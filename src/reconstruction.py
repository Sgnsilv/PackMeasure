"""Orquestrador do pipeline da Issue #4: segmentação, plano de apoio e reconstrução 3D.

Integra os módulos ``src.segmentation``, ``src.plane`` e ``src.pointcloud``
sem duplicar a reprojeção pela matriz ``Q`` (reutilizando ``DepthResult``),
sem preencher disparidades ausentes, validando incondicionalmente o fundo vazio
(inclusive quando usado apenas pelo RANSAC) e emitindo elegibilidade estruturada
para medição automática sem confundir elegibilidade algorítmica com precisão
dimensional validada fisicamente (Issue #8).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.calibration import StereoCalibrationResult
from src.capture import PackMeasureError, StereoPair
from src.depth import DepthResult
from src.plane import (
    PLANE_REFERENCE_DEFAULT_PATH,
    ChessboardPlaneConfig,
    IncompatiblePlaneReferenceError,
    PlaneCompatibilityResult,
    PlaneEstimationError,
    PlaneEstimationResult,
    RansacPlaneConfig,
    compute_calibration_fingerprint,
    estimate_plane_from_chessboard_pair,
    estimate_plane_ransac,
    load_and_validate_plane_reference,
    load_plane_reference,
    validate_plane_reference_compatibility,
)
from src.pointcloud import (
    PointCloud,
    PointCloudBounds,
    PointCloudFilterConfig,
    PointCloudFilterResult,
    build_point_cloud,
    build_scene_and_object_clouds,
    filter_object_point_cloud,
)
from src.rectification import RectificationResult
from src.segmentation import (
    BG_COMPAT_KNOWN_INCOMPATIBLE,
    BG_COMPAT_UNKNOWN_PHYSICAL,
    BackgroundCompatibilityResult,
    SegmentationConfig,
    SegmentationResult,
    segment_object,
    validate_background_compatibility,
)

logger = logging.getLogger(__name__)

PLANE_METHODS: Tuple[str, ...] = ("chessboard", "ransac", "saved_reference", "none")

DEFAULT_VALIDATION_DISCLAIMER = (
    "Reconstrução 3D concluída sem validação dimensional física. "
    "A precisão métrica definitiva depende da recalibração e validação física (Issue #8)."
)

DEFAULT_ELIGIBILITY_DISCLAIMER = (
    "Elegibilidade algorítmica indica apenas que a segmentação, o plano de apoio e a "
    "nuvem 3D atendem aos pré-requisitos computacionais para medição. Ela NÃO equivale "
    "a precisão dimensional validada fisicamente, que ocorrerá exclusivamente na Issue #8."
)


# ============================================================================
# Exceções Customizadas
# ============================================================================


class ReconstructionError(PackMeasureError):
    """Exceção base para o pipeline integrado da Issue #4."""

    pass


class ReconstructionConfigError(ReconstructionError):
    """Parâmetros inválidos no pipeline de reconstrução."""

    pass


# ============================================================================
# Modelos de Dados, Configuração e Elegibilidade
# ============================================================================


@dataclass
class ReconstructionConfig:
    """Configuração integrada de segmentação, plano de apoio e filtragem 3D."""

    bounds: PointCloudBounds = field(default_factory=PointCloudBounds)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    plane_method: str = "ransac"
    chessboard_plane: ChessboardPlaneConfig = field(default_factory=ChessboardPlaneConfig)
    ransac_plane: RansacPlaneConfig = field(default_factory=RansacPlaneConfig)
    filtering: PointCloudFilterConfig = field(default_factory=PointCloudFilterConfig)
    low_coverage_warning_pct: float = 40.0
    critical_coverage_warning_pct: float = 20.0
    min_recommended_points: int = 100

    def validate(self) -> None:
        self.bounds.validate()
        self.segmentation.validate()
        if self.plane_method not in PLANE_METHODS:
            raise ReconstructionConfigError(
                f"Método de plano inválido: {self.plane_method!r}. Opções: {PLANE_METHODS}."
            )
        self.chessboard_plane.validate()
        self.ransac_plane.validate()
        self.filtering.validate()
        if float(self.critical_coverage_warning_pct) > float(self.low_coverage_warning_pct):
            raise ReconstructionConfigError(
                "critical_coverage_warning_pct não pode exceder low_coverage_warning_pct."
            )
        if int(self.min_recommended_points) < 1:
            raise ReconstructionConfigError("min_recommended_points deve ser >= 1.")


@dataclass
class MeasurementEligibility:
    """Indicador estruturado de elegibilidade algorítmica para medição automática."""

    eligible: bool
    status: str  # "eligible_algorithmic" | "blocked"
    blocking_codes: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    advisory_warnings: List[str] = field(default_factory=list)
    dimensional_accuracy_validated: bool = False
    disclaimer: str = DEFAULT_ELIGIBILITY_DISCLAIMER


@dataclass
class ReconstructionQuality:
    """Indicadores consolidados de qualidade da segmentação, plano e nuvem 3D."""

    visual_mask_area_px: int
    visual_mask_area_pct_valid: float
    object_valid_depth_pixels: int
    object_depth_coverage_pct: float
    scene_point_count: int
    initial_point_count: int
    final_point_count: int
    retained_point_pct: float
    removed_by_step: Dict[str, int]
    plane_available: bool
    plane_method: str
    plane_normal: Optional[Tuple[float, float, float]]
    plane_d: Optional[float]
    plane_rmse_m: Optional[float]
    plane_max_residual_m: Optional[float]
    plane_inlier_count: int
    plane_inlier_ratio: Optional[float]
    plane_quality_status: str
    warnings: List[str] = field(default_factory=list)
    dimensional_accuracy_validated: bool = False
    validation_disclaimer: str = DEFAULT_VALIDATION_DISCLAIMER
    eligible_for_measurement: bool = False
    eligibility_status: str = "blocked"
    blocking_reasons: List[str] = field(default_factory=list)
    background_compatibility_status: Optional[str] = None


@dataclass
class ReconstructionResult:
    """Saída completa do pipeline de segmentação e reconstrução 3D (Issue #4)."""

    segmentation: SegmentationResult
    plane_result: PlaneEstimationResult
    scene_cloud: PointCloud
    object_cloud_raw: PointCloud
    filter_result: PointCloudFilterResult
    object_cloud_filtered: PointCloud
    quality: ReconstructionQuality
    total_time_ms: float
    eligibility: MeasurementEligibility = field(
        default_factory=lambda: MeasurementEligibility(eligible=False, status="blocked")
    )
    background_compatibility: Optional[BackgroundCompatibilityResult] = None
    plane_compatibility: Optional[PlaneCompatibilityResult] = None


# ============================================================================
# Avaliação de Elegibilidade e Compatibilidade
# ============================================================================


def evaluate_measurement_eligibility(
    seg_result: SegmentationResult,
    plane_result: PlaneEstimationResult,
    object_cloud_filtered: PointCloud,
    config: ReconstructionConfig,
    background_compatibility: Optional[BackgroundCompatibilityResult] = None,
    plane_compatibility: Optional[PlaneCompatibilityResult] = None,
    known_incompatibilities: Optional[Sequence[str]] = None,
    advisory_warnings: Optional[Sequence[str]] = None,
) -> MeasurementEligibility:
    """Avalia se a reconstrução está algoritmicamente elegível para medição (Issue #5)."""
    blocking_codes: List[str] = []
    blocking_reasons: List[str] = []
    advisories: List[str] = list(advisory_warnings) if advisory_warnings else []

    def _block(code: str, reason: str) -> None:
        if code not in blocking_codes:
            blocking_codes.append(code)
        blocking_reasons.append(reason)

    # 1. Plano de apoio válido e confirmado como referência física da mesa
    if not plane_result.success or plane_result.plane is None:
        reason = plane_result.failure_reason or "Plano de apoio indisponível."
        _block("no_valid_support_plane", f"Ausência de plano de apoio válido: {reason}")
    elif not plane_result.is_physical_table_reference:
        _block(
            "unconfirmed_diagnostic_plane",
            "Plano estimado não foi confirmado como superfície física da mesa da montagem "
            "(uso apenas diagnóstico).",
        )

    # 2. Máscara visual e ambiguidade da segmentação
    if seg_result.visual_area_px <= 0:
        _block("empty_visual_mask", "Máscara visual do objeto está vazia (0 px).")

    if seg_result.is_ambiguous:
        _block(
            "ambiguous_segmentation",
            "Segmentação ambígua não resolvida (múltiplas componentes competitivas detectadas).",
        )

    # 3. Nuvem final e cobertura crítica de profundidade
    min_pts = int(config.min_recommended_points)
    if object_cloud_filtered.size <= 0:
        _block("empty_or_insufficient_cloud", "Nuvem 3D final do objeto está vazia (0 pontos).")
    elif object_cloud_filtered.size < min_pts:
        _block(
            "empty_or_insufficient_cloud",
            f"Nuvem 3D final insuficiente ({object_cloud_filtered.size} pts < mínimo configurado {min_pts} pts).",
        )

    cov_pct = (
        float(seg_result.depth_coverage_pct)
        if seg_result.depth_coverage_pct is not None
        else 0.0
    )
    if seg_result.visual_area_px > 0 and cov_pct < float(config.critical_coverage_warning_pct):
        _block(
            "critically_low_depth_coverage",
            f"Cobertura de profundidade criticamente baixa no objeto ({cov_pct:.1f}% < "
            f"{config.critical_coverage_warning_pct:.1f}%).",
        )

    # 4. Incompatibilidades geométricas conhecidas
    if background_compatibility is not None:
        if background_compatibility.status == BG_COMPAT_KNOWN_INCOMPATIBLE or not background_compatibility.compatible:
            detail = " ; ".join(background_compatibility.reasons) or "fundo incompatível"
            _block("known_geometric_incompatibility", f"Incompatibilidade geométrica do fundo: {detail}")
        elif background_compatibility.status == BG_COMPAT_UNKNOWN_PHYSICAL:
            advisories.append(
                "Fundo offline sem metadados completos de sessão (compatibilidade física desconhecida)."
            )

    if plane_compatibility is not None and not plane_compatibility.compatible:
        detail = " ; ".join(plane_compatibility.reasons) or "referência de plano incompatível"
        _block("known_geometric_incompatibility", f"Incompatibilidade da referência de plano: {detail}")

    if known_incompatibilities:
        for inc in known_incompatibilities:
            if inc and str(inc).strip():
                _block("known_geometric_incompatibility", str(inc).strip())

    eligible = len(blocking_codes) == 0
    return MeasurementEligibility(
        eligible=eligible,
        status="eligible_algorithmic" if eligible else "blocked",
        blocking_codes=blocking_codes,
        blocking_reasons=blocking_reasons,
        advisory_warnings=advisories,
        dimensional_accuracy_validated=False,
        disclaimer=DEFAULT_ELIGIBILITY_DISCLAIMER,
    )


def _build_empty_segmentation_on_bg_incompatibility(
    rect_result: RectificationResult,
    depth_result: DepthResult,
    cfg: SegmentationConfig,
    bg_compat: BackgroundCompatibilityResult,
) -> SegmentationResult:
    """Constrói ``SegmentationResult`` vazio preservando diagnóstico quando fundo é incompatível."""
    h, w = rect_result.left_rectified.shape[:2]
    vm = rect_result.valid_mask_left.astype(bool)
    dm = depth_result.valid_mask.astype(bool).copy()
    empty = np.zeros((h, w), dtype=bool)
    warnings = list(bg_compat.warnings)
    warnings.append(
        "Segmentação por subtração de fundo bloqueada por incompatibilidade geométrica/sessão: "
        + (" ; ".join(bg_compat.reasons) or "fundo incompatível.")
    )
    return SegmentationResult(
        strategy_used=cfg.strategy,
        visual_mask=empty,
        depth_valid_mask=dm,
        object_depth_mask=empty.copy(),
        raw_foreground_mask=empty.copy(),
        diff_or_score_map=None,
        roi_xywh=cfg.roi_xywh,
        components=[],
        selected_component_labels=[],
        visual_area_px=0,
        valid_image_area_px=max(1, int(np.count_nonzero(vm))),
        visual_area_pct_valid=0.0,
        depth_valid_pixels_in_object=0,
        depth_coverage_pct=0.0,
        is_ambiguous=False,
        warnings=warnings,
        background_compatibility=bg_compat,
        compute_time_ms=0.0,
    )


def _resolve_plane_estimation(
    cfg: ReconstructionConfig,
    scene_cloud: PointCloud,
    object_cloud_raw: PointCloud,
    seg_result: SegmentationResult,
    rect_result: RectificationResult,
    calibration: Optional[StereoCalibrationResult],
    background_cloud: Optional[PointCloud],
    background_provided: bool,
    bg_compat: Optional[BackgroundCompatibilityResult],
    chessboard_pair: Optional[StereoPair],
    saved_plane_path: Union[str, Path],
    expected_setup_id: Optional[str],
    require_physical_table_reference: bool,
    precomputed_plane_result: Optional[PlaneEstimationResult],
) -> Tuple[PlaneEstimationResult, Optional[PlaneCompatibilityResult]]:
    """Resolve a estimação do plano de apoio e sua compatibilidade."""
    if precomputed_plane_result is not None:
        return precomputed_plane_result, None

    method = cfg.plane_method
    if method == "none":
        return (
            PlaneEstimationResult(
                success=False,
                method="none",
                source_description="desativado",
                quality_status="unavailable",
                failure_reason="Estimação de plano desativada pelo usuário.",
            ),
            None,
        )

    if method == "chessboard":
        if chessboard_pair is None or calibration is None:
            return (
                PlaneEstimationResult(
                    success=False,
                    method="chessboard",
                    quality_status="unavailable",
                    failure_reason=(
                        "Estratégia 'chessboard' exige captura do tabuleiro apoiado na mesa "
                        "e calibração estéreo carregada."
                    ),
                ),
                None,
            )
        return (
            estimate_plane_from_chessboard_pair(
                pair=chessboard_pair,
                calibration=calibration,
                maps=rect_result.maps,
                config=cfg.chessboard_plane,
                source_pair_id="chessboard_plane_pair",
            ),
            None,
        )

    if method == "saved_reference":
        if calibration is None:
            return (
                PlaneEstimationResult(
                    success=False,
                    method="saved_reference",
                    quality_status="unavailable",
                    failure_reason="Carregamento de referência salva exige calibração estéreo ativa.",
                ),
                None,
            )
        try:
            plane_res, compat = load_and_validate_plane_reference(
                calibration=calibration,
                maps=rect_result.maps,
                filepath=saved_plane_path,
                expected_setup_id=expected_setup_id,
                require_physical_table_reference=require_physical_table_reference,
            )
            return plane_res, compat
        except IncompatiblePlaneReferenceError as exc:
            try:
                ref = load_plane_reference(saved_plane_path)
                compat = validate_plane_reference_compatibility(
                    reference=ref,
                    calibration=calibration,
                    maps=rect_result.maps,
                    expected_setup_id=expected_setup_id,
                    require_physical_table_reference=require_physical_table_reference,
                )
            except Exception:
                compat = None
            return (
                PlaneEstimationResult(
                    success=False,
                    method="saved_reference",
                    quality_status="unavailable",
                    failure_reason=str(exc),
                ),
                compat,
            )
        except PlaneEstimationError as exc:
            return (
                PlaneEstimationResult(
                    success=False,
                    method="saved_reference",
                    quality_status="unavailable",
                    failure_reason=str(exc),
                ),
                None,
            )

    # Estratégia alternativa: RANSAC (recusa explicitamente se fundo fornecido for incompatível)
    if (
        background_provided
        and bg_compat is not None
        and (bg_compat.status == BG_COMPAT_KNOWN_INCOMPATIBLE or not bg_compat.compatible)
    ):
        reason = " ; ".join(bg_compat.reasons) or "Captura de fundo incompatível."
        return (
            PlaneEstimationResult(
                success=False,
                method="ransac",
                source_description="background_cloud (incompativel)",
                quality_status="unavailable",
                warnings=list(bg_compat.warnings),
                failure_reason=f"Fundo vazio rejeitado para RANSAC: {reason}",
            ),
            None,
        )

    ransac_res = estimate_plane_ransac(
        scene_cloud=scene_cloud,
        object_mask=seg_result.visual_mask,
        background_cloud=background_cloud,
        object_cloud=object_cloud_raw,
        config=cfg.ransac_plane,
    )
    if bg_compat is not None and bg_compat.warnings:
        for w_msg in bg_compat.warnings:
            if w_msg not in ransac_res.warnings:
                ransac_res.warnings.append(w_msg)
    return ransac_res, None


# ============================================================================
# Orquestração Principal
# ============================================================================


def run_reconstruction_pipeline(
    rect_result: RectificationResult,
    depth_result: DepthResult,
    config: Optional[ReconstructionConfig] = None,
    calibration: Optional[StereoCalibrationResult] = None,
    background_rect_result: Optional[RectificationResult] = None,
    background_depth_result: Optional[DepthResult] = None,
    chessboard_pair: Optional[StereoPair] = None,
    saved_plane_path: Union[str, Path] = PLANE_REFERENCE_DEFAULT_PATH,
    expected_setup_id: Optional[str] = None,
    precomputed_plane_result: Optional[PlaneEstimationResult] = None,
    current_setup_id: Optional[str] = None,
    background_setup_id: Optional[str] = None,
    background_calibration_fingerprint: Optional[str] = None,
    known_incompatibilities: Optional[Sequence[str]] = None,
    require_physical_table_reference: bool = True,
) -> ReconstructionResult:
    """Executa segmentação 2D, validação do fundo, plano de apoio, filtragem 3D e elegibilidade."""
    cfg = config if config is not None else ReconstructionConfig()
    cfg.validate()

    t0 = time.perf_counter()

    eff_setup_id = expected_setup_id if expected_setup_id is not None else current_setup_id
    cur_calib_fp = (
        compute_calibration_fingerprint(calibration)
        if calibration is not None
        else None
    )

    # 1. Validação incondicional do fundo vazio quando fornecido (inclusive só para RANSAC)
    bg_compat: Optional[BackgroundCompatibilityResult] = None
    background_provided = background_rect_result is not None
    if background_rect_result is not None:
        bg_compat = validate_background_compatibility(
            current_left_rectified=rect_result.left_rectified,
            background_left_rectified=background_rect_result.left_rectified,
            valid_mask_left=rect_result.valid_mask_left,
            current_cache_key=rect_result.maps.cache_key,
            background_cache_key=background_rect_result.maps.cache_key,
            current_setup_id=current_setup_id,
            background_setup_id=background_setup_id,
            current_calibration_fingerprint=cur_calib_fp,
            background_calibration_fingerprint=background_calibration_fingerprint,
        )
        if (
            background_depth_result is not None
            and background_depth_result.points_3d_m.shape[:2] != rect_result.left_rectified.shape[:2]
        ):
            bg_compat.compatible = False
            bg_compat.status = BG_COMPAT_KNOWN_INCOMPATIBLE
            bg_compat.reasons.append(
                f"Mapa de profundidade do fundo ({background_depth_result.points_3d_m.shape[:2]}) "
                f"tem resolução distinta da cena atual ({rect_result.left_rectified.shape[:2]})."
            )

    # 2. Segmentação 2D (separada da máscara de profundidade válida)
    if (
        cfg.segmentation.strategy == "background_subtraction"
        and bg_compat is not None
        and (bg_compat.status == BG_COMPAT_KNOWN_INCOMPATIBLE or not bg_compat.compatible)
    ):
        seg_result = _build_empty_segmentation_on_bg_incompatibility(
            rect_result=rect_result,
            depth_result=depth_result,
            cfg=cfg.segmentation,
            bg_compat=bg_compat,
        )
    else:
        bg_left = (
            background_rect_result.left_rectified
            if background_rect_result is not None
            else None
        )
        bg_key = (
            background_rect_result.maps.cache_key
            if background_rect_result is not None
            else None
        )
        seg_result = segment_object(
            left_rectified=rect_result.left_rectified,
            config=cfg.segmentation,
            valid_mask_left=rect_result.valid_mask_left,
            depth_valid_mask=depth_result.valid_mask,
            background_left_rectified=bg_left,
            current_rectification_key=rect_result.maps.cache_key,
            background_rectification_key=bg_key,
            current_setup_id=current_setup_id,
            background_setup_id=background_setup_id,
            current_calibration_fingerprint=cur_calib_fp,
            background_calibration_fingerprint=background_calibration_fingerprint,
        )
        if bg_compat is None and seg_result.background_compatibility is not None:
            bg_compat = seg_result.background_compatibility

    # 3. Construção das nuvens (cena completa e objeto) sem duplicar matriz Q
    scene_cloud, object_cloud_raw = build_scene_and_object_clouds(
        depth_result=depth_result,
        left_rectified=rect_result.left_rectified,
        object_visual_mask=seg_result.visual_mask,
        bounds=cfg.bounds,
    )

    bg_cloud: Optional[PointCloud] = None
    if (
        background_rect_result is not None
        and background_depth_result is not None
        and bg_compat is not None
        and bg_compat.compatible
    ):
        bg_cloud = build_point_cloud(
            depth_result=background_depth_result,
            left_rectified=background_rect_result.left_rectified,
            bounds=cfg.bounds,
            mask=None,
        )

    # 4. Estimação do plano de apoio
    plane_result, plane_compat = _resolve_plane_estimation(
        cfg=cfg,
        scene_cloud=scene_cloud,
        object_cloud_raw=object_cloud_raw,
        seg_result=seg_result,
        rect_result=rect_result,
        calibration=calibration,
        background_cloud=bg_cloud,
        background_provided=background_provided,
        bg_compat=bg_compat,
        chessboard_pair=chessboard_pair,
        saved_plane_path=saved_plane_path,
        expected_setup_id=eff_setup_id,
        require_physical_table_reference=require_physical_table_reference,
        precomputed_plane_result=precomputed_plane_result,
    )

    # 5. Filtragem da nuvem do objeto
    filter_cfg = cfg.filtering
    if filter_cfg.bounds is None:
        filter_cfg = PointCloudFilterConfig(
            bounds=cfg.bounds,
            reject_below_plane=cfg.filtering.reject_below_plane,
            below_plane_tolerance_m=cfg.filtering.below_plane_tolerance_m,
            remove_plane_points=cfg.filtering.remove_plane_points,
            plane_distance_threshold_m=cfg.filtering.plane_distance_threshold_m,
            enable_sor=cfg.filtering.enable_sor,
            sor_k_neighbors=cfg.filtering.sor_k_neighbors,
            sor_std_ratio=cfg.filtering.sor_std_ratio,
            preserve_extremities=cfg.filtering.preserve_extremities,
            extremity_percentile=cfg.filtering.extremity_percentile,
            extremity_min_close_neighbors=cfg.filtering.extremity_min_close_neighbors,
            extremity_radius_factor=cfg.filtering.extremity_radius_factor,
            extremity_max_relaxed_factor=cfg.filtering.extremity_max_relaxed_factor,
            enable_cluster_removal=cfg.filtering.enable_cluster_removal,
            cluster_radius_m=cfg.filtering.cluster_radius_m,
            min_cluster_points=cfg.filtering.min_cluster_points,
            min_cluster_ratio=cfg.filtering.min_cluster_ratio,
        )
    filter_result = filter_object_point_cloud(
        cloud=object_cloud_raw,
        plane=plane_result.plane if plane_result.success else None,
        config=filter_cfg,
    )
    object_cloud_filtered = filter_result.filtered_cloud

    # 6. Consolidação de indicadores de qualidade, avisos e elegibilidade
    warnings: List[str] = list(seg_result.warnings)
    for pw in plane_result.warnings:
        if pw not in warnings:
            warnings.append(pw)
    if bg_compat is not None:
        for bw in bg_compat.warnings:
            if bw not in warnings:
                warnings.append(bw)

    if not plane_result.success and cfg.plane_method != "none":
        warnings.append(
            f"Plano de apoio indisponível ({plane_result.method}): "
            f"{plane_result.failure_reason or 'evidência insuficiente'}. "
            "Filtragem executada sem referência planar."
        )

    cov_pct = (
        float(seg_result.depth_coverage_pct)
        if seg_result.depth_coverage_pct is not None
        else 0.0
    )
    if seg_result.visual_area_px == 0:
        warnings.append("Máscara visual do objeto vazia; nenhum ponto 3D pôde ser associado.")
    elif cov_pct < float(cfg.critical_coverage_warning_pct):
        warnings.append(
            f"Cobertura de profundidade crítica no objeto ({cov_pct:.1f}% < "
            f"{cfg.critical_coverage_warning_pct:.1f}%): reconstrução muito esparsa."
        )
    elif cov_pct < float(cfg.low_coverage_warning_pct):
        warnings.append(
            f"Cobertura de profundidade baixa no objeto ({cov_pct:.1f}% < "
            f"{cfg.low_coverage_warning_pct:.1f}%): parte do objeto sem disparidade confiável."
        )

    if object_cloud_filtered.size < int(cfg.min_recommended_points):
        warnings.append(
            f"Nuvem final filtrada possui apenas {object_cloud_filtered.size} pontos "
            f"(< mínimo recomendado {cfg.min_recommended_points})."
        )

    eligibility = evaluate_measurement_eligibility(
        seg_result=seg_result,
        plane_result=plane_result,
        object_cloud_filtered=object_cloud_filtered,
        config=cfg,
        background_compatibility=bg_compat,
        plane_compatibility=plane_compat,
        known_incompatibilities=known_incompatibilities,
        advisory_warnings=warnings,
    )

    initial_cnt = object_cloud_raw.size
    final_cnt = object_cloud_filtered.size
    retained_pct = 100.0 * float(final_cnt) / float(initial_cnt) if initial_cnt > 0 else 0.0

    plane_obj = plane_result.plane if plane_result.success else None
    plane_res = plane_result.residuals if plane_result.success else None

    quality = ReconstructionQuality(
        visual_mask_area_px=seg_result.visual_area_px,
        visual_mask_area_pct_valid=seg_result.visual_area_pct_valid,
        object_valid_depth_pixels=seg_result.depth_valid_pixels_in_object,
        object_depth_coverage_pct=cov_pct,
        scene_point_count=scene_cloud.size,
        initial_point_count=initial_cnt,
        final_point_count=final_cnt,
        retained_point_pct=retained_pct,
        removed_by_step=filter_result.removed_by_step(),
        plane_available=bool(plane_result.success and plane_obj is not None),
        plane_method=plane_result.method,
        plane_normal=(
            (float(plane_obj.normal[0]), float(plane_obj.normal[1]), float(plane_obj.normal[2]))
            if plane_obj is not None
            else None
        ),
        plane_d=float(plane_obj.d) if plane_obj is not None else None,
        plane_rmse_m=float(plane_res.rmse_m) if plane_res is not None else None,
        plane_max_residual_m=float(plane_res.max_abs_m) if plane_res is not None else None,
        plane_inlier_count=int(plane_result.points_used) if plane_result.success else 0,
        plane_inlier_ratio=plane_result.inlier_ratio if plane_result.success else None,
        plane_quality_status=plane_result.quality_status,
        warnings=warnings,
        dimensional_accuracy_validated=False,
        validation_disclaimer=DEFAULT_VALIDATION_DISCLAIMER,
        eligible_for_measurement=eligibility.eligible,
        eligibility_status=eligibility.status,
        blocking_reasons=list(eligibility.blocking_reasons),
        background_compatibility_status=bg_compat.status if bg_compat is not None else None,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ReconstructionResult(
        segmentation=seg_result,
        plane_result=plane_result,
        scene_cloud=scene_cloud,
        object_cloud_raw=object_cloud_raw,
        filter_result=filter_result,
        object_cloud_filtered=object_cloud_filtered,
        quality=quality,
        total_time_ms=elapsed_ms,
        eligibility=eligibility,
        background_compatibility=bg_compat,
        plane_compatibility=plane_compat,
    )
