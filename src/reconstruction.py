"""Orquestrador do pipeline da Issue #4: segmentação, plano de apoio e reconstrução 3D.

Integra os módulos ``src.segmentation``, ``src.plane`` e ``src.pointcloud``
sem duplicar a reprojeção pela matriz ``Q`` (reutilizando ``DepthResult``),
sem preencher disparidades ausentes e sem classificar a reconstrução como
dimensionalmente precisa antes da validação física da Issue #8.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src.calibration import StereoCalibrationResult
from src.capture import PackMeasureError, StereoPair
from src.depth import DepthResult
from src.plane import (
    PLANE_REFERENCE_DEFAULT_PATH,
    ChessboardPlaneConfig,
    PlaneEstimationError,
    PlaneEstimationResult,
    RansacPlaneConfig,
    estimate_plane_from_chessboard_pair,
    estimate_plane_ransac,
    load_and_validate_plane_reference,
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
    SegmentationConfig,
    SegmentationResult,
    segment_object,
)

logger = logging.getLogger(__name__)

PLANE_METHODS: Tuple[str, ...] = ("chessboard", "ransac", "saved_reference", "none")

DEFAULT_VALIDATION_DISCLAIMER = (
    "Reconstrução 3D concluída sem validação dimensional física. "
    "A precisão métrica definitiva depende da recalibração e validação física (Issue #8)."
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
# Modelos de Dados e Configuração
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


# ============================================================================
# Orquestração do Pipeline
# ============================================================================


def _resolve_plane_estimation(
    cfg: ReconstructionConfig,
    scene_cloud: PointCloud,
    object_cloud_raw: PointCloud,
    seg_result: SegmentationResult,
    rect_result: RectificationResult,
    calibration: Optional[StereoCalibrationResult],
    background_cloud: Optional[PointCloud],
    chessboard_pair: Optional[StereoPair],
    saved_plane_path: Union[str, Path],
    expected_setup_id: Optional[str],
    precomputed_plane_result: Optional[PlaneEstimationResult],
) -> PlaneEstimationResult:
    """Resolve a estimação do plano de apoio conforme a estratégia escolhida."""
    if precomputed_plane_result is not None:
        return precomputed_plane_result

    method = cfg.plane_method
    if method == "none":
        return PlaneEstimationResult(
            success=False,
            method="none",
            source_description="desativado",
            quality_status="unavailable",
            failure_reason="Estimação de plano desativada pelo usuário.",
        )

    if method == "chessboard":
        if chessboard_pair is None or calibration is None:
            return PlaneEstimationResult(
                success=False,
                method="chessboard",
                quality_status="unavailable",
                failure_reason=(
                    "Estratégia 'chessboard' exige captura do tabuleiro apoiado na mesa "
                    "e calibração estéreo carregada."
                ),
            )
        return estimate_plane_from_chessboard_pair(
            pair=chessboard_pair,
            calibration=calibration,
            maps=rect_result.maps,
            config=cfg.chessboard_plane,
            source_pair_id="chessboard_plane_pair",
        )

    if method == "saved_reference":
        if calibration is None:
            return PlaneEstimationResult(
                success=False,
                method="saved_reference",
                quality_status="unavailable",
                failure_reason="Carregamento de referência salva exige calibração estéreo ativa.",
            )
        try:
            plane_res, _ = load_and_validate_plane_reference(
                calibration=calibration,
                maps=rect_result.maps,
                filepath=saved_plane_path,
                expected_setup_id=expected_setup_id,
            )
            return plane_res
        except PlaneEstimationError as exc:
            return PlaneEstimationResult(
                success=False,
                method="saved_reference",
                quality_status="unavailable",
                failure_reason=str(exc),
            )

    # Estratégia alternativa: RANSAC
    return estimate_plane_ransac(
        scene_cloud=scene_cloud,
        object_mask=seg_result.visual_mask,
        background_cloud=background_cloud,
        object_cloud=object_cloud_raw,
        config=cfg.ransac_plane,
    )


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
) -> ReconstructionResult:
    """Executa segmentação 2D, reconstrução de nuvem 3D, plano de apoio e filtragem."""
    cfg = config if config is not None else ReconstructionConfig()
    cfg.validate()

    t0 = time.perf_counter()

    # 1. Segmentação 2D (separada da máscara de profundidade válida)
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
    )

    # 2. Construção das nuvens (cena completa e objeto) sem duplicar matriz Q
    scene_cloud, object_cloud_raw = build_scene_and_object_clouds(
        depth_result=depth_result,
        left_rectified=rect_result.left_rectified,
        object_visual_mask=seg_result.visual_mask,
        bounds=cfg.bounds,
    )

    bg_cloud: Optional[PointCloud] = None
    if background_rect_result is not None and background_depth_result is not None:
        bg_cloud = build_point_cloud(
            depth_result=background_depth_result,
            left_rectified=background_rect_result.left_rectified,
            bounds=cfg.bounds,
            mask=None,
        )

    # 3. Estimação do plano de apoio
    plane_result = _resolve_plane_estimation(
        cfg=cfg,
        scene_cloud=scene_cloud,
        object_cloud_raw=object_cloud_raw,
        seg_result=seg_result,
        rect_result=rect_result,
        calibration=calibration,
        background_cloud=bg_cloud,
        chessboard_pair=chessboard_pair,
        saved_plane_path=saved_plane_path,
        expected_setup_id=expected_setup_id,
        precomputed_plane_result=precomputed_plane_result,
    )

    # 4. Filtragem da nuvem do objeto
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

    # 5. Consolidação de indicadores de qualidade e avisos
    warnings: List[str] = list(seg_result.warnings)
    warnings.extend(plane_result.warnings)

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
    )
