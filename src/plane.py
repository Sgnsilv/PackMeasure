"""Módulo de estimação, validação e persistência do plano de apoio no PackMeasure.

Implementa duas estratégias complementares no referencial da câmera esquerda
retificada (``rectified_left_camera_m``, unidades em metros):

    1. **Estratégia principal — Tabuleiro de referência** (``estimate_plane_from_chessboard``):
       Detecta os cantos correspondentes de um tabuleiro apoiado horizontalmente sobre
       a mesa, triangula-os com a geometria estéreo calibrada (``cv2.triangulatePoints``),
       ajusta o plano por SVD, compensa a espessura física do suporte do tabuleiro
       (``board_thickness_m``) e persiste a referência localmente vinculada à calibração
       e à geometria da montagem.

    2. **Estratégia alternativa — RANSAC 3D** (``estimate_plane_ransac``):
       Estima o plano a partir de pontos 3D válidos externos ao objeto (ou de uma
       captura do cenário vazio), refina os parâmetros por SVD nos inliers, orienta
       a normal consistentemente para o lado onde o objeto está apoiado e evita aceitar
       uma face do próprio objeto como plano da mesa.

Convenção Matemática do Plano e Compensação da Espessura:
    ``n · X + d = 0``, com ``||n|| = 1`` e ``X = (X, Y, Z)`` em metros.
    Altura assinada acima do plano: ``h(X) = n · X + d``.
    A normal ``n`` é orientada para o semiespaço da origem da câmera esquerda retificada
    (lado onde o objeto está apoiado), garantindo ``h(0, 0, 0) = d > 0``.

    Quando um tabuleiro rígido de espessura ``t = board_thickness_m >= 0`` repousa
    horizontalmente sobre a mesa, os cantos detectados pertencem à face superior
    do tabuleiro (``n · X_board + d_board = 0``), enquanto a superfície real da
    mesa está deslocada de ``-t · n`` (abaixo do tabuleiro):
        ``X_table = X_board - t · n``
    Substituindo na equação do plano da mesa ``n · X_table + d_table = 0``:
        ``n · (X_board - t · n) + d_table = 0``
        ``(n · X_board) - t · ||n||^2 + d_table = 0``
        ``(-d_board) - t + d_table = 0  ==>  d_table = d_board + t``.
    Logo, ``h_table(X_board) = n · X_board + d_board + t = +t > 0`` (a face superior
    do tabuleiro fica exatamente ``+t`` metros acima da mesa real) e a distância da
    câmera à mesa aumenta para ``d_table = d_board + t > d_board``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.calibration import (
    ChessboardConfig,
    StereoCalibrationResult,
    detect_stereo_corners,
)
from src.capture import PackMeasureError, StereoPair
from src.pointcloud import PointCloud
from src.rectification import RectificationMaps

logger = logging.getLogger(__name__)

PLANE_STORAGE_VERSION = "1.0"
PLANE_REFERENCE_DEFAULT_PATH = Path("data/calibration/support_plane.json")

PLANE_REFERENCE_USAGE_PHYSICAL = "physical_table_reference"
PLANE_REFERENCE_USAGE_DIAGNOSTIC = "diagnostic_only"

COMPATIBILITY_CONFIRMED_METADATA = "confirmed_by_metadata"
COMPATIBILITY_UNKNOWN_PHYSICAL = "unknown_physical_compatibility"
COMPATIBILITY_KNOWN_INCOMPATIBLE = "known_incompatible"


# ============================================================================
# Exceções Customizadas
# ============================================================================


class PlaneEstimationError(PackMeasureError):
    """Exceção base para estimação do plano de apoio."""

    pass


class PlaneConfigError(PlaneEstimationError):
    """Parâmetros inválidos de configuração da estimação de plano."""

    pass


class PlanePersistenceError(PlaneEstimationError):
    """Falha ao salvar ou carregar referência persistida de plano."""

    pass


class IncompatiblePlaneReferenceError(PlanePersistenceError):
    """Referência de plano salva incompatível com a calibração/montagem atual."""

    pass


# ============================================================================
# Modelos de Dados e Configuração
# ============================================================================


@dataclass
class SupportPlane:
    """Representação normalizada do plano de apoio ``n · P + d = 0`` em metros."""

    normal: np.ndarray
    d: float
    centroid: np.ndarray
    coordinate_frame: str = "rectified_left_camera_m"

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=np.float64).reshape(3)
        c = np.asarray(self.centroid, dtype=np.float64).reshape(3)
        if not (np.all(np.isfinite(n)) and np.all(np.isfinite(c)) and np.isfinite(self.d)):
            raise PlaneEstimationError("Parâmetros do plano contêm valores não finitos.")
        norm = float(np.linalg.norm(n))
        if norm <= 1e-12:
            raise PlaneEstimationError("Vetor normal do plano tem norma nula.")
        self.normal = n / norm
        self.d = float(self.d) / norm
        self.centroid = c

    def signed_distances(self, points_xyz: np.ndarray) -> np.ndarray:
        """Calcula altura assinada ``n · P + d`` (positiva no lado do objeto)."""
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64)
        return pts @ self.normal + self.d

    def abs_distances(self, points_xyz: np.ndarray) -> np.ndarray:
        """Calcula distância ortogonal absoluta ``|n · P + d|`` em metros."""
        return np.abs(self.signed_distances(points_xyz))

    def project_points(self, points_xyz: np.ndarray) -> np.ndarray:
        """Projeta ortogonalmente pontos 3D sobre o plano."""
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        signed = self.signed_distances(pts)[:, None]
        return pts - signed * self.normal[None, :]

    def tangent_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """Retorna dois vetores tangentes ortonormais ``(u, v)`` paralelos ao plano."""
        n = self.normal
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(n, ref))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(n, ref)
        u = u / float(np.linalg.norm(u))
        v = np.cross(n, u)
        v = v / float(np.linalg.norm(v))
        return u, v

    def shift_along_normal(self, offset_m: float) -> "SupportPlane":
        """Desloca o plano ao longo de ``+n`` por ``offset_m`` metros.

        Demonstração para ``n · X + d = 0`` (``||n|| = 1``):
            Para ``X' = X + offset_m * n``, tem-se:
            ``n · X' + d' = (n · X) + offset_m + d' = -d + offset_m + d' = 0``
            Logo ``d' = d - offset_m``.
            Em particular, quando a mesa real está ``t = board_thickness_m >= 0`` abaixo
            da face superior do tabuleiro (``offset_m = -t``), obtém-se exatamente
            ``d_table = d_board + t``.
        """
        if not np.isfinite(offset_m):
            raise PlaneConfigError(f"offset_m inválido: {offset_m!r}.")
        proj_centroid = self.project_points(self.centroid.reshape(1, 3))[0]
        new_centroid = proj_centroid + float(offset_m) * self.normal
        new_d = float(self.d) - float(offset_m)
        return SupportPlane(
            normal=self.normal.copy(),
            d=new_d,
            centroid=new_centroid,
            coordinate_frame=self.coordinate_frame,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializa o plano para dicionário compatível com JSON."""
        return {
            "normal": [float(v) for v in self.normal],
            "d": float(self.d),
            "centroid": [float(v) for v in self.centroid],
            "coordinate_frame": self.coordinate_frame,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SupportPlane":
        """Reconstrói ``SupportPlane`` a partir de dicionário JSON."""
        return cls(
            normal=np.asarray(payload["normal"], dtype=np.float64),
            d=float(payload["d"]),
            centroid=np.asarray(payload["centroid"], dtype=np.float64),
            coordinate_frame=str(payload.get("coordinate_frame", "rectified_left_camera_m")),
        )


@dataclass
class PlaneResiduals:
    """Métricas de resíduo ortogonal (metros) dos pontos ajustados ao plano."""

    rmse_m: float
    mae_m: float
    median_abs_m: float
    p95_abs_m: float
    max_abs_m: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PlaneResiduals":
        return cls(
            rmse_m=float(payload["rmse_m"]),
            mae_m=float(payload["mae_m"]),
            median_abs_m=float(payload["median_abs_m"]),
            p95_abs_m=float(payload["p95_abs_m"]),
            max_abs_m=float(payload["max_abs_m"]),
        )


@dataclass
class ChessboardPlaneConfig:
    """Configuração da estimação de plano pela triangulação do tabuleiro."""

    board_thickness_m: float = 0.0
    max_epipolar_error_px: float = 5.0
    min_depth_m: float = 0.15
    max_depth_m: float = 2.00
    max_rmse_m: float = 0.010
    chessboard_config: Optional[ChessboardConfig] = None
    confirmed_resting_on_table: bool = False

    def validate(self) -> None:
        if not np.isfinite(self.board_thickness_m) or float(self.board_thickness_m) < 0.0:
            raise PlaneConfigError(
                f"board_thickness_m ({self.board_thickness_m}) deve ser finito e >= 0."
            )
        if not np.isfinite(self.max_epipolar_error_px) or float(self.max_epipolar_error_px) <= 0.0:
            raise PlaneConfigError("max_epipolar_error_px deve ser finito e > 0.")
        if not np.isfinite(self.min_depth_m) or not np.isfinite(self.max_depth_m):
            raise PlaneConfigError("Limites de profundidade do tabuleiro devem ser finitos.")
        if float(self.min_depth_m) <= 0.0 or float(self.min_depth_m) >= float(self.max_depth_m):
            raise PlaneConfigError("min_depth_m deve ser > 0 e < max_depth_m.")
        if not np.isfinite(self.max_rmse_m) or float(self.max_rmse_m) <= 0.0:
            raise PlaneConfigError("max_rmse_m deve ser finito e > 0.")


@dataclass
class RansacPlaneConfig:
    """Configuração da estimação alternativa de plano via RANSAC 3D."""

    distance_threshold_m: float = 0.008
    max_iterations: int = 1000
    min_inliers: int = 300
    min_inlier_ratio: float = 0.15
    max_rmse_m: float = 0.015
    min_plane_span_m: float = 0.03
    object_mask_dilation_px: int = 9
    reject_object_face: bool = True
    max_object_below_ratio: float = 0.35
    below_check_tolerance_m: float = 0.010
    max_peel_attempts: int = 2
    random_seed: int = 42

    def validate(self) -> None:
        if not np.isfinite(self.distance_threshold_m) or float(self.distance_threshold_m) <= 0.0:
            raise PlaneConfigError("distance_threshold_m deve ser finito e > 0.")
        if int(self.max_iterations) < 10:
            raise PlaneConfigError("max_iterations deve ser >= 10.")
        if int(self.min_inliers) < 3:
            raise PlaneConfigError("min_inliers deve ser >= 3.")
        if not np.isfinite(self.min_inlier_ratio) or not (0.0 < float(self.min_inlier_ratio) <= 1.0):
            raise PlaneConfigError("min_inlier_ratio deve estar em (0, 1].")
        if not np.isfinite(self.max_rmse_m) or float(self.max_rmse_m) <= 0.0:
            raise PlaneConfigError("max_rmse_m deve ser finito e > 0.")
        if not np.isfinite(self.min_plane_span_m) or float(self.min_plane_span_m) <= 0.0:
            raise PlaneConfigError("min_plane_span_m deve ser finito e > 0.")
        if int(self.object_mask_dilation_px) < 0:
            raise PlaneConfigError("object_mask_dilation_px deve ser >= 0.")
        if not np.isfinite(self.max_object_below_ratio) or not (0.0 < float(self.max_object_below_ratio) < 1.0):
            raise PlaneConfigError("max_object_below_ratio deve estar em (0, 1).")
        if not np.isfinite(self.below_check_tolerance_m) or float(self.below_check_tolerance_m) < 0.0:
            raise PlaneConfigError("below_check_tolerance_m deve ser >= 0.")
        if int(self.max_peel_attempts) < 0:
            raise PlaneConfigError("max_peel_attempts deve ser >= 0.")


@dataclass
class PlaneEstimationResult:
    """Resultado unificado da estimação (ou falha explícita) do plano de apoio."""

    success: bool
    method: str
    plane: Optional[SupportPlane] = None
    raw_board_plane: Optional[SupportPlane] = None
    board_thickness_m: float = 0.0
    residuals: Optional[PlaneResiduals] = None
    points_used: int = 0
    total_candidate_points: int = 0
    inlier_ratio: Optional[float] = None
    source_description: str = ""
    quality_status: str = "unavailable"
    is_physical_table_reference: bool = False
    compatibility_status: Optional[str] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    failure_reason: Optional[str] = None
    compute_time_ms: float = 0.0


@dataclass
class PlaneReferenceMetadata:
    """Metadados de vínculo geométrico da referência de plano salva localmente."""

    storage_version: str
    created_at: str
    calibration_fingerprint: str
    rectification_cache_key: str
    image_size: Tuple[int, int]
    baseline_m: float
    focal_length_px: float
    alpha: float
    zero_disparity: bool
    R1: List[List[float]]
    setup_id: str
    source_pair_id: str
    board_thickness_m: float
    confirmed_resting_on_table: bool = False
    reference_usage: str = PLANE_REFERENCE_USAGE_DIAGNOSTIC
    invalidated: bool = False
    invalidated_at: Optional[str] = None
    invalidated_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["image_size"] = [int(self.image_size[0]), int(self.image_size[1])]
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PlaneReferenceMetadata":
        img_sz = payload["image_size"]
        confirmed = bool(payload.get("confirmed_resting_on_table", False))
        default_usage = (
            PLANE_REFERENCE_USAGE_PHYSICAL if confirmed else PLANE_REFERENCE_USAGE_DIAGNOSTIC
        )
        return cls(
            storage_version=str(payload["storage_version"]),
            created_at=str(payload["created_at"]),
            calibration_fingerprint=str(payload["calibration_fingerprint"]),
            rectification_cache_key=str(payload["rectification_cache_key"]),
            image_size=(int(img_sz[0]), int(img_sz[1])),
            baseline_m=float(payload["baseline_m"]),
            focal_length_px=float(payload["focal_length_px"]),
            alpha=float(payload["alpha"]),
            zero_disparity=bool(payload["zero_disparity"]),
            R1=[[float(x) for x in row] for row in payload["R1"]],
            setup_id=str(payload.get("setup_id", "default")),
            source_pair_id=str(payload.get("source_pair_id", "")),
            board_thickness_m=float(payload.get("board_thickness_m", 0.0)),
            confirmed_resting_on_table=confirmed,
            reference_usage=str(payload.get("reference_usage", default_usage)),
            invalidated=bool(payload.get("invalidated", False)),
            invalidated_at=payload.get("invalidated_at"),
            invalidated_reason=payload.get("invalidated_reason"),
        )


@dataclass
class PersistedPlaneReference:
    """Referência persistida do plano de apoio associada à calibração e montagem."""

    plane: SupportPlane
    raw_board_plane: Optional[SupportPlane]
    residuals: PlaneResiduals
    points_used: int
    quality_status: str
    extra_metrics: Dict[str, Any]
    metadata: PlaneReferenceMetadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plane": self.plane.to_dict(),
            "raw_board_plane": self.raw_board_plane.to_dict() if self.raw_board_plane is not None else None,
            "residuals": self.residuals.to_dict(),
            "points_used": int(self.points_used),
            "quality_status": self.quality_status,
            "extra_metrics": dict(self.extra_metrics),
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PersistedPlaneReference":
        raw_bp = payload.get("raw_board_plane")
        return cls(
            plane=SupportPlane.from_dict(payload["plane"]),
            raw_board_plane=SupportPlane.from_dict(raw_bp) if raw_bp is not None else None,
            residuals=PlaneResiduals.from_dict(payload["residuals"]),
            points_used=int(payload["points_used"]),
            quality_status=str(payload["quality_status"]),
            extra_metrics=dict(payload.get("extra_metrics", {})),
            metadata=PlaneReferenceMetadata.from_dict(payload["metadata"]),
        )


@dataclass
class PlaneCompatibilityResult:
    """Diagnóstico de compatibilidade entre referência salva e montagem atual."""

    compatible: bool
    status: str = COMPATIBILITY_UNKNOWN_PHYSICAL
    physical_immobility_verified: bool = False
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ============================================================================
# Ajuste SVD, Resíduos e Orientação Consistente
# ============================================================================


def compute_plane_residuals(plane: SupportPlane, points_xyz: np.ndarray) -> PlaneResiduals:
    """Calcula estatísticas de resíduo ortogonal (metros) em um conjunto 3D."""
    dists = plane.abs_distances(points_xyz)
    if dists.size == 0:
        raise PlaneEstimationError("Conjunto vazio fornecido para cálculo de resíduos do plano.")
    return PlaneResiduals(
        rmse_m=float(np.sqrt(np.mean(dists * dists))),
        mae_m=float(np.mean(dists)),
        median_abs_m=float(np.median(dists)),
        p95_abs_m=float(np.percentile(dists, 95)),
        max_abs_m=float(np.max(dists)),
    )


def orient_plane_normal(
    normal: np.ndarray,
    centroid: np.ndarray,
    reference_above_point: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Orienta ``n`` para o lado do objeto/câmera e retorna ``(n, d)``.

    Quando ``reference_above_point`` é ``None``, usa a origem da câmera
    esquerda retificada ``(0, 0, 0)``, impondo ``d = -n · centroid > 0``.
    """
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    c = np.asarray(centroid, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12:
        raise PlaneEstimationError("Vetor normal nulo ao orientar plano.")
    n = n / norm

    ref = (
        np.zeros((3,), dtype=np.float64)
        if reference_above_point is None
        else np.asarray(reference_above_point, dtype=np.float64).reshape(3)
    )
    signed_ref = float(np.dot(n, ref - c))
    if abs(signed_ref) < 1e-9:
        raise PlaneEstimationError(
            "O plano estimado passa pelo ponto de referência (câmera); orientação da normal é ambígua."
        )
    if signed_ref < 0.0:
        n = -n
    d = -float(np.dot(n, c))
    return n, d


def fit_plane_svd(
    points_xyz: np.ndarray,
    reference_above_point: Optional[np.ndarray] = None,
    min_span_m: float = 0.01,
) -> Tuple[SupportPlane, PlaneResiduals, np.ndarray]:
    """Ajusta um plano por SVD aos pontos 3D e retorna ``(plane, residuals, singular_values)``."""
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 3:
        raise PlaneEstimationError(f"São necessários pelo menos 3 pontos finitos para ajustar plano (recebido {len(pts)}).")

    centroid = np.mean(pts, axis=0)
    centered = pts - centroid[None, :]
    _, s_vals, vh = np.linalg.svd(centered, full_matrices=False)

    # s_vals[1] proporcional à dispersão na 2ª direção tangente (evita nuvens colineares 1D)
    span_2nd = float(s_vals[1]) / np.sqrt(float(len(pts)))
    if span_2nd < float(min_span_m):
        raise PlaneEstimationError(
            f"Pontos degenerados/colineares para ajuste planar (dispersão no 2º eixo={span_2nd * 1000.0:.2f} mm < {min_span_m * 1000.0:.2f} mm)."
        )

    n, d = orient_plane_normal(vh[-1], centroid, reference_above_point=reference_above_point)
    plane = SupportPlane(normal=n, d=d, centroid=centroid)
    residuals = compute_plane_residuals(plane, pts)
    return plane, residuals, s_vals


def _classify_plane_quality(rmse_m: float, max_rmse_m: float) -> str:
    if rmse_m <= 0.002:
        return "good"
    if rmse_m <= min(0.005, max_rmse_m):
        return "acceptable"
    if rmse_m <= max_rmse_m:
        return "poor"
    return "poor"


# ============================================================================
# Estratégia Principal: Plano de Referência pelo Tabuleiro
# ============================================================================


def estimate_plane_from_chessboard(
    left_image: np.ndarray,
    right_image: np.ndarray,
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    config: Optional[ChessboardPlaneConfig] = None,
    source_pair_id: str = "chessboard_ref",
) -> PlaneEstimationResult:
    """Estima o plano da mesa a partir de uma captura do tabuleiro apoiado horizontalmente."""
    cfg = config if config is not None else ChessboardPlaneConfig()
    cfg.validate()
    cb_cfg = cfg.chessboard_config if cfg.chessboard_config is not None else calibration.chessboard_config

    t0 = time.perf_counter()
    if left_image is None or right_image is None:
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            failure_reason="Imagens do tabuleiro nulas ou não fornecidas.",
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    exp_w, exp_h = int(calibration.image_size[0]), int(calibration.image_size[1])
    if (left_image.shape[1], left_image.shape[0]) != (exp_w, exp_h) or (
        right_image.shape[1],
        right_image.shape[0],
    ) != (exp_w, exp_h):
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            failure_reason=(
                f"Resolução do par do tabuleiro diverge da calibração ({exp_w}×{exp_h})."
            ),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    corner_res = detect_stereo_corners(
        left_image=left_image,
        right_image=right_image,
        config=cb_cfg,
        pair_id=source_pair_id,
    )
    if not corner_res.is_valid or corner_res.left.corners is None or corner_res.right.corners is None:
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            failure_reason=corner_res.rejection_reason
            or "Não foi possível detectar cantos correspondentes do tabuleiro.",
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    K_l = calibration.left_camera.camera_matrix.astype(np.float64)
    D_l = calibration.left_camera.dist_coeffs.astype(np.float64)
    K_r = calibration.right_camera.camera_matrix.astype(np.float64)
    D_r = calibration.right_camera.dist_coeffs.astype(np.float64)

    pts_l = corner_res.left.corners.reshape(-1, 1, 2).astype(np.float64)
    pts_r = corner_res.right.corners.reshape(-1, 1, 2).astype(np.float64)

    ul = cv2.undistortPoints(pts_l, K_l, D_l, R=maps.R1, P=maps.P1).reshape(-1, 2)
    ur = cv2.undistortPoints(pts_r, K_r, D_r, R=maps.R2, P=maps.P2).reshape(-1, 2)

    abs_dy = np.abs(ul[:, 1] - ur[:, 1])
    median_dy = float(np.median(abs_dy))
    if median_dy > float(cfg.max_epipolar_error_px):
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            extra_metrics={"epipolar_median_abs_dy_px": median_dy},
            failure_reason=(
                f"Erro epipolar excessivo nos cantos do tabuleiro (mediana |yL-yR|={median_dy:.2f} px > "
                f"{cfg.max_epipolar_error_px:.2f} px). A captura pode ser incompatível com a calibração ativa."
            ),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    pts4d = cv2.triangulatePoints(maps.P1.astype(np.float64), maps.P2.astype(np.float64), ul.T, ur.T)
    w_hom = pts4d[3]
    valid_w = np.isfinite(w_hom) & (np.abs(w_hom) > 1e-9)
    pts3d = np.full((len(ul), 3), np.nan, dtype=np.float64)
    pts3d[valid_w] = (pts4d[:3, valid_w] / w_hom[None, valid_w]).T

    phys_ok = (
        np.all(np.isfinite(pts3d), axis=1)
        & (pts3d[:, 2] >= float(cfg.min_depth_m))
        & (pts3d[:, 2] <= float(cfg.max_depth_m))
    )
    pts3d_valid = pts3d[phys_ok]
    if len(pts3d_valid) < 6:
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            total_candidate_points=len(pts3d),
            points_used=len(pts3d_valid),
            failure_reason=(
                f"Apenas {len(pts3d_valid)}/{len(pts3d)} cantos triangulados dentro dos limites físicos "
                f"[{cfg.min_depth_m:.2f}, {cfg.max_depth_m:.2f}] m."
            ),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    try:
        raw_plane, residuals, _ = fit_plane_svd(pts3d_valid, reference_above_point=None, min_span_m=0.01)
    except PlaneEstimationError as exc:
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            total_candidate_points=len(pts3d),
            points_used=len(pts3d_valid),
            failure_reason=str(exc),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    warnings: List[str] = []
    if residuals.rmse_m > float(cfg.max_rmse_m):
        return PlaneEstimationResult(
            success=False,
            method="chessboard",
            source_description=source_pair_id,
            residuals=residuals,
            total_candidate_points=len(pts3d),
            points_used=len(pts3d_valid),
            failure_reason=(
                f"Resíduo RMSE do plano do tabuleiro ({residuals.rmse_m * 1000.0:.2f} mm) excede o máximo "
                f"permitido ({cfg.max_rmse_m * 1000.0:.2f} mm)."
            ),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Erro métrico de espaçamento entre cantos adjacentes (indicador de qualidade local)
    spacing_rmse_mm: Optional[float] = None
    if len(pts3d_valid) == cb_cfg.total_corners:
        grid = pts3d.reshape(cb_cfg.rows, cb_cfg.columns, 3)
        dx_dists = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2).ravel()
        dy_dists = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2).ravel()
        err_x = dx_dists - float(cb_cfg.square_size_x)
        err_y = dy_dists - float(cb_cfg.square_size_y)
        all_err = np.concatenate([err_x, err_y])
        spacing_rmse_mm = float(np.sqrt(np.mean(all_err * all_err)) * 1000.0)

    thickness = float(cfg.board_thickness_m)
    if thickness > 0.0:
        table_plane = raw_plane.shift_along_normal(-thickness)
    else:
        table_plane = raw_plane

    quality_status = _classify_plane_quality(residuals.rmse_m, cfg.max_rmse_m)
    if quality_status == "poor":
        warnings.append(
            f"Plano do tabuleiro ajustado com RMSE elevado ({residuals.rmse_m * 1000.0:.2f} mm)."
        )
    if not cfg.confirmed_resting_on_table:
        warnings.append(
            "Plano do tabuleiro calculado apenas para diagnóstico; não confirmado como apoiado "
            "horizontalmente sobre a mesa física da montagem."
        )

    extra_metrics: Dict[str, Any] = {
        "epipolar_median_abs_dy_px": median_dy,
        "epipolar_max_abs_dy_px": float(np.max(abs_dy)),
        "board_thickness_m": thickness,
        "corner_detection_method_left": corner_res.left.method_used,
        "corner_detection_method_right": corner_res.right.method_used,
        "corner_spacing_rmse_mm": spacing_rmse_mm,
        "board_z_median_m": float(np.median(pts3d_valid[:, 2])),
    }

    return PlaneEstimationResult(
        success=True,
        method="chessboard",
        plane=table_plane,
        raw_board_plane=raw_plane,
        board_thickness_m=thickness,
        residuals=residuals,
        points_used=len(pts3d_valid),
        total_candidate_points=len(pts3d),
        inlier_ratio=float(len(pts3d_valid)) / float(len(pts3d)),
        source_description=source_pair_id,
        quality_status=quality_status,
        is_physical_table_reference=bool(cfg.confirmed_resting_on_table),
        extra_metrics=extra_metrics,
        warnings=warnings,
        failure_reason=None,
        compute_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


def estimate_plane_from_chessboard_pair(
    pair: StereoPair,
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    config: Optional[ChessboardPlaneConfig] = None,
    source_pair_id: str = "chessboard_ref",
) -> PlaneEstimationResult:
    """Atalho para ``estimate_plane_from_chessboard`` a partir de um ``StereoPair``."""
    return estimate_plane_from_chessboard(
        left_image=pair.left,
        right_image=pair.right,
        calibration=calibration,
        maps=maps,
        config=config,
        source_pair_id=source_pair_id,
    )


# ============================================================================
# Persistência Local e Validação de Compatibilidade da Referência
# ============================================================================


def compute_calibration_fingerprint(calibration: StereoCalibrationResult) -> str:
    """Calcula assinatura SHA-256 determinística da calibração estéreo."""
    hasher = hashlib.sha256()
    arrays = (
        calibration.left_camera.camera_matrix,
        calibration.left_camera.dist_coeffs,
        calibration.right_camera.camera_matrix,
        calibration.right_camera.dist_coeffs,
        calibration.R,
        calibration.T,
    )
    for arr in arrays:
        arr64 = np.ascontiguousarray(arr, dtype=np.float64)
        hasher.update(str(arr64.shape).encode("ascii"))
        hasher.update(arr64.tobytes())
    hasher.update(f"{calibration.image_size[0]}x{calibration.image_size[1]}".encode("ascii"))
    return hasher.hexdigest()


def create_plane_reference(
    plane_result: PlaneEstimationResult,
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    setup_id: str = "default",
    source_pair_id: Optional[str] = None,
    confirmed_resting_on_table: bool = False,
    reference_usage: Optional[str] = None,
) -> PersistedPlaneReference:
    """Empacota um ``PlaneEstimationResult`` bem-sucedido com vínculo à calibração."""
    if not plane_result.success or plane_result.plane is None or plane_result.residuals is None:
        raise PlanePersistenceError(
            "Somente uma estimação de plano bem-sucedida pode ser persistida como referência."
        )

    resolved_usage = (
        reference_usage
        if reference_usage is not None
        else (
            PLANE_REFERENCE_USAGE_PHYSICAL
            if confirmed_resting_on_table
            else PLANE_REFERENCE_USAGE_DIAGNOSTIC
        )
    )
    if resolved_usage not in (PLANE_REFERENCE_USAGE_PHYSICAL, PLANE_REFERENCE_USAGE_DIAGNOSTIC):
        raise PlanePersistenceError(f"reference_usage inválido: {resolved_usage!r}.")
    if resolved_usage == PLANE_REFERENCE_USAGE_PHYSICAL and not confirmed_resting_on_table:
        raise PlanePersistenceError(
            "Referência física da mesa exige confirmação explícita (confirmed_resting_on_table=True)."
        )

    meta = PlaneReferenceMetadata(
        storage_version=PLANE_STORAGE_VERSION,
        created_at=datetime.now().astimezone().isoformat(),
        calibration_fingerprint=compute_calibration_fingerprint(calibration),
        rectification_cache_key=maps.cache_key,
        image_size=(int(maps.image_size[0]), int(maps.image_size[1])),
        baseline_m=float(maps.baseline_rect_m),
        focal_length_px=float(maps.focal_length_px),
        alpha=float(maps.alpha),
        zero_disparity=bool(maps.zero_disparity),
        R1=[[float(x) for x in row] for row in maps.R1.astype(np.float64)],
        setup_id=str(setup_id),
        source_pair_id=str(source_pair_id or plane_result.source_description),
        board_thickness_m=float(plane_result.board_thickness_m),
        confirmed_resting_on_table=bool(confirmed_resting_on_table),
        reference_usage=resolved_usage,
        invalidated=False,
    )
    return PersistedPlaneReference(
        plane=plane_result.plane,
        raw_board_plane=plane_result.raw_board_plane,
        residuals=plane_result.residuals,
        points_used=int(plane_result.points_used),
        quality_status=plane_result.quality_status,
        extra_metrics=dict(plane_result.extra_metrics),
        metadata=meta,
    )


def save_plane_reference(
    reference: PersistedPlaneReference,
    filepath: Union[str, Path] = PLANE_REFERENCE_DEFAULT_PATH,
) -> Path:
    """Persiste a referência do plano em disco no formato JSON UTF-8."""
    dest = Path(filepath)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("w", encoding="utf-8") as fh:
            json.dump(reference.to_dict(), fh, indent=2, ensure_ascii=False)
        logger.info("Referência de plano salva em %s", dest)
        return dest.resolve()
    except Exception as exc:
        raise PlanePersistenceError(f"Falha ao gravar referência de plano em {dest}: {exc}") from exc


def load_plane_reference(
    filepath: Union[str, Path] = PLANE_REFERENCE_DEFAULT_PATH,
) -> PersistedPlaneReference:
    """Carrega e valida estruturalmente uma referência de plano em JSON."""
    src = Path(filepath)
    if not src.exists():
        raise PlanePersistenceError(f"Arquivo de referência de plano não encontrado: {src}")
    try:
        with src.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return PersistedPlaneReference.from_dict(payload)
    except PlaneEstimationError:
        raise
    except Exception as exc:
        raise PlanePersistenceError(
            f"Falha ao carregar/validar referência de plano em {src}: {exc}"
        ) from exc


def invalidate_plane_reference(
    filepath: Union[str, Path] = PLANE_REFERENCE_DEFAULT_PATH,
    reason: str = "Invalidada manualmente (câmera movida ou bancada remontada).",
) -> Path:
    """Marca uma referência de plano salva como invalidada e grava em disco."""
    ref = load_plane_reference(filepath)
    ref.metadata.invalidated = True
    ref.metadata.invalidated_at = datetime.now().astimezone().isoformat()
    ref.metadata.invalidated_reason = str(reason)
    return save_plane_reference(ref, filepath)


def validate_plane_reference_compatibility(
    reference: PersistedPlaneReference,
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    expected_setup_id: Optional[str] = None,
    strict_rectification: bool = False,
    require_physical_table_reference: bool = True,
) -> PlaneCompatibilityResult:
    """Valida vínculo entre a referência de plano salva e a calibração/montagem atual.

    Nota importante:
        Igualdade de ``setup_id``, ``calibration_fingerprint`` ou chaves de
        retificação confirma apenas consistência de metadados declarados e nunca
        comprova que as câmeras permaneceram fisicamente imóveis entre capturas.
    """
    reasons: List[str] = []
    warnings: List[str] = []
    meta = reference.metadata

    if meta.invalidated:
        reasons.append(
            f"Referência de plano foi invalidada explicitamente em {meta.invalidated_at or 'data desconhecida'}"
            f" ({meta.invalidated_reason or 'sem motivo registrado'})."
        )

    if require_physical_table_reference and (
        meta.reference_usage != PLANE_REFERENCE_USAGE_PHYSICAL or not meta.confirmed_resting_on_table
    ):
        reasons.append(
            "Referência de plano é apenas diagnóstica ou não possui confirmação explícita de que o "
            "tabuleiro estava apoiado horizontalmente sobre a mesa física."
        )

    cur_fp = compute_calibration_fingerprint(calibration)
    if meta.calibration_fingerprint != cur_fp:
        reasons.append(
            "Assinatura da calibração estéreo diverge da referência de plano salva."
        )

    if tuple(meta.image_size) != (int(maps.image_size[0]), int(maps.image_size[1])):
        reasons.append(
            f"Resolução da referência ({meta.image_size}) diverge da retificação atual ({maps.image_size})."
        )

    if abs(float(meta.baseline_m) - float(maps.baseline_rect_m)) > 1e-4:
        reasons.append(
            f"Baseline da referência ({meta.baseline_m * 100:.2f} cm) diverge da atual ({maps.baseline_rect_m * 100:.2f} cm)."
        )

    ref_r1 = np.asarray(meta.R1, dtype=np.float64)
    if ref_r1.shape != (3, 3) or np.linalg.norm(ref_r1 - maps.R1.astype(np.float64)) > 1e-4:
        reasons.append(
            "Matriz de rotação retificada R1 da referência é incompatível com o referencial esquerdo retificado atual."
        )

    exp_setup = expected_setup_id.strip() if isinstance(expected_setup_id, str) else expected_setup_id
    if exp_setup is not None and exp_setup != "" and meta.setup_id != str(exp_setup):
        reasons.append(
            f"Identificador de montagem '{meta.setup_id}' diverge da sessão ativa '{exp_setup}'."
        )

    if meta.rectification_cache_key != maps.cache_key:
        msg = (
            f"Parâmetros de retificação mudaram desde a gravação da referência "
            f"(salvo: alpha={meta.alpha:.2f}, zero_disp={meta.zero_disparity}; "
            f"atual: alpha={maps.alpha:.2f}, zero_disp={maps.zero_disparity})."
        )
        if strict_rectification:
            reasons.append(msg)
        else:
            warnings.append(msg)

    if reasons:
        status = COMPATIBILITY_KNOWN_INCOMPATIBLE
    elif exp_setup is not None and exp_setup != "":
        status = COMPATIBILITY_CONFIRMED_METADATA
        warnings.append(
            "Compatibilidade confirmada por metadados da sessão e calibração; isso não detecta "
            "automaticamente movimentações físicas das câmeras."
        )
    else:
        status = COMPATIBILITY_UNKNOWN_PHYSICAL
        warnings.append(
            "Referência carregada sem validação de sessão física (expected_setup_id ausente): "
            "compatibilidade física desconhecida."
        )

    return PlaneCompatibilityResult(
        compatible=(len(reasons) == 0),
        status=status,
        physical_immobility_verified=False,
        reasons=reasons,
        warnings=warnings,
    )


def load_and_validate_plane_reference(
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    filepath: Union[str, Path] = PLANE_REFERENCE_DEFAULT_PATH,
    expected_setup_id: Optional[str] = None,
    strict_rectification: bool = False,
    require_physical_table_reference: bool = True,
) -> Tuple[PlaneEstimationResult, PlaneCompatibilityResult]:
    """Carrega referência local e rejeita explicitamente caso seja incompatível."""
    ref = load_plane_reference(filepath)
    compat = validate_plane_reference_compatibility(
        reference=ref,
        calibration=calibration,
        maps=maps,
        expected_setup_id=expected_setup_id,
        strict_rectification=strict_rectification,
        require_physical_table_reference=require_physical_table_reference,
    )
    if not compat.compatible:
        raise IncompatiblePlaneReferenceError(" ; ".join(compat.reasons))

    is_phys = (
        ref.metadata.reference_usage == PLANE_REFERENCE_USAGE_PHYSICAL
        and ref.metadata.confirmed_resting_on_table
    )
    est = PlaneEstimationResult(
        success=True,
        method="saved_reference",
        plane=ref.plane,
        raw_board_plane=ref.raw_board_plane,
        board_thickness_m=ref.metadata.board_thickness_m,
        residuals=ref.residuals,
        points_used=ref.points_used,
        total_candidate_points=ref.points_used,
        inlier_ratio=1.0,
        source_description=f"{Path(filepath).name} ({ref.metadata.source_pair_id})",
        quality_status=ref.quality_status,
        is_physical_table_reference=is_phys,
        compatibility_status=compat.status,
        extra_metrics=dict(ref.extra_metrics),
        warnings=list(compat.warnings),
        failure_reason=None,
        compute_time_ms=0.0,
    )
    return est, compat


# ============================================================================
# Estratégia Alternativa: RANSAC 3D com Proteção Contra Face do Objeto
# ============================================================================


def _select_ransac_candidates(
    scene_cloud: Optional[PointCloud],
    background_cloud: Optional[PointCloud],
    object_mask: Optional[np.ndarray],
    dilation_px: int,
) -> Tuple[np.ndarray, str, List[str]]:
    """Seleciona pontos candidatos preferindo cenário vazio ou área externa ao objeto."""
    warnings: List[str] = []

    if background_cloud is not None and not background_cloud.is_empty:
        pts = background_cloud.points_xyz.astype(np.float64)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        return pts, "background_cloud", warnings

    if scene_cloud is None or scene_cloud.is_empty:
        return np.zeros((0, 3), dtype=np.float64), "none", warnings

    if object_mask is not None:
        obj_m = np.asarray(object_mask, dtype=bool)
        if obj_m.shape != scene_cloud.image_shape:
            raise PlaneEstimationError(
                f"object_mask tem shape {obj_m.shape}, esperado {scene_cloud.image_shape}."
            )
        if int(dilation_px) > 0:
            k = 2 * int(dilation_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            excl_mask = cv2.dilate(obj_m.astype(np.uint8), kernel) > 0
        else:
            excl_mask = obj_m
        external_cloud = scene_cloud.subset_by_mask(~excl_mask)
        pts = external_cloud.points_xyz.astype(np.float64)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        return pts, "scene_outside_object_mask", warnings

    warnings.append(
        "RANSAC executado sem máscara do objeto nem captura de fundo vazio; "
        "faces planas do objeto podem competir com o plano de apoio."
    )
    pts = scene_cloud.points_xyz.astype(np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return pts, "scene_full_unmasked", warnings


def _run_ransac_search(
    pts: np.ndarray,
    cfg: RansacPlaneConfig,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Executa busca RANSAC vetorizada e retorna ``(best_n, best_d, inlier_mask)``."""
    n_pts = len(pts)
    if n_pts < max(3, int(cfg.min_inliers)):
        return None

    # Se a nuvem candidata for muito densa, faz busca inicial em subamostra estratificada
    if n_pts > 15000:
        search_idx = rng.choice(n_pts, size=15000, replace=False)
        search_pts = pts[search_idx]
    else:
        search_pts = pts
    n_search = len(search_pts)

    thr = float(cfg.distance_threshold_m)
    max_iters = int(cfg.max_iterations)
    batch_size = min(200, max_iters)

    best_score = -1
    best_model: Optional[Tuple[np.ndarray, float]] = None

    remaining = max_iters
    while remaining > 0:
        b = min(batch_size, remaining)
        remaining -= b

        i0 = rng.integers(0, n_search, size=b)
        i1 = rng.integers(0, n_search, size=b)
        i2 = rng.integers(0, n_search, size=b)
        distinct = (i0 != i1) & (i1 != i2) & (i0 != i2)
        if not np.any(distinct):
            continue
        i0, i1, i2 = i0[distinct], i1[distinct], i2[distinct]

        p0 = search_pts[i0]
        v1 = search_pts[i1] - p0
        v2 = search_pts[i2] - p0
        normals = np.cross(v1, v2)
        norms = np.linalg.norm(normals, axis=1)
        non_collinear = norms > 1e-6
        if not np.any(non_collinear):
            continue

        normals = normals[non_collinear] / norms[non_collinear, None]
        p0 = p0[non_collinear]
        ds = -np.sum(normals * p0, axis=1)  # (K,)

        # Distância ortogonal de todos os pontos de busca às K hipóteses: (K, M)
        dists = np.abs(normals @ search_pts.T + ds[:, None])
        counts = np.sum(dists <= thr, axis=1)
        top_idx = int(np.argmax(counts))
        top_cnt = int(counts[top_idx])
        if top_cnt > best_score:
            best_score = top_cnt
            best_model = (normals[top_idx], float(ds[top_idx]))

    if best_model is None:
        return None

    n_cand, d_cand = best_model
    inliers = np.abs(pts @ n_cand + d_cand) <= thr
    return n_cand, np.array([d_cand], dtype=np.float64), inliers


def estimate_plane_ransac(
    scene_cloud: Optional[PointCloud] = None,
    object_mask: Optional[np.ndarray] = None,
    background_cloud: Optional[PointCloud] = None,
    object_cloud: Optional[PointCloud] = None,
    config: Optional[RansacPlaneConfig] = None,
) -> PlaneEstimationResult:
    """Estima o plano de apoio via RANSAC + refinamento SVD sobre inliers."""
    cfg = config if config is not None else RansacPlaneConfig()
    cfg.validate()

    t0 = time.perf_counter()
    pts_all, source_desc, warnings = _select_ransac_candidates(
        scene_cloud=scene_cloud,
        background_cloud=background_cloud,
        object_mask=object_mask,
        dilation_px=int(cfg.object_mask_dilation_px),
    )
    total_candidates = len(pts_all)

    if total_candidates < max(3, int(cfg.min_inliers)):
        return PlaneEstimationResult(
            success=False,
            method="ransac",
            total_candidate_points=total_candidates,
            source_description=source_desc,
            warnings=warnings,
            failure_reason=(
                f"Pontos candidatos insuficientes para RANSAC ({total_candidates} < mínimo {cfg.min_inliers})."
            ),
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Prepara nuvem do objeto para verificar se o plano candidato invadiu a face do objeto
    obj_pts: Optional[np.ndarray] = None
    if object_cloud is not None and not object_cloud.is_empty:
        obj_pts = object_cloud.points_xyz.astype(np.float64)
        obj_pts = obj_pts[np.all(np.isfinite(obj_pts), axis=1)]
    elif scene_cloud is not None and object_mask is not None:
        oc = scene_cloud.subset_by_mask(object_mask)
        if not oc.is_empty:
            obj_pts = oc.points_xyz.astype(np.float64)
            obj_pts = obj_pts[np.all(np.isfinite(obj_pts), axis=1)]

    rng = np.random.default_rng(int(cfg.random_seed))
    pool = pts_all
    last_reject_reason: Optional[str] = None

    for attempt in range(int(cfg.max_peel_attempts) + 1):
        if len(pool) < max(3, int(cfg.min_inliers)):
            last_reject_reason = (
                f"Pontos restantes insuficientes ({len(pool)}) após rejeição de plano candidato."
            )
            break

        search_res = _run_ransac_search(pool, cfg, rng)
        if search_res is None:
            last_reject_reason = "RANSAC não encontrou hipótese planar não colinear."
            break

        _, _, initial_inliers = search_res
        n_init_inl = int(np.count_nonzero(initial_inliers))
        if n_init_inl < int(cfg.min_inliers):
            last_reject_reason = (
                f"Melhor hipótese obteve apenas {n_init_inl} inliers (< mínimo {cfg.min_inliers})."
            )
            break

        # Refinamento iterativo (2 passos) por SVD nos inliers
        try:
            plane_ref, _, _ = fit_plane_svd(
                pool[initial_inliers],
                reference_above_point=None,
                min_span_m=float(cfg.min_plane_span_m),
            )
            inliers_ref = plane_ref.abs_distances(pool) <= float(cfg.distance_threshold_m)
            if int(np.count_nonzero(inliers_ref)) < int(cfg.min_inliers):
                last_reject_reason = (
                    f"Após refinamento SVD restaram {int(np.count_nonzero(inliers_ref))} inliers (< {cfg.min_inliers})."
                )
                break
            plane_final, residuals, _ = fit_plane_svd(
                pool[inliers_ref],
                reference_above_point=None,
                min_span_m=float(cfg.min_plane_span_m),
            )
        except PlaneEstimationError as exc:
            last_reject_reason = str(exc)
            break

        inlier_count = int(np.count_nonzero(inliers_ref))
        inlier_ratio = float(inlier_count) / float(total_candidates)
        if inlier_ratio < float(cfg.min_inlier_ratio):
            last_reject_reason = (
                f"Proporção de inliers insuficiente ({inlier_ratio * 100.0:.1f}% < {cfg.min_inlier_ratio * 100.0:.1f}%)."
            )
            break

        if residuals.rmse_m > float(cfg.max_rmse_m):
            last_reject_reason = (
                f"Resíduo RMSE dos inliers ({residuals.rmse_m * 1000.0:.2f} mm) excede máximo ({cfg.max_rmse_m * 1000.0:.2f} mm)."
            )
            break

        # Guarda contra aceitar uma face do objeto como plano da mesa
        obj_below_ratio: Optional[float] = None
        if cfg.reject_object_face and obj_pts is not None and len(obj_pts) >= 20:
            h_obj = plane_final.signed_distances(obj_pts)
            obj_below_ratio = float(np.mean(h_obj < -float(cfg.below_check_tolerance_m)))
            if obj_below_ratio > float(cfg.max_object_below_ratio):
                msg = (
                    f"Tentativa {attempt + 1}: plano candidato rejeitado por posicionar "
                    f"{obj_below_ratio * 100.0:.1f}% do objeto abaixo do plano "
                    "(provável face superior/frontal do objeto)."
                )
                warnings.append(msg)
                last_reject_reason = msg
                pool = pool[~inliers_ref]
                continue

        quality_status = _classify_plane_quality(residuals.rmse_m, cfg.max_rmse_m)
        if quality_status == "poor":
            warnings.append(
                f"Plano RANSAC ajustado com RMSE moderado/alto ({residuals.rmse_m * 1000.0:.2f} mm)."
            )

        return PlaneEstimationResult(
            success=True,
            method="ransac",
            plane=plane_final,
            raw_board_plane=None,
            board_thickness_m=0.0,
            residuals=residuals,
            points_used=inlier_count,
            total_candidate_points=total_candidates,
            inlier_ratio=inlier_ratio,
            source_description=source_desc,
            quality_status=quality_status,
            is_physical_table_reference=True,
            extra_metrics={
                "peel_attempt": attempt,
                "object_below_ratio": obj_below_ratio,
                "distance_threshold_m": float(cfg.distance_threshold_m),
            },
            warnings=warnings,
            failure_reason=None,
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return PlaneEstimationResult(
        success=False,
        method="ransac",
        total_candidate_points=total_candidates,
        source_description=source_desc,
        warnings=warnings,
        failure_reason=last_reject_reason
        or "Não há evidência planar suficiente para estimar o plano de apoio via RANSAC.",
        compute_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ============================================================================
# Utilitários Geométricos de Comparação de Planos (Diagnóstico)
# ============================================================================


def compute_plane_angle_error_deg(
    normal_a: np.ndarray,
    normal_b: np.ndarray,
    unsigned: bool = False,
) -> float:
    """Calcula o ângulo em graus entre dois vetores normais unitários."""
    na = np.asarray(normal_a, dtype=np.float64).reshape(3)
    nb = np.asarray(normal_b, dtype=np.float64).reshape(3)
    na = na / max(float(np.linalg.norm(na)), 1e-12)
    nb = nb / max(float(np.linalg.norm(nb)), 1e-12)
    dot = float(np.dot(na, nb))
    if unsigned:
        dot = abs(dot)
    dot = float(np.clip(dot, -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def compare_planes(
    estimated: SupportPlane,
    ground_truth: SupportPlane,
) -> Dict[str, float]:
    """Compara plano estimado com plano de referência conhecido."""
    signed_angle_deg = compute_plane_angle_error_deg(
        estimated.normal, ground_truth.normal, unsigned=False
    )
    unsigned_angle_deg = compute_plane_angle_error_deg(
        estimated.normal, ground_truth.normal, unsigned=True
    )
    centroid_dist_m = float(ground_truth.abs_distances(estimated.centroid.reshape(1, 3))[0])
    offset_diff_m = float(abs(estimated.d - ground_truth.d))
    return {
        "normal_angle_error_deg": signed_angle_deg,
        "unsigned_angle_error_deg": unsigned_angle_deg,
        "centroid_to_gt_distance_m": centroid_dist_m,
        "offset_diff_m": offset_diff_m,
    }
