"""Módulo de estimação da Bounding Box 3D orientada, dimensões e projeção (Issue #5).

Consome diretamente ``object_cloud_filtered``, ``SupportPlane``,
``ReconstructionResult`` e ``MeasurementEligibility`` produzidos pela Issue #4,
e integra-se ao ``PackageRecommender`` implementado na Issue #6.

Convenções de Sistema de Coordenadas e Equações
===============================================

1. Referencial da Câmera Esquerda Retificada (``rectified_left_camera_m``):
   - Origem ``(0, 0, 0)``: centro óptico da câmera esquerda retificada.
   - Eixo ``+X``: direita (coluna crescente ``u``).
   - Eixo ``+Y``: baixo (linha crescente ``v``).
   - Eixo ``+Z``: frente ao longo do eixo óptico retificado (profundidade).
   - Sistema cartesiano destro em metros (m).

2. Plano de Apoio e Referencial Local Alinhado ao Plano:
   Dado o plano normalizado:
       ``n · X + d = 0``,  com ``||n|| = 1`` e ``n`` orientado para o lado do objeto.
   Seleciona-se uma origem ``O`` pertencente ao plano pela projeção ortogonal de
   um ponto de referência (por padrão ``plane.centroid``):
       ``O = c - (n · c + d) n``,  garantindo ``n · O + d = 0``.
   Constrói-se a base ortonormal destra ``(u, v, n)`` com ``u, v`` tangentes ao plano:
       - ``u_raw = ref - (ref · n) n``,  ``u = u_raw / ||u_raw||``
       - ``v = n × u`` (garantindo ``(u × v) · n = +1``)
   Transformação direta (câmera -> local):
       ``a = (X - O) · u``,  ``b = (X - O) · v``,  ``h = (X - O) · n``
   Transformação inversa (local -> câmera):
       ``X = O + a u + b v + h n``.

3. Bounding Box Orientada (OBB) com Base Paralela ao Plano:
   - Os pontos locais projetados no plano ``(a, b)`` formam um fecho convexo 2D.
   - Calcula-se o retângulo envolvente orientado de área mínima sobre os vértices
     do fecho convexo (sem PCA como estratégia principal), normalizando:
         ``comprimento (L) >= largura (W)``, com base destra ``det([e_L, e_W]) = +1``.
   - A base da caixa é ancorada sobre o plano de apoio (``h_base = 0``), e a altura
     é obtida pela distância assinada máxima ao plano:
         ``altura (H) = max_i h_i``.
   - Volume delimitador:
         ``V_m3 = L * W * H``,  ``V_cm3 = V_m3 * 1e6``,  ``V_L = V_m3 * 1000``.
   - O volume delimitador NÃO representa o volume físico real de objetos não cuboidais.

4. Projeção 3D -> 2D:
   - Imagem esquerda retificada: os vértices já estão no referencial retificado;
     projeta-se diretamente por ``P1 · [X, Y, Z, 1]^T`` (sem reaplicar ``R1`` nem ``D_left``).
   - Imagem esquerda original: transforma-se do referencial retificado para o
     referencial original da câmera esquerda via ``X_orig = R1^T X_rect`` e
     projeta-se com ``cv2.projectPoints(..., K_left, D_left)``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, QhullError

from src.capture import PackMeasureError
from src.packaging import (
    DEFAULT_MARGIN_PER_FACE,
    DEFAULT_MIN_OCCUPANCY_THRESHOLD,
    DEFAULT_WALL_THICKNESS,
    PackageRecommender,
    RecommendationResult,
)
from src.plane import SupportPlane
from src.pointcloud import PointCloud
from src.reconstruction import MeasurementEligibility, ReconstructionResult
from src.segmentation import SegmentationResult

logger = logging.getLogger(__name__)


# ============================================================================
# Constantes Geométricas e Avisos de Validação
# ============================================================================

# 8 vértices: 0..3 na base (h=0), 4..7 no topo (h=H)
# Ordem CCW na base: (-L/2,-W/2), (+L/2,-W/2), (+L/2,+W/2), (-L/2,+W/2)
BBOX_EDGES: Tuple[Tuple[int, int], ...] = (
    # Base sobre o plano de apoio (h = 0)
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    # Topo (h = H)
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    # Arestas verticais (perpendiculares ao plano)
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

BBOX_EDGE_ROLES: Dict[Tuple[int, int], str] = {
    (0, 1): "length",
    (2, 3): "length",
    (4, 5): "length",
    (6, 7): "length",
    (1, 2): "width",
    (3, 0): "width",
    (5, 6): "width",
    (7, 4): "width",
    (0, 4): "height",
    (1, 5): "height",
    (2, 6): "height",
    (3, 7): "height",
}

DEFAULT_MEASUREMENT_DISCLAIMER: str = (
    "As dimensões estimadas refletem a extensão observada da nuvem 3D filtrada em relação ao "
    "plano de apoio (volume delimitador, não volume físico real). A precisão dimensional física "
    "ainda NÃO foi validada com a bancada definitiva (pendência exclusiva da Issue #8)."
)

SYNTHETIC_MEASUREMENT_DISCLAIMER: str = (
    "Resultado obtido sobre cenário SINTÉTICO controlado para validação matemática e de integração. "
    "NÃO representa evidência de precisão dimensional física do sistema PackMeasure (Issue #8)."
)


# ============================================================================
# Exceções Customizadas
# ============================================================================


class MeasurementError(PackMeasureError):
    """Exceção base para estimação da Bounding Box 3D e dimensões."""

    pass


class MeasurementConfigError(MeasurementError):
    """Parâmetros inválidos de configuração da medição."""

    pass


class DegenerateGeometryError(MeasurementError):
    """Nuvem 3D ou plano geometricamente degenerado para construir a OBB."""

    pass


class ProjectionError(MeasurementError):
    """Erro nos parâmetros de projeção 3D -> 2D."""

    pass


# ============================================================================
# Sistema de Coordenadas Alinhado ao Plano
# ============================================================================


@dataclass
class PlaneCoordinateFrame:
    """Referencial ortonormal destro ``(O; u, v, n)`` alinhado ao plano de apoio.

    Atributos:
        origin: Origem ``O`` (3,) em metros pertencente ao plano (``n · O + d = 0``).
        u_axis: Vetor unitário tangente ao plano (3,).
        v_axis: Vetor unitário tangente ao plano (3,), satisfazendo ``v = n × u``.
        n_axis: Normal unitária do plano (3,), apontando para o lado do objeto.
        rotation_cam_from_local: Matriz ortogonal ``(3, 3)`` com colunas ``[u, v, n]``.
        plane_d: Termo independente normalizado ``d`` da equação ``n · X + d = 0``.
        coordinate_frame: Identificador do referencial pai (``rectified_left_camera_m``).
    """

    origin: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    n_axis: np.ndarray
    rotation_cam_from_local: np.ndarray
    plane_d: float
    coordinate_frame: str = "rectified_left_camera_m"

    def __post_init__(self) -> None:
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        self.u_axis = np.asarray(self.u_axis, dtype=np.float64).reshape(3)
        self.v_axis = np.asarray(self.v_axis, dtype=np.float64).reshape(3)
        self.n_axis = np.asarray(self.n_axis, dtype=np.float64).reshape(3)
        self.rotation_cam_from_local = np.asarray(
            self.rotation_cam_from_local, dtype=np.float64
        ).reshape(3, 3)
        self.plane_d = float(self.plane_d)

    def world_to_local(
        self,
        points_xyz: np.ndarray,
        filter_non_finite: bool = False,
    ) -> np.ndarray:
        """Transforma pontos do referencial da câmera para coordenadas locais ``(a, b, h)``.

        Equação:
            ``a = (X - O) · u``,  ``b = (X - O) · v``,  ``h = (X - O) · n``.
        """
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        finite_mask = np.all(np.isfinite(pts), axis=1)
        if not np.all(finite_mask):
            if not filter_non_finite:
                raise MeasurementError(
                    "Pontos de entrada contêm valores não finitos (NaN/Inf) em world_to_local."
                )
            pts = pts[finite_mask]
            if len(pts) == 0:
                return np.zeros((0, 3), dtype=np.float64)
        return (pts - self.origin[None, :]) @ self.rotation_cam_from_local

    def local_to_world(self, points_abh: np.ndarray) -> np.ndarray:
        """Transforma coordenadas locais ``(a, b, h)`` de volta para o referencial da câmera.

        Equação:
            ``X = O + a u + b v + h n``.
        """
        pts = np.asarray(points_abh, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if not np.all(np.isfinite(pts)):
            raise MeasurementError(
                "Coordenadas locais contêm valores não finitos (NaN/Inf) em local_to_world."
            )
        return self.origin[None, :] + pts @ self.rotation_cam_from_local.T

    def verify_orthonormality(self, tol: float = 1e-9) -> Dict[str, Any]:
        """Verifica numericamente ortonormalidade, mão direita e pertinência da origem."""
        r_mat = self.rotation_cam_from_local
        ortho_err = float(np.max(np.abs(r_mat.T @ r_mat - np.eye(3, dtype=np.float64))))
        det_val = float(np.linalg.det(r_mat))
        origin_res = abs(float(np.dot(self.n_axis, self.origin) + self.plane_d))
        is_valid = (
            ortho_err <= tol
            and abs(det_val - 1.0) <= tol
            and origin_res <= tol
        )
        return {
            "max_ortho_error": ortho_err,
            "determinant": det_val,
            "origin_plane_residual_m": origin_res,
            "is_valid": bool(is_valid),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializa o referencial local para dicionário compatível com JSON."""
        return {
            "origin_m": [float(v) for v in self.origin],
            "u_axis": [float(v) for v in self.u_axis],
            "v_axis": [float(v) for v in self.v_axis],
            "n_axis": [float(v) for v in self.n_axis],
            "plane_d_m": float(self.plane_d),
            "coordinate_frame": self.coordinate_frame,
            "orthonormality": self.verify_orthonormality(),
        }


def build_plane_coordinate_frame(
    plane: SupportPlane,
    origin_hint: Optional[np.ndarray] = None,
) -> PlaneCoordinateFrame:
    """Constrói referencial ortonormal destro ``(O; u, v, n)`` sobre o plano de apoio.

    Seleciona um vetor de referência canônico não colinear com ``n``, projeta-o
    ortogonalmente sobre o plano para formar ``u`` e define ``v = n × u``,
    assegurando ``det([u, v, n]) = (u × v) · n = +1``.
    """
    if plane is None:
        raise DegenerateGeometryError("Plano de apoio é nulo.")

    n = np.asarray(plane.normal, dtype=np.float64).reshape(3)
    d = float(plane.d)
    if not (np.all(np.isfinite(n)) and np.isfinite(d)):
        raise DegenerateGeometryError("Parâmetros do plano contêm valores não finitos.")
    norm_n = float(np.linalg.norm(n))
    if norm_n <= 1e-12:
        raise DegenerateGeometryError("Vetor normal do plano possui norma degenerada.")
    n = n / norm_n
    d = d / norm_n

    hint = plane.centroid if origin_hint is None else np.asarray(origin_hint, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(hint)):
        raise DegenerateGeometryError("Ponto de referência para origem do plano contém valores não finitos.")

    # Projeta a referência exatamente sobre o plano: n · O + d = 0
    signed_hint = float(np.dot(n, hint) + d)
    origin = hint - signed_hint * n

    # Escolhe vetor canônico com menor alinhamento a n para evitar degeneração
    canonical_refs = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    best_ref = min(canonical_refs, key=lambda r: abs(float(np.dot(n, r))))
    u_raw = best_ref - float(np.dot(best_ref, n)) * n
    u_norm = float(np.linalg.norm(u_raw))
    if u_norm <= 1e-9 or not np.isfinite(u_norm):
        raise DegenerateGeometryError("Falha ao construir vetor tangente u não degenerado.")
    u = u_raw / u_norm

    # Para base destra (u, v, n): u × v = n  <==>  v = n × u
    v_raw = np.cross(n, u)
    v_norm = float(np.linalg.norm(v_raw))
    if v_norm <= 1e-9 or not np.isfinite(v_norm):
        raise DegenerateGeometryError("Falha ao construir vetor tangente v não degenerado.")
    v = v_raw / v_norm

    # Reortogonalização de segurança
    v = v - float(np.dot(v, u)) * u - float(np.dot(v, n)) * n
    v = v / float(np.linalg.norm(v))

    rot_mat = np.column_stack([u, v, n])
    frame = PlaneCoordinateFrame(
        origin=origin,
        u_axis=u,
        v_axis=v,
        n_axis=n,
        rotation_cam_from_local=rot_mat,
        plane_d=d,
        coordinate_frame=plane.coordinate_frame,
    )
    checks = frame.verify_orthonormality()
    if not checks["is_valid"]:
        raise DegenerateGeometryError(
            f"Referencial local falhou na verificação de ortonormalidade: {checks}"
        )
    return frame


# ============================================================================
# Modelos de Dados, Configuração e Resultados
# ============================================================================


@dataclass
class MeasurementConfig:
    """Configuração geométrica e de diagnósticos da estimação da OBB 3D."""

    min_points: int = 10
    min_dimension_m: float = 0.002
    square_aspect_tolerance: float = 0.02
    compute_robust_comparison: bool = True
    robust_lower_percentile: float = 2.0
    robust_upper_percentile: float = 98.0
    robust_discrepancy_abs_m: float = 0.010
    robust_discrepancy_rel_pct: float = 8.0
    robust_discrepancy_severe_rel_pct: float = 15.0
    below_plane_warning_m: float = 0.005
    below_plane_review_pct: float = 1.0
    below_plane_review_min_count: int = 10
    base_occlusion_gap_m: float = 0.020
    base_occlusion_ratio: float = 0.20
    extreme_aspect_ratio: float = 20.0
    low_coverage_review_pct: float = 40.0
    min_octants_for_reliable_distribution: int = 3
    min_density_per_cm2: float = 0.5
    min_extremity_points: int = 10
    min_extremity_ratio: float = 0.005
    min_top_extremity_ratio: float = 0.01
    min_top_extremity_points: int = 30
    boundary_truncation_margin_px: int = 2

    def validate(self) -> None:
        """Valida finitude e faixas físicas dos parâmetros."""
        if int(self.min_points) < 3:
            raise MeasurementConfigError("min_points deve ser >= 3.")
        if not np.isfinite(self.min_dimension_m) or float(self.min_dimension_m) <= 0.0:
            raise MeasurementConfigError("min_dimension_m deve ser finito e > 0.")
        if not np.isfinite(self.square_aspect_tolerance) or not (0.0 <= float(self.square_aspect_tolerance) < 1.0):
            raise MeasurementConfigError("square_aspect_tolerance deve estar em [0, 1).")
        if not (
            np.isfinite(self.robust_lower_percentile)
            and np.isfinite(self.robust_upper_percentile)
            and 0.0 <= float(self.robust_lower_percentile) < float(self.robust_upper_percentile) <= 100.0
        ):
            raise MeasurementConfigError(
                "Percentis robustos devem satisfazer 0 <= lower < upper <= 100."
            )
        if not np.isfinite(self.robust_discrepancy_abs_m) or float(self.robust_discrepancy_abs_m) < 0.0:
            raise MeasurementConfigError("robust_discrepancy_abs_m deve ser >= 0.")
        if not np.isfinite(self.robust_discrepancy_rel_pct) or float(self.robust_discrepancy_rel_pct) < 0.0:
            raise MeasurementConfigError("robust_discrepancy_rel_pct deve ser >= 0.")
        if not np.isfinite(self.below_plane_warning_m) or float(self.below_plane_warning_m) < 0.0:
            raise MeasurementConfigError("below_plane_warning_m deve ser >= 0.")
        if not np.isfinite(self.low_coverage_review_pct) or not (0.0 <= float(self.low_coverage_review_pct) <= 100.0):
            raise MeasurementConfigError("low_coverage_review_pct deve estar em [0, 100].")
        if int(self.min_octants_for_reliable_distribution) < 1 or int(self.min_octants_for_reliable_distribution) > 8:
            raise MeasurementConfigError("min_octants_for_reliable_distribution deve estar em [1, 8].")
        if not np.isfinite(self.min_density_per_cm2) or float(self.min_density_per_cm2) < 0.0:
            raise MeasurementConfigError("min_density_per_cm2 deve ser >= 0.")
        if int(self.boundary_truncation_margin_px) < 0:
            raise MeasurementConfigError("boundary_truncation_margin_px deve ser >= 0.")


class MeasurementQualityStatus(str, Enum):
    """Status estruturado da qualidade dimensional para condicionar a recomendação."""

    BLOCKED = "blocked"
    ESTIMATED_REQUIRES_REVIEW = "estimated_requires_review"
    ESTIMATED_NO_CRITICAL_ALERTS = "estimated_no_critical_alerts"


@dataclass
class RecommendationReadiness:
    """Prontidão estruturada para recomendação automática de embalagem e revisão na Issue #7."""

    status: MeasurementQualityStatus
    automatic_recommendation_allowed: bool
    requires_operator_review: bool
    suggested_operator_action: str  # "recapture_required" | "review_or_recapture" | "proceed_unvalidated_provisional"
    review_codes: List[str] = field(default_factory=list)
    review_reasons: List[str] = field(default_factory=list)
    informational_warnings: List[str] = field(default_factory=list)
    blocking_codes: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    limitations_note: str = (
        "Os indicadores de qualidade sinalizam limitações observáveis nos dados (discrepância por percentis, "
        "baixa cobertura, distribuição esparsa, extremidades frágeis, pontos abaixo do plano ou truncamento "
        "na borda), mas NÃO detectam todas as oclusões possíveis nem comprovam que as dimensões físicas reais "
        "foram integralmente observadas."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "automatic_recommendation_allowed": bool(self.automatic_recommendation_allowed),
            "requires_operator_review": bool(self.requires_operator_review),
            "suggested_operator_action": self.suggested_operator_action,
            "review_codes": list(self.review_codes),
            "review_reasons": list(self.review_reasons),
            "informational_warnings": list(self.informational_warnings),
            "blocking_codes": list(self.blocking_codes),
            "blocking_reasons": list(self.blocking_reasons),
            "limitations_note": self.limitations_note,
        }


@dataclass
class PackagingParams:
    """Parâmetros de integração com o ``PackageRecommender`` (Issue #6)."""

    margin_per_face_cm: float = DEFAULT_MARGIN_PER_FACE
    wall_thickness_cm: float = DEFAULT_WALL_THICKNESS
    min_occupancy_threshold_pct: float = DEFAULT_MIN_OCCUPANCY_THRESHOLD
    catalog_path: Optional[Union[str, Path]] = None


@dataclass
class RobustDimensionComparison:
    """Comparação diagnóstica entre extensão observada e estimativa robusta por percentis."""

    lower_percentile: float
    upper_percentile: float
    observed_dimensions_m: Tuple[float, float, float]
    robust_dimensions_m: Tuple[float, float, float]
    observed_dimensions_cm: Tuple[float, float, float]
    robust_dimensions_cm: Tuple[float, float, float]
    abs_diff_mm: Tuple[float, float, float]
    rel_diff_pct: Tuple[float, float, float]
    max_abs_diff_mm: float
    max_rel_diff_pct: float
    has_significant_discrepancy: bool
    note: str = (
        "Estimativa por percentis exibida apenas para diagnóstico de sensibilidade a outliers; "
        "a dimensão oficial preservada é a extensão observada da nuvem filtrada."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lower_percentile": float(self.lower_percentile),
            "upper_percentile": float(self.upper_percentile),
            "observed_dimensions_cm": [round(float(v), 3) for v in self.observed_dimensions_cm],
            "robust_dimensions_cm": [round(float(v), 3) for v in self.robust_dimensions_cm],
            "abs_diff_mm": [round(float(v), 3) for v in self.abs_diff_mm],
            "rel_diff_pct": [round(float(v), 2) for v in self.rel_diff_pct],
            "max_abs_diff_mm": round(float(self.max_abs_diff_mm), 3),
            "max_rel_diff_pct": round(float(self.max_rel_diff_pct), 2),
            "has_significant_discrepancy": bool(self.has_significant_discrepancy),
            "note": self.note,
        }


@dataclass
class OrientedBoundingBox3D:
    """Representação geométrica completa da Bounding Box 3D alinhada ao plano."""

    length_m: float
    width_m: float
    height_m: float
    length_cm: float
    width_cm: float
    height_cm: float
    bounding_volume_m3: float
    bounding_volume_cm3: float
    bounding_volume_liters: float
    center_3d_m: np.ndarray
    base_center_3d_m: np.ndarray
    orientation_rad: float
    orientation_deg: float
    orientation_deg_mod90: float
    is_nearly_square: bool
    axes_3d: np.ndarray  # (3, 3) colunas [axis_L, axis_W, axis_H]
    vertices_3d_m: np.ndarray  # (8, 3)
    edges: Tuple[Tuple[int, int], ...]
    plane: SupportPlane
    plane_frame: PlaneCoordinateFrame
    hull_vertices_2d_m: np.ndarray  # (K, 2) no referencial (a, b)
    rect_corners_2d_m: np.ndarray  # (4, 2) no referencial (a, b)
    coordinate_frame: str = "rectified_left_camera_m"
    coherence_checks: Dict[str, Any] = field(default_factory=dict)

    @property
    def dimensions_m(self) -> Tuple[float, float, float]:
        """Tupla ``(comprimento, largura, altura)`` em metros."""
        return (self.length_m, self.width_m, self.height_m)

    @property
    def dimensions_cm(self) -> Tuple[float, float, float]:
        """Tupla ``(comprimento, largura, altura)`` em centímetros."""
        return (self.length_cm, self.width_cm, self.height_cm)

    @property
    def axis_length(self) -> np.ndarray:
        return self.axes_3d[:, 0]

    @property
    def axis_width(self) -> np.ndarray:
        return self.axes_3d[:, 1]

    @property
    def axis_height(self) -> np.ndarray:
        return self.axes_3d[:, 2]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "length_m": float(self.length_m),
            "width_m": float(self.width_m),
            "height_m": float(self.height_m),
            "length_cm": float(self.length_cm),
            "width_cm": float(self.width_cm),
            "height_cm": float(self.height_cm),
            "bounding_volume_m3": float(self.bounding_volume_m3),
            "bounding_volume_cm3": float(self.bounding_volume_cm3),
            "bounding_volume_liters": float(self.bounding_volume_liters),
            "center_3d_m": [float(v) for v in self.center_3d_m],
            "base_center_3d_m": [float(v) for v in self.base_center_3d_m],
            "orientation_rad": float(self.orientation_rad),
            "orientation_deg": float(self.orientation_deg),
            "orientation_deg_mod90": float(self.orientation_deg_mod90),
            "is_nearly_square": bool(self.is_nearly_square),
            "axes_3d": [[float(x) for x in row] for row in self.axes_3d],
            "vertices_3d_m": [[float(x) for x in row] for row in self.vertices_3d_m],
            "edges": [list(e) for e in self.edges],
            "plane": self.plane.to_dict(),
            "plane_frame": self.plane_frame.to_dict(),
            "coordinate_frame": self.coordinate_frame,
            "coherence_checks": dict(self.coherence_checks),
        }


@dataclass
class DimensionalQuality:
    """Indicadores objetivos de qualidade dimensional (sem porcentagens arbitrárias)."""

    points_used: int
    raw_points_count: int
    non_finite_rejected_count: int
    object_depth_coverage_pct: Optional[float]
    point_density_per_cm2: Optional[float]
    occupied_octants_count: int
    axis_std_ratio: Optional[Tuple[float, float, float]]
    min_observed_height_m: Optional[float]
    max_observed_height_m: Optional[float]
    observed_height_span_m: Optional[float]
    base_gap_m: Optional[float]
    near_extremity_ratios: Dict[str, float]
    below_plane_count: int
    below_plane_pct: float
    min_signed_height_m: Optional[float]
    near_extremity_counts: Dict[str, int] = field(default_factory=dict)
    boundary_truncation: Dict[str, Any] = field(
        default_factory=lambda: {
            "touches_image_border": False,
            "touches_roi_border": False,
            "edges_touched": [],
        }
    )
    degenerate_flags: List[str] = field(default_factory=list)
    robust_comparison: Optional[RobustDimensionComparison] = None
    incomplete_coverage_indicators: List[str] = field(default_factory=list)
    review_codes: List[str] = field(default_factory=list)
    review_reasons: List[str] = field(default_factory=list)
    informational_warnings: List[str] = field(default_factory=list)
    failure_codes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    note_unobserved_faces: str = (
        "O fato de os pontos observados estarem contidos na bounding box NÃO garante que "
        "todas as faces ou extremidades físicas do objeto tenham sido visíveis às câmeras."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "points_used": int(self.points_used),
            "raw_points_count": int(self.raw_points_count),
            "non_finite_rejected_count": int(self.non_finite_rejected_count),
            "object_depth_coverage_pct": (
                round(float(self.object_depth_coverage_pct), 2)
                if self.object_depth_coverage_pct is not None
                else None
            ),
            "point_density_per_cm2": (
                round(float(self.point_density_per_cm2), 3)
                if self.point_density_per_cm2 is not None
                else None
            ),
            "occupied_octants_count": int(self.occupied_octants_count),
            "axis_std_ratio": (
                [round(float(v), 4) for v in self.axis_std_ratio]
                if self.axis_std_ratio is not None
                else None
            ),
            "min_observed_height_m": (
                float(self.min_observed_height_m) if self.min_observed_height_m is not None else None
            ),
            "max_observed_height_m": (
                float(self.max_observed_height_m) if self.max_observed_height_m is not None else None
            ),
            "observed_height_span_m": (
                float(self.observed_height_span_m) if self.observed_height_span_m is not None else None
            ),
            "base_gap_m": float(self.base_gap_m) if self.base_gap_m is not None else None,
            "near_extremity_ratios": {
                k: round(float(v), 4) for k, v in self.near_extremity_ratios.items()
            },
            "near_extremity_counts": {k: int(v) for k, v in self.near_extremity_counts.items()},
            "boundary_truncation": dict(self.boundary_truncation),
            "below_plane_count": int(self.below_plane_count),
            "below_plane_pct": round(float(self.below_plane_pct), 2),
            "min_signed_height_m": (
                float(self.min_signed_height_m) if self.min_signed_height_m is not None else None
            ),
            "degenerate_flags": list(self.degenerate_flags),
            "robust_comparison": (
                self.robust_comparison.to_dict() if self.robust_comparison is not None else None
            ),
            "incomplete_coverage_indicators": list(self.incomplete_coverage_indicators),
            "review_codes": list(self.review_codes),
            "review_reasons": list(self.review_reasons),
            "informational_warnings": list(self.informational_warnings),
            "failure_codes": list(self.failure_codes),
            "warnings": list(self.warnings),
            "note_unobserved_faces": self.note_unobserved_faces,
        }


@dataclass
class MeasurementResult:
    """Saída integrada da Issue #5 (OBB 3D, qualidade dimensional e embalagem)."""

    success: bool
    status: str  # "measured" | "blocked_by_eligibility" | "degenerate_geometry" | "failed"
    eligibility: Optional[MeasurementEligibility]
    bounding_box: Optional[OrientedBoundingBox3D]
    quality: DimensionalQuality
    quality_status: MeasurementQualityStatus = MeasurementQualityStatus.BLOCKED
    recommendation_readiness: Optional[RecommendationReadiness] = None
    recommendation: Optional[RecommendationResult] = None
    recommendation_context: str = "blocked"
    is_synthetic: bool = False
    dimensional_accuracy_validated: bool = False
    physical_compatibility_status: str = "unknown_physical_compatibility"
    blocking_codes: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    failure_reason: Optional[str] = None
    disclaimer: str = DEFAULT_MEASUREMENT_DISCLAIMER
    compute_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": bool(self.success),
            "status": self.status,
            "quality_status": self.quality_status.value,
            "recommendation_readiness": (
                self.recommendation_readiness.to_dict()
                if self.recommendation_readiness is not None
                else None
            ),
            "bounding_box": self.bounding_box.to_dict() if self.bounding_box is not None else None,
            "quality": self.quality.to_dict(),
            "recommendation": (
                self.recommendation.to_dict() if self.recommendation is not None else None
            ),
            "recommendation_context": self.recommendation_context,
            "is_synthetic": bool(self.is_synthetic),
            "dimensional_accuracy_validated": bool(self.dimensional_accuracy_validated),
            "physical_compatibility_status": self.physical_compatibility_status,
            "blocking_codes": list(self.blocking_codes),
            "blocking_reasons": list(self.blocking_reasons),
            "warnings": list(self.warnings),
            "failure_reason": self.failure_reason,
            "disclaimer": self.disclaimer,
            "compute_time_ms": round(float(self.compute_time_ms), 3),
        }


@dataclass
class ProjectedEdge:
    """Segmento ou polilinha 2D projetada correspondente a uma aresta da OBB 3D."""

    edge_indices: Tuple[int, int]
    role: str
    valid: bool
    visible: bool
    clipped: bool
    p0_px: Optional[Tuple[float, float]] = None
    p1_px: Optional[Tuple[float, float]] = None
    polyline_segments: List[List[Tuple[float, float]]] = field(default_factory=list)
    sampled_points_2d: Optional[np.ndarray] = None
    sample_count: int = 2


@dataclass
class BoundingBoxProjectionResult:
    """Resultado da projeção dos 8 vértices e 12 arestas da OBB para imagem 2D."""

    target_space: str  # "rectified_left" | "original_left"
    image_size: Tuple[int, int]  # (width, height)
    vertices_2d: np.ndarray  # (8, 2) float64, NaN quando inválido
    vertices_valid: np.ndarray  # (8,) bool (finito e na frente da câmera)
    vertices_in_frame: np.ndarray  # (8,) bool
    vertices_depth_m: np.ndarray  # (8,) float64
    edges: List[ProjectedEdge]
    valid_vertex_count: int
    in_frame_vertex_count: int
    drawn_edge_count: int
    clipped_edge_count: int
    invalid_edge_count: int
    edge_samples: int = 2
    uses_curved_polylines: bool = False
    warnings: List[str] = field(default_factory=list)


# ============================================================================
# Verificação Numérica e Retângulo Envolvente de Área Mínima
# ============================================================================


def _canonicalize_2d_axes(
    ax_l: np.ndarray,
    ax_w: np.ndarray,
    l_min: float,
    l_max: float,
    w_min: float,
    w_max: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Canonicaliza direção do eixo de comprimento para ``yaw in [0, pi)`` mantendo mão direita."""
    al = np.asarray(ax_l, dtype=np.float64).reshape(2)
    aw = np.asarray(ax_w, dtype=np.float64).reshape(2)
    if al[1] < -1e-12 or (abs(float(al[1])) <= 1e-12 and al[0] < 0.0):
        al = -al
        aw = -aw
        l_min, l_max = -l_max, -l_min
        w_min, w_max = -w_max, -w_min
    return al, aw, float(l_min), float(l_max), float(w_min), float(w_max)


def _compute_min_area_rectangle_2d(
    points_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float, float, float, np.ndarray, np.ndarray]:
    """Calcula o retângulo envolvente de área mínima sobre o fecho convexo 2D.

    Não utiliza PCA para evitar viés por densidade não uniforme dos pontos.
    Retorna ``(ax_l, ax_w, l_min, l_max, w_min, w_max, length, width, hull_pts, rect_corners_2d)``.
    """
    pts = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise DegenerateGeometryError(
            f"São necessários ao menos 3 pontos 2D para calcular fecho convexo (recebido {len(pts)})."
        )

    try:
        hull = ConvexHull(pts)
    except QhullError as exc:
        raise DegenerateGeometryError(
            f"Pontos projetados no plano são colineares ou geometricamente degenerados: {exc}"
        ) from exc

    hull_pts = pts[hull.vertices]
    if len(hull_pts) < 3:
        raise DegenerateGeometryError("Fecho convexo 2D possui menos de 3 vértices.")

    best_area: Optional[float] = None
    best_tie_key: Optional[Tuple[float, float]] = None
    best_tuple: Optional[
        Tuple[np.ndarray, np.ndarray, float, float, float, float, float, float]
    ] = None

    n_hull = len(hull_pts)
    for i in range(n_hull):
        p_a = hull_pts[i]
        p_b = hull_pts[(i + 1) % n_hull]
        edge = p_b - p_a
        elen = float(np.linalg.norm(edge))
        if elen <= 1e-12:
            continue

        e1 = edge / elen
        # e2 ortogonal com det([e1, e2]) = +1
        e2 = np.array([-e1[1], e1[0]], dtype=np.float64)

        proj1 = hull_pts @ e1
        proj2 = hull_pts @ e2
        min1, max1 = float(np.min(proj1)), float(np.max(proj1))
        min2, max2 = float(np.min(proj2)), float(np.max(proj2))
        span1 = max1 - min1
        span2 = max2 - min2
        area = span1 * span2
        if not np.isfinite(area):
            continue

        if span1 >= span2:
            length, width = span1, span2
            ax_l, ax_w = e1, e2
            l_min, l_max, w_min, w_max = min1, max1, min2, max2
        else:
            length, width = span2, span1
            # Rotação +90°: (e2, -e1) preserva det([ax_l, ax_w]) = +1
            ax_l, ax_w = e2, -e1
            l_min, l_max, w_min, w_max = min2, max2, -max1, -min1

        ax_l, ax_w, l_min, l_max, w_min, w_max = _canonicalize_2d_axes(
            ax_l, ax_w, l_min, l_max, w_min, w_max
        )
        ang_rad = float(np.arctan2(ax_l[1], ax_l[0])) % np.pi
        ang_mod90 = ang_rad % (0.5 * np.pi)
        tie_key = (ang_mod90, ang_rad)

        cand = (ax_l, ax_w, l_min, l_max, w_min, w_max, length, width)
        if best_tuple is None or best_area is None or best_tie_key is None:
            best_area = area
            best_tie_key = tie_key
            best_tuple = cand
            continue

        area_tol = 1e-9 * max(area, best_area, 1e-12)
        if area + area_tol < best_area or (abs(area - best_area) <= area_tol and tie_key < best_tie_key):
            best_area = area
            best_tie_key = tie_key
            best_tuple = cand

    if best_tuple is None:
        raise DegenerateGeometryError(
            "Todas as arestas do fecho convexo 2D possuem comprimento nulo."
        )

    ax_l, ax_w, l_min, l_max, w_min, w_max, length, width = best_tuple
    rect_corners_2d = np.array(
        [
            l_min * ax_l + w_min * ax_w,
            l_max * ax_l + w_min * ax_w,
            l_max * ax_l + w_max * ax_w,
            l_min * ax_l + w_max * ax_w,
        ],
        dtype=np.float64,
    )
    return ax_l, ax_w, l_min, l_max, w_min, w_max, length, width, hull_pts, rect_corners_2d


def verify_bounding_box_coherence(
    obb: OrientedBoundingBox3D,
    tol_m: float = 1e-7,
) -> Dict[str, Any]:
    """Verifica numericamente vértices, arestas, base no plano, ortonormalidade e volumes."""
    base_heights = obb.plane.signed_distances(obb.vertices_3d_m[:4])
    top_heights = obb.plane.signed_distances(obb.vertices_3d_m[4:])
    max_base_err_m = float(np.max(np.abs(base_heights)))
    max_top_err_m = float(np.max(np.abs(top_heights - obb.height_m)))

    expected_by_role = {
        "length": obb.length_m,
        "width": obb.width_m,
        "height": obb.height_m,
    }
    max_edge_err_m = 0.0
    for edge in obb.edges:
        role = BBOX_EDGE_ROLES[edge]
        dist = float(np.linalg.norm(obb.vertices_3d_m[edge[1]] - obb.vertices_3d_m[edge[0]]))
        max_edge_err_m = max(max_edge_err_m, abs(dist - expected_by_role[role]))

    axes_ortho_err = float(np.max(np.abs(obb.axes_3d.T @ obb.axes_3d - np.eye(3))))
    axes_det = float(np.linalg.det(obb.axes_3d))
    mean_v = np.mean(obb.vertices_3d_m, axis=0)
    center_err_m = float(np.linalg.norm(mean_v - obb.center_3d_m))
    vol_err_m3 = abs(obb.bounding_volume_m3 - (obb.length_m * obb.width_m * obb.height_m))
    vol_cm3_err = abs(obb.bounding_volume_cm3 - obb.bounding_volume_m3 * 1e6)
    vol_l_err = abs(obb.bounding_volume_liters - obb.bounding_volume_m3 * 1000.0)

    is_coherent = (
        max_base_err_m <= tol_m
        and max_top_err_m <= tol_m
        and max_edge_err_m <= tol_m
        and axes_ortho_err <= 1e-9
        and abs(axes_det - 1.0) <= 1e-9
        and center_err_m <= tol_m
        and vol_err_m3 <= 1e-12
        and vol_cm3_err <= 1e-6
        and vol_l_err <= 1e-9
    )
    return {
        "is_coherent": bool(is_coherent),
        "max_base_plane_error_m": max_base_err_m,
        "max_top_height_error_m": max_top_err_m,
        "max_edge_length_error_m": max_edge_err_m,
        "axes_ortho_error": axes_ortho_err,
        "axes_determinant": axes_det,
        "center_consistency_error_m": center_err_m,
        "volume_consistency_error_m3": vol_err_m3,
    }


# ============================================================================
# Estimação da OBB 3D e Indicadores de Qualidade Dimensional
# ============================================================================


def _compute_robust_comparison(
    proj_l: np.ndarray,
    proj_w: np.ndarray,
    heights_h: np.ndarray,
    length_m: float,
    width_m: float,
    height_m: float,
    cfg: MeasurementConfig,
) -> RobustDimensionComparison:
    """Calcula estimativa robusta por percentis apenas para comparação diagnóstica."""
    p_lo = float(cfg.robust_lower_percentile)
    p_hi = float(cfg.robust_upper_percentile)

    rob_l_raw = max(0.0, float(np.percentile(proj_l, p_hi) - np.percentile(proj_l, p_lo)))
    rob_w_raw = max(0.0, float(np.percentile(proj_w, p_hi) - np.percentile(proj_w, p_lo)))
    rob_l, rob_w = (rob_l_raw, rob_w_raw) if rob_l_raw >= rob_w_raw else (rob_w_raw, rob_l_raw)
    # Altura ancorada na mesa (h_base = 0)
    rob_h = max(0.0, float(np.percentile(heights_h, p_hi)))

    obs_m = (float(length_m), float(width_m), float(height_m))
    rob_m = (float(rob_l), float(rob_w), float(rob_h))
    obs_cm = tuple(v * 100.0 for v in obs_m)
    rob_cm = tuple(v * 100.0 for v in rob_m)
    abs_diff_mm = tuple(abs(o - r) * 1000.0 for o, r in zip(obs_m, rob_m))
    rel_diff_pct = tuple(
        (100.0 * abs(o - r) / max(o, 1e-9)) for o, r in zip(obs_m, rob_m)
    )

    max_abs_mm = float(max(abs_diff_mm))
    max_rel_pct = float(max(rel_diff_pct))
    has_disc = (
        max_abs_mm >= float(cfg.robust_discrepancy_abs_m) * 1000.0
        and max_rel_pct >= float(cfg.robust_discrepancy_rel_pct)
    )
    return RobustDimensionComparison(
        lower_percentile=p_lo,
        upper_percentile=p_hi,
        observed_dimensions_m=obs_m,
        robust_dimensions_m=rob_m,
        observed_dimensions_cm=(obs_cm[0], obs_cm[1], obs_cm[2]),
        robust_dimensions_cm=(rob_cm[0], rob_cm[1], rob_cm[2]),
        abs_diff_mm=(abs_diff_mm[0], abs_diff_mm[1], abs_diff_mm[2]),
        rel_diff_pct=(rel_diff_pct[0], rel_diff_pct[1], rel_diff_pct[2]),
        max_abs_diff_mm=max_abs_mm,
        max_rel_diff_pct=max_rel_pct,
        has_significant_discrepancy=bool(has_disc),
    )


def _detect_boundary_truncation(
    segmentation: Optional[SegmentationResult],
    margin_px: int,
) -> Dict[str, Any]:
    """Detecta se a máscara visual toca as bordas da imagem ou da ROI configurada."""
    result: Dict[str, Any] = {
        "touches_image_border": False,
        "touches_roi_border": False,
        "edges_touched": [],
    }
    if segmentation is None or segmentation.visual_mask is None:
        return result
    mask = np.asarray(segmentation.visual_mask, dtype=bool)
    if mask.ndim != 2 or not np.any(mask):
        return result

    h, w = mask.shape
    m = max(0, int(margin_px))
    ys, xs = np.nonzero(mask)
    x_min, x_max = int(np.min(xs)), int(np.max(xs))
    y_min, y_max = int(np.min(ys)), int(np.max(ys))

    img_edges: List[str] = []
    if x_min <= m:
        img_edges.append("imagem_esquerda")
    if x_max >= (w - 1 - m):
        img_edges.append("imagem_direita")
    if y_min <= m:
        img_edges.append("imagem_superior")
    if y_max >= (h - 1 - m):
        img_edges.append("imagem_inferior")

    roi_edges: List[str] = []
    if segmentation.roi_xywh is not None:
        rx, ry, rw, rh = [int(v) for v in segmentation.roi_xywh]
        if rw > 0 and rh > 0:
            if x_min <= rx + m:
                roi_edges.append("roi_esquerda")
            if x_max >= (rx + rw - 1 - m):
                roi_edges.append("roi_direita")
            if y_min <= ry + m:
                roi_edges.append("roi_superior")
            if y_max >= (ry + rh - 1 - m):
                roi_edges.append("roi_inferior")

    result["touches_image_border"] = len(img_edges) > 0
    result["touches_roi_border"] = len(roi_edges) > 0
    result["edges_touched"] = img_edges + roi_edges
    return result


def _evaluate_dimensional_quality(
    pts_finite: np.ndarray,
    raw_points_count: int,
    non_finite_rejected_count: int,
    obb: OrientedBoundingBox3D,
    heights_h: np.ndarray,
    cfg: MeasurementConfig,
    segmentation: Optional[SegmentationResult] = None,
) -> DimensionalQuality:
    """Avalia indicadores objetivos de qualidade dimensional sem criar % de confiança."""
    n_pts = len(pts_finite)
    rel_center = pts_finite - obb.center_3d_m[None, :]
    coords_obb = rel_center @ obb.axes_3d  # (N, 3): (cL, cW, cH relativo ao centro)
    proj_l = coords_obb[:, 0]
    proj_w = coords_obb[:, 1]

    cov_pct = (
        float(segmentation.depth_coverage_pct)
        if segmentation is not None and segmentation.depth_coverage_pct is not None
        else None
    )

    # Densidade superficial aproximada (pontos por cm² da área da base L*W)
    base_area_cm2 = max(obb.length_cm * obb.width_cm, 1e-6)
    density_cm2 = float(n_pts) / base_area_cm2

    # Ocupação de octantes (0..8) ao redor do centro geométrico da OBB
    octant_bits = (
        ((coords_obb[:, 0] >= 0.0).astype(np.int32) << 2)
        | ((coords_obb[:, 1] >= 0.0).astype(np.int32) << 1)
        | ((coords_obb[:, 2] >= 0.0).astype(np.int32))
    )
    occupied_octants = int(len(np.unique(octant_bits)))

    stds = np.std(coords_obb, axis=0)
    axis_std_ratio = (
        float(stds[0] / max(obb.length_m, 1e-9)),
        float(stds[1] / max(obb.width_m, 1e-9)),
        float(stds[2] / max(obb.height_m, 1e-9)),
    )

    min_h = float(np.min(heights_h))
    max_h = float(np.max(heights_h))
    span_h = max(0.0, max_h - min_h)
    base_gap = max(0.0, min_h)

    # Proximidade da nuvem às extremidades da OBB (faixa de 10% ou 5 mm)
    tol_l = max(0.005, 0.10 * obb.length_m)
    tol_w = max(0.005, 0.10 * obb.width_m)
    tol_h = max(0.005, 0.10 * obb.height_m)
    ext_masks = {
        "length_neg_end": proj_l <= (-0.5 * obb.length_m + tol_l),
        "length_pos_end": proj_l >= (0.5 * obb.length_m - tol_l),
        "width_neg_end": proj_w <= (-0.5 * obb.width_m + tol_w),
        "width_pos_end": proj_w >= (0.5 * obb.width_m - tol_w),
        "base_plane_h0": np.abs(heights_h) <= tol_h,
        "top_h_max": heights_h >= (obb.height_m - tol_h),
    }
    near_counts = {k: int(np.count_nonzero(m)) for k, m in ext_masks.items()}
    near_ratios = {k: float(c) / float(max(1, n_pts)) for k, c in near_counts.items()}

    below_mask = heights_h < -float(cfg.below_plane_warning_m)
    below_cnt = int(np.count_nonzero(below_mask))
    below_pct = 100.0 * float(below_cnt) / float(max(1, n_pts))
    severe_below_mask = heights_h < (-2.0 * float(cfg.below_plane_warning_m))
    severe_below_cnt = int(np.count_nonzero(severe_below_mask))
    severe_below_pct = 100.0 * float(severe_below_cnt) / float(max(1, n_pts))

    truncation = _detect_boundary_truncation(segmentation, cfg.boundary_truncation_margin_px)

    degenerate_flags: List[str] = []
    incomplete_indicators: List[str] = []
    review_codes: List[str] = []
    review_reasons: List[str] = []
    informational_warnings: List[str] = []
    warnings: List[str] = []

    def _add_review(code: str, msg: str) -> None:
        if code not in review_codes:
            review_codes.append(code)
        review_reasons.append(msg)
        warnings.append(msg)

    def _add_info(msg: str) -> None:
        informational_warnings.append(msg)
        warnings.append(msg)

    aspect_lw = obb.length_m / max(obb.width_m, 1e-9)
    if aspect_lw >= float(cfg.extreme_aspect_ratio):
        degenerate_flags.append(f"razao_aspecto_extrema_{aspect_lw:.1f}x")
        _add_review(
            "degenerate_aspect_ratio",
            f"Proporção extrema na base da OBB (L/W = {aspect_lw:.1f}×): nuvem pode estar quase colinear.",
        )

    if below_cnt > 0:
        below_msg = (
            f"Detectados {below_cnt} ponto(s) ({below_pct:.1f}%) abaixo da tolerância do plano de apoio "
            f"(min h = {min_h * 1000.0:.1f} mm < -{cfg.below_plane_warning_m * 1000.0:.1f} mm)."
        )
        if severe_below_pct >= float(cfg.below_plane_review_pct) or severe_below_cnt >= int(cfg.below_plane_review_min_count):
            _add_review("significant_points_below_plane", below_msg)
        else:
            _add_info(below_msg)

    # Oclusão isolada da base é informativa (não requer revisão nem bloqueia quando o plano é válido)
    if base_gap > max(float(cfg.base_occlusion_gap_m), float(cfg.base_occlusion_ratio) * obb.height_m):
        incomplete_indicators.append("lacuna_na_base_junto_ao_plano")
        _add_info(
            f"Nenhuma observação próxima ao plano de apoio (altura mínima observada = {min_h * 1000.0:.1f} mm): "
            "base parcialmente ocluída; altura preservada a partir do plano (h = 0)."
        )

    if occupied_octants <= int(cfg.min_octants_for_reliable_distribution) or density_cm2 < float(cfg.min_density_per_cm2):
        incomplete_indicators.append(f"baixa_ocupacao_octantes_{occupied_octants}_de_8")
        _add_review(
            "limited_spatial_distribution",
            f"Distribuição espacial muito limitada ({occupied_octants}/8 octantes ocupados, "
            f"densidade {density_cm2:.2f} pts/cm²): possível cobertura incompleta ou visão excessivamente parcial.",
        )
    elif occupied_octants <= 4:
        incomplete_indicators.append(f"baixa_ocupacao_octantes_{occupied_octants}_de_8")
        _add_info(
            f"Nuvem ocupa {occupied_octants}/8 octantes ao redor do centro da OBB: "
            "visão unilateral típica de câmera estéreo frontal (faces traseiras podem estar ocluídas)."
        )

    # Extremidades sustentadas por poucos pontos (laterais e topo; exclui base junto ao plano)
    weak_lateral = [
        k for k in ("length_neg_end", "length_pos_end", "width_neg_end", "width_pos_end")
        if near_counts[k] < int(cfg.min_extremity_points) or near_ratios[k] < float(cfg.min_extremity_ratio)
    ]
    weak_top = (
        near_ratios["top_h_max"] < float(cfg.min_top_extremity_ratio)
        or near_counts["top_h_max"] < int(cfg.min_top_extremity_points)
    )
    if weak_top:
        incomplete_indicators.append("poucos_pontos_no_topo")
    if weak_lateral or weak_top:
        fragile_desc = ", ".join(weak_lateral + (["top_h_max"] if weak_top else []))
        _add_review(
            "sparse_extremity_support",
            f"Extremidade(s) sustentada(s) por poucos pontos ({fragile_desc}): "
            "risco de outlier pontual ou borda esparsa deformando a OBB.",
        )

    if cov_pct is not None and cov_pct < float(cfg.low_coverage_review_pct):
        incomplete_indicators.append(f"cobertura_profundidade_baixa_{cov_pct:.1f}pct")
        _add_review(
            "insufficient_depth_coverage",
            f"Cobertura de profundidade insuficiente na máscara visual ({cov_pct:.1f}% < "
            f"{cfg.low_coverage_review_pct:.1f}%): extremidades sem disparidade podem subestimar dimensões.",
        )

    if truncation["touches_image_border"] or truncation["touches_roi_border"]:
        incomplete_indicators.append("possivel_truncamento_borda_ou_roi")
        edges_str = ", ".join(truncation["edges_touched"])
        _add_review(
            "possible_boundary_truncation",
            f"Objeto toca os limites da imagem/ROI ({edges_str}): possível truncamento espacial com subestimação.",
        )

    robust_cmp: Optional[RobustDimensionComparison] = None
    if cfg.compute_robust_comparison:
        robust_cmp = _compute_robust_comparison(
            proj_l=proj_l,
            proj_w=proj_w,
            heights_h=heights_h,
            length_m=obb.length_m,
            width_m=obb.width_m,
            height_m=obb.height_m,
            cfg=cfg,
        )
        if robust_cmp.has_significant_discrepancy:
            _add_review(
                "significant_percentile_discrepancy",
                f"Discrepância relevante entre extensão observada e estimativa robusta por percentis "
                f"(P{cfg.robust_lower_percentile:.0f}–P{cfg.robust_upper_percentile:.0f}): "
                f"máx Δ = {robust_cmp.max_abs_diff_mm:.1f} mm ({robust_cmp.max_rel_diff_pct:.1f}%). "
                "Possível influência de outliers residuais ou cobertura incompleta nas extremidades; "
                "dimensões observadas mantidas por segurança.",
            )

    if non_finite_rejected_count > 0:
        _add_info(
            f"Descartados {non_finite_rejected_count} ponto(s) não finito(s) antes do cálculo da OBB."
        )

    return DimensionalQuality(
        points_used=n_pts,
        raw_points_count=int(raw_points_count),
        non_finite_rejected_count=int(non_finite_rejected_count),
        object_depth_coverage_pct=cov_pct,
        point_density_per_cm2=density_cm2,
        occupied_octants_count=occupied_octants,
        axis_std_ratio=axis_std_ratio,
        min_observed_height_m=min_h,
        max_observed_height_m=max_h,
        observed_height_span_m=span_h,
        base_gap_m=base_gap,
        near_extremity_ratios=near_ratios,
        near_extremity_counts=near_counts,
        boundary_truncation=truncation,
        below_plane_count=below_cnt,
        below_plane_pct=below_pct,
        min_signed_height_m=min_h,
        degenerate_flags=degenerate_flags,
        robust_comparison=robust_cmp,
        incomplete_coverage_indicators=incomplete_indicators,
        review_codes=review_codes,
        review_reasons=review_reasons,
        informational_warnings=informational_warnings,
        failure_codes=[],
        warnings=warnings,
    )


def estimate_oriented_bounding_box(
    cloud: PointCloud,
    plane: SupportPlane,
    config: Optional[MeasurementConfig] = None,
    segmentation: Optional[SegmentationResult] = None,
    raw_points_count: Optional[int] = None,
) -> Tuple[Optional[OrientedBoundingBox3D], DimensionalQuality, Optional[str]]:
    """Estima a Bounding Box 3D orientada com base paralela ao plano de apoio.

    Retorna ``(obb_or_none, dimensional_quality, failure_reason_or_none)``.
    """
    cfg = config if config is not None else MeasurementConfig()
    cfg.validate()

    raw_cnt = int(raw_points_count) if raw_points_count is not None else int(cloud.size)
    cov_pct = (
        float(segmentation.depth_coverage_pct)
        if segmentation is not None and segmentation.depth_coverage_pct is not None
        else None
    )

    def _fail_quality(
        code: str,
        reason: str,
        n_used: int = 0,
        non_fin: int = 0,
        min_h: Optional[float] = None,
        max_h: Optional[float] = None,
        below_cnt: int = 0,
    ) -> Tuple[None, DimensionalQuality, str]:
        pct_b = 100.0 * float(below_cnt) / float(max(1, n_used)) if n_used > 0 else 0.0
        qual = DimensionalQuality(
            points_used=n_used,
            raw_points_count=raw_cnt,
            non_finite_rejected_count=non_fin,
            object_depth_coverage_pct=cov_pct,
            point_density_per_cm2=None,
            occupied_octants_count=0,
            axis_std_ratio=None,
            min_observed_height_m=min_h,
            max_observed_height_m=max_h,
            observed_height_span_m=(max(0.0, max_h - min_h) if (min_h is not None and max_h is not None) else None),
            base_gap_m=(max(0.0, min_h) if min_h is not None else None),
            near_extremity_ratios={},
            below_plane_count=below_cnt,
            below_plane_pct=pct_b,
            min_signed_height_m=min_h,
            degenerate_flags=[code],
            robust_comparison=None,
            incomplete_coverage_indicators=[],
            failure_codes=[code],
            warnings=[reason],
        )
        return None, qual, reason

    if plane is None:
        return _fail_quality("missing_support_plane", "Plano de apoio ausente para alinhar a Bounding Box 3D.")

    pts_all = np.asarray(cloud.points_xyz, dtype=np.float64).reshape(-1, 3)
    finite_mask = np.all(np.isfinite(pts_all), axis=1)
    non_finite_rejected = int(len(pts_all) - np.count_nonzero(finite_mask))
    pts_finite = pts_all[finite_mask]

    if len(pts_finite) < max(3, int(cfg.min_points)):
        return _fail_quality(
            "insufficient_points",
            f"Pontos finitos insuficientes para estimar OBB 3D ({len(pts_finite)} < mínimo {max(3, int(cfg.min_points))}).",
            n_used=len(pts_finite),
            non_fin=non_finite_rejected,
        )

    try:
        frame = build_plane_coordinate_frame(plane)
        pts_local = frame.world_to_local(pts_finite)
    except MeasurementError as exc:
        return _fail_quality(
            "invalid_plane_frame",
            f"Falha ao construir referencial alinhado ao plano: {exc}",
            n_used=len(pts_finite),
            non_fin=non_finite_rejected,
        )

    pts_2d = pts_local[:, :2]
    heights_h = pts_local[:, 2]
    min_h = float(np.min(heights_h))
    max_h = float(np.max(heights_h))
    below_cnt = int(np.count_nonzero(heights_h < -float(cfg.below_plane_warning_m)))

    if not np.isfinite(max_h) or max_h < float(cfg.min_dimension_m):
        return _fail_quality(
            "degenerate_or_non_positive_height",
            f"Altura máxima observada acima do plano é insuficiente ou não positiva "
            f"({max_h * 1000.0:.2f} mm < mínimo {cfg.min_dimension_m * 1000.0:.2f} mm).",
            n_used=len(pts_finite),
            non_fin=non_finite_rejected,
            min_h=min_h,
            max_h=max_h,
            below_cnt=below_cnt,
        )

    try:
        (
            ax_l_2d,
            ax_w_2d,
            l_min,
            l_max,
            w_min,
            w_max,
            length_m,
            width_m,
            hull_pts_2d,
            rect_corners_2d,
        ) = _compute_min_area_rectangle_2d(pts_2d)
    except DegenerateGeometryError as exc:
        return _fail_quality(
            "collinear_or_degenerate_base",
            str(exc),
            n_used=len(pts_finite),
            non_fin=non_finite_rejected,
            min_h=min_h,
            max_h=max_h,
            below_cnt=below_cnt,
        )

    if length_m < float(cfg.min_dimension_m) or width_m < float(cfg.min_dimension_m):
        return _fail_quality(
            "degenerate_base_extent",
            f"Extensão da base da OBB é degenerada (L={length_m * 1000.0:.2f} mm, W={width_m * 1000.0:.2f} mm < "
            f"mínimo {cfg.min_dimension_m * 1000.0:.2f} mm).",
            n_used=len(pts_finite),
            non_fin=non_finite_rejected,
            min_h=min_h,
            max_h=max_h,
            below_cnt=below_cnt,
        )

    height_m = float(max_h)
    axis_l_3d = ax_l_2d[0] * frame.u_axis + ax_l_2d[1] * frame.v_axis
    axis_w_3d = ax_w_2d[0] * frame.u_axis + ax_w_2d[1] * frame.v_axis
    axis_h_3d = frame.n_axis
    axes_3d = np.column_stack([axis_l_3d, axis_w_3d, axis_h_3d])

    # Centro da base sobre o plano (h = 0) e centro geométrico 3D (h = H/2)
    center_ab = 0.5 * (l_min + l_max) * ax_l_2d + 0.5 * (w_min + w_max) * ax_w_2d
    base_center_3d = frame.local_to_world(np.array([[center_ab[0], center_ab[1], 0.0]]))[0]
    center_3d = base_center_3d + 0.5 * height_m * axis_h_3d

    # 8 vértices: 0..3 na base (h=0), 4..7 no topo (h=H)
    hl, hw = 0.5 * length_m, 0.5 * width_m
    local_offsets = np.array(
        [
            [-hl, -hw, 0.0],
            [+hl, -hw, 0.0],
            [+hl, +hw, 0.0],
            [-hl, +hw, 0.0],
            [-hl, -hw, height_m],
            [+hl, -hw, height_m],
            [+hl, +hw, height_m],
            [-hl, +hw, height_m],
        ],
        dtype=np.float64,
    )
    vertices_3d = base_center_3d[None, :] + local_offsets @ axes_3d.T

    orientation_rad = float(np.arctan2(ax_l_2d[1], ax_l_2d[0])) % np.pi
    orientation_deg = float(np.degrees(orientation_rad))
    orientation_deg_mod90 = float(orientation_deg % 90.0)
    is_nearly_square = bool((length_m - width_m) / max(length_m, 1e-9) <= float(cfg.square_aspect_tolerance))

    vol_m3 = float(length_m * width_m * height_m)
    obb = OrientedBoundingBox3D(
        length_m=float(length_m),
        width_m=float(width_m),
        height_m=height_m,
        length_cm=float(length_m * 100.0),
        width_cm=float(width_m * 100.0),
        height_cm=float(height_m * 100.0),
        bounding_volume_m3=vol_m3,
        bounding_volume_cm3=float(vol_m3 * 1e6),
        bounding_volume_liters=float(vol_m3 * 1000.0),
        center_3d_m=center_3d,
        base_center_3d_m=base_center_3d,
        orientation_rad=orientation_rad,
        orientation_deg=orientation_deg,
        orientation_deg_mod90=orientation_deg_mod90,
        is_nearly_square=is_nearly_square,
        axes_3d=axes_3d,
        vertices_3d_m=vertices_3d,
        edges=BBOX_EDGES,
        plane=plane,
        plane_frame=frame,
        hull_vertices_2d_m=hull_pts_2d,
        rect_corners_2d_m=rect_corners_2d,
        coordinate_frame=frame.coordinate_frame,
    )
    obb.coherence_checks = verify_bounding_box_coherence(obb)
    if not obb.coherence_checks["is_coherent"]:
        return _fail_quality(
            "bbox_coherence_failed",
            f"Falha na verificação numérica de coerência da Bounding Box 3D: {obb.coherence_checks}",
            n_used=len(pts_finite),
            non_fin=non_finite_rejected,
            min_h=min_h,
            max_h=max_h,
            below_cnt=below_cnt,
        )

    quality = _evaluate_dimensional_quality(
        pts_finite=pts_finite,
        raw_points_count=raw_cnt,
        non_finite_rejected_count=non_finite_rejected,
        obb=obb,
        heights_h=heights_h,
        cfg=cfg,
        segmentation=segmentation,
    )
    return obb, quality, None


# ============================================================================
# Orquestração com Elegibilidade (Issue #4) e Recomendador (Issue #6)
# ============================================================================


def _infer_physical_compatibility_status(reconstruction: ReconstructionResult) -> str:
    """Resume o estado conhecido de compatibilidade física a partir da Issue #4."""
    bgc = reconstruction.background_compatibility
    plc = reconstruction.plane_compatibility
    if bgc is not None and (not bgc.compatible or bgc.status == "known_incompatible"):
        return "known_incompatible"
    if plc is not None and not plc.compatible:
        return "known_incompatible"
    if bgc is not None:
        return str(bgc.status)
    if plc is not None:
        return str(plc.status)
    return "unknown_physical_compatibility"


def recommend_packaging_for_obb(
    obb: OrientedBoundingBox3D,
    recommender: Optional[PackageRecommender] = None,
    packaging_params: Optional[PackagingParams] = None,
) -> RecommendationResult:
    """Executa o ``PackageRecommender`` para uma ``OrientedBoundingBox3D`` (m -> cm, margem única)."""
    pkg_cfg = packaging_params if packaging_params is not None else PackagingParams()
    active_rec = (
        recommender
        if recommender is not None
        else PackageRecommender(catalog_path=pkg_cfg.catalog_path)
    )
    return active_rec.recommend(
        length=obb.length_cm,
        width=obb.width_cm,
        height=obb.height_cm,
        margin_per_face=float(pkg_cfg.margin_per_face_cm),
        wall_thickness=float(pkg_cfg.wall_thickness_cm),
        min_occupancy_threshold=float(pkg_cfg.min_occupancy_threshold_pct),
    )


def measure_object_from_reconstruction(
    reconstruction: ReconstructionResult,
    measurement_config: Optional[MeasurementConfig] = None,
    recommender: Optional[PackageRecommender] = None,
    packaging_params: Optional[PackagingParams] = None,
    run_recommendation: bool = True,
    is_synthetic: bool = False,
    is_offline_diagnostic: bool = False,
) -> MeasurementResult:
    """Executa a medição 3D e avalia prontidão para recomendação consumindo ``ReconstructionResult``.

    Respeita integralmente ``reconstruction.eligibility`` sem duplicar regras da Issue #4.
    Distingue:
        - ``blocked``: medição bloqueada por elegibilidade ou geometria degenerada.
        - ``estimated_requires_review``: OBB e diagnósticos preservados, mas recomendação
          automática suprimida por indícios de qualidade insuficiente (pronto para revisão
          ou nova captura na Issue #7).
        - ``estimated_no_critical_alerts``: recomendação automática executada (ainda não
          validada fisicamente até a Issue #8).
    """
    t0 = time.perf_counter()
    cfg = measurement_config if measurement_config is not None else MeasurementConfig()
    cfg.validate()
    pkg_cfg = packaging_params if packaging_params is not None else PackagingParams()

    elig = reconstruction.eligibility
    phys_status = _infer_physical_compatibility_status(reconstruction)
    disclaimer = SYNTHETIC_MEASUREMENT_DISCLAIMER if is_synthetic else DEFAULT_MEASUREMENT_DISCLAIMER

    # 1. Respeito estrito à elegibilidade herdada da Issue #4
    if not elig.eligible:
        n_filt = reconstruction.object_cloud_filtered.size
        n_raw = reconstruction.object_cloud_raw.size
        cov_pct = (
            float(reconstruction.segmentation.depth_coverage_pct)
            if reconstruction.segmentation.depth_coverage_pct is not None
            else None
        )
        diag_qual = DimensionalQuality(
            points_used=n_filt,
            raw_points_count=n_raw,
            non_finite_rejected_count=0,
            object_depth_coverage_pct=cov_pct,
            point_density_per_cm2=None,
            occupied_octants_count=0,
            axis_std_ratio=None,
            min_observed_height_m=None,
            max_observed_height_m=None,
            observed_height_span_m=None,
            base_gap_m=None,
            near_extremity_ratios={},
            below_plane_count=0,
            below_plane_pct=0.0,
            min_signed_height_m=None,
            failure_codes=list(elig.blocking_codes),
            informational_warnings=list(elig.advisory_warnings),
            warnings=list(elig.advisory_warnings),
        )
        readiness = RecommendationReadiness(
            status=MeasurementQualityStatus.BLOCKED,
            automatic_recommendation_allowed=False,
            requires_operator_review=True,
            suggested_operator_action="recapture_required",
            informational_warnings=list(elig.advisory_warnings),
            blocking_codes=list(elig.blocking_codes),
            blocking_reasons=list(elig.blocking_reasons),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MeasurementResult(
            success=False,
            status="blocked_by_eligibility",
            eligibility=elig,
            bounding_box=None,
            quality=diag_qual,
            quality_status=MeasurementQualityStatus.BLOCKED,
            recommendation_readiness=readiness,
            recommendation=None,
            recommendation_context="blocked",
            is_synthetic=bool(is_synthetic),
            dimensional_accuracy_validated=False,
            physical_compatibility_status=phys_status,
            blocking_codes=list(elig.blocking_codes),
            blocking_reasons=list(elig.blocking_reasons),
            warnings=list(elig.advisory_warnings),
            failure_reason=(
                "Medição automática bloqueada pela elegibilidade da reconstrução 3D (Issue #4): "
                + (" ; ".join(elig.blocking_reasons) or "pré-requisitos não atendidos.")
            ),
            disclaimer=disclaimer,
            compute_time_ms=elapsed_ms,
        )

    plane = reconstruction.plane_result.plane
    if plane is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        reason = "Plano de apoio ausente apesar de elegibilidade marcada."
        diag_qual = DimensionalQuality(
            points_used=0,
            raw_points_count=reconstruction.object_cloud_raw.size,
            non_finite_rejected_count=0,
            object_depth_coverage_pct=None,
            point_density_per_cm2=None,
            occupied_octants_count=0,
            axis_std_ratio=None,
            min_observed_height_m=None,
            max_observed_height_m=None,
            observed_height_span_m=None,
            base_gap_m=None,
            near_extremity_ratios={},
            below_plane_count=0,
            below_plane_pct=0.0,
            min_signed_height_m=None,
            failure_codes=["missing_support_plane"],
            warnings=[reason],
        )
        readiness = RecommendationReadiness(
            status=MeasurementQualityStatus.BLOCKED,
            automatic_recommendation_allowed=False,
            requires_operator_review=True,
            suggested_operator_action="recapture_required",
            blocking_codes=["missing_support_plane"],
            blocking_reasons=[reason],
        )
        return MeasurementResult(
            success=False,
            status="failed",
            eligibility=elig,
            bounding_box=None,
            quality=diag_qual,
            quality_status=MeasurementQualityStatus.BLOCKED,
            recommendation_readiness=readiness,
            recommendation=None,
            recommendation_context="blocked",
            is_synthetic=bool(is_synthetic),
            dimensional_accuracy_validated=False,
            physical_compatibility_status=phys_status,
            blocking_codes=["missing_support_plane"],
            blocking_reasons=[reason],
            warnings=[reason],
            failure_reason=reason,
            disclaimer=disclaimer,
            compute_time_ms=elapsed_ms,
        )

    # 2. Estimação da Bounding Box 3D sobre object_cloud_filtered
    obb, quality, fail_reason = estimate_oriented_bounding_box(
        cloud=reconstruction.object_cloud_filtered,
        plane=plane,
        config=cfg,
        segmentation=reconstruction.segmentation,
        raw_points_count=reconstruction.object_cloud_raw.size,
    )
    if obb is None or fail_reason is not None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        all_warnings = list(elig.advisory_warnings)
        for w in quality.warnings:
            if w not in all_warnings:
                all_warnings.append(w)
        readiness = RecommendationReadiness(
            status=MeasurementQualityStatus.BLOCKED,
            automatic_recommendation_allowed=False,
            requires_operator_review=True,
            suggested_operator_action="recapture_required",
            informational_warnings=list(elig.advisory_warnings),
            blocking_codes=list(quality.failure_codes),
            blocking_reasons=[fail_reason or "Geometria degenerada para OBB 3D."],
        )
        return MeasurementResult(
            success=False,
            status="degenerate_geometry",
            eligibility=elig,
            bounding_box=None,
            quality=quality,
            quality_status=MeasurementQualityStatus.BLOCKED,
            recommendation_readiness=readiness,
            recommendation=None,
            recommendation_context="blocked",
            is_synthetic=bool(is_synthetic),
            dimensional_accuracy_validated=False,
            physical_compatibility_status=phys_status,
            blocking_codes=list(quality.failure_codes),
            blocking_reasons=[fail_reason or "Geometria degenerada para OBB 3D."],
            warnings=all_warnings,
            failure_reason=fail_reason,
            disclaimer=disclaimer,
            compute_time_ms=elapsed_ms,
        )

    # 3. Classificação de prontidão da recomendação
    info_msgs = list(quality.informational_warnings)
    for w in elig.advisory_warnings:
        if w not in info_msgs:
            info_msgs.append(w)

    requires_review = len(quality.review_codes) > 0
    if requires_review:
        q_status = MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW
        readiness = RecommendationReadiness(
            status=q_status,
            automatic_recommendation_allowed=False,
            requires_operator_review=True,
            suggested_operator_action="review_or_recapture",
            review_codes=list(quality.review_codes),
            review_reasons=list(quality.review_reasons),
            informational_warnings=info_msgs,
        )
    else:
        q_status = MeasurementQualityStatus.ESTIMATED_NO_CRITICAL_ALERTS
        readiness = RecommendationReadiness(
            status=q_status,
            automatic_recommendation_allowed=True,
            requires_operator_review=False,
            suggested_operator_action="proceed_unvalidated_provisional",
            review_codes=[],
            review_reasons=[],
            informational_warnings=info_msgs,
        )

    # 4. Integração condicional com PackageRecommender (m -> cm, margem única na Issue #6)
    rec_result: Optional[RecommendationResult] = None
    rec_warnings: List[str] = []
    if run_recommendation and readiness.automatic_recommendation_allowed:
        try:
            rec_result = recommend_packaging_for_obb(
                obb=obb,
                recommender=recommender,
                packaging_params=pkg_cfg,
            )
        except Exception as exc:
            rec_warnings.append(f"Falha ao executar recomendador de embalagens: {exc}")

    if requires_review:
        rec_ctx = "requires_review_suppressed"
    elif rec_result is None:
        rec_ctx = "none"
    elif is_synthetic:
        rec_ctx = "demonstracao_sintetica"
    elif is_offline_diagnostic or phys_status == "unknown_physical_compatibility":
        rec_ctx = "diagnostico_offline_nao_validado"
    else:
        rec_ctx = "nao_validado_fisicamente"

    merged_warnings: List[str] = list(quality.warnings)
    for w in elig.advisory_warnings + rec_warnings:
        if w not in merged_warnings:
            merged_warnings.append(w)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MeasurementResult(
        success=True,
        status="measured",
        eligibility=elig,
        bounding_box=obb,
        quality=quality,
        quality_status=q_status,
        recommendation_readiness=readiness,
        recommendation=rec_result,
        recommendation_context=rec_ctx,
        is_synthetic=bool(is_synthetic),
        dimensional_accuracy_validated=False,
        physical_compatibility_status=phys_status,
        blocking_codes=[],
        blocking_reasons=[],
        warnings=merged_warnings,
        failure_reason=None,
        disclaimer=disclaimer,
        compute_time_ms=elapsed_ms,
    )


# ============================================================================
# Projeção 3D -> 2D sobre Imagem Esquerda (Retificada e Original)
# ============================================================================


def _clip_segment_liang_barsky(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    width: int,
    height: int,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], bool]]:
    """Recorta segmento 2D aos limites ``[0, width-1] x [0, height-1]`` via Liang-Barsky."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(x1) and np.isfinite(y1)):
        return None

    xmin, xmax = 0.0, float(max(0, width - 1))
    ymin, ymax = 0.0, float(max(0, height - 1))
    dx = x1 - x0
    dy = y1 - y0

    t0, t1 = 0.0, 1.0
    checks = (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    )
    for p, q in checks:
        if abs(p) <= 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r

    clipped = (t0 > 0.0) or (t1 < 1.0)
    cx0, cy0 = x0 + t0 * dx, y0 + t0 * dy
    cx1, cy1 = x0 + t1 * dx, y0 + t1 * dy
    return (cx0, cy0), (cx1, cy1), bool(clipped)


def _assemble_projection_result(
    target_space: str,
    image_size: Tuple[int, int],
    vertices_2d: np.ndarray,
    vertices_valid: np.ndarray,
    vertices_depth_m: np.ndarray,
    edges_out: List[ProjectedEdge],
    edge_samples: int,
    uses_curved_polylines: bool,
) -> BoundingBoxProjectionResult:
    """Valida vértices no quadro e contabiliza métricas de projeção."""
    w, h = int(image_size[0]), int(image_size[1])
    in_frame = np.zeros((8,), dtype=bool)
    for i in range(8):
        if vertices_valid[i]:
            u, v = float(vertices_2d[i, 0]), float(vertices_2d[i, 1])
            in_frame[i] = (0.0 <= u <= float(w - 1)) and (0.0 <= v <= float(h - 1))

    drawn_cnt = sum(1 for e in edges_out if e.valid and e.visible)
    clipped_cnt = sum(1 for e in edges_out if e.valid and e.visible and e.clipped)
    invalid_cnt = sum(1 for e in edges_out if not e.valid)

    warnings: List[str] = []
    valid_v_cnt = int(np.count_nonzero(vertices_valid))
    in_frame_cnt = int(np.count_nonzero(in_frame))
    if valid_v_cnt < 8:
        warnings.append(
            f"{8 - valid_v_cnt} vértice(s) da OBB estão atrás da câmera ou com profundidade inválida; "
            "arestas incidentes não foram desenhadas."
        )
    if in_frame_cnt < valid_v_cnt:
        warnings.append(
            f"{valid_v_cnt - in_frame_cnt} vértice(s) válido(s) ficam fora dos limites da imagem ({w}×{h})."
        )

    return BoundingBoxProjectionResult(
        target_space=target_space,
        image_size=(w, h),
        vertices_2d=vertices_2d,
        vertices_valid=vertices_valid,
        vertices_in_frame=in_frame,
        vertices_depth_m=vertices_depth_m,
        edges=edges_out,
        valid_vertex_count=valid_v_cnt,
        in_frame_vertex_count=in_frame_cnt,
        drawn_edge_count=drawn_cnt,
        clipped_edge_count=clipped_cnt,
        invalid_edge_count=invalid_cnt,
        edge_samples=int(edge_samples),
        uses_curved_polylines=bool(uses_curved_polylines),
        warnings=warnings,
    )


def project_bounding_box_to_rectified_left(
    obb: OrientedBoundingBox3D,
    P1: np.ndarray,
    image_size: Tuple[int, int],
    min_depth_m: float = 1e-3,
) -> BoundingBoxProjectionResult:
    """Projeta os 8 vértices e 12 arestas retas sobre a imagem esquerda retificada via ``P1``.

    Os vértices 3D da OBB já estão no referencial da câmera esquerda retificada;
    portanto NÃO reaplica ``R1`` nem coeficientes de distorção ``D_left``.
    """
    p1 = np.asarray(P1, dtype=np.float64)
    if p1.shape != (3, 4) or not np.all(np.isfinite(p1)):
        raise ProjectionError(f"Matriz de projeção P1 inválida: shape={p1.shape}.")
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ProjectionError(f"image_size inválido: {image_size!r}.")
    if not np.isfinite(min_depth_m) or float(min_depth_m) <= 0.0:
        raise ProjectionError("min_depth_m deve ser finito e > 0.")

    verts = np.asarray(obb.vertices_3d_m, dtype=np.float64).reshape(8, 3)
    pts_2d = np.full((8, 2), np.nan, dtype=np.float64)
    valid = np.zeros((8,), dtype=bool)
    depths = verts[:, 2].copy()

    for i in range(8):
        v = verts[i]
        if not np.all(np.isfinite(v)) or v[2] <= float(min_depth_m):
            continue
        hom = p1 @ np.array([v[0], v[1], v[2], 1.0], dtype=np.float64)
        w_h = float(hom[2])
        if not np.isfinite(w_h) or w_h <= float(min_depth_m):
            continue
        uv = hom[:2] / w_h
        if np.all(np.isfinite(uv)):
            pts_2d[i] = uv
            valid[i] = True

    edges_out: List[ProjectedEdge] = []
    for edge in obb.edges:
        i0, i1 = int(edge[0]), int(edge[1])
        role = BBOX_EDGE_ROLES[edge]
        if not (valid[i0] and valid[i1]):
            edges_out.append(
                ProjectedEdge(edge_indices=edge, role=role, valid=False, visible=False, clipped=False)
            )
            continue

        clip_res = _clip_segment_liang_barsky(
            (pts_2d[i0, 0], pts_2d[i0, 1]),
            (pts_2d[i1, 0], pts_2d[i1, 1]),
            width=w,
            height=h,
        )
        if clip_res is None:
            edges_out.append(
                ProjectedEdge(edge_indices=edge, role=role, valid=True, visible=False, clipped=False)
            )
            continue

        cp0, cp1, was_clipped = clip_res
        edges_out.append(
            ProjectedEdge(
                edge_indices=edge,
                role=role,
                valid=True,
                visible=True,
                clipped=was_clipped,
                p0_px=cp0,
                p1_px=cp1,
                polyline_segments=[[cp0, cp1]],
                sampled_points_2d=np.array([pts_2d[i0], pts_2d[i1]], dtype=np.float64),
                sample_count=2,
            )
        )

    return _assemble_projection_result(
        target_space="rectified_left",
        image_size=(w, h),
        vertices_2d=pts_2d,
        vertices_valid=valid,
        vertices_depth_m=depths,
        edges_out=edges_out,
        edge_samples=2,
        uses_curved_polylines=False,
    )


def project_bounding_box_to_original_left(
    obb: OrientedBoundingBox3D,
    R1: np.ndarray,
    K_left: np.ndarray,
    D_left: np.ndarray,
    image_size: Tuple[int, int],
    min_depth_m: float = 1e-3,
    edge_samples: int = 24,
) -> BoundingBoxProjectionResult:
    """Projeta os 8 vértices e 12 arestas amostradas como polilinhas na imagem esquerda original.

    Etapas:
        1. Converte os vértices do referencial retificado para o original da câmera
           esquerda via ``X_orig = R1^T · X_rect``.
        2. Valida finitude e ``Z_orig > min_depth_m`` antes de projetar os vértices.
        3. Amostra ``edge_samples`` pontos 3D ao longo de cada aresta válida,
           transforma por ``R1^T``, projeta com ``cv2.projectPoints(..., K_left, D_left)``
           e recorta cada subsegmento válido ao quadro sem conectar através de amostras inválidas.
    """
    r1 = np.asarray(R1, dtype=np.float64)
    k_l = np.asarray(K_left, dtype=np.float64)
    d_l = np.asarray(D_left, dtype=np.float64)
    if r1.shape != (3, 3) or not np.all(np.isfinite(r1)):
        raise ProjectionError(f"Matriz R1 inválida: shape={r1.shape}.")
    if k_l.shape != (3, 3) or not np.all(np.isfinite(k_l)):
        raise ProjectionError(f"Matriz K_left inválida: shape={k_l.shape}.")
    if not np.all(np.isfinite(d_l)):
        raise ProjectionError("Coeficientes D_left contêm valores não finitos.")
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ProjectionError(f"image_size inválido: {image_size!r}.")
    if not np.isfinite(min_depth_m) or float(min_depth_m) <= 0.0:
        raise ProjectionError("min_depth_m deve ser finito e > 0.")
    m_samples = int(edge_samples)
    if m_samples < 2:
        raise ProjectionError("edge_samples deve ser >= 2.")

    verts_rect = np.asarray(obb.vertices_3d_m, dtype=np.float64).reshape(8, 3)
    finite_rect = np.all(np.isfinite(verts_rect), axis=1)
    verts_orig = np.full((8, 3), np.nan, dtype=np.float64)
    verts_orig[finite_rect] = (r1.T @ verts_rect[finite_rect].T).T

    depths = verts_orig[:, 2].copy()
    pre_valid = np.all(np.isfinite(verts_orig), axis=1) & (depths > float(min_depth_m))

    pts_2d = np.full((8, 2), np.nan, dtype=np.float64)
    valid = np.zeros((8,), dtype=bool)
    valid_idx = np.flatnonzero(pre_valid)

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    if len(valid_idx) > 0:
        proj, _ = cv2.projectPoints(
            verts_orig[valid_idx].reshape(-1, 1, 3),
            rvec,
            tvec,
            k_l,
            d_l,
        )
        proj_2d = proj.reshape(-1, 2)
        for k, idx in enumerate(valid_idx):
            uv = proj_2d[k]
            if np.all(np.isfinite(uv)):
                pts_2d[idx] = uv
                valid[idx] = True

    ts = np.linspace(0.0, 1.0, m_samples, dtype=np.float64)[:, None]
    edges_out: List[ProjectedEdge] = []
    for edge in obb.edges:
        i0, i1 = int(edge[0]), int(edge[1])
        role = BBOX_EDGE_ROLES[edge]
        if not (valid[i0] and valid[i1]):
            edges_out.append(
                ProjectedEdge(
                    edge_indices=edge,
                    role=role,
                    valid=False,
                    visible=False,
                    clipped=False,
                    sample_count=m_samples,
                )
            )
            continue

        # Amostragem 3D no referencial retificado e transformação R1^T
        pts_edge_rect = (1.0 - ts) * verts_rect[i0][None, :] + ts * verts_rect[i1][None, :]
        pts_edge_orig = (r1.T @ pts_edge_rect.T).T
        samp_pre_valid = (
            np.all(np.isfinite(pts_edge_orig), axis=1)
            & (pts_edge_orig[:, 2] > float(min_depth_m))
        )
        samp_2d = np.full((m_samples, 2), np.nan, dtype=np.float64)
        samp_valid = np.zeros((m_samples,), dtype=bool)
        s_idx = np.flatnonzero(samp_pre_valid)
        if len(s_idx) > 0:
            s_proj, _ = cv2.projectPoints(
                pts_edge_orig[s_idx].reshape(-1, 1, 3),
                rvec,
                tvec,
                k_l,
                d_l,
            )
            s_proj_2d = s_proj.reshape(-1, 2)
            for k, idx in enumerate(s_idx):
                uv = s_proj_2d[k]
                if np.all(np.isfinite(uv)):
                    samp_2d[idx] = uv
                    samp_valid[idx] = True

        polylines: List[List[Tuple[float, float]]] = []
        current_poly: List[Tuple[float, float]] = []
        any_clipped = False

        for k in range(m_samples - 1):
            if not (samp_valid[k] and samp_valid[k + 1]):
                if len(current_poly) >= 2:
                    polylines.append(current_poly)
                current_poly = []
                continue

            clip_res = _clip_segment_liang_barsky(
                (float(samp_2d[k, 0]), float(samp_2d[k, 1])),
                (float(samp_2d[k + 1, 0]), float(samp_2d[k + 1, 1])),
                width=w,
                height=h,
            )
            if clip_res is None:
                if len(current_poly) >= 2:
                    polylines.append(current_poly)
                current_poly = []
                continue

            cp0, cp1, seg_clipped = clip_res
            if seg_clipped:
                any_clipped = True
            if not current_poly:
                current_poly = [cp0, cp1]
            else:
                last_pt = current_poly[-1]
                if np.hypot(cp0[0] - last_pt[0], cp0[1] - last_pt[1]) <= 1e-4:
                    current_poly.append(cp1)
                else:
                    if len(current_poly) >= 2:
                        polylines.append(current_poly)
                    current_poly = [cp0, cp1]

        if len(current_poly) >= 2:
            polylines.append(current_poly)

        visible = len(polylines) > 0
        edges_out.append(
            ProjectedEdge(
                edge_indices=edge,
                role=role,
                valid=True,
                visible=visible,
                clipped=any_clipped,
                p0_px=polylines[0][0] if visible else None,
                p1_px=polylines[-1][-1] if visible else None,
                polyline_segments=polylines,
                sampled_points_2d=samp_2d,
                sample_count=m_samples,
            )
        )

    return _assemble_projection_result(
        target_space="original_left",
        image_size=(w, h),
        vertices_2d=pts_2d,
        vertices_valid=valid,
        vertices_depth_m=depths,
        edges_out=edges_out,
        edge_samples=m_samples,
        uses_curved_polylines=(m_samples > 2),
    )


def _draw_pill_label(
    canvas: np.ndarray,
    text: str,
    center_xy: Tuple[int, int],
    accent_bgr: Tuple[int, int, int],
) -> None:
    """Desenha rótulo discreto legível mantido dentro dos limites da imagem."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 5, 4
    box_w = tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    x0 = int(np.clip(center_xy[0] - box_w // 2, 4, max(4, w - box_w - 4)))
    y0 = int(np.clip(center_xy[1] - box_h // 2, 4, max(4, h - box_h - 4)))
    x1 = x0 + box_w
    y1 = y0 + box_h

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, dst=canvas)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), accent_bgr, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        text,
        (x0 + pad_x, y0 + pad_y + th),
        font,
        scale,
        (241, 245, 249),
        thickness,
        cv2.LINE_AA,
    )


def render_bounding_box_projection(
    image_bgr: np.ndarray,
    obb: OrientedBoundingBox3D,
    projection: BoundingBoxProjectionResult,
    show_labels: bool = True,
    tag_text: Optional[str] = None,
) -> np.ndarray:
    """Renderiza a Bounding Box 3D sobre uma cópia da imagem (nunca altera a entrada)."""
    if image_bgr is None or image_bgr.size == 0:
        raise ProjectionError("Imagem de entrada vazia para renderização da OBB.")
    canvas = (
        cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        if image_bgr.ndim == 2
        else image_bgr.copy()
    )

    role_colors_bgr: Dict[str, Tuple[int, int, int]] = {
        "length": (166, 184, 20),   # Teal (#14B8A6 em BGR)
        "width": (248, 189, 56),    # Sky Blue (#38BDF8 em BGR)
        "height": (11, 158, 245),   # Amber (#F59E0B em BGR)
    }

    # Desenha arestas válidas e visíveis (polilinhas contínuas recortadas ou segmentos retos)
    for edge in projection.edges:
        if not (edge.valid and edge.visible):
            continue
        color = role_colors_bgr.get(edge.role, (203, 213, 225))
        if edge.polyline_segments:
            for poly in edge.polyline_segments:
                if len(poly) < 2:
                    continue
                pts_arr = np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts_arr], False, color, 2, cv2.LINE_AA)
        elif edge.p0_px is not None and edge.p1_px is not None:
            p0 = (int(round(edge.p0_px[0])), int(round(edge.p0_px[1])))
            p1 = (int(round(edge.p1_px[0])), int(round(edge.p1_px[1])))
            cv2.line(canvas, p0, p1, color, 2, cv2.LINE_AA)

    # Desenha vértices válidos dentro do quadro
    for i in range(8):
        if projection.vertices_valid[i] and projection.vertices_in_frame[i]:
            pt = (
                int(round(projection.vertices_2d[i, 0])),
                int(round(projection.vertices_2d[i, 1])),
            )
            cv2.circle(canvas, pt, 4, (241, 245, 249), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 4, (15, 23, 42), 1, cv2.LINE_AA)

    # Rótulos discretos C, L, A em cm nas arestas visíveis mais frontais (menor Z médio)
    if show_labels:
        dim_cm_map = {
            "length": f"C: {obb.length_cm:.1f} cm",
            "width": f"L: {obb.width_cm:.1f} cm",
            "height": f"A: {obb.height_cm:.1f} cm",
        }
        offsets_px = {"length": (0, 14), "width": (0, -14), "height": (38, 0)}
        for role in ("length", "width", "height"):
            candidates = [
                e for e in projection.edges
                if e.role == role and e.valid and e.visible and (e.polyline_segments or (e.p0_px is not None and e.p1_px is not None))
            ]
            if not candidates:
                continue
            best_edge = min(
                candidates,
                key=lambda e: 0.5 * (
                    float(projection.vertices_depth_m[e.edge_indices[0]])
                    + float(projection.vertices_depth_m[e.edge_indices[1]])
                ),
            )
            if best_edge.polyline_segments:
                longest_poly = max(best_edge.polyline_segments, key=len)
                mid_pt = longest_poly[len(longest_poly) // 2]
                mx = int(round(mid_pt[0])) + offsets_px[role][0]
                my = int(round(mid_pt[1])) + offsets_px[role][1]
            else:
                mx = int(round(0.5 * (best_edge.p0_px[0] + best_edge.p1_px[0]))) + offsets_px[role][0]  # type: ignore[index]
                my = int(round(0.5 * (best_edge.p0_px[1] + best_edge.p1_px[1]))) + offsets_px[role][1]  # type: ignore[index]
            _draw_pill_label(canvas, dim_cm_map[role], (mx, my), role_colors_bgr[role])

    if tag_text:
        h, w = canvas.shape[:2]
        _draw_pill_label(canvas, tag_text, (min(w // 2, 165), 18), (166, 184, 20))

    return canvas


# ============================================================================
# Visualizações Técnicas Auxiliares (Plotly 3D/2D e OpenCV 2D no Plano)
# ============================================================================


def add_bounding_box_to_plotly_figure(
    fig: go.Figure,
    obb: OrientedBoundingBox3D,
    show_axes: bool = True,
    line_color: str = "#F59E0B",
    name_prefix: str = "Bounding Box 3D",
) -> None:
    """Adiciona wireframe dos 8 vértices, 12 arestas, centro e eixos da OBB em Plotly 3D."""
    verts = obb.vertices_3d_m
    xs: List[Optional[float]] = []
    ys: List[Optional[float]] = []
    zs: List[Optional[float]] = []
    for i0, i1 in obb.edges:
        xs.extend([float(verts[i0, 0]), float(verts[i1, 0]), None])
        ys.extend([float(verts[i0, 1]), float(verts[i1, 1]), None])
        zs.extend([float(verts[i0, 2]), float(verts[i1, 2]), None])

    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            name=f"{name_prefix} ({obb.length_cm:.1f}×{obb.width_cm:.1f}×{obb.height_cm:.1f} cm)",
            line={"color": line_color, "width": 5},
            hoverinfo="name",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            mode="markers",
            name="Vértices OBB (8)",
            marker={"size": 4, "color": "#FBBF24"},
            text=[f"V{i}" for i in range(8)],
            hovertemplate="%{text}<br>X: %{x:.3f} m<br>Y: %{y:.3f} m<br>Z: %{z:.3f} m<extra></extra>",
        )
    )

    if show_axes:
        center = obb.center_3d_m
        axis_specs = [
            ("Eixo C (L)", obb.axis_length, max(0.04, 0.35 * obb.length_m), "#14B8A6"),
            ("Eixo L (W)", obb.axis_width, max(0.04, 0.35 * obb.width_m), "#38BDF8"),
            ("Eixo A (H)", obb.axis_height, max(0.04, 0.35 * obb.height_m), "#F59E0B"),
        ]
        for label, vec, scale_m, col in axis_specs:
            tip = center + scale_m * vec
            fig.add_trace(
                go.Scatter3d(
                    x=[float(center[0]), float(tip[0])],
                    y=[float(center[1]), float(tip[1])],
                    z=[float(center[2]), float(tip[2])],
                    mode="lines",
                    name=label,
                    line={"color": col, "width": 4},
                    hoverinfo="name",
                )
            )


def create_plane_projection_plotly_figure(
    cloud: PointCloud,
    obb: OrientedBoundingBox3D,
    max_points: int = 8000,
    title: str = "Projeção 2D no Plano de Apoio — Fecho Convexo e Retângulo Mínimo (cm)",
) -> go.Figure:
    """Cria figura Plotly 2D no referencial ``(a, b)`` do plano de apoio."""
    pts = cloud.points_xyz.astype(np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) > max_points:
        step = max(1, len(pts) // max_points)
        pts = pts[::step]

    local_pts = obb.plane_frame.world_to_local(pts) * 100.0  # cm
    hull_cm = np.vstack([obb.hull_vertices_2d_m, obb.hull_vertices_2d_m[:1]]) * 100.0
    rect_cm = np.vstack([obb.rect_corners_2d_m, obb.rect_corners_2d_m[:1]]) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=local_pts[:, 0],
            y=local_pts[:, 1],
            mode="markers",
            name=f"Pontos projetados ({len(local_pts)} exibidos)",
            marker={"size": 4, "color": "rgba(148, 163, 184, 0.55)"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hull_cm[:, 0],
            y=hull_cm[:, 1],
            mode="lines",
            name="Fecho convexo 2D",
            line={"color": "#38BDF8", "width": 2, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rect_cm[:, 0],
            y=rect_cm[:, 1],
            mode="lines+markers",
            name=f"Retângulo área mínima ({obb.length_cm:.1f} × {obb.width_cm:.1f} cm)",
            line={"color": "#14B8A6", "width": 3},
            marker={"size": 6, "color": "#14B8A6"},
        )
    )

    c_ab = obb.plane_frame.world_to_local(obb.base_center_3d_m.reshape(1, 3))[0, :2] * 100.0
    al_2d = np.array([float(np.dot(obb.axis_length, obb.plane_frame.u_axis)), float(np.dot(obb.axis_length, obb.plane_frame.v_axis))])
    aw_2d = np.array([float(np.dot(obb.axis_width, obb.plane_frame.u_axis)), float(np.dot(obb.axis_width, obb.plane_frame.v_axis))])
    tip_l = c_ab + 0.45 * obb.length_cm * al_2d
    tip_w = c_ab + 0.45 * obb.width_cm * aw_2d
    fig.add_trace(
        go.Scatter(
            x=[c_ab[0], tip_l[0]],
            y=[c_ab[1], tip_l[1]],
            mode="lines",
            name="Eixo Comprimento",
            line={"color": "#F59E0B", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[c_ab[0], tip_w[0]],
            y=[c_ab[1], tip_w[1]],
            mode="lines",
            name="Eixo Largura",
            line={"color": "#F87171", "width": 3},
        )
    )

    fig.update_layout(
        title={"text": title, "font": {"color": "#F1F5F9", "size": 14}},
        paper_bgcolor="#0F172A",
        plot_bgcolor="#090E17",
        font={"color": "#CBD5E1"},
        height=420,
        margin={"l": 50, "r": 20, "t": 45, "b": 45},
        xaxis={
            "title": "Coordenada local a (cm) [eixo u]",
            "gridcolor": "#334155",
            "zerolinecolor": "#475569",
        },
        yaxis={
            "title": "Coordenada local b (cm) [eixo v]",
            "gridcolor": "#334155",
            "zerolinecolor": "#475569",
            "scaleanchor": "x",
            "scaleratio": 1.0,
        },
        legend={"bgcolor": "rgba(15, 23, 42, 0.78)", "bordercolor": "#334155", "borderwidth": 1},
    )
    return fig


def render_plane_projection_image(
    cloud: PointCloud,
    obb: OrientedBoundingBox3D,
    title: str = "Projecao 2D no Plano de Apoio (Fecho Convexo + OBB)",
) -> np.ndarray:
    """Gera imagem OpenCV da projeção 2D no plano ``(a, b)`` com fecho convexo e retângulo mínimo."""
    w, h = 760, 560
    canvas = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)

    pts = cloud.points_xyz.astype(np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    local_cm = obb.plane_frame.world_to_local(pts)[:, :2] * 100.0
    hull_cm = obb.hull_vertices_2d_m * 100.0
    rect_cm = obb.rect_corners_2d_m * 100.0

    stacked = np.vstack([local_cm, hull_cm, rect_cm]) if len(local_cm) > 0 else rect_cm
    xmin, ymin = np.min(stacked, axis=0)
    xmax, ymax = np.max(stacked, axis=0)
    span = max(float(xmax - xmin), float(ymax - ymin), 1.0)
    pad = 0.15 * span
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half = 0.5 * span + pad

    margin_l, margin_r, margin_t, margin_b = 55, 25, 60, 45
    pw = w - margin_l - margin_r
    ph = h - margin_t - margin_b
    scale = min(pw, ph) / (2.0 * half)
    ox = margin_l + 0.5 * pw
    oy = margin_t + 0.5 * ph

    def to_px(pt_cm: np.ndarray) -> Tuple[int, int]:
        px = int(round(ox + (float(pt_cm[0]) - cx) * scale))
        py = int(round(oy - (float(pt_cm[1]) - cy) * scale))
        return int(np.clip(px, 0, w - 1)), int(np.clip(py, 0, h - 1))

    cv2.rectangle(canvas, (margin_l, margin_t), (w - margin_r, h - margin_b), (51, 65, 85), 1)
    for pt in local_cm[:: max(1, len(local_cm) // 5000)]:
        cv2.circle(canvas, to_px(pt), 2, (139, 116, 100), -1)

    hull_px = np.array([to_px(p) for p in hull_cm], dtype=np.int32).reshape(-1, 1, 2)
    rect_px = np.array([to_px(p) for p in rect_cm], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [hull_px], True, (248, 189, 56), 2, cv2.LINE_AA)
    cv2.polylines(canvas, [rect_px], True, (166, 184, 20), 2, cv2.LINE_AA)

    cv2.putText(canvas, title, (margin_l, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (241, 245, 249), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"L={obb.length_cm:.2f} cm | W={obb.width_cm:.2f} cm | H={obb.height_cm:.2f} cm | Yaw={obb.orientation_deg:.1f} deg",
        (margin_l, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Cinza: pontos (a,b) | Azul: fecho convexo | Teal: retangulo de area minima",
        (margin_l, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return canvas
