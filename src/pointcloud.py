"""Módulo de reconstrução, filtragem e visualização 3D de nuvens de pontos do PackMeasure.

Reutiliza diretamente ``points_3d_m`` e ``valid_mask`` produzidos por
``src.depth.DepthResult`` (sem duplicar a reprojeção pela matriz ``Q``),
preservando unidades em metros (m), associação exata com as coordenadas ``(u, v)``
dos pixels na imagem esquerda retificada, cores RGB e rastreabilidade 2D ↔ 3D.

Sistema de Coordenadas da Câmera Esquerda Retificada (``rectified_left_camera_m``):
    - Origem ``(0, 0, 0)``: centro óptico da câmera esquerda retificada.
    - Eixo ``+X``: direita (direção crescente do índice de coluna ``u`` na imagem).
    - Eixo ``+Y``: baixo (direção crescente do índice de linha ``v`` na imagem).
    - Eixo ``+Z``: frente, ao longo do eixo óptico retificado (profundidade
      perpendicular ao plano focal).
    - Sistema cartesiano destro, com todas as coordenadas expressas em metros (m).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src.capture import PackMeasureError
from src.depth import DepthResult

if TYPE_CHECKING:
    from src.plane import SupportPlane

logger = logging.getLogger(__name__)


# ============================================================================
# Documentação Explícita do Sistema de Coordenadas
# ============================================================================

RECTIFIED_LEFT_COORDINATE_SYSTEM: Dict[str, str] = {
    "name": "rectified_left_camera_m",
    "origin": "Centro óptico da câmera esquerda retificada (0, 0, 0)",
    "x_axis": "+X aponta para a direita (direção crescente de coluna u)",
    "y_axis": "+Y aponta para baixo (direção crescente de linha v)",
    "z_axis": "+Z aponta para a frente ao longo do eixo óptico retificado",
    "handedness": "Sistema cartesiano destro (right-handed)",
    "units": "metros (m)",
}


# ============================================================================
# Exceções Customizadas
# ============================================================================


class PointCloudError(PackMeasureError):
    """Exceção base para reconstrução e manipulação de nuvens de pontos."""

    pass


class PointCloudConfigError(PointCloudError):
    """Parâmetros inválidos de configuração ou limites físicos da nuvem."""

    pass


# ============================================================================
# Modelos de Dados e Configuração
# ============================================================================


@dataclass
class PointCloudBounds:
    """Limites físicos espaciais (metros) no referencial esquerdo retificado."""

    x_min_m: float = -1.50
    x_max_m: float = 1.50
    y_min_m: float = -1.50
    y_max_m: float = 1.50
    z_min_m: float = 0.15
    z_max_m: float = 2.00

    def validate(self) -> None:
        """Valida finitude e ordenação dos limites físicos em metros."""
        vals = [
            self.x_min_m,
            self.x_max_m,
            self.y_min_m,
            self.y_max_m,
            self.z_min_m,
            self.z_max_m,
        ]
        if not all(np.isfinite(v) for v in vals):
            raise PointCloudConfigError("Todos os limites espaciais da nuvem devem ser finitos.")
        if float(self.x_min_m) >= float(self.x_max_m):
            raise PointCloudConfigError(
                f"x_min_m ({self.x_min_m}) deve ser menor que x_max_m ({self.x_max_m})."
            )
        if float(self.y_min_m) >= float(self.y_max_m):
            raise PointCloudConfigError(
                f"y_min_m ({self.y_min_m}) deve ser menor que y_max_m ({self.y_max_m})."
            )
        if float(self.z_min_m) <= 0.0 or float(self.z_min_m) >= float(self.z_max_m):
            raise PointCloudConfigError(
                f"Limites de profundidade inválidos: z_min_m={self.z_min_m}, z_max_m={self.z_max_m}."
            )

    def contains_mask(self, points_xyz: np.ndarray) -> np.ndarray:
        """Retorna máscara booleana 1D dos pontos dentro dos limites configurados."""
        self.validate()
        if points_xyz.size == 0:
            return np.zeros((0,), dtype=bool)
        return (
            (points_xyz[:, 0] >= float(self.x_min_m))
            & (points_xyz[:, 0] <= float(self.x_max_m))
            & (points_xyz[:, 1] >= float(self.y_min_m))
            & (points_xyz[:, 1] <= float(self.y_max_m))
            & (points_xyz[:, 2] >= float(self.z_min_m))
            & (points_xyz[:, 2] <= float(self.z_max_m))
        )


@dataclass
class PointCloud:
    """Nuvem de pontos 3D em metros associada a pixels retificados e cores RGB."""

    points_xyz: np.ndarray
    colors_rgb: np.ndarray
    pixels_uv: np.ndarray
    image_shape: Tuple[int, int]
    coordinate_frame: str = "rectified_left_camera_m"
    rejected_invalid_mask_count: int = 0
    rejected_non_finite_count: int = 0
    rejected_out_of_bounds_count: int = 0

    def __post_init__(self) -> None:
        self.points_xyz = np.asarray(self.points_xyz, dtype=np.float32).reshape(-1, 3)
        self.colors_rgb = np.asarray(self.colors_rgb, dtype=np.uint8).reshape(-1, 3)
        self.pixels_uv = np.asarray(self.pixels_uv, dtype=np.int32).reshape(-1, 2)
        if not (len(self.points_xyz) == len(self.colors_rgb) == len(self.pixels_uv)):
            raise PointCloudError(
                "Tamanhos incompatíveis entre points_xyz, colors_rgb e pixels_uv: "
                f"{len(self.points_xyz)}, {len(self.colors_rgb)}, {len(self.pixels_uv)}."
            )
        h, w = int(self.image_shape[0]), int(self.image_shape[1])
        if h <= 0 or w <= 0:
            raise PointCloudError(f"image_shape inválido: {self.image_shape!r}.")
        self.image_shape = (h, w)

    @classmethod
    def empty(cls, image_shape: Tuple[int, int]) -> "PointCloud":
        """Cria uma nuvem de pontos vazia preservando ``image_shape``."""
        return cls(
            points_xyz=np.zeros((0, 3), dtype=np.float32),
            colors_rgb=np.zeros((0, 3), dtype=np.uint8),
            pixels_uv=np.zeros((0, 2), dtype=np.int32),
            image_shape=image_shape,
        )

    @property
    def size(self) -> int:
        """Quantidade de pontos 3D na nuvem."""
        return int(len(self.points_xyz))

    @property
    def is_empty(self) -> bool:
        """Indica se a nuvem não possui pontos."""
        return self.size == 0

    def subset_by_indices(self, indices: np.ndarray) -> "PointCloud":
        """Retorna nova ``PointCloud`` preservando correspondência exata 2D ↔ 3D."""
        idx = np.asarray(indices)
        return PointCloud(
            points_xyz=self.points_xyz[idx].copy(),
            colors_rgb=self.colors_rgb[idx].copy(),
            pixels_uv=self.pixels_uv[idx].copy(),
            image_shape=self.image_shape,
            coordinate_frame=self.coordinate_frame,
        )

    def subset_by_mask(self, mask_2d: np.ndarray) -> "PointCloud":
        """Extrai subconjunto cujos pixels ``(u, v)`` pertencem a ``mask_2d``."""
        m = np.asarray(mask_2d, dtype=bool)
        if m.shape != self.image_shape:
            raise PointCloudError(
                f"Máscara 2D tem shape {m.shape}, esperado {self.image_shape}."
            )
        if self.is_empty:
            return PointCloud.empty(self.image_shape)
        us = self.pixels_uv[:, 0]
        vs = self.pixels_uv[:, 1]
        in_bounds = (
            (us >= 0)
            & (us < self.image_shape[1])
            & (vs >= 0)
            & (vs < self.image_shape[0])
        )
        keep = np.zeros((self.size,), dtype=bool)
        valid_idx = np.flatnonzero(in_bounds)
        keep[valid_idx] = m[vs[valid_idx], us[valid_idx]]
        return self.subset_by_indices(keep)

    def to_2d_mask(self) -> np.ndarray:
        """Reconstrói a máscara booleana 2D ``(H, W)`` dos pixels presentes na nuvem."""
        mask = np.zeros(self.image_shape, dtype=bool)
        if self.is_empty:
            return mask
        us = self.pixels_uv[:, 0]
        vs = self.pixels_uv[:, 1]
        in_bounds = (
            (us >= 0)
            & (us < self.image_shape[1])
            & (vs >= 0)
            & (vs < self.image_shape[0])
        )
        mask[vs[in_bounds], us[in_bounds]] = True
        return mask

    def bounds_summary(self) -> Dict[str, Optional[float]]:
        """Retorna limites mínimo, máximo e extensão por eixo (metros)."""
        if self.is_empty:
            return {
                "x_min_m": None,
                "x_max_m": None,
                "x_span_m": None,
                "y_min_m": None,
                "y_max_m": None,
                "y_span_m": None,
                "z_min_m": None,
                "z_max_m": None,
                "z_span_m": None,
            }
        mins = np.min(self.points_xyz, axis=0)
        maxs = np.max(self.points_xyz, axis=0)
        spans = maxs - mins
        return {
            "x_min_m": float(mins[0]),
            "x_max_m": float(maxs[0]),
            "x_span_m": float(spans[0]),
            "y_min_m": float(mins[1]),
            "y_max_m": float(maxs[1]),
            "y_span_m": float(spans[1]),
            "z_min_m": float(mins[2]),
            "z_max_m": float(maxs[2]),
            "z_span_m": float(spans[2]),
        }


@dataclass
class PointCloudFilterConfig:
    """Configuração das etapas de filtragem da nuvem 3D do objeto."""

    bounds: Optional[PointCloudBounds] = None
    reject_below_plane: bool = True
    below_plane_tolerance_m: float = 0.005
    remove_plane_points: bool = True
    plane_distance_threshold_m: float = 0.008
    enable_sor: bool = True
    sor_k_neighbors: int = 20
    sor_std_ratio: float = 2.5
    preserve_extremities: bool = True
    extremity_percentile: float = 5.0
    extremity_min_close_neighbors: int = 3
    extremity_radius_factor: float = 2.0
    extremity_max_relaxed_factor: float = 1.8
    enable_cluster_removal: bool = True
    cluster_radius_m: float = 0.015
    min_cluster_points: int = 30
    min_cluster_ratio: float = 0.05

    def validate(self) -> None:
        """Valida os parâmetros de filtragem geométrica e estatística."""
        if self.bounds is not None:
            self.bounds.validate()
        if not np.isfinite(self.below_plane_tolerance_m) or float(self.below_plane_tolerance_m) < 0.0:
            raise PointCloudConfigError(
                f"below_plane_tolerance_m ({self.below_plane_tolerance_m}) deve ser finito e >= 0."
            )
        if not np.isfinite(self.plane_distance_threshold_m) or float(self.plane_distance_threshold_m) < 0.0:
            raise PointCloudConfigError(
                f"plane_distance_threshold_m ({self.plane_distance_threshold_m}) deve ser finito e >= 0."
            )
        if int(self.sor_k_neighbors) < 2:
            raise PointCloudConfigError("sor_k_neighbors deve ser >= 2.")
        if not np.isfinite(self.sor_std_ratio) or float(self.sor_std_ratio) <= 0.0:
            raise PointCloudConfigError("sor_std_ratio deve ser finito e > 0.")
        if not np.isfinite(self.extremity_percentile) or not (0.0 < float(self.extremity_percentile) < 25.0):
            raise PointCloudConfigError("extremity_percentile deve estar no intervalo (0, 25).")
        if int(self.extremity_min_close_neighbors) < 1:
            raise PointCloudConfigError("extremity_min_close_neighbors deve ser >= 1.")
        if not np.isfinite(self.extremity_radius_factor) or float(self.extremity_radius_factor) <= 0.0:
            raise PointCloudConfigError("extremity_radius_factor deve ser > 0.")
        if not np.isfinite(self.extremity_max_relaxed_factor) or float(self.extremity_max_relaxed_factor) < 1.0:
            raise PointCloudConfigError("extremity_max_relaxed_factor deve ser >= 1.0.")
        if not np.isfinite(self.cluster_radius_m) or float(self.cluster_radius_m) <= 0.0:
            raise PointCloudConfigError("cluster_radius_m deve ser finito e > 0.")
        if int(self.min_cluster_points) < 1:
            raise PointCloudConfigError("min_cluster_points deve ser >= 1.")
        if not np.isfinite(self.min_cluster_ratio) or not (0.0 <= float(self.min_cluster_ratio) <= 1.0):
            raise PointCloudConfigError("min_cluster_ratio deve estar em [0, 1].")


@dataclass
class FilterStepRecord:
    """Registro de pontos antes, depois e removidos em uma etapa de filtragem."""

    step_name: str
    enabled: bool
    input_count: int
    output_count: int
    removed_count: int
    removed_pct: float
    details: str = ""


@dataclass
class PointCloudFilterResult:
    """Resultado completo do pipeline de filtragem da nuvem 3D."""

    input_cloud: PointCloud
    filtered_cloud: PointCloud
    steps: List[FilterStepRecord] = field(default_factory=list)
    compute_time_ms: float = 0.0

    def removed_by_step(self) -> Dict[str, int]:
        """Retorna mapeamento ``{step_name: removed_count}``."""
        return {step.step_name: step.removed_count for step in self.steps}


# ============================================================================
# Construção da Nuvem a partir de DepthResult (Sem Duplicar Matriz Q)
# ============================================================================


def _extract_rgb_image(left_rectified: np.ndarray) -> np.ndarray:
    """Converte a imagem esquerda retificada para RGB uint8."""
    if left_rectified is None or left_rectified.size == 0:
        raise PointCloudError("Imagem esquerda retificada vazia ou nula.")
    if left_rectified.ndim == 2:
        return cv2.cvtColor(left_rectified, cv2.COLOR_GRAY2RGB).astype(np.uint8)
    if left_rectified.ndim == 3 and left_rectified.shape[2] == 3:
        return cv2.cvtColor(left_rectified, cv2.COLOR_BGR2RGB).astype(np.uint8)
    raise PointCloudError(
        f"Formato de imagem inválido: shape={left_rectified.shape} (esperado HxW ou HxWx3 BGR)."
    )


def build_point_cloud(
    depth_result: DepthResult,
    left_rectified: np.ndarray,
    bounds: Optional[PointCloudBounds] = None,
    mask: Optional[np.ndarray] = None,
) -> PointCloud:
    """Constrói ``PointCloud`` em metros reutilizando ``DepthResult.points_3d_m``.

    Não executa nova reprojeção pela matriz ``Q``; aplica validação explícita de
    máscara, finitude e limites físicos espaciais, preservando coordenadas de
    pixel ``(u, v)`` e cores RGB da imagem esquerda retificada.
    """
    pts_grid = depth_result.points_3d_m
    depth_valid = depth_result.valid_mask.astype(bool)
    if pts_grid.ndim != 3 or pts_grid.shape[2] != 3:
        raise PointCloudError(f"points_3d_m possui shape inesperado: {pts_grid.shape}.")

    h, w = pts_grid.shape[:2]
    rgb_img = _extract_rgb_image(left_rectified)
    if rgb_img.shape[:2] != (h, w):
        raise PointCloudError(
            f"Dimensão da imagem esquerda retificada ({rgb_img.shape[:2]}) "
            f"diverge de points_3d_m ({(h, w)})."
        )

    if mask is not None:
        sel_mask = np.asarray(mask, dtype=bool)
        if sel_mask.shape != (h, w):
            raise PointCloudError(
                f"Máscara de extração tem shape {sel_mask.shape}, esperado {(h, w)}."
            )
    else:
        sel_mask = np.ones((h, w), dtype=bool)

    if bounds is not None:
        bounds.validate()

    finite_mask = np.all(np.isfinite(pts_grid), axis=2)
    base_mask = sel_mask & depth_valid
    rejected_invalid_mask = int(np.count_nonzero(sel_mask & ~depth_valid))
    rejected_non_finite = int(np.count_nonzero(base_mask & ~finite_mask))

    candidate_mask = base_mask & finite_mask
    if bounds is not None:
        with np.errstate(invalid="ignore"):
            in_bounds = (
                (pts_grid[:, :, 0] >= float(bounds.x_min_m))
                & (pts_grid[:, :, 0] <= float(bounds.x_max_m))
                & (pts_grid[:, :, 1] >= float(bounds.y_min_m))
                & (pts_grid[:, :, 1] <= float(bounds.y_max_m))
                & (pts_grid[:, :, 2] >= float(bounds.z_min_m))
                & (pts_grid[:, :, 2] <= float(bounds.z_max_m))
            )
        rejected_out_of_bounds = int(np.count_nonzero(candidate_mask & ~in_bounds))
        final_mask = candidate_mask & in_bounds
    else:
        rejected_out_of_bounds = 0
        final_mask = candidate_mask

    vs, us = np.nonzero(final_mask)
    if len(vs) == 0:
        cloud = PointCloud.empty((h, w))
        cloud.rejected_invalid_mask_count = rejected_invalid_mask
        cloud.rejected_non_finite_count = rejected_non_finite
        cloud.rejected_out_of_bounds_count = rejected_out_of_bounds
        return cloud

    points_xyz = pts_grid[vs, us].astype(np.float32)
    colors_rgb = rgb_img[vs, us].astype(np.uint8)
    pixels_uv = np.column_stack([us, vs]).astype(np.int32)

    return PointCloud(
        points_xyz=points_xyz,
        colors_rgb=colors_rgb,
        pixels_uv=pixels_uv,
        image_shape=(h, w),
        coordinate_frame="rectified_left_camera_m",
        rejected_invalid_mask_count=rejected_invalid_mask,
        rejected_non_finite_count=rejected_non_finite,
        rejected_out_of_bounds_count=rejected_out_of_bounds,
    )


def build_scene_and_object_clouds(
    depth_result: DepthResult,
    left_rectified: np.ndarray,
    object_visual_mask: Optional[np.ndarray] = None,
    bounds: Optional[PointCloudBounds] = None,
) -> Tuple[PointCloud, PointCloud]:
    """Extrai a nuvem completa do cenário e a nuvem restrita à máscara do objeto."""
    scene_cloud = build_point_cloud(
        depth_result=depth_result,
        left_rectified=left_rectified,
        bounds=bounds,
        mask=None,
    )
    if object_visual_mask is None:
        return scene_cloud, PointCloud.empty(scene_cloud.image_shape)

    object_cloud = build_point_cloud(
        depth_result=depth_result,
        left_rectified=left_rectified,
        bounds=bounds,
        mask=object_visual_mask,
    )
    return scene_cloud, object_cloud


# ============================================================================
# Etapas de Filtragem da Nuvem 3D
# ============================================================================


def _make_step_record(
    step_name: str,
    enabled: bool,
    input_count: int,
    output_count: int,
    details: str = "",
) -> FilterStepRecord:
    removed = max(0, int(input_count) - int(output_count))
    removed_pct = 100.0 * float(removed) / float(max(1, int(input_count))) if input_count > 0 else 0.0
    return FilterStepRecord(
        step_name=step_name,
        enabled=enabled,
        input_count=int(input_count),
        output_count=int(output_count),
        removed_count=removed,
        removed_pct=removed_pct,
        details=details,
    )


def _apply_statistical_outlier_removal(
    cloud: PointCloud,
    cfg: PointCloudFilterConfig,
) -> Tuple[PointCloud, FilterStepRecord]:
    """Aplica filtro estatístico de vizinhos (SOR) preservando extremidades reais."""
    n_in = cloud.size
    if not cfg.enable_sor:
        return cloud, _make_step_record("statistical_outlier_removal", False, n_in, n_in, "desabilitado")
    if n_in <= 3:
        return cloud, _make_step_record(
            "statistical_outlier_removal",
            True,
            n_in,
            n_in,
            "pontos insuficientes (<= 3) para SOR",
        )

    pts64 = cloud.points_xyz.astype(np.float64)
    k_query = min(int(cfg.sor_k_neighbors) + 1, n_in)
    tree = cKDTree(pts64)
    dists, _ = tree.query(pts64, k=k_query)
    if dists.ndim == 1:
        dists = dists[:, None]

    neighbor_dists = dists[:, 1:] if dists.shape[1] > 1 else dists
    mean_k_dist = np.mean(neighbor_dists, axis=1)
    mu = float(np.mean(mean_k_dist))
    sigma = float(np.std(mean_k_dist))
    thresh = mu + float(cfg.sor_std_ratio) * sigma

    keep = mean_k_dist <= thresh
    rescued_count = 0

    if cfg.preserve_extremities and n_in > int(cfg.extremity_min_close_neighbors) + 1:
        p = float(cfg.extremity_percentile)
        lo_vals = np.percentile(pts64, p, axis=0)
        hi_vals = np.percentile(pts64, 100.0 - p, axis=0)
        in_extremity = np.any((pts64 <= lo_vals) | (pts64 >= hi_vals), axis=1)

        close_idx = min(int(cfg.extremity_min_close_neighbors), neighbor_dists.shape[1] - 1)
        d_close = neighbor_dists[:, close_idx]
        med_d_close = float(np.median(d_close))
        support_ok = d_close <= float(cfg.extremity_radius_factor) * max(med_d_close, 1e-6)
        relaxed_ok = mean_k_dist <= float(cfg.extremity_max_relaxed_factor) * thresh
        rescue_mask = (~keep) & in_extremity & support_ok & relaxed_ok
        rescued_count = int(np.count_nonzero(rescue_mask))
        keep = keep | rescue_mask

    out_cloud = cloud.subset_by_indices(keep)
    detail = f"k={k_query - 1}, limiar={thresh * 1000.0:.2f} mm"
    if cfg.preserve_extremities:
        detail += f", extremidades_preservadas={rescued_count}"
    return out_cloud, _make_step_record(
        "statistical_outlier_removal",
        True,
        n_in,
        out_cloud.size,
        detail,
    )


def _apply_small_cluster_removal(
    cloud: PointCloud,
    cfg: PointCloudFilterConfig,
) -> Tuple[PointCloud, FilterStepRecord]:
    """Remove pequenos agrupamentos desconectados sem alterar coordenadas 3D."""
    n_in = cloud.size
    if not cfg.enable_cluster_removal:
        return cloud, _make_step_record("small_cluster_removal", False, n_in, n_in, "desabilitado")
    if n_in <= 1:
        return cloud, _make_step_record(
            "small_cluster_removal",
            True,
            n_in,
            n_in,
            "pontos insuficientes para clustering",
        )

    pts64 = cloud.points_xyz.astype(np.float64)
    radius = float(cfg.cluster_radius_m)

    # Quantização apenas para indexação de conectividade espacial (coordenadas originais intactas)
    voxel_coords = np.floor(pts64 / radius).astype(np.int64)
    uniq_vox, inv_idx = np.unique(voxel_coords, axis=0, return_inverse=True)
    n_vox = len(uniq_vox)

    if n_vox <= 1:
        return cloud, _make_step_record(
            "small_cluster_removal",
            True,
            n_in,
            n_in,
            "1 componente conectado (sem remoção)",
        )

    vox_tree = cKDTree(uniq_vox.astype(np.float64))
    pairs = vox_tree.query_pairs(r=1.75, output_type="ndarray")

    if len(pairs) > 0:
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        data = np.ones(len(rows), dtype=np.int8)
        adj = coo_matrix((data, (rows, cols)), shape=(n_vox, n_vox))
    else:
        adj = coo_matrix((n_vox, n_vox), dtype=np.int8)

    n_components, vox_labels = connected_components(adj, directed=False)
    point_labels = vox_labels[inv_idx]
    counts = np.bincount(point_labels, minlength=n_components)

    max_cluster_size = int(np.max(counts))
    min_req = max(int(cfg.min_cluster_points), int(np.ceil(float(cfg.min_cluster_ratio) * max_cluster_size)))
    valid_labels = np.flatnonzero(counts >= min_req)

    fallback_note = ""
    if len(valid_labels) == 0:
        # Não apaga nuvem pequena inteira se nenhum grupo atingir min_cluster_points
        valid_labels = np.array([int(np.argmax(counts))], dtype=np.int64)
        fallback_note = "; fallback=maior_componente"

    keep = np.isin(point_labels, valid_labels)
    out_cloud = cloud.subset_by_indices(keep)
    detail = (
        f"clusters={n_components}, mantidos={len(valid_labels)}, "
        f"min_pts={min_req}, raio={radius * 1000.0:.1f} mm{fallback_note}"
    )
    return out_cloud, _make_step_record(
        "small_cluster_removal",
        True,
        n_in,
        out_cloud.size,
        detail,
    )


def filter_object_point_cloud(
    cloud: PointCloud,
    plane: Optional["SupportPlane"] = None,
    config: Optional[PointCloudFilterConfig] = None,
) -> PointCloudFilterResult:
    """Filtra a nuvem do objeto registrando contagens antes/depois por etapa.

    Etapas aplicadas em ordem:
        1. Validação de finitude e limites físicos (``bounds``).
        2. Rejeição de pontos abaixo do plano de apoio (com tolerância).
        3. Remoção de pontos pertencentes ao plano de apoio.
        4. Filtragem estatística de outliers (SOR) com preservação de extremidades.
        5. Remoção opcional de pequenos agrupamentos desconectados.

    Não realiza suavização, interpolação ou reconstrução de superfícies ocultas.
    """
    cfg = config if config is not None else PointCloudFilterConfig()
    cfg.validate()

    t0 = time.perf_counter()
    steps: List[FilterStepRecord] = []
    curr = cloud

    # Etapa 1: Finitude e limites físicos
    n1 = curr.size
    if n1 > 0:
        finite_keep = np.all(np.isfinite(curr.points_xyz), axis=1)
        if cfg.bounds is not None:
            bounds_keep = cfg.bounds.contains_mask(curr.points_xyz)
            keep1 = finite_keep & bounds_keep
            detail1 = (
                f"Z in [{cfg.bounds.z_min_m:.2f}, {cfg.bounds.z_max_m:.2f}] m"
            )
        else:
            keep1 = finite_keep
            detail1 = "apenas finitude"
        curr = curr.subset_by_indices(keep1)
    else:
        detail1 = "nuvem vazia"
    steps.append(_make_step_record("finite_and_bounds", True, n1, curr.size, detail1))

    # Etapa 2: Rejeição de pontos abaixo do plano de apoio
    n2 = curr.size
    if plane is not None and cfg.reject_below_plane:
        if n2 > 0:
            signed_h = plane.signed_distances(curr.points_xyz)
            keep2 = signed_h >= -float(cfg.below_plane_tolerance_m)
            curr = curr.subset_by_indices(keep2)
        steps.append(
            _make_step_record(
                "below_plane_rejection",
                True,
                n2,
                curr.size,
                f"tolerância={cfg.below_plane_tolerance_m * 1000.0:.1f} mm",
            )
        )
    else:
        reason2 = "sem plano" if plane is None else "desabilitado"
        steps.append(_make_step_record("below_plane_rejection", False, n2, n2, reason2))

    # Etapa 3: Remoção de pontos pertencentes ao plano de apoio
    n3 = curr.size
    if plane is not None and cfg.remove_plane_points:
        if n3 > 0:
            signed_h = plane.signed_distances(curr.points_xyz)
            if cfg.reject_below_plane:
                keep3 = signed_h > float(cfg.plane_distance_threshold_m)
            else:
                keep3 = np.abs(signed_h) > float(cfg.plane_distance_threshold_m)
            curr = curr.subset_by_indices(keep3)
        steps.append(
            _make_step_record(
                "plane_point_removal",
                True,
                n3,
                curr.size,
                f"limiar={cfg.plane_distance_threshold_m * 1000.0:.1f} mm",
            )
        )
    else:
        reason3 = "sem plano" if plane is None else "desabilitado"
        steps.append(_make_step_record("plane_point_removal", False, n3, n3, reason3))

    # Etapa 4: Filtragem estatística de outliers (SOR)
    curr, step4 = _apply_statistical_outlier_removal(curr, cfg)
    steps.append(step4)

    # Etapa 5: Remoção de pequenos agrupamentos desconectados
    curr, step5 = _apply_small_cluster_removal(curr, cfg)
    steps.append(step5)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PointCloudFilterResult(
        input_cloud=cloud,
        filtered_cloud=curr,
        steps=steps,
        compute_time_ms=elapsed_ms,
    )


# ============================================================================
# Amostragem Exclusiva de Exibição e Visualização Interativa Plotly
# ============================================================================


def subsample_point_cloud_for_display(
    cloud: PointCloud,
    max_points: int = 15000,
    seed: int = 42,
) -> Tuple[PointCloud, bool]:
    """Reduz deterministicamente o número de pontos APENAS para visualização."""
    if max_points <= 0:
        raise PointCloudConfigError(f"max_points ({max_points}) deve ser > 0.")
    if cloud.size <= max_points:
        return cloud, False
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(cloud.size, size=int(max_points), replace=False))
    return cloud.subset_by_indices(idx), True


def _format_rgb_colors(colors_rgb: np.ndarray) -> List[str]:
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in colors_rgb]


def _build_scatter_trace(
    cloud: PointCloud,
    name: str,
    color_mode: str = "rgb",
    plane: Optional["SupportPlane"] = None,
    fixed_color: Optional[str] = None,
    marker_size: float = 2.6,
    opacity: float = 0.92,
) -> go.Scatter3d:
    pts = cloud.points_xyz
    if pts.shape[0] == 0:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers", name=name)

    if fixed_color is not None:
        marker_cfg: Dict[str, Any] = {
            "size": marker_size,
            "color": fixed_color,
            "opacity": opacity,
        }
        custom_vals = pts[:, 2]
        hover_tpl = "X: %{x:.3f} m<br>Y: %{y:.3f} m<br>Z: %{z:.3f} m<extra>" + name + "</extra>"
    elif color_mode == "height_above_plane" and plane is not None:
        heights_mm = plane.signed_distances(pts) * 1000.0
        marker_cfg = {
            "size": marker_size,
            "color": heights_mm,
            "colorscale": "Turbo",
            "colorbar": {"title": "Altura (mm)", "thickness": 14, "len": 0.72},
            "opacity": opacity,
        }
        custom_vals = heights_mm
        hover_tpl = (
            "X: %{x:.3f} m<br>Y: %{y:.3f} m<br>Z: %{z:.3f} m"
            "<br>Altura: %{customdata:.1f} mm<extra>" + name + "</extra>"
        )
    elif color_mode == "depth_z":
        z_vals = pts[:, 2]
        marker_cfg = {
            "size": marker_size,
            "color": z_vals,
            "colorscale": "Viridis_r",
            "colorbar": {"title": "Z (m)", "thickness": 14, "len": 0.72},
            "opacity": opacity,
        }
        custom_vals = z_vals
        hover_tpl = "X: %{x:.3f} m<br>Y: %{y:.3f} m<br>Z: %{z:.3f} m<extra>" + name + "</extra>"
    else:
        marker_cfg = {
            "size": marker_size,
            "color": _format_rgb_colors(cloud.colors_rgb),
            "opacity": opacity,
        }
        custom_vals = pts[:, 2]
        hover_tpl = "X: %{x:.3f} m<br>Y: %{y:.3f} m<br>Z: %{z:.3f} m<extra>" + name + "</extra>"

    return go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers",
        name=name,
        marker=marker_cfg,
        customdata=custom_vals,
        hovertemplate=hover_tpl,
    )


def _add_plane_traces(
    fig: go.Figure,
    plane: "SupportPlane",
    ref_points: np.ndarray,
    plane_name: str = "Plano de apoio",
) -> None:
    """Adiciona malha translúcida do plano de apoio e vetor normal em metros."""
    u_vec, v_vec = plane.tangent_basis()
    center = plane.project_points(plane.centroid.reshape(1, 3))[0]

    if len(ref_points) >= 3:
        rel = ref_points.astype(np.float64) - center[None, :]
        u_coords = rel @ u_vec
        v_coords = rel @ v_vec
        u_min, u_max = float(np.percentile(u_coords, 1)), float(np.percentile(u_coords, 99))
        v_min, v_max = float(np.percentile(v_coords, 1)), float(np.percentile(v_coords, 99))
        pad_u = max(0.04, 0.15 * (u_max - u_min))
        pad_v = max(0.04, 0.15 * (v_max - v_min))
        u_lo, u_hi = u_min - pad_u, u_max + pad_u
        v_lo, v_hi = v_min - pad_v, v_max + pad_v
    else:
        u_lo, u_hi = -0.20, 0.20
        v_lo, v_hi = -0.20, 0.20

    corners = np.array(
        [
            center + u_lo * u_vec + v_lo * v_vec,
            center + u_hi * u_vec + v_lo * v_vec,
            center + u_hi * u_vec + v_hi * v_vec,
            center + u_lo * u_vec + v_hi * v_vec,
        ],
        dtype=np.float64,
    )

    fig.add_trace(
        go.Mesh3d(
            x=corners[:, 0],
            y=corners[:, 1],
            z=corners[:, 2],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#14B8A6",
            opacity=0.22,
            name=plane_name,
            showscale=False,
            hoverinfo="name",
        )
    )

    # Seta discreta do vetor normal orientada para o lado do objeto
    arrow_len = max(0.05, min(0.15, 0.25 * max(u_hi - u_lo, v_hi - v_lo)))
    tip = center + arrow_len * plane.normal
    fig.add_trace(
        go.Scatter3d(
            x=[center[0], tip[0]],
            y=[center[1], tip[1]],
            z=[center[2], tip[2]],
            mode="lines+markers",
            name="Normal do plano",
            line={"color": "#38BDF8", "width": 5},
            marker={"size": [3, 5], "color": "#38BDF8"},
            hovertemplate="Normal<br>X: %{x:.3f} m<br>Y: %{y:.3f} m<br>Z: %{z:.3f} m<extra></extra>",
        )
    )


def create_point_cloud_plotly_figure(
    primary_cloud: PointCloud,
    primary_name: str = "Objeto 3D",
    secondary_cloud: Optional[PointCloud] = None,
    secondary_name: str = "Referência / Antes",
    plane: Optional["SupportPlane"] = None,
    show_plane: bool = True,
    color_mode: str = "rgb",
    secondary_fixed_color: Optional[str] = "rgba(148, 163, 184, 0.35)",
    max_display_points: int = 15000,
    title: str = "Nuvem de Pontos 3D (m)",
    bounding_box: Optional[Any] = None,
    show_bounding_box: bool = True,
) -> Tuple[go.Figure, bool]:
    """Cria figura interativa Plotly 3D com eixos em metros e tema PackMeasure.

    Retorna ``(figure, was_subsampled)``. A amostragem afeta apenas a renderização.
    """
    p_disp, p_sub = subsample_point_cloud_for_display(primary_cloud, max_points=max_display_points, seed=42)
    s_sub = False
    s_disp: Optional[PointCloud] = None
    if secondary_cloud is not None and not secondary_cloud.is_empty:
        s_disp, s_sub = subsample_point_cloud_for_display(
            secondary_cloud, max_points=max_display_points, seed=99
        )

    fig = go.Figure()

    if s_disp is not None:
        fig.add_trace(
            _build_scatter_trace(
                s_disp,
                name=f"{secondary_name} ({secondary_cloud.size} pts)",
                color_mode="rgb" if secondary_fixed_color is None else color_mode,
                plane=plane,
                fixed_color=secondary_fixed_color,
                marker_size=2.0,
                opacity=0.45,
            )
        )

    fig.add_trace(
        _build_scatter_trace(
            p_disp,
            name=f"{primary_name} ({primary_cloud.size} pts)",
            color_mode=color_mode,
            plane=plane,
            fixed_color=None,
            marker_size=2.8,
            opacity=0.95,
        )
    )

    ref_pts_list = [p_disp.points_xyz]
    if s_disp is not None and not s_disp.is_empty:
        ref_pts_list.append(s_disp.points_xyz)
    if show_bounding_box and bounding_box is not None and hasattr(bounding_box, "vertices_3d_m"):
        ref_pts_list.append(np.asarray(bounding_box.vertices_3d_m, dtype=np.float32))
    ref_pts = np.vstack(ref_pts_list) if any(len(a) > 0 for a in ref_pts_list) else np.zeros((0, 3))

    if show_plane and plane is not None:
        _add_plane_traces(fig, plane, ref_pts)

    if show_bounding_box and bounding_box is not None:
        from src.measurement import add_bounding_box_to_plotly_figure

        add_bounding_box_to_plotly_figure(fig, bounding_box)

    fig.update_layout(
        title={"text": title, "font": {"color": "#F1F5F9", "size": 14}},
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font={"color": "#CBD5E1"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        height=520,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 0.01,
            "xanchor": "left",
            "x": 0.01,
            "bgcolor": "rgba(15, 23, 42, 0.75)",
            "bordercolor": "#334155",
            "borderwidth": 1,
        },
        scene={
            "aspectmode": "data",
            "bgcolor": "#090E17",
            "xaxis": {
                "title": "X (m) [+direita]",
                "gridcolor": "#334155",
                "zerolinecolor": "#475569",
                "backgroundcolor": "#090E17",
            },
            "yaxis": {
                "title": "Y (m) [+baixo]",
                "gridcolor": "#334155",
                "zerolinecolor": "#475569",
                "backgroundcolor": "#090E17",
            },
            "zaxis": {
                "title": "Z (m) [+profundidade]",
                "gridcolor": "#334155",
                "zerolinecolor": "#475569",
                "backgroundcolor": "#090E17",
            },
            "camera": {
                "eye": {"x": 1.25, "y": -1.35, "z": -1.10},
                "up": {"x": 0.0, "y": -1.0, "z": 0.0},
            },
        },
    )
    return fig, bool(p_sub or s_sub)
