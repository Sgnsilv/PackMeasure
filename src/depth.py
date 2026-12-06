"""Módulo de estimativa de profundidade métrica estéreo do PackMeasure.

Utiliza a matriz de reprojeção ``Q`` produzida por ``cv2.stereoRectify`` e a
função ``cv2.reprojectImageTo3D`` para converter mapas de disparidade em
profundidade métrica ``Z`` (metros), coordenadas 3D ``(X, Y, Z)`` e distância
euclidiana radial ``r = sqrt(X^2 + Y^2 + Z^2)``, sem preenchimento artificial
de regiões desconhecidas.

Relação Matemática entre Disparidade e Profundidade:
    Na retificação estéreo ideal do OpenCV, a matriz ``Q`` (4×4) mapeia
    coordenadas homogêneas ``[u, v, d, 1]^T`` da imagem esquerda retificada para
    coordenadas homogêneas 3D ``[X_h, Y_h, Z_h, W]^T = Q * [u, v, d, 1]^T``:

        Q = [[ 1,  0,   0,        -c_x1         ],
             [ 0,  1,   0,        -c_y          ],
             [ 0,  0,   0,         f_rect       ],
             [ 0,  0, -1/T_x, (c_x1 - c_x2)/T_x ]]

    Como ``T_x = -B_rect`` no arranjo esquerdo→direito (com ``B_rect > 0``):
        W = (d - (c_x1 - c_x2)) / B_rect
        Z = Z_h / W = f_rect * B_rect / (d - (c_x1 - c_x2))

    Condições de validade da forma simplificada ``Z = f * B / d``:
        1. Centros principais horizontais igualados (``c_x1 == c_x2``, obtido via
           ``cv2.CALIB_ZERO_DISPARITY``, resultando em ``Q[3, 3] == 0``).
        2. Eixos ópticos das duas câmeras estritamente paralelos e coplanares
           (epipolos no infinito após retificação).
        3. Mesma distância focal efetiva ``f_rect`` em ambas as câmeras retificadas.
        4. Translação pura ao longo do eixo X (``T_y = T_z = 0`` no referencial retificado).
        5. Disparidade efetiva estritamente positiva (``d > 0``).

Distinção entre Profundidade Z e Distância Euclidiana:
    - ``Z`` (``depth_z_m``): componente ao longo do eixo óptico da câmera esquerda
      retificada (distância perpendicular ao plano focal).
    - ``r`` (``euclidean_distance_m``): norma euclidiana ``sqrt(X^2 + Y^2 + Z^2)``
      do centro óptico da câmera esquerda retificada até o ponto 3D; satisfaz
      sempre ``r >= |Z|``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.capture import PackMeasureError
from src.disparity import DisparityResult, _build_colorbar_panel
from src.rectification import RectificationMaps

logger = logging.getLogger(__name__)


# ============================================================================
# Exceções Customizadas
# ============================================================================


class DepthError(PackMeasureError):
    """Exceção base para estimativa de profundidade métrica."""

    pass


class DepthConfigError(DepthError):
    """Parâmetros físicos inválidos para estimativa de profundidade."""

    pass


# ============================================================================
# Modelos de Dados e Configuração
# ============================================================================


@dataclass
class DepthConfig:
    """Limites físicos e critérios de validação da profundidade métrica.

    Attributes:
        min_depth_m: Profundidade mínima fisicamente plausível em metros (> 0).
        max_depth_m: Profundidade máxima fisicamente plausível em metros (> min_depth_m).
        min_effective_disparity_px: Disparidade efetiva mínima ``d - (cx1 - cx2)``
            exigida para evitar singularidade na divisão por ``W``.
    """

    min_depth_m: float = 0.15
    max_depth_m: float = 2.00
    min_effective_disparity_px: float = 1e-3

    def validate(self) -> None:
        """Valida finitude e ordenação física dos limites de profundidade."""
        if not (np.isfinite(self.min_depth_m) and np.isfinite(self.max_depth_m)):
            raise DepthConfigError("Limites de profundidade devem ser valores finitos.")
        if float(self.min_depth_m) <= 0.0:
            raise DepthConfigError(
                f"min_depth_m ({self.min_depth_m}) deve ser estritamente positivo (> 0 m)."
            )
        if float(self.max_depth_m) <= float(self.min_depth_m):
            raise DepthConfigError(
                f"max_depth_m ({self.max_depth_m}) deve ser maior que min_depth_m ({self.min_depth_m})."
            )
        if not np.isfinite(self.min_effective_disparity_px) or float(self.min_effective_disparity_px) <= 0.0:
            raise DepthConfigError(
                f"min_effective_disparity_px ({self.min_effective_disparity_px}) deve ser finito e > 0."
            )


@dataclass
class DepthFormulaMetadata:
    """Metadados da equação projetiva associada à matriz ``Q``."""

    focal_length_px: float
    baseline_m: float
    principal_point_delta_x: float
    q32: float
    q33: float
    simple_formula_valid: bool
    formula_description: str


@dataclass
class DepthStats:
    """Estatísticas descritivas do mapa de profundidade ``Z`` em metros."""

    total_pixels: int
    valid_pixels: int
    valid_pct_total: float
    reference_pixels: int
    valid_pct_reference: float
    min_m: Optional[float]
    p05_m: Optional[float]
    p25_m: Optional[float]
    median_m: Optional[float]
    mean_m: Optional[float]
    p75_m: Optional[float]
    p95_m: Optional[float]
    max_m: Optional[float]
    std_m: Optional[float]
    euclidean_median_m: Optional[float]
    euclidean_mean_m: Optional[float]


@dataclass
class DepthResult:
    """Resultado completo da reprojeção 3D e mapa de profundidade métrica."""

    depth_z_m: np.ndarray
    euclidean_distance_m: np.ndarray
    points_3d_m: np.ndarray
    valid_mask: np.ndarray
    rejected_non_finite_count: int
    rejected_non_physical_count: int
    config: DepthConfig
    formula_metadata: DepthFormulaMetadata
    stats_full: DepthStats
    compute_time_ms: float
    stats_searchable: Optional[DepthStats] = None


# ============================================================================
# Estatísticas e Reprojeção 3D via Matriz Q
# ============================================================================


def compute_depth_stats(
    depth_z_m: np.ndarray,
    valid_mask: np.ndarray,
    euclidean_distance_m: Optional[np.ndarray] = None,
    reference_mask: Optional[np.ndarray] = None,
) -> DepthStats:
    """Calcula estatísticas métricas de profundidade ``Z`` em metros."""
    if reference_mask is not None:
        ref = reference_mask.astype(bool)
        total_px = int(ref.size)
        ref_px = int(np.count_nonzero(ref))
        eff_mask = valid_mask.astype(bool) & ref
    else:
        total_px = int(valid_mask.size)
        ref_px = total_px
        eff_mask = valid_mask.astype(bool)

    eff_mask = eff_mask & np.isfinite(depth_z_m)
    valid_z = depth_z_m[eff_mask]
    valid_cnt = int(valid_z.size)

    valid_pct_total = 100.0 * float(valid_cnt) / float(max(1, total_px))
    valid_pct_ref = 100.0 * float(valid_cnt) / float(max(1, ref_px))

    if valid_cnt == 0:
        return DepthStats(
            total_pixels=total_px,
            valid_pixels=0,
            valid_pct_total=0.0,
            reference_pixels=ref_px,
            valid_pct_reference=0.0,
            min_m=None,
            p05_m=None,
            p25_m=None,
            median_m=None,
            mean_m=None,
            p75_m=None,
            p95_m=None,
            max_m=None,
            std_m=None,
            euclidean_median_m=None,
            euclidean_mean_m=None,
        )

    pcts = np.percentile(valid_z, [5, 25, 50, 75, 95])

    euc_med: Optional[float] = None
    euc_mean: Optional[float] = None
    if euclidean_distance_m is not None:
        euc_vals = euclidean_distance_m[eff_mask]
        euc_vals = euc_vals[np.isfinite(euc_vals)]
        if euc_vals.size > 0:
            euc_med = float(np.median(euc_vals))
            euc_mean = float(np.mean(euc_vals))

    return DepthStats(
        total_pixels=total_px,
        valid_pixels=valid_cnt,
        valid_pct_total=valid_pct_total,
        reference_pixels=ref_px,
        valid_pct_reference=valid_pct_ref,
        min_m=float(np.min(valid_z)),
        p05_m=float(pcts[0]),
        p25_m=float(pcts[1]),
        median_m=float(pcts[2]),
        mean_m=float(np.mean(valid_z)),
        p75_m=float(pcts[3]),
        p95_m=float(pcts[4]),
        max_m=float(np.max(valid_z)),
        std_m=float(np.std(valid_z)),
        euclidean_median_m=euc_med,
        euclidean_mean_m=euc_mean,
    )


def estimate_depth(
    disparity_result: DisparityResult,
    maps: RectificationMaps,
    config: Optional[DepthConfig] = None,
) -> DepthResult:
    """Estima profundidade métrica ``Z`` (metros) via ``cv2.reprojectImageTo3D``.

    Rejeita valores não finitos, disparidades efetivas não positivas e
    profundidades fora do intervalo físico configurado ``[min_depth_m, max_depth_m]``,
    atribuindo ``np.nan`` às regiões inválidas sem preenchimento artificial.
    """
    cfg = config if config is not None else DepthConfig()
    cfg.validate()

    disp_px = disparity_result.disparity_px
    disp_valid = disparity_result.valid_mask.astype(bool)

    if disp_px.shape != (maps.image_size[1], maps.image_size[0]):
        raise DepthError(
            f"Dimensão do mapa de disparidade ({disp_px.shape[1]}×{disp_px.shape[0]}) "
            f"diverge da resolução da retificação ({maps.image_size[0]}×{maps.image_size[1]})."
        )

    Q = maps.Q.astype(np.float64)
    if Q.shape != (4, 4) or not np.all(np.isfinite(Q)):
        raise DepthError("Matriz Q inválida ou contendo valores não finitos.")

    q32 = float(Q[3, 2])
    q33 = float(Q[3, 3])
    dcx = float(maps.principal_point_delta_x)
    simple_valid = abs(q33) < 1e-6

    if simple_valid:
        formula_desc = (
            f"Z = f*B / d  (f={maps.focal_length_px:.1f} px, "
            f"B={maps.baseline_rect_m:.4f} m, cx1-cx2=0.0 px)"
        )
    else:
        formula_desc = (
            f"Z = f*B / (d - (cx1 - cx2))  (f={maps.focal_length_px:.1f} px, "
            f"B={maps.baseline_rect_m:.4f} m, cx1-cx2={dcx:.1f} px)"
        )

    formula_meta = DepthFormulaMetadata(
        focal_length_px=float(maps.focal_length_px),
        baseline_m=float(maps.baseline_rect_m),
        principal_point_delta_x=dcx,
        q32=q32,
        q33=q33,
        simple_formula_valid=simple_valid,
        formula_description=formula_desc,
    )

    t0 = time.perf_counter()

    # Evita propagação de NaN/Inf dentro do OpenCV antes de mascarar
    finite_disp = disp_valid & np.isfinite(disp_px)
    disp_safe = np.where(finite_disp, disp_px, 0.0).astype(np.float32)

    try:
        pts3d = cv2.reprojectImageTo3D(
            disp_safe, Q, handleMissingValues=False
        ).astype(np.float32)
    except Exception as exc:
        raise DepthError(f"Falha ao executar cv2.reprojectImageTo3D: {exc}") from exc

    # Denominador projetivo W = Q[3,2]*d + Q[3,3] e disparidade efetiva d_eff
    w_denom = q32 * disp_safe.astype(np.float64) + q33
    d_eff = disp_safe.astype(np.float64) - dcx

    all_finite_3d = np.all(np.isfinite(pts3d), axis=2)
    z_raw = pts3d[:, :, 2]

    physical_ok = (
        finite_disp
        & all_finite_3d
        & (w_denom > 1e-6)
        & (d_eff >= float(cfg.min_effective_disparity_px))
        & (z_raw >= float(cfg.min_depth_m))
        & (z_raw <= float(cfg.max_depth_m))
    )

    rejected_non_finite = int(np.count_nonzero(finite_disp & ~all_finite_3d))
    rejected_non_physical = int(np.count_nonzero(finite_disp & all_finite_3d & ~physical_ok))

    # Preserva NaN estritamente fora da máscara válida
    points_3d_m = np.where(physical_ok[:, :, None], pts3d, np.nan).astype(np.float32)
    depth_z_m = points_3d_m[:, :, 2].copy()

    # Distância euclidiana radial r = sqrt(X^2 + Y^2 + Z^2) != Z
    with np.errstate(invalid="ignore"):
        r_raw = np.linalg.norm(points_3d_m, axis=2)
    euclidean_distance_m = np.where(physical_ok, r_raw, np.nan).astype(np.float32)

    compute_time_ms = (time.perf_counter() - t0) * 1000.0

    stats_full = compute_depth_stats(
        depth_z_m=depth_z_m,
        valid_mask=physical_ok,
        euclidean_distance_m=euclidean_distance_m,
        reference_mask=maps.valid_mask_left,
    )

    stats_searchable: Optional[DepthStats] = None
    if disparity_result.searchable_mask_left is not None:
        stats_searchable = compute_depth_stats(
            depth_z_m=depth_z_m,
            valid_mask=physical_ok,
            euclidean_distance_m=euclidean_distance_m,
            reference_mask=disparity_result.searchable_mask_left,
        )

    return DepthResult(
        depth_z_m=depth_z_m,
        euclidean_distance_m=euclidean_distance_m,
        points_3d_m=points_3d_m,
        valid_mask=physical_ok,
        rejected_non_finite_count=rejected_non_finite,
        rejected_non_physical_count=rejected_non_physical,
        config=cfg,
        formula_metadata=formula_meta,
        stats_full=stats_full,
        compute_time_ms=compute_time_ms,
        stats_searchable=stats_searchable,
    )


# ============================================================================
# Visualização com Barra de Cores e Unidades Explícitas
# ============================================================================


def render_depth_visualization(
    depth_z_m: np.ndarray,
    valid_mask: np.ndarray,
    min_depth_m: Optional[float] = None,
    max_depth_m: Optional[float] = None,
    colormap: int = cv2.COLORMAP_TURBO,
    invert_colormap: bool = True,
    include_colorbar: bool = True,
) -> np.ndarray:
    """Gera visualização BGR do mapa de profundidade ``Z`` com escala em metros (m).

    Por padrão ``invert_colormap=True`` mapeia objetos próximos em tons quentes
    (vermelho/laranja) e fundo distante em tons frios (azul), mantendo regiões
    inválidas em cinza-azulado escuro ``(18, 24, 38)`` com legenda explícita.
    """
    h, w = depth_z_m.shape[:2]
    eff_valid = valid_mask.astype(bool) & np.isfinite(depth_z_m)
    valid_vals = depth_z_m[eff_valid]

    if valid_vals.size == 0:
        vis = np.full((h, w, 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(
            vis,
            "Sem profundidades validas",
            (24, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (248, 113, 113),
            2,
            cv2.LINE_AA,
        )
        if include_colorbar:
            bar = _build_colorbar_panel(
                h,
                0.0,
                1.0,
                "Profund. Z",
                "m",
                colormap,
                invert_colormap,
                "Invalido (NaN)",
                decimals=2,
            )
            return np.hstack([vis, bar])
        return vis

    lo = float(min_depth_m) if min_depth_m is not None else float(np.percentile(valid_vals, 2))
    hi = float(max_depth_m) if max_depth_m is not None else float(np.percentile(valid_vals, 98))
    if hi <= lo:
        hi = lo + 0.05

    norm = np.clip((np.where(eff_valid, depth_z_m, lo) - lo) / (hi - lo), 0.0, 1.0)
    if invert_colormap:
        norm = 1.0 - norm
    gray = np.rint(norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(gray, colormap)
    vis[~eff_valid] = (18, 24, 38)

    if include_colorbar:
        bar = _build_colorbar_panel(
            h,
            lo,
            hi,
            "Profund. Z",
            "m",
            colormap,
            invert_colormap,
            "Invalido (NaN)",
            decimals=2,
        )
        return np.hstack([vis, bar])
    return vis
