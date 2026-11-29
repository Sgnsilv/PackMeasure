"""Módulo de cálculo e análise de disparidade estéreo (StereoSGBM) do PackMeasure.

Fornece estimativa da faixa de disparidade a partir da geometria retificada,
configuração validada do ``cv2.StereoSGBM_create``, conversão explícita de ponto
fixo (escala ×16) para disparidade em pixels com preservação do mapa numérico
original, filtragem de regiões inválidas sem preenchimento artificial, avaliação
de consistência esquerda-direita (LRC) e visualização separada com barra de cores.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

from src.capture import PackMeasureError
from src.rectification import RectificationMaps

logger = logging.getLogger(__name__)

# Mapeamento de modos suportados pelo StereoSGBM do OpenCV
SGBM_MODES: Dict[str, int] = {
    "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
    "HH": cv2.STEREO_SGBM_MODE_HH,
    "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "HH4": cv2.STEREO_SGBM_MODE_HH4,
}
_INT_TO_SGBM_MODE: Dict[int, str] = {val: key for key, val in SGBM_MODES.items()}


# ============================================================================
# Exceções Customizadas
# ============================================================================


class DisparityError(PackMeasureError):
    """Exceção base para cálculo e análise de disparidade."""

    pass


class DisparityConfigError(DisparityError):
    """Parâmetros inválidos na configuração do algoritmo StereoSGBM."""

    pass


# ============================================================================
# Modelos de Dados e Configuração
# ============================================================================


@dataclass
class SGBMConfig:
    """Configuração completa e validada para ``cv2.StereoSGBM_create``.

    Attributes:
        min_disparity: Disparidade mínima de busca (pixels inteiros, pode ser negativa).
        num_disparities: Amplitude da janela de busca (positiva e múltipla de 16).
        block_size: Tamanho da janela de correspondência (ímpar em ``[1, 21]``).
        p1: Penalidade de suavidade para variação de 1 pixel (se ``None``, usa ``8*C*bs^2``).
        p2: Penalidade de suavidade para descontinuidades (se ``None``, usa ``32*C*bs^2``).
        disp12_max_diff: Diferença máxima permitida na verificação nativa esquerda-direita
            do OpenCV (``-1`` desabilita).
        uniqueness_ratio: Margem percentual de unicidade do melhor custo (tipicamente 5–15).
        speckle_window_size: Área mínima de regiões conectadas para filtro de ruído (0 desativa).
        speckle_range: Variação máxima de disparidade dentro de um componente conectado.
        pre_filter_cap: Limite de saturação do pré-filtro Sobel-X (em ``[1, 63]``).
        mode: Modo SGBM (``'SGBM_3WAY'``, ``'SGBM'``, ``'HH'``, ``'HH4'`` ou constante int).
        use_grayscale: Se ``True``, converte imagens BGR para cinza (1 canal) antes do SGBM.
        compute_lrc: Se ``True``, executa validação explícita direita-esquerda por flip horizontal.
        apply_lrc_filter: Se ``True`` (e ``compute_lrc=True``), invalida pixels reprovados no LRC.
        lrc_max_diff_px: Tolerância máxima em pixels na verificação LRC explícita.
    """

    min_disparity: int = 80
    num_disparities: int = 448
    block_size: int = 7
    p1: Optional[int] = None
    p2: Optional[int] = None
    disp12_max_diff: int = 2
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    pre_filter_cap: int = 31
    mode: Union[str, int] = "SGBM_3WAY"
    use_grayscale: bool = False
    compute_lrc: bool = False
    apply_lrc_filter: bool = False
    lrc_max_diff_px: float = 1.5

    def resolve_penalties(self, channels: int = 3) -> Tuple[int, int]:
        """Retorna ``(P1, P2)`` resolvidos conforme o número de canais de entrada."""
        bs2 = int(self.block_size) ** 2
        p1_val = int(self.p1) if self.p1 is not None else 8 * int(channels) * bs2
        p2_val = int(self.p2) if self.p2 is not None else 32 * int(channels) * bs2
        return p1_val, p2_val

    def resolve_mode(self) -> Tuple[int, str]:
        """Resolve o modo SGBM para ``(constante_cv2, nome_legivel)``."""
        if isinstance(self.mode, str):
            key = self.mode.strip().upper()
            if key not in SGBM_MODES:
                raise DisparityConfigError(
                    f"Modo SGBM inválido: {self.mode!r}. Opções válidas: {list(SGBM_MODES.keys())}."
                )
            return SGBM_MODES[key], key

        mode_int = int(self.mode)
        if mode_int not in _INT_TO_SGBM_MODE:
            raise DisparityConfigError(
                f"Constante de modo SGBM inválida: {self.mode!r}."
            )
        return mode_int, _INT_TO_SGBM_MODE[mode_int]

    def validate(self, channels: int = 3) -> None:
        """Valida todas as restrições matemáticas e do OpenCV para os parâmetros SGBM."""
        if channels not in (1, 3):
            raise DisparityConfigError(f"Número de canais inválido para SGBM: {channels} (esperado 1 ou 3).")

        if not isinstance(self.min_disparity, (int, np.integer)):
            raise DisparityConfigError(f"minDisparity deve ser inteiro, recebido: {self.min_disparity!r}.")

        if not isinstance(self.num_disparities, (int, np.integer)) or int(self.num_disparities) <= 0:
            raise DisparityConfigError(
                f"numDisparities deve ser inteiro positivo (> 0), recebido: {self.num_disparities!r}."
            )
        if int(self.num_disparities) % 16 != 0:
            raise DisparityConfigError(
                f"numDisparities ({self.num_disparities}) deve ser múltiplo de 16."
            )

        bs = int(self.block_size)
        if bs < 1 or bs > 21 or bs % 2 == 0:
            raise DisparityConfigError(
                f"blockSize ({self.block_size}) deve ser inteiro ímpar entre 1 e 21."
            )

        p1_val, p2_val = self.resolve_penalties(channels)
        if p1_val < 0:
            raise DisparityConfigError(f"P1 ({p1_val}) deve ser >= 0.")
        if p2_val <= p1_val:
            raise DisparityConfigError(f"P2 ({p2_val}) deve ser estritamente maior que P1 ({p1_val}).")

        if int(self.disp12_max_diff) < -1:
            raise DisparityConfigError(f"disp12MaxDiff ({self.disp12_max_diff}) deve ser >= -1.")
        if int(self.uniqueness_ratio) < 0:
            raise DisparityConfigError(f"uniquenessRatio ({self.uniqueness_ratio}) deve ser >= 0.")
        if int(self.speckle_window_size) < 0:
            raise DisparityConfigError(f"speckleWindowSize ({self.speckle_window_size}) deve ser >= 0.")
        if int(self.speckle_range) < 0:
            raise DisparityConfigError(f"speckleRange ({self.speckle_range}) deve ser >= 0.")

        cap = int(self.pre_filter_cap)
        if cap < 1 or cap > 63:
            raise DisparityConfigError(f"preFilterCap ({self.pre_filter_cap}) deve estar no intervalo [1, 63].")

        self.resolve_mode()

        if not np.isfinite(self.lrc_max_diff_px) or float(self.lrc_max_diff_px) <= 0.0:
            raise DisparityConfigError(
                f"lrc_max_diff_px ({self.lrc_max_diff_px}) deve ser finito e > 0."
            )


@dataclass
class DisparityRangeEstimate:
    """Faixa de disparidade estimada a partir da geometria retificada e limites de Z."""

    min_depth_m: float
    max_depth_m: float
    focal_length_px: float
    baseline_m: float
    principal_point_delta_x: float
    raw_d_min_px: float
    raw_d_max_px: float
    min_disparity: int
    num_disparities: int
    effective_z_min_m: Optional[float]
    effective_z_max_m: Optional[float]
    clipped_to_max_range: bool


@dataclass
class LRCValidationResult:
    """Resultado da verificação explícita de consistência esquerda-direita (LRC)."""

    checked_pixels: int
    consistent_pixels: int
    consistent_ratio_pct: float
    median_abs_diff_px: Optional[float]
    p95_abs_diff_px: Optional[float]
    max_diff_threshold_px: float
    consistent_mask: np.ndarray


@dataclass
class DisparityStats:
    """Estatísticas numéricas de um mapa de disparidade sobre uma região ou imagem."""

    total_pixels: int
    valid_pixels: int
    valid_pct_total: float
    reference_pixels: int
    valid_pct_reference: float
    min_px: Optional[float]
    p05_px: Optional[float]
    p25_px: Optional[float]
    median_px: Optional[float]
    mean_px: Optional[float]
    p75_px: Optional[float]
    p95_px: Optional[float]
    max_px: Optional[float]
    std_px: Optional[float]


@dataclass
class DisparityResult:
    """Resultado completo do cálculo de disparidade estéreo."""

    raw_disparity_int16: np.ndarray
    disparity_px: np.ndarray
    valid_mask: np.ndarray
    sgbm_valid_mask: np.ndarray
    config: SGBMConfig
    resolved_p1: int
    resolved_p2: int
    resolved_mode_name: str
    lrc_result: Optional[LRCValidationResult]
    stats_full: DisparityStats
    compute_time_ms: float
    lrc_time_ms: float


# ============================================================================
# Estimativa Geométrica da Faixa de Disparidade
# ============================================================================


def estimate_disparity_range(
    maps: RectificationMaps,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.50,
    max_num_disparities: int = 512,
) -> DisparityRangeEstimate:
    """Calcula ``minDisparity`` e ``numDisparities`` a partir da geometria retificada.

    A relação exata no sistema retificado é:
        ``d(Z) = (f_rect * B_rect / Z) + (c_x1 - c_x2)``
    onde ``c_x1 - c_x2 = 0`` quando ``CALIB_ZERO_DISPARITY`` está ativo, e pode
    assumir valores expressivos (ex.: ``-516,7 px``) quando os centros principais
    não são igualados.

    Args:
        maps: Mapas e matrizes produzidos por ``StereoRectifier``.
        min_depth_m: Profundidade mínima esperada do objeto (metros).
        max_depth_m: Profundidade máxima esperada do cenário (metros).
        max_num_disparities: Teto múltiplo de 16 para evitar buscas excessivas.

    Returns:
        DisparityRangeEstimate: Faixa alinhada a múltiplos de 16 e profundidades efetivas.
    """
    if min_depth_m <= 0 or max_depth_m <= min_depth_m:
        raise DisparityConfigError(
            f"Limites de profundidade inválidos para estimativa de disparidade: "
            f"min_depth_m={min_depth_m}, max_depth_m={max_depth_m}."
        )
    if max_num_disparities < 16 or max_num_disparities % 16 != 0:
        raise DisparityConfigError(
            f"max_num_disparities ({max_num_disparities}) deve ser >= 16 e múltiplo de 16."
        )

    f = float(maps.focal_length_px)
    B = float(maps.baseline_rect_m)
    dcx = float(maps.principal_point_delta_x)
    if f <= 0 or B <= 0:
        raise DisparityError(
            f"Geometria retificada inválida para estimativa de disparidade: f={f}, B={B}."
        )

    raw_d_min = (f * B / float(max_depth_m)) + dcx
    raw_d_max = (f * B / float(min_depth_m)) + dcx

    min_disp = int(np.floor(raw_d_min / 16.0) * 16)
    needed_span = int(np.ceil((raw_d_max - float(min_disp)) / 16.0) * 16)
    needed_span = max(16, needed_span)

    clipped = False
    if needed_span > int(max_num_disparities):
        num_disp = int(max_num_disparities)
        clipped = True
    else:
        num_disp = needed_span

    d_eff_near = float(min_disp + num_disp - 1) - dcx
    d_eff_far = float(min_disp) - dcx
    effective_z_min = float(f * B / d_eff_near) if d_eff_near > 1e-6 else None
    effective_z_max = float(f * B / d_eff_far) if d_eff_far > 1e-6 else None

    return DisparityRangeEstimate(
        min_depth_m=float(min_depth_m),
        max_depth_m=float(max_depth_m),
        focal_length_px=f,
        baseline_m=B,
        principal_point_delta_x=dcx,
        raw_d_min_px=float(raw_d_min),
        raw_d_max_px=float(raw_d_max),
        min_disparity=min_disp,
        num_disparities=num_disp,
        effective_z_min_m=effective_z_min,
        effective_z_max_m=effective_z_max,
        clipped_to_max_range=clipped,
    )


# ============================================================================
# Estatísticas e Cálculo SGBM
# ============================================================================


def compute_disparity_stats(
    disparity_px: np.ndarray,
    valid_mask: np.ndarray,
    reference_mask: Optional[np.ndarray] = None,
) -> DisparityStats:
    """Calcula estatísticas descritivas das disparidades válidas em uma região."""
    if reference_mask is not None:
        ref = reference_mask.astype(bool)
        total_px = int(ref.size)
        ref_px = int(np.count_nonzero(ref))
        eff_mask = valid_mask.astype(bool) & ref
    else:
        total_px = int(valid_mask.size)
        ref_px = total_px
        eff_mask = valid_mask.astype(bool)

    valid_vals = disparity_px[eff_mask]
    valid_vals = valid_vals[np.isfinite(valid_vals)]
    valid_cnt = int(valid_vals.size)

    valid_pct_total = 100.0 * float(valid_cnt) / float(max(1, total_px))
    valid_pct_ref = 100.0 * float(valid_cnt) / float(max(1, ref_px))

    if valid_cnt == 0:
        return DisparityStats(
            total_pixels=total_px,
            valid_pixels=0,
            valid_pct_total=0.0,
            reference_pixels=ref_px,
            valid_pct_reference=0.0,
            min_px=None,
            p05_px=None,
            p25_px=None,
            median_px=None,
            mean_px=None,
            p75_px=None,
            p95_px=None,
            max_px=None,
            std_px=None,
        )

    pcts = np.percentile(valid_vals, [5, 25, 50, 75, 95])
    return DisparityStats(
        total_pixels=total_px,
        valid_pixels=valid_cnt,
        valid_pct_total=valid_pct_total,
        reference_pixels=ref_px,
        valid_pct_reference=valid_pct_ref,
        min_px=float(np.min(valid_vals)),
        p05_px=float(pcts[0]),
        p25_px=float(pcts[1]),
        median_px=float(pcts[2]),
        mean_px=float(np.mean(valid_vals)),
        p75_px=float(pcts[3]),
        p95_px=float(pcts[4]),
        max_px=float(np.max(valid_vals)),
        std_px=float(np.std(valid_vals)),
    )


def _prepare_sgbm_inputs(
    left_rectified: np.ndarray,
    right_rectified: np.ndarray,
    use_grayscale: bool,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Prepara as entradas (BGR ou cinza) e retorna ``(left_in, right_in, channels)``."""
    if left_rectified is None or right_rectified is None:
        raise DisparityError("Imagens retificadas nulas fornecidas para cálculo de disparidade.")
    if left_rectified.size == 0 or right_rectified.size == 0:
        raise DisparityError("Imagens retificadas vazias fornecidas para cálculo de disparidade.")
    if left_rectified.shape[:2] != right_rectified.shape[:2]:
        raise DisparityError(
            f"Dimensões incompatíveis entre imagens retificadas: "
            f"{left_rectified.shape[:2]} vs {right_rectified.shape[:2]}."
        )

    if use_grayscale:
        l_in = (
            cv2.cvtColor(left_rectified, cv2.COLOR_BGR2GRAY)
            if left_rectified.ndim == 3
            else left_rectified
        )
        r_in = (
            cv2.cvtColor(right_rectified, cv2.COLOR_BGR2GRAY)
            if right_rectified.ndim == 3
            else right_rectified
        )
        return l_in, r_in, 1

    l_in = (
        cv2.cvtColor(left_rectified, cv2.COLOR_GRAY2BGR)
        if left_rectified.ndim == 2
        else left_rectified
    )
    r_in = (
        cv2.cvtColor(right_rectified, cv2.COLOR_GRAY2BGR)
        if right_rectified.ndim == 2
        else right_rectified
    )
    if l_in.shape[2] != 3 or r_in.shape[2] != 3:
        raise DisparityError("Imagens coloridas devem possuir 3 canais BGR para o SGBM.")
    return l_in, r_in, 3


def _evaluate_lrc_consistency(
    sgbm: cv2.StereoSGBM,
    left_in: np.ndarray,
    right_in: np.ndarray,
    disp_lr_px: np.ndarray,
    base_valid_mask: np.ndarray,
    min_disparity: int,
    max_diff_px: float,
    valid_mask_right: Optional[np.ndarray] = None,
) -> LRCValidationResult:
    """Avalia consistência esquerda-direita invertendo horizontalmente o par estéreo.

    Com ``I'_L = flip_x(I_R)`` e ``I'_R = flip_x(I_L)``, um par correspondente
    ``(x_L, x_R)`` torna-se ``(x'_L, x'_R) = (W - 1 - x_R, W - 1 - x_L)``, logo:
        ``x'_L - x'_R = x_L - x_R = d``
    preservando exatamente a mesma faixa ``[minDisparity, minDisparity + numDisparities)``
    sem necessidade de dependências extras (como ``ximgproc``).
    """
    h, w = disp_lr_px.shape
    raw_rl_flip = sgbm.compute(cv2.flip(right_in, 1), cv2.flip(left_in, 1))
    valid_rl_flip = raw_rl_flip >= (int(min_disparity) * 16)
    disp_rl = cv2.flip(raw_rl_flip.astype(np.float32) / 16.0, 1)
    valid_rl = cv2.flip(valid_rl_flip.astype(np.uint8), 1) > 0
    if valid_mask_right is not None:
        valid_rl &= valid_mask_right

    xs = np.arange(w, dtype=np.int32)[None, :]
    ys = np.arange(h, dtype=np.int32)[:, None]

    disp_safe = np.where(base_valid_mask, disp_lr_px, 0.0)
    xr = np.rint(xs.astype(np.float32) - disp_safe).astype(np.int32)
    in_bounds = (xr >= 0) & (xr < w)
    xr_clipped = np.clip(xr, 0, w - 1)

    rl_at_xr = disp_rl[ys, xr_clipped]
    rl_valid_at_xr = valid_rl[ys, xr_clipped]

    comparable = base_valid_mask & in_bounds & rl_valid_at_xr
    abs_diff = np.abs(disp_lr_px - rl_at_xr)
    consistent_mask = comparable & (abs_diff <= float(max_diff_px))

    checked_cnt = int(np.count_nonzero(comparable))
    consistent_cnt = int(np.count_nonzero(consistent_mask))
    ratio_pct = 100.0 * float(consistent_cnt) / float(max(1, checked_cnt))

    if checked_cnt > 0:
        comp_diffs = abs_diff[comparable]
        med_diff = float(np.median(comp_diffs))
        p95_diff = float(np.percentile(comp_diffs, 95))
    else:
        med_diff = None
        p95_diff = None

    return LRCValidationResult(
        checked_pixels=checked_cnt,
        consistent_pixels=consistent_cnt,
        consistent_ratio_pct=ratio_pct,
        median_abs_diff_px=med_diff,
        p95_abs_diff_px=p95_diff,
        max_diff_threshold_px=float(max_diff_px),
        consistent_mask=consistent_mask,
    )


def compute_disparity(
    left_rectified: np.ndarray,
    right_rectified: np.ndarray,
    config: Optional[SGBMConfig] = None,
    valid_mask_left: Optional[np.ndarray] = None,
    valid_mask_right: Optional[np.ndarray] = None,
) -> DisparityResult:
    """Calcula o mapa de disparidade via ``cv2.StereoSGBM_create``.

    Preserva o mapa bruto ``int16`` (escala ×16) em ``raw_disparity_int16`` e gera
    ``disparity_px`` em ``float32`` com ``np.nan`` nas regiões inválidas ou sem
    correspondência confiável.
    """
    cfg = config if config is not None else SGBMConfig()
    left_in, right_in, channels = _prepare_sgbm_inputs(
        left_rectified, right_rectified, cfg.use_grayscale
    )
    cfg.validate(channels=channels)

    h, w = left_in.shape[:2]
    if valid_mask_left is not None and valid_mask_left.shape != (h, w):
        raise DisparityError(
            f"valid_mask_left tem shape {valid_mask_left.shape}, esperado {(h, w)}."
        )
    if valid_mask_right is not None and valid_mask_right.shape != (h, w):
        raise DisparityError(
            f"valid_mask_right tem shape {valid_mask_right.shape}, esperado {(h, w)}."
        )

    p1_val, p2_val = cfg.resolve_penalties(channels)
    mode_val, mode_name = cfg.resolve_mode()

    t0 = time.perf_counter()
    try:
        sgbm = cv2.StereoSGBM_create(
            minDisparity=int(cfg.min_disparity),
            numDisparities=int(cfg.num_disparities),
            blockSize=int(cfg.block_size),
            P1=p1_val,
            P2=p2_val,
            disp12MaxDiff=int(cfg.disp12_max_diff),
            preFilterCap=int(cfg.pre_filter_cap),
            uniquenessRatio=int(cfg.uniqueness_ratio),
            speckleWindowSize=int(cfg.speckle_window_size),
            speckleRange=int(cfg.speckle_range),
            mode=mode_val,
        )
        raw_disp16 = sgbm.compute(left_in, right_in)
    except Exception as exc:
        raise DisparityError(f"Falha ao executar StereoSGBM: {exc}") from exc
    compute_time_ms = (time.perf_counter() - t0) * 1000.0

    # No OpenCV, pixels inválidos recebem (minDisparity - 1) * 16 em int16
    sgbm_valid_mask = raw_disp16 >= (int(cfg.min_disparity) * 16)
    disp_float = raw_disp16.astype(np.float32) / 16.0

    valid_mask = sgbm_valid_mask.copy()
    if valid_mask_left is not None:
        valid_mask &= valid_mask_left.astype(bool)

    # Rejeita correspondências cuja projeção x_r = round(x_l - d) caia fora da imagem
    # ou dentro da borda preta inválida da imagem direita retificada
    xs = np.arange(w, dtype=np.int32)[None, :]
    disp_safe = np.where(valid_mask, disp_float, 0.0)
    xr = np.rint(xs.astype(np.float32) - disp_safe).astype(np.int32)
    xr_in_bounds = (xr >= 0) & (xr < w)
    valid_mask &= xr_in_bounds

    if valid_mask_right is not None:
        ys = np.arange(h, dtype=np.int32)[:, None]
        xr_clipped = np.clip(xr, 0, w - 1)
        valid_mask &= valid_mask_right.astype(bool)[ys, xr_clipped]

    lrc_result: Optional[LRCValidationResult] = None
    lrc_time_ms = 0.0
    if cfg.compute_lrc:
        t_lrc0 = time.perf_counter()
        lrc_result = _evaluate_lrc_consistency(
            sgbm=sgbm,
            left_in=left_in,
            right_in=right_in,
            disp_lr_px=disp_float,
            base_valid_mask=valid_mask,
            min_disparity=int(cfg.min_disparity),
            max_diff_px=float(cfg.lrc_max_diff_px),
            valid_mask_right=valid_mask_right,
        )
        lrc_time_ms = (time.perf_counter() - t_lrc0) * 1000.0
        if cfg.apply_lrc_filter:
            valid_mask &= lrc_result.consistent_mask

    disparity_px = np.where(valid_mask, disp_float, np.nan).astype(np.float32)
    stats_full = compute_disparity_stats(
        disparity_px,
        valid_mask,
        reference_mask=valid_mask_left,
    )

    return DisparityResult(
        raw_disparity_int16=raw_disp16,
        disparity_px=disparity_px,
        valid_mask=valid_mask,
        sgbm_valid_mask=sgbm_valid_mask,
        config=cfg,
        resolved_p1=p1_val,
        resolved_p2=p2_val,
        resolved_mode_name=mode_name,
        lrc_result=lrc_result,
        stats_full=stats_full,
        compute_time_ms=compute_time_ms,
        lrc_time_ms=lrc_time_ms,
    )


# ============================================================================
# Visualização Separada do Mapa de Disparidade
# ============================================================================


def _build_colorbar_panel(
    height: int,
    vmin: float,
    vmax: float,
    title: str,
    unit: str,
    colormap: int,
    invert_colormap: bool,
    invalid_label: str,
    decimals: int = 1,
) -> np.ndarray:
    """Constrói painel lateral com barra de cores, unidades e legenda de inválidos."""
    panel_w = 138
    panel = np.full((height, panel_w, 3), (15, 23, 42), dtype=np.uint8)

    # Título
    cv2.putText(
        panel,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )

    bar_top = 44
    bar_bottom = max(bar_top + 60, height - 56)
    bar_h = bar_bottom - bar_top
    bar_x1, bar_x2 = 16, 42

    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    if invert_colormap:
        grad = 255 - grad
    grad_color = cv2.applyColorMap(np.repeat(grad, bar_x2 - bar_x1, axis=1), colormap)
    panel[bar_top:bar_bottom, bar_x1:bar_x2] = grad_color
    cv2.rectangle(panel, (bar_x1, bar_top), (bar_x2, bar_bottom), (148, 163, 184), 1)

    # 5 marcações numéricas de vmax (topo) até vmin (base)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y_tick = int(round(bar_top + frac * (bar_h - 1)))
        val = vmax - frac * (vmax - vmin)
        cv2.line(panel, (bar_x2, y_tick), (bar_x2 + 5, y_tick), (203, 213, 225), 1)
        cv2.putText(
            panel,
            f"{val:.{decimals}f} {unit}",
            (bar_x2 + 9, min(height - 34, y_tick + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    # Legenda explícita de pixels inválidos
    inv_y = height - 28
    cv2.rectangle(panel, (16, inv_y), (32, inv_y + 14), (18, 24, 38), -1)
    cv2.rectangle(panel, (16, inv_y), (32, inv_y + 14), (100, 116, 139), 1)
    cv2.putText(
        panel,
        invalid_label,
        (38, inv_y + 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return panel


def render_disparity_visualization(
    disparity_px: np.ndarray,
    valid_mask: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colormap: int = cv2.COLORMAP_TURBO,
    include_colorbar: bool = True,
) -> np.ndarray:
    """Gera visualização BGR colorida da disparidade sem alterar o mapa numérico.

    Pixels inválidos são mantidos explicitamente em cinza-azulado escuro ``(18, 24, 38)``.
    """
    h, w = disparity_px.shape[:2]
    eff_valid = valid_mask.astype(bool) & np.isfinite(disparity_px)
    valid_vals = disparity_px[eff_valid]

    if valid_vals.size == 0:
        vis = np.full((h, w, 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(
            vis,
            "Sem disparidades validas",
            (24, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (248, 113, 113),
            2,
            cv2.LINE_AA,
        )
        if include_colorbar:
            bar = _build_colorbar_panel(
                h, 0.0, 1.0, "Disparidade", "px", colormap, False, "Invalido", decimals=1
            )
            return np.hstack([vis, bar])
        return vis

    lo = float(vmin) if vmin is not None else float(np.percentile(valid_vals, 2))
    hi = float(vmax) if vmax is not None else float(np.percentile(valid_vals, 98))
    if hi <= lo:
        hi = lo + 1.0

    norm = np.clip((np.where(eff_valid, disparity_px, lo) - lo) / (hi - lo), 0.0, 1.0)
    gray = np.rint(norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(gray, colormap)
    vis[~eff_valid] = (18, 24, 38)

    if include_colorbar:
        bar = _build_colorbar_panel(
            h,
            lo,
            hi,
            "Disparidade",
            "px",
            colormap,
            False,
            "Sem corresp.",
            decimals=0,
        )
        return np.hstack([vis, bar])
    return vis
