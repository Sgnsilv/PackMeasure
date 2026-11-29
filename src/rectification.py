"""Módulo de retificação estéreo do PackMeasure.

Fornece cálculo e cache de mapas de retificação epipolar utilizando
``cv2.stereoRectify`` e ``cv2.initUndistortRectifyMap``, remapeamento via
``cv2.remap`` sem redimensionamento silencioso e sem mutação das imagens originais,
identificação explícita de regiões inválidas e métricas de sobreposição e
alinhamento vertical de cantos após a retificação.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.calibration import (
    ChessboardConfig,
    StereoCalibrationResult,
    detect_stereo_corners,
)
from src.capture import PackMeasureError, StereoPair

logger = logging.getLogger(__name__)


# ============================================================================
# Exceções Customizadas
# ============================================================================


class RectificationError(PackMeasureError):
    """Exceção base para operações de retificação estéreo."""

    pass


class ResolutionMismatchError(RectificationError):
    """Resolução incompatível entre imagens ou em relação à calibração."""

    pass


class RectificationConfigError(RectificationError):
    """Parâmetros inválidos de configuração da retificação."""

    pass


# ============================================================================
# Modelos de Dados e Configuração
# ============================================================================


@dataclass
class RectificationConfig:
    """Configuração da retificação epipolar estéreo.

    Attributes:
        alpha: Fator de escala livre da retificação do OpenCV.
            ``0.0`` recorta para manter apenas pixels válidos (pode ampliar ``f_rect``);
            ``1.0`` preserva todos os pixels originais introduzindo bordas inválidas;
            ``-1.0`` delega o ajuste automático ao OpenCV; valores em ``[0.0, 1.0]``
            interpolam entre esses extremos.
        zero_disparity: Se ``True``, aplica ``cv2.CALIB_ZERO_DISPARITY`` para
            alinhar os centros principais retificados (``cx1 == cx2``).
        interpolation: Método de interpolação do ``cv2.remap`` para as imagens.
    """

    alpha: float = 1.0
    zero_disparity: bool = True
    interpolation: int = cv2.INTER_LINEAR

    def validate(self) -> None:
        """Valida os parâmetros de retificação."""
        if not np.isfinite(self.alpha):
            raise RectificationConfigError(
                f"Parâmetro alpha deve ser finito, recebido: {self.alpha!r}."
            )
        alpha_val = float(self.alpha)
        if alpha_val != -1.0 and not (0.0 <= alpha_val <= 1.0):
            raise RectificationConfigError(
                f"Parâmetro alpha inválido ({alpha_val}). Utilize -1.0 ou valor em [0.0, 1.0]."
            )

        valid_interps = {
            cv2.INTER_NEAREST,
            cv2.INTER_LINEAR,
            cv2.INTER_CUBIC,
            cv2.INTER_AREA,
            cv2.INTER_LANCZOS4,
        }
        if self.interpolation not in valid_interps:
            raise RectificationConfigError(
                f"Modo de interpolação não suportado: {self.interpolation!r}."
            )

    @property
    def flags(self) -> int:
        """Retorna as flags inteiras correspondentes para ``cv2.stereoRectify``."""
        return cv2.CALIB_ZERO_DISPARITY if self.zero_disparity else 0


@dataclass
class RectificationMaps:
    """Matrizes de projeção, mapas de remapeamento e máscaras de validade.

    Nota:
        ``valid_overlap_mask_pct`` mede a interseção ``valid_mask_left & valid_mask_right``
        na mesma coordenada ``(x, y)`` (referência em disparidade ``d = 0``), não devendo
        ser usada como restrição para correspondências com disparidade não nula.
    """

    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    roi_left: Tuple[int, int, int, int]
    roi_right: Tuple[int, int, int, int]
    common_roi: Tuple[int, int, int, int]
    map1_left: np.ndarray
    map2_left: np.ndarray
    map1_right: np.ndarray
    map2_right: np.ndarray
    valid_mask_left: np.ndarray
    valid_mask_right: np.ndarray
    image_size: Tuple[int, int]  # (width, height)
    alpha: float
    zero_disparity: bool
    interpolation: int
    focal_length_px: float
    baseline_rect_m: float
    cx_left: float
    cy_left: float
    cx_right: float
    cy_right: float
    principal_point_delta_x: float
    valid_area_left_pct: float
    valid_area_right_pct: float
    valid_overlap_mask_pct: float
    common_roi_area_pct: float
    epipolar_row_overlap_pct: float
    cache_key: str
    compute_time_ms: float


@dataclass
class RectificationResult:
    """Resultado da retificação de um par de imagens estéreo."""

    left_rectified: np.ndarray
    right_rectified: np.ndarray
    valid_mask_left: np.ndarray
    valid_mask_right: np.ndarray
    maps: RectificationMaps
    was_cached: bool
    remap_time_ms: float


@dataclass
class EpipolarAlignmentStats:
    """Estatísticas de alinhamento vertical de cantos correspondentes pós-retificação."""

    num_pairs: int
    total_corners: int
    corners_in_frame_both: int
    in_frame_pct: float
    mean_abs_dy_px: float
    median_abs_dy_px: float
    p95_abs_dy_px: float
    max_abs_dy_px: float
    signed_median_dy_px: float
    disparity_min_px: float
    disparity_median_px: float
    disparity_max_px: float
    per_pair_stats: List[Dict[str, Any]] = field(default_factory=list)


# ============================================================================
# Helpers Internos de Geometria e Máscaras
# ============================================================================


def _compute_common_roi(
    roi_left: Tuple[int, int, int, int],
    roi_right: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """Calcula a interseção retangular (x, y, w, h) entre duas ROIs válidas."""
    x1 = max(int(roi_left[0]), int(roi_right[0]))
    y1 = max(int(roi_left[1]), int(roi_right[1]))
    x2 = min(int(roi_left[0]) + int(roi_left[2]), int(roi_right[0]) + int(roi_right[2]))
    y2 = min(int(roi_left[1]) + int(roi_left[3]), int(roi_right[1]) + int(roi_right[3]))
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    if w == 0 or h == 0:
        return (0, 0, 0, 0)
    return (x1, y1, w, h)


def _compute_valid_mask(
    map1: np.ndarray,
    map2: np.ndarray,
    width: int,
    height: int,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Identifica pixels da imagem retificada com vizinhança totalmente válida.

    Considera o suporte do método de interpolação aplicado no ``cv2.remap`` para
    evitar que pixels próximos à borda incorporem valores da borda artificial
    (``borderValue=0``):
    - ``INTER_NEAREST``: exige apenas que o pixel amostrado caia dentro da imagem.
    - ``INTER_LINEAR`` / ``INTER_AREA``: remapeia máscara 255 com ``INTER_LINEAR``
      e exige ``remapped == 255`` (todos os 4 vizinhos bilineares válidos).
    - ``INTER_CUBIC``: exige suporte 4×4 dentro da imagem (``[1, W-2] × [1, H-2]``).
    - ``INTER_LANCZOS4``: exige suporte 8×8 dentro da imagem (``[3, W-4] × [3, H-4]``).
    """
    if interpolation == cv2.INTER_NEAREST:
        ones = np.full((height, width), 255, dtype=np.uint8)
        remapped = cv2.remap(
            ones,
            map1,
            map2,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return remapped == 255

    if interpolation in (cv2.INTER_LINEAR, cv2.INTER_AREA):
        ones = np.full((height, width), 255, dtype=np.uint8)
        remapped = cv2.remap(
            ones,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return remapped == 255

    finite_maps = np.isfinite(map1) & np.isfinite(map2)
    if interpolation == cv2.INTER_CUBIC:
        return (
            finite_maps
            & (map1 >= 1.0)
            & (map1 <= float(width) - 2.0)
            & (map2 >= 1.0)
            & (map2 <= float(height) - 2.0)
        )

    if interpolation == cv2.INTER_LANCZOS4:
        return (
            finite_maps
            & (map1 >= 3.0)
            & (map1 <= float(width) - 4.0)
            & (map2 >= 3.0)
            & (map2 <= float(height) - 4.0)
        )

    raise RectificationConfigError(
        f"Modo de interpolação não suportado para cálculo de máscara: {interpolation!r}."
    )


# ============================================================================
# Retificador Estéreo com Cache de Mapas
# ============================================================================


class StereoRectifier:
    """Gerencia o cálculo, cache e aplicação de mapas de retificação estéreo."""

    def __init__(self) -> None:
        self._cached_key: Optional[str] = None
        self._cached_maps: Optional[RectificationMaps] = None

    def clear_cache(self) -> None:
        """Limpa os mapas de retificação armazenados em cache."""
        self._cached_key = None
        self._cached_maps = None

    @staticmethod
    def _build_cache_key(
        calibration: StereoCalibrationResult,
        config: RectificationConfig,
    ) -> str:
        """Gera chave determinística SHA-256 para calibração e configuração."""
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
            arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
            hasher.update(str(arr_f64.shape).encode("ascii"))
            hasher.update(arr_f64.tobytes())

        meta = (
            f"{calibration.image_size[0]}x{calibration.image_size[1]}|"
            f"{float(config.alpha):.8f}|{int(config.zero_disparity)}|{int(config.interpolation)}"
        )
        hasher.update(meta.encode("ascii"))
        return hasher.hexdigest()

    @staticmethod
    def validate_images(
        left_image: np.ndarray,
        right_image: np.ndarray,
        expected_size: Tuple[int, int],
    ) -> Tuple[int, int]:
        """Valida integridade e compatibilidade exata de resolução sem redimensionar.

        Args:
            left_image: Imagem da câmera esquerda.
            right_image: Imagem da câmera direita.
            expected_size: Resolução esperada da calibração ``(largura, altura)``.

        Returns:
            Tupla ``(largura, altura)`` validada.

        Raises:
            ResolutionMismatchError: Se houver nulidade, tamanho vazio ou divergência dimensional.
        """
        if left_image is None or right_image is None:
            raise ResolutionMismatchError("Imagem esquerda ou direita nula recebida na retificação.")
        if left_image.size == 0 or right_image.size == 0:
            raise ResolutionMismatchError("Imagem esquerda ou direita vazia (size=0).")

        h_l, w_l = left_image.shape[:2]
        h_r, w_r = right_image.shape[:2]

        if (w_l, h_l) != (w_r, h_r):
            raise ResolutionMismatchError(
                f"Resoluções incompatíveis no par estéreo: esquerda={w_l}×{h_l}, direita={w_r}×{h_r}."
            )

        exp_w, exp_h = int(expected_size[0]), int(expected_size[1])
        if (w_l, h_l) != (exp_w, exp_h):
            raise ResolutionMismatchError(
                f"Resolução das imagens ({w_l}×{h_l}) é incompatível com a resolução da calibração "
                f"({exp_w}×{exp_h}). Redimensionamento silencioso não é permitido."
            )

        return w_l, h_l

    def get_maps(
        self,
        calibration: StereoCalibrationResult,
        config: Optional[RectificationConfig] = None,
    ) -> Tuple[RectificationMaps, bool]:
        """Calcula ou reutiliza os mapas de retificação para uma calibração e configuração.

        Returns:
            Tupla ``(RectificationMaps, was_cached)``.
        """
        cfg = config if config is not None else RectificationConfig()
        cfg.validate()

        if len(calibration.image_size) != 2 or calibration.image_size[0] <= 0 or calibration.image_size[1] <= 0:
            raise RectificationError(f"Resolução de calibração inválida: {calibration.image_size!r}.")

        cache_key = self._build_cache_key(calibration, cfg)
        if self._cached_maps is not None and self._cached_key == cache_key:
            return self._cached_maps, True

        t0 = time.perf_counter()
        width, height = int(calibration.image_size[0]), int(calibration.image_size[1])
        image_size = (width, height)

        K_left = calibration.left_camera.camera_matrix.astype(np.float64)
        D_left = calibration.left_camera.dist_coeffs.astype(np.float64)
        K_right = calibration.right_camera.camera_matrix.astype(np.float64)
        D_right = calibration.right_camera.dist_coeffs.astype(np.float64)
        R = calibration.R.astype(np.float64)
        T = calibration.T.astype(np.float64).reshape(3, 1)

        for mat_name, mat in [
            ("K_left", K_left),
            ("D_left", D_left),
            ("K_right", K_right),
            ("D_right", D_right),
            ("R", R),
            ("T", T),
        ]:
            if not np.all(np.isfinite(mat)):
                raise RectificationError(
                    f"Parâmetro de entrada {mat_name} da calibração contém valores não finitos (NaN ou Inf)."
                )

        try:
            R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
                cameraMatrix1=K_left,
                distCoeffs1=D_left,
                cameraMatrix2=K_right,
                distCoeffs2=D_right,
                imageSize=image_size,
                R=R,
                T=T,
                flags=cfg.flags,
                alpha=float(cfg.alpha),
            )
            map1_left, map2_left = cv2.initUndistortRectifyMap(
                K_left, D_left, R1, P1, image_size, cv2.CV_32FC1
            )
            map1_right, map2_right = cv2.initUndistortRectifyMap(
                K_right, D_right, R2, P2, image_size, cv2.CV_32FC1
            )
        except Exception as exc:
            raise RectificationError(f"Falha ao calcular mapas de retificação: {exc}") from exc

        for mat_name, mat in [
            ("R1", R1),
            ("R2", R2),
            ("P1", P1),
            ("P2", P2),
            ("Q", Q),
            ("map1_left", map1_left),
            ("map2_left", map2_left),
            ("map1_right", map1_right),
            ("map2_right", map2_right),
        ]:
            if not np.all(np.isfinite(mat)):
                raise RectificationError(f"Matriz/mapa retificado {mat_name} contém valores não finitos (NaN ou Inf).")

        # Validação explícita da geometria estéreo horizontal compatível com StereoSGBM
        fx1 = float(P1[0, 0])
        fy1 = float(P1[1, 1])
        fx2 = float(P2[0, 0])
        fy2 = float(P2[1, 1])
        cx_left = float(P1[0, 2])
        cy_left = float(P1[1, 2])
        cx_right = float(P2[0, 2])
        cy_right = float(P2[1, 2])

        for param_name, val in [
            ("P1[0,0] (fx1)", fx1),
            ("P1[1,1] (fy1)", fy1),
            ("P2[0,0] (fx2)", fx2),
            ("P2[1,1] (fy2)", fy2),
            ("P1[0,2] (cx1)", cx_left),
            ("P1[1,2] (cy1)", cy_left),
            ("P2[0,2] (cx2)", cx_right),
            ("P2[1,2] (cy2)", cy_right),
        ]:
            if not np.isfinite(val):
                raise RectificationError(f"Parâmetro geométrico retificado {param_name} não é finito.")

        if fx1 <= 1e-6 or fy1 <= 1e-6 or fx2 <= 1e-6 or fy2 <= 1e-6:
            raise RectificationError(
                f"Distâncias focais retificadas inválidas ou não positivas: "
                f"fx1={fx1:.4f}, fy1={fy1:.4f}, fx2={fx2:.4f}, fy2={fy2:.4f}."
            )

        if abs(fx1 - fx2) > 1e-3 * max(1.0, abs(fx1)) or abs(fy1 - fy2) > 1e-3 * max(1.0, abs(fy1)):
            raise RectificationError(
                f"Matrizes P1 e P2 possuem distâncias focais inconsistentes após retificação: "
                f"(fx1={fx1:.3f}, fy1={fy1:.3f}) vs (fx2={fx2:.3f}, fy2={fy2:.3f})."
            )

        if abs(cy_left - cy_right) > 1e-3:
            raise RectificationError(
                f"Linhas epipolares não estão alinhadas horizontalmente: cy1={cy_left:.4f} px != cy2={cy_right:.4f} px."
            )

        if abs(float(P1[0, 3])) > 1e-6 or abs(float(P1[1, 3])) > 1e-6 or abs(float(P2[2, 3])) > 1e-6:
            raise RectificationError(
                "Matrizes de projeção P1/P2 apresentam componentes de translação espúrios incompatíveis com retificação padrão."
            )

        tx_rect_m = float(P2[0, 3]) / fx2
        ty_rect_m = float(P2[1, 3]) / fy2
        if not (np.isfinite(tx_rect_m) and np.isfinite(ty_rect_m)):
            raise RectificationError("Componentes de translação retificada (Tx, Ty) não são finitos.")

        if abs(ty_rect_m) > 1e-6 or abs(float(P2[1, 3])) > 1e-4:
            raise RectificationError(
                f"Retificação resultou em configuração estéreo vertical/não horizontal "
                f"(P2[1,3]={float(P2[1, 3]):.5f}, Ty_rect={ty_rect_m:.6f} m), "
                "incompatível com o algoritmo StereoSGBM (busca horizontal)."
            )

        # Baseline horizontal com sinal preservado (sem abs()): arranjo esquerdo->direito exige Tx_rect < 0
        baseline_rect_m = float(-tx_rect_m)
        if not np.isfinite(baseline_rect_m):
            raise RectificationError("Baseline horizontal retificada não é finita.")
        if abs(baseline_rect_m) <= 1e-6:
            raise RectificationError(
                f"Baseline horizontal retificada é nula ({baseline_rect_m:.6e} m); "
                "impossível triangular profundidade horizontalmente."
            )
        if baseline_rect_m < 0.0:
            raise RectificationError(
                f"Baseline horizontal retificada negativa (baseline_rect={baseline_rect_m:.5f} m, "
                f"Tx_rect={tx_rect_m:.5f} m). Verifique se as câmeras esquerda e direita estão invertidas "
                "ou se a convenção de T na calibração é incompatível com StereoSGBM."
            )

        q32 = float(Q[3, 2])
        if not np.isfinite(q32) or q32 <= 1e-6:
            raise RectificationError(
                f"Matriz Q incompatível com baseline horizontal positiva: Q[3,2]={q32!r}."
            )
        expected_q32 = 1.0 / baseline_rect_m
        if abs(q32 - expected_q32) > 1e-3 * max(1.0, abs(q32)):
            raise RectificationError(
                f"Inconsistência entre Q[3,2]={q32:.6f} e 1/baseline_rect={expected_q32:.6f}."
            )

        focal_length_px = fx1

        roi_left = tuple(int(v) for v in roi1)
        roi_right = tuple(int(v) for v in roi2)
        common_roi = _compute_common_roi(roi_left, roi_right)  # type: ignore[arg-type]

        valid_mask_left = _compute_valid_mask(
            map1_left, map2_left, width, height, interpolation=cfg.interpolation
        )
        valid_mask_right = _compute_valid_mask(
            map1_right, map2_right, width, height, interpolation=cfg.interpolation
        )

        total_pixels = float(width * height)
        valid_area_left_pct = 100.0 * float(np.count_nonzero(valid_mask_left)) / total_pixels
        valid_area_right_pct = 100.0 * float(np.count_nonzero(valid_mask_right)) / total_pixels
        valid_overlap_mask_pct = (
            100.0 * float(np.count_nonzero(valid_mask_left & valid_mask_right)) / total_pixels
        )
        common_roi_area_pct = 100.0 * float(common_roi[2] * common_roi[3]) / total_pixels

        rows_both_valid = np.any(valid_mask_left, axis=1) & np.any(valid_mask_right, axis=1)
        epipolar_row_overlap_pct = 100.0 * float(np.count_nonzero(rows_both_valid)) / float(height)

        compute_time_ms = (time.perf_counter() - t0) * 1000.0

        maps = RectificationMaps(
            R1=R1,
            R2=R2,
            P1=P1,
            P2=P2,
            Q=Q,
            roi_left=roi_left,  # type: ignore[arg-type]
            roi_right=roi_right,  # type: ignore[arg-type]
            common_roi=common_roi,
            map1_left=map1_left,
            map2_left=map2_left,
            map1_right=map1_right,
            map2_right=map2_right,
            valid_mask_left=valid_mask_left,
            valid_mask_right=valid_mask_right,
            image_size=image_size,
            alpha=float(cfg.alpha),
            zero_disparity=bool(cfg.zero_disparity),
            interpolation=int(cfg.interpolation),
            focal_length_px=focal_length_px,
            baseline_rect_m=baseline_rect_m,
            cx_left=cx_left,
            cy_left=cy_left,
            cx_right=cx_right,
            cy_right=cy_right,
            principal_point_delta_x=cx_left - cx_right,
            valid_area_left_pct=valid_area_left_pct,
            valid_area_right_pct=valid_area_right_pct,
            valid_overlap_mask_pct=valid_overlap_mask_pct,
            common_roi_area_pct=common_roi_area_pct,
            epipolar_row_overlap_pct=epipolar_row_overlap_pct,
            cache_key=cache_key,
            compute_time_ms=compute_time_ms,
        )

        self._cached_key = cache_key
        self._cached_maps = maps
        logger.debug(
            "Mapas de retificação calculados em %.2f ms (alpha=%.2f, zero_disp=%s, f_rect=%.1f px).",
            compute_time_ms,
            cfg.alpha,
            cfg.zero_disparity,
            focal_length_px,
        )
        return maps, False

    def rectify_pair(
        self,
        left_image: np.ndarray,
        right_image: np.ndarray,
        calibration: StereoCalibrationResult,
        config: Optional[RectificationConfig] = None,
    ) -> RectificationResult:
        """Retifica um par estéreo preservando as imagens originais intactas."""
        cfg = config if config is not None else RectificationConfig()
        cfg.validate()
        self.validate_images(left_image, right_image, calibration.image_size)

        maps, was_cached = self.get_maps(calibration, cfg)

        t0 = time.perf_counter()
        left_rect = cv2.remap(
            left_image,
            maps.map1_left,
            maps.map2_left,
            interpolation=cfg.interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        right_rect = cv2.remap(
            right_image,
            maps.map1_right,
            maps.map2_right,
            interpolation=cfg.interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        remap_time_ms = (time.perf_counter() - t0) * 1000.0

        return RectificationResult(
            left_rectified=left_rect,
            right_rectified=right_rect,
            valid_mask_left=maps.valid_mask_left,
            valid_mask_right=maps.valid_mask_right,
            maps=maps,
            was_cached=was_cached,
            remap_time_ms=remap_time_ms,
        )

    def rectify_stereo_pair(
        self,
        pair: StereoPair,
        calibration: StereoCalibrationResult,
        config: Optional[RectificationConfig] = None,
    ) -> RectificationResult:
        """Atalho para retificar diretamente uma instância de ``StereoPair``."""
        return self.rectify_pair(pair.left, pair.right, calibration, config=config)


# ============================================================================
# Visualização e Validação Numérica de Alinhamento Epipolar
# ============================================================================


def create_epipolar_comparison_image(
    left_rectified: np.ndarray,
    right_rectified: np.ndarray,
    line_step_px: int = 40,
    line_color: Tuple[int, int, int] = (180, 220, 20),
    draw_roi: bool = False,
    roi_left: Optional[Tuple[int, int, int, int]] = None,
    roi_right: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Gera imagem lado a lado das imagens retificadas com linhas epipolares horizontais.

    Args:
        left_rectified: Imagem esquerda retificada (BGR ou escala de cinza).
        right_rectified: Imagem direita retificada (BGR ou escala de cinza).
        line_step_px: Espaçamento vertical entre linhas horizontais auxiliares em pixels.
        line_color: Cor BGR das linhas horizontais auxiliares.
        draw_roi: Se True e ROIs fornecidas, desenha as ROIs válidas retificadas.
        roi_left: ROI válida esquerda ``(x, y, w, h)``.
        roi_right: ROI válida direita ``(x, y, w, h)``.

    Returns:
        np.ndarray: Imagem BGR combinada lado a lado.
    """
    if left_rectified.shape[:2] != right_rectified.shape[:2]:
        raise ResolutionMismatchError(
            "Imagens retificadas devem possuir o mesmo tamanho para visualização lado a lado."
        )

    left_bgr = (
        cv2.cvtColor(left_rectified, cv2.COLOR_GRAY2BGR)
        if left_rectified.ndim == 2
        else left_rectified.copy()
    )
    right_bgr = (
        cv2.cvtColor(right_rectified, cv2.COLOR_GRAY2BGR)
        if right_rectified.ndim == 2
        else right_rectified.copy()
    )

    h, w = left_bgr.shape[:2]

    if draw_roi:
        if roi_left is not None and roi_left[2] > 0 and roi_left[3] > 0:
            x, y, rw, rh = roi_left
            cv2.rectangle(left_bgr, (x, y), (x + rw - 1, y + rh - 1), (255, 180, 0), 2)
        if roi_right is not None and roi_right[2] > 0 and roi_right[3] > 0:
            x, y, rw, rh = roi_right
            cv2.rectangle(right_bgr, (x, y), (x + rw - 1, y + rh - 1), (255, 180, 0), 2)

    combined = np.hstack([left_bgr, right_bgr])
    total_w = combined.shape[1]

    # Separador central vertical
    cv2.line(combined, (w, 0), (w, h - 1), (200, 200, 200), 1)

    step = max(10, int(line_step_px))
    for y in range(step // 2, h, step):
        cv2.line(combined, (0, y), (total_w - 1, y), line_color, 1, cv2.LINE_AA)
        cv2.putText(
            combined,
            f"y={y}",
            (8, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            line_color,
            1,
            cv2.LINE_AA,
        )

    # Rótulos discretos no topo
    for label, x_pos in [("Esquerda (Retificada)", 14), ("Direita (Retificada)", w + 14)]:
        cv2.rectangle(combined, (x_pos - 6, 8), (x_pos + 210, 32), (15, 23, 42), -1)
        cv2.putText(
            combined,
            label,
            (x_pos, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

    return combined


def evaluate_chessboard_rectification_alignment(
    corners_left_list: Sequence[np.ndarray],
    corners_right_list: Sequence[np.ndarray],
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    pair_ids: Optional[Sequence[str]] = None,
) -> EpipolarAlignmentStats:
    """Valida numericamente o alinhamento vertical ``|y_left - y_right|`` após retificação.

    Mapeia os cantos detectados nas imagens originais diretamente para o referencial
    retificado via ``cv2.undistortPoints(..., R=R1/R2, P=P1/P2)``, evitando erros de
    quantização da re-detecção sobre imagens já reamostradas.
    """
    if len(corners_left_list) != len(corners_right_list):
        raise RectificationError(
            f"Listas de cantos têm comprimentos distintos: {len(corners_left_list)} vs {len(corners_right_list)}."
        )

    if len(corners_left_list) == 0:
        return EpipolarAlignmentStats(
            num_pairs=0,
            total_corners=0,
            corners_in_frame_both=0,
            in_frame_pct=0.0,
            mean_abs_dy_px=0.0,
            median_abs_dy_px=0.0,
            p95_abs_dy_px=0.0,
            max_abs_dy_px=0.0,
            signed_median_dy_px=0.0,
            disparity_min_px=0.0,
            disparity_median_px=0.0,
            disparity_max_px=0.0,
            per_pair_stats=[],
        )

    w, h = maps.image_size
    K_l = calibration.left_camera.camera_matrix.astype(np.float64)
    D_l = calibration.left_camera.dist_coeffs.astype(np.float64)
    K_r = calibration.right_camera.camera_matrix.astype(np.float64)
    D_r = calibration.right_camera.dist_coeffs.astype(np.float64)

    all_abs_dy: List[float] = []
    all_signed_dy: List[float] = []
    all_disp: List[float] = []
    per_pair_stats: List[Dict[str, Any]] = []
    total_corners = 0
    corners_in_frame_both = 0

    for idx, (cl, cr) in enumerate(zip(corners_left_list, corners_right_list)):
        pid = pair_ids[idx] if pair_ids is not None and idx < len(pair_ids) else f"pair_{idx:03d}"
        pts_l = cl.reshape(-1, 1, 2).astype(np.float64)
        pts_r = cr.reshape(-1, 1, 2).astype(np.float64)

        ul = cv2.undistortPoints(pts_l, K_l, D_l, R=maps.R1, P=maps.P1).reshape(-1, 2)
        ur = cv2.undistortPoints(pts_r, K_r, D_r, R=maps.R2, P=maps.P2).reshape(-1, 2)

        signed_dy = ul[:, 1] - ur[:, 1]
        abs_dy = np.abs(signed_dy)
        disp = ul[:, 0] - ur[:, 0]

        in_l = (ul[:, 0] >= 0.0) & (ul[:, 0] < float(w)) & (ul[:, 1] >= 0.0) & (ul[:, 1] < float(h))
        in_r = (ur[:, 0] >= 0.0) & (ur[:, 0] < float(w)) & (ur[:, 1] >= 0.0) & (ur[:, 1] < float(h))
        in_both = in_l & in_r

        n_pts = len(abs_dy)
        n_in = int(np.count_nonzero(in_both))
        total_corners += n_pts
        corners_in_frame_both += n_in

        all_abs_dy.extend(abs_dy.tolist())
        all_signed_dy.extend(signed_dy.tolist())
        all_disp.extend(disp.tolist())

        per_pair_stats.append({
            "pair_id": pid,
            "num_corners": n_pts,
            "in_frame_both": n_in,
            "mean_abs_dy_px": float(np.mean(abs_dy)),
            "median_abs_dy_px": float(np.median(abs_dy)),
            "p95_abs_dy_px": float(np.percentile(abs_dy, 95)),
            "max_abs_dy_px": float(np.max(abs_dy)),
            "disp_min_px": float(np.min(disp)),
            "disp_max_px": float(np.max(disp)),
        })

    arr_abs = np.asarray(all_abs_dy, dtype=np.float64)
    arr_signed = np.asarray(all_signed_dy, dtype=np.float64)
    arr_disp = np.asarray(all_disp, dtype=np.float64)

    return EpipolarAlignmentStats(
        num_pairs=len(corners_left_list),
        total_corners=total_corners,
        corners_in_frame_both=corners_in_frame_both,
        in_frame_pct=100.0 * float(corners_in_frame_both) / float(max(1, total_corners)),
        mean_abs_dy_px=float(np.mean(arr_abs)),
        median_abs_dy_px=float(np.median(arr_abs)),
        p95_abs_dy_px=float(np.percentile(arr_abs, 95)),
        max_abs_dy_px=float(np.max(arr_abs)),
        signed_median_dy_px=float(np.median(arr_signed)),
        disparity_min_px=float(np.min(arr_disp)),
        disparity_median_px=float(np.median(arr_disp)),
        disparity_max_px=float(np.max(arr_disp)),
        per_pair_stats=per_pair_stats,
    )


def evaluate_pair_chessboard_alignment(
    left_image: np.ndarray,
    right_image: np.ndarray,
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
    chessboard_config: Optional[ChessboardConfig] = None,
    pair_id: str = "",
) -> Optional[EpipolarAlignmentStats]:
    """Detecta tabuleiro em um par individual e avalia o alinhamento pós-retificação."""
    cfg = chessboard_config if chessboard_config is not None else calibration.chessboard_config
    det = detect_stereo_corners(
        left_image,
        right_image,
        config=cfg,
        pair_id=pair_id,
        prefer_sb=True,
        annotate=False,
    )
    if not det.is_valid or det.left.corners is None or det.right.corners is None:
        return None
    return evaluate_chessboard_rectification_alignment(
        [det.left.corners],
        [det.right.corners],
        calibration,
        maps,
        pair_ids=[pair_id or "pair"],
    )
