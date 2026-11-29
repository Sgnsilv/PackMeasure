"""Módulo clássico de segmentação 2D do objeto em imagens retificadas do PackMeasure.

Implementa três estratégias no sistema de coordenadas da imagem esquerda retificada:
    1. ``background_subtraction`` (principal): subtração de fundo com captura
       estéreo do cenário vazio compatível, limiarização (fixa ou Otsu) e
       operações morfológicas.
    2. ``color_intensity`` (alternativa): segmentação por intensidade/cor (HSV)
       para objetos opacos não pretos sobre mesa preta.
    3. ``manual_roi``: delimitação explícita de região de interesse para
       diagnóstico e recuperação de casos difíceis.

Princípios fundamentais:
    - Separa estritamente a máscara visual do objeto (``visual_mask``) da máscara
      de profundidade válida (``depth_valid_mask``).
    - Nunca preenche artificialmente regiões sem disparidade confiável.
    - Não assume cegamente que a maior componente conexa é sempre o objeto;
      combina área, centralidade, solidez, contraste e penalização de borda,
      sinalizando ambiguidades quando múltiplos candidatos competem.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.capture import PackMeasureError

logger = logging.getLogger(__name__)

SEGMENTATION_STRATEGIES: Tuple[str, ...] = (
    "background_subtraction",
    "color_intensity",
    "manual_roi",
)
COMPONENT_SELECTION_MODES: Tuple[str, ...] = (
    "best_score",
    "largest",
    "most_central",
    "all_valid",
)

BG_COMPAT_CONFIRMED_METADATA = "confirmed_by_metadata"
BG_COMPAT_UNKNOWN_PHYSICAL = "unknown_physical_compatibility"
BG_COMPAT_KNOWN_INCOMPATIBLE = "known_incompatible"


# ============================================================================
# Exceções Customizadas
# ============================================================================


class SegmentationError(PackMeasureError):
    """Exceção base para segmentação 2D do objeto."""

    pass


class SegmentationConfigError(SegmentationError):
    """Parâmetros inválidos na configuração de segmentação."""

    pass


class BackgroundCompatibilityError(SegmentationError):
    """Captura de fundo incompatível com a imagem/retificação atual."""

    pass


# ============================================================================
# Modelos de Dados e Configuração
# ============================================================================


@dataclass
class SegmentationConfig:
    """Parâmetros configuráveis da segmentação clássica 2D."""

    strategy: str = "background_subtraction"
    roi_xywh: Optional[Tuple[int, int, int, int]] = None

    # Subtração de fundo
    blur_ksize: int = 5
    diff_threshold: float = 22.0
    use_otsu: bool = False
    min_otsu_threshold: float = 18.0
    lightness_weight: float = 0.7

    # Segmentação por cor/intensidade (objetos não pretos sobre mesa preta)
    min_hsv_value: int = 60
    min_hsv_saturation: int = 50
    min_value_for_saturated: int = 35

    # Morfologia (aplicada apenas à máscara VISUAL)
    morph_open_ksize: int = 5
    morph_close_ksize: int = 9
    fill_holes: bool = True

    # Seleção de componentes conexos
    min_area_px: int = 500
    max_area_ratio: float = 0.85
    border_margin_px: int = 4
    component_selection: str = "best_score"
    ambiguity_area_ratio: float = 0.35
    ambiguity_score_ratio: float = 0.75

    def validate(self) -> None:
        """Valida opções e faixas numéricas de configuração."""
        if self.strategy not in SEGMENTATION_STRATEGIES:
            raise SegmentationConfigError(
                f"Estratégia de segmentação inválida: {self.strategy!r}. "
                f"Opções válidas: {SEGMENTATION_STRATEGIES}."
            )
        if self.component_selection not in COMPONENT_SELECTION_MODES:
            raise SegmentationConfigError(
                f"Modo de seleção de componente inválido: {self.component_selection!r}. "
                f"Opções válidas: {COMPONENT_SELECTION_MODES}."
            )
        if self.roi_xywh is not None:
            if len(self.roi_xywh) != 4:
                raise SegmentationConfigError(f"roi_xywh deve ter 4 elementos (x,y,w,h): {self.roi_xywh!r}.")
            _, _, rw, rh = self.roi_xywh
            if int(rw) <= 0 or int(rh) <= 0:
                raise SegmentationConfigError(
                    f"Dimensões da ROI devem ser positivas (w>0, h>0), recebido: {self.roi_xywh!r}."
                )
        for kname, kval in [
            ("blur_ksize", self.blur_ksize),
            ("morph_open_ksize", self.morph_open_ksize),
            ("morph_close_ksize", self.morph_close_ksize),
        ]:
            k = int(kval)
            if k < 0 or (k > 0 and k % 2 == 0):
                raise SegmentationConfigError(f"{kname} ({k}) deve ser 0 ou inteiro ímpar positivo.")
        if not np.isfinite(self.diff_threshold) or float(self.diff_threshold) <= 0.0:
            raise SegmentationConfigError("diff_threshold deve ser finito e > 0.")
        if not np.isfinite(self.min_otsu_threshold) or float(self.min_otsu_threshold) <= 0.0:
            raise SegmentationConfigError("min_otsu_threshold deve ser finito e > 0.")
        if not np.isfinite(self.lightness_weight) or not (0.0 <= float(self.lightness_weight) <= 1.0):
            raise SegmentationConfigError("lightness_weight deve estar em [0, 1].")
        if not (0 <= int(self.min_hsv_value) <= 255):
            raise SegmentationConfigError("min_hsv_value deve estar em [0, 255].")
        if not (0 <= int(self.min_hsv_saturation) <= 255):
            raise SegmentationConfigError("min_hsv_saturation deve estar em [0, 255].")
        if not (0 <= int(self.min_value_for_saturated) <= 255):
            raise SegmentationConfigError("min_value_for_saturated deve estar em [0, 255].")
        if int(self.min_area_px) < 1:
            raise SegmentationConfigError("min_area_px deve ser >= 1.")
        if not np.isfinite(self.max_area_ratio) or not (0.0 < float(self.max_area_ratio) <= 1.0):
            raise SegmentationConfigError("max_area_ratio deve estar em (0, 1].")
        if int(self.border_margin_px) < 0:
            raise SegmentationConfigError("border_margin_px deve ser >= 0.")


@dataclass
class BackgroundCompatibilityResult:
    """Resultado da verificação tri-estado de compatibilidade entre fundo vazio e cena atual."""

    compatible: bool
    status: str = BG_COMPAT_UNKNOWN_PHYSICAL
    physical_immobility_verified: bool = False
    current_setup_id: Optional[str] = None
    background_setup_id: Optional[str] = None
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    mean_abs_luma_shift: Optional[float] = None


@dataclass
class ConnectedComponentInfo:
    """Métricas de uma componente conexa candidata à máscara do objeto."""

    label: int
    area_px: int
    bbox_xywh: Tuple[int, int, int, int]
    centroid_xy: Tuple[float, float]
    touches_border: bool
    solidity: float
    centrality_score: float
    contrast_score: float
    composite_score: float
    selected: bool


@dataclass
class SegmentationResult:
    """Resultado da segmentação 2D do objeto com separação visual/profundidade."""

    strategy_used: str
    visual_mask: np.ndarray
    depth_valid_mask: Optional[np.ndarray]
    object_depth_mask: Optional[np.ndarray]
    raw_foreground_mask: np.ndarray
    diff_or_score_map: Optional[np.ndarray]
    roi_xywh: Optional[Tuple[int, int, int, int]]
    components: List[ConnectedComponentInfo]
    selected_component_labels: List[int]
    visual_area_px: int
    valid_image_area_px: int
    visual_area_pct_valid: float
    depth_valid_pixels_in_object: int
    depth_coverage_pct: Optional[float]
    is_ambiguous: bool
    warnings: List[str] = field(default_factory=list)
    background_compatibility: Optional[BackgroundCompatibilityResult] = None
    compute_time_ms: float = 0.0


# ============================================================================
# Validação de Compatibilidade do Fundo Vazio
# ============================================================================


def _to_bgr(image: np.ndarray, name: str) -> np.ndarray:
    if image is None or image.size == 0:
        raise SegmentationError(f"Imagem '{name}' nula ou vazia.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise SegmentationError(f"Imagem '{name}' tem formato inesperado: {image.shape}.")


def validate_background_compatibility(
    current_left_rectified: np.ndarray,
    background_left_rectified: np.ndarray,
    valid_mask_left: Optional[np.ndarray] = None,
    current_cache_key: Optional[str] = None,
    background_cache_key: Optional[str] = None,
    current_setup_id: Optional[str] = None,
    background_setup_id: Optional[str] = None,
    current_calibration_fingerprint: Optional[str] = None,
    background_calibration_fingerprint: Optional[str] = None,
) -> BackgroundCompatibilityResult:
    """Valida se a imagem de fundo vazio é compatível com a captura atual.

    Diferencia explicitamente:
        - ``confirmed_by_metadata``: mesma calibração/retificação e mesmo ``setup_id``
          declarado (ainda assim sem comprovar imobilidade física das câmeras);
        - ``unknown_physical_compatibility``: sem incompatibilidade conhecida, porém
          faltam metadados de sessão física (ex.: capturas offline legadas);
        - ``known_incompatible``: divergência explícita de resolução, retificação,
          calibração ou sessão física (``setup_id``).
    """
    reasons: List[str] = []
    warnings: List[str] = []

    cur_sid = current_setup_id.strip() if isinstance(current_setup_id, str) else current_setup_id
    bg_sid = background_setup_id.strip() if isinstance(background_setup_id, str) else background_setup_id
    if cur_sid == "":
        cur_sid = None
    if bg_sid == "":
        bg_sid = None

    if current_left_rectified is None or current_left_rectified.size == 0:
        reasons.append("Imagem atual esquerda retificada vazia ou nula.")
    if background_left_rectified is None or background_left_rectified.size == 0:
        reasons.append("Imagem de fundo vazio retificada vazia ou nula.")
    if reasons:
        return BackgroundCompatibilityResult(
            compatible=False,
            status=BG_COMPAT_KNOWN_INCOMPATIBLE,
            physical_immobility_verified=False,
            current_setup_id=cur_sid,
            background_setup_id=bg_sid,
            reasons=reasons,
            warnings=warnings,
        )

    if current_left_rectified.shape[:2] != background_left_rectified.shape[:2]:
        reasons.append(
            f"Resolução incompatível entre cena atual ({current_left_rectified.shape[:2]}) "
            f"e fundo vazio ({background_left_rectified.shape[:2]})."
        )

    if (
        current_cache_key is not None
        and background_cache_key is not None
        and current_cache_key != background_cache_key
    ):
        reasons.append(
            "Geometria de retificação distinta entre o fundo vazio e a captura atual "
            "(calibração ou parâmetros de retificação incompatíveis)."
        )

    if (
        current_calibration_fingerprint is not None
        and background_calibration_fingerprint is not None
        and current_calibration_fingerprint != background_calibration_fingerprint
    ):
        reasons.append(
            "Calibração estéreo associada ao fundo vazio diverge da calibração atual."
        )

    if cur_sid is not None and bg_sid is not None and cur_sid != bg_sid:
        reasons.append(
            f"Sessão física do fundo vazio ('{bg_sid}') diverge da sessão atual ('{cur_sid}')."
        )

    if reasons:
        return BackgroundCompatibilityResult(
            compatible=False,
            status=BG_COMPAT_KNOWN_INCOMPATIBLE,
            physical_immobility_verified=False,
            current_setup_id=cur_sid,
            background_setup_id=bg_sid,
            reasons=reasons,
            warnings=warnings,
        )

    cur_gray = cv2.cvtColor(_to_bgr(current_left_rectified, "current"), cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = cv2.cvtColor(_to_bgr(background_left_rectified, "background"), cv2.COLOR_BGR2GRAY).astype(np.float32)

    if valid_mask_left is not None:
        vm = np.asarray(valid_mask_left, dtype=bool)
        if vm.shape != cur_gray.shape:
            reasons.append(
                f"valid_mask_left ({vm.shape}) incompatível com imagem ({cur_gray.shape})."
            )
            return BackgroundCompatibilityResult(
                compatible=False,
                status=BG_COMPAT_KNOWN_INCOMPATIBLE,
                physical_immobility_verified=False,
                current_setup_id=cur_sid,
                background_setup_id=bg_sid,
                reasons=reasons,
                warnings=warnings,
            )
    else:
        vm = np.ones(cur_gray.shape, dtype=bool)

    if np.count_nonzero(vm) == 0:
        reasons.append("Nenhum pixel válido na região retificada para comparar fundo.")
        return BackgroundCompatibilityResult(
            compatible=False,
            status=BG_COMPAT_KNOWN_INCOMPATIBLE,
            physical_immobility_verified=False,
            current_setup_id=cur_sid,
            background_setup_id=bg_sid,
            reasons=reasons,
            warnings=warnings,
        )

    luma_shift = float(abs(np.median(cur_gray[vm]) - np.median(bg_gray[vm])))
    if luma_shift > 25.0:
        warnings.append(
            f"Deslocamento global de luminância elevado entre fundo e cena ({luma_shift:.1f} níveis); "
            "variações de iluminação podem gerar falsos positivos."
        )

    if cur_sid is not None and bg_sid is not None:
        status = BG_COMPAT_CONFIRMED_METADATA
        warnings.append(
            "Compatibilidade do fundo confirmada por metadados de sessão e retificação; "
            "igualdade de chaves não comprova que as câmeras permaneceram fisicamente fixas."
        )
    else:
        status = BG_COMPAT_UNKNOWN_PHYSICAL
        warnings.append(
            "Captura de fundo sem metadados completos de sessão física (compatibilidade física "
            "desconhecida). Igualdade de chaves de retificação não prova câmeras imóveis."
        )

    return BackgroundCompatibilityResult(
        compatible=True,
        status=status,
        physical_immobility_verified=False,
        current_setup_id=cur_sid,
        background_setup_id=bg_sid,
        reasons=[],
        warnings=warnings,
        mean_abs_luma_shift=luma_shift,
    )


# ============================================================================
# Helpers Internos de Pré-processamento, Morfologia e Seleção de Componentes
# ============================================================================


def _build_roi_mask(
    shape: Tuple[int, int],
    roi_xywh: Optional[Tuple[int, int, int, int]],
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    h, w = shape
    if roi_xywh is None:
        return np.ones((h, w), dtype=bool), None

    x, y, rw, rh = (int(v) for v in roi_xywh)
    x0 = max(0, min(w - 1, x))
    y0 = max(0, min(h - 1, y))
    x1 = max(x0 + 1, min(w, x + rw))
    y1 = max(y0 + 1, min(h, y + rh))
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask, (x0, y0, x1 - x0, y1 - y0)


def _apply_morphology(
    binary_mask: np.ndarray,
    active_region: np.ndarray,
    cfg: SegmentationConfig,
) -> np.ndarray:
    """Aplica abertura, fechamento e preenchimento de buracos na máscara VISUAL."""
    work = (binary_mask & active_region).astype(np.uint8) * 255

    if int(cfg.morph_open_ksize) > 0:
        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(cfg.morph_open_ksize), int(cfg.morph_open_ksize))
        )
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, k_open)

    if int(cfg.morph_close_ksize) > 0:
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(cfg.morph_close_ksize), int(cfg.morph_close_ksize))
        )
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k_close)

    if cfg.fill_holes and np.count_nonzero(work) > 0:
        h, w = work.shape
        flood = work.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        # Preenche a partir das bordas da imagem (onde fundo é 0)
        padded = np.pad(flood, pad_width=1, mode="constant", constant_values=0)
        ff2 = np.zeros((h + 4, w + 4), dtype=np.uint8)
        cv2.floodFill(padded, ff2, (0, 0), 255)
        holes = (padded[1:-1, 1:-1] == 0) & (work == 0)
        work[holes] = 255

    return (work > 0) & active_region


def _select_components(
    foreground_mask: np.ndarray,
    score_map: np.ndarray,
    active_region: np.ndarray,
    cfg: SegmentationConfig,
) -> Tuple[np.ndarray, List[ConnectedComponentInfo], List[int], bool, List[str]]:
    """Analisa componentes conexos evitando assumir cegamente a maior região."""
    h, w = foreground_mask.shape
    warnings: List[str] = []
    fg_u8 = (foreground_mask.astype(np.uint8)) * 255
    num_labels, labels_img, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)

    active_area = max(1, int(np.count_nonzero(active_region)))
    max_area_px = int(float(cfg.max_area_ratio) * float(active_area))

    # Centro de referência: centroide da região ativa (ROI ou valid_mask_left)
    ys_act, xs_act = np.nonzero(active_region)
    if len(xs_act) > 0:
        ref_cx = float(np.mean(xs_act))
        ref_cy = float(np.mean(ys_act))
        ref_diag = float(np.hypot(xs_act.max() - xs_act.min() + 1, ys_act.max() - ys_act.min() + 1))
    else:
        ref_cx = 0.5 * float(w)
        ref_cy = 0.5 * float(h)
        ref_diag = float(np.hypot(w, h))
    ref_diag = max(ref_diag, 1.0)

    # Máscara de borda da região ativa (para detectar componentes cortados/espurios na borda)
    margin = int(cfg.border_margin_px)
    if margin > 0:
        k_edge = 2 * margin + 1
        eroded_act = cv2.erode(
            active_region.astype(np.uint8),
            np.ones((k_edge, k_edge), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0
        border_band = active_region & ~eroded_act
    else:
        border_band = np.zeros((h, w), dtype=bool)
        border_band[0, :] = True
        border_band[-1, :] = True
        border_band[:, 0] = True
        border_band[:, -1] = True

    candidates: List[ConnectedComponentInfo] = []
    max_score_val = float(np.max(score_map[active_region])) if np.any(active_region) else 1.0
    max_score_val = max(max_score_val, 1e-6)

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < int(cfg.min_area_px) or area > max_area_px:
            continue

        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])

        comp_mask = labels_img == lbl
        touches_border = bool(np.any(comp_mask & border_band))

        # Solidez geométrica via fecho convexo
        ys_c, xs_c = np.nonzero(comp_mask)
        if len(xs_c) >= 3:
            pts_cnt = np.column_stack([xs_c, ys_c]).astype(np.int32)
            hull = cv2.convexHull(pts_cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = float(min(1.0, float(area) / max(hull_area, 1.0)))
        else:
            solidity = 0.0

        dist_norm = float(np.hypot(cx - ref_cx, cy - ref_cy)) / (0.5 * ref_diag)
        centrality = float(np.clip(1.0 - 0.75 * dist_norm, 0.05, 1.0))

        contrast = float(np.mean(score_map[comp_mask])) / max_score_val
        contrast = float(np.clip(contrast, 0.05, 1.0))

        area_term = float(np.log1p(area) / np.log1p(max(active_area, int(cfg.min_area_px) + 1)))
        border_factor = 0.35 if touches_border else 1.0
        composite = border_factor * (
            0.35 * area_term + 0.30 * centrality + 0.20 * solidity + 0.15 * contrast
        )

        candidates.append(
            ConnectedComponentInfo(
                label=lbl,
                area_px=area,
                bbox_xywh=(bx, by, bw, bh),
                centroid_xy=(cx, cy),
                touches_border=touches_border,
                solidity=solidity,
                centrality_score=centrality,
                contrast_score=contrast,
                composite_score=composite,
                selected=False,
            )
        )

    if not candidates:
        warnings.append(
            f"Nenhuma componente conexa atingiu os critérios (área mínima {cfg.min_area_px} px)."
        )
        return np.zeros((h, w), dtype=bool), [], [], False, warnings

    mode = cfg.component_selection
    selected_labels: List[int] = []

    if mode == "all_valid":
        for comp in candidates:
            comp.selected = True
            selected_labels.append(comp.label)
    else:
        if mode == "largest":
            ranked = sorted(candidates, key=lambda c: c.area_px, reverse=True)
        elif mode == "most_central":
            ranked = sorted(candidates, key=lambda c: (c.centrality_score, not c.touches_border, c.area_px), reverse=True)
        else:  # best_score
            ranked = sorted(candidates, key=lambda c: c.composite_score, reverse=True)

        best = ranked[0]
        best.selected = True
        selected_labels = [best.label]
        candidates = ranked

    # Detecção de ambiguidade entre múltiplos candidatos competitivos
    is_ambiguous = False
    if len(candidates) > 1 and mode != "all_valid":
        best = candidates[0]
        competitors = [
            c
            for c in candidates[1:]
            if (
                c.area_px >= float(cfg.ambiguity_area_ratio) * float(best.area_px)
                and c.composite_score >= float(cfg.ambiguity_score_ratio) * float(best.composite_score)
            )
        ]
        if competitors:
            is_ambiguous = True
            warnings.append(
                f"Segmentação potencialmente ambígua: {len(competitors) + 1} componentes competitivas "
                f"encontradas (selecionada: {best.area_px} px, maior competidora: {competitors[0].area_px} px). "
                "Considere delimitar uma ROI manual."
            )
        if best.touches_border:
            warnings.append(
                "A componente selecionada toca a borda da região válida retificada; "
                "verifique se parte do objeto está recortada ou se há artefato de iluminação."
            )

    final_mask = np.isin(labels_img, selected_labels)
    return final_mask, candidates, selected_labels, is_ambiguous, warnings


# ============================================================================
# Execução Principal da Segmentação
# ============================================================================


def segment_object(
    left_rectified: np.ndarray,
    config: Optional[SegmentationConfig] = None,
    valid_mask_left: Optional[np.ndarray] = None,
    depth_valid_mask: Optional[np.ndarray] = None,
    background_left_rectified: Optional[np.ndarray] = None,
    current_rectification_key: Optional[str] = None,
    background_rectification_key: Optional[str] = None,
    current_setup_id: Optional[str] = None,
    background_setup_id: Optional[str] = None,
    current_calibration_fingerprint: Optional[str] = None,
    background_calibration_fingerprint: Optional[str] = None,
) -> SegmentationResult:
    """Segmenta o objeto na imagem esquerda retificada separando máscara visual e profundidade."""
    cfg = config if config is not None else SegmentationConfig()
    cfg.validate()

    t0 = time.perf_counter()
    bgr = _to_bgr(left_rectified, "left_rectified")
    h, w = bgr.shape[:2]

    if valid_mask_left is not None:
        vm_left = np.asarray(valid_mask_left, dtype=bool)
        if vm_left.shape != (h, w):
            raise SegmentationError(
                f"valid_mask_left tem shape {vm_left.shape}, esperado {(h, w)}."
            )
    else:
        vm_left = np.ones((h, w), dtype=bool)

    depth_mask_copy: Optional[np.ndarray] = None
    if depth_valid_mask is not None:
        dm = np.asarray(depth_valid_mask, dtype=bool)
        if dm.shape != (h, w):
            raise SegmentationError(
                f"depth_valid_mask tem shape {dm.shape}, esperado {(h, w)}."
            )
        depth_mask_copy = dm.copy()

    roi_mask, resolved_roi = _build_roi_mask((h, w), cfg.roi_xywh)
    active_region = vm_left & roi_mask
    if np.count_nonzero(active_region) == 0:
        raise SegmentationError(
            "Interseção entre região retificada válida e ROI está vazia."
        )

    warnings: List[str] = []
    bg_compat: Optional[BackgroundCompatibilityResult] = None
    score_map = np.zeros((h, w), dtype=np.float32)

    if cfg.strategy == "background_subtraction":
        if background_left_rectified is None:
            raise BackgroundCompatibilityError(
                "Estratégia 'background_subtraction' requer uma captura do cenário vazio."
            )
        bg_compat = validate_background_compatibility(
            current_left_rectified=bgr,
            background_left_rectified=background_left_rectified,
            valid_mask_left=vm_left,
            current_cache_key=current_rectification_key,
            background_cache_key=background_rectification_key,
            current_setup_id=current_setup_id,
            background_setup_id=background_setup_id,
            current_calibration_fingerprint=current_calibration_fingerprint,
            background_calibration_fingerprint=background_calibration_fingerprint,
        )
        if not bg_compat.compatible:
            raise BackgroundCompatibilityError(" ; ".join(bg_compat.reasons))
        warnings.extend(bg_compat.warnings)

        bg_bgr = _to_bgr(background_left_rectified, "background_left_rectified")
        if int(cfg.blur_ksize) > 0:
            cur_blur = cv2.GaussianBlur(bgr, (int(cfg.blur_ksize), int(cfg.blur_ksize)), 0)
            bg_blur = cv2.GaussianBlur(bg_bgr, (int(cfg.blur_ksize), int(cfg.blur_ksize)), 0)
        else:
            cur_blur = bgr
            bg_blur = bg_bgr

        cur_lab = cv2.cvtColor(cur_blur, cv2.COLOR_BGR2Lab).astype(np.float32)
        bg_lab = cv2.cvtColor(bg_blur, cv2.COLOR_BGR2Lab).astype(np.float32)
        dl = np.abs(cur_lab[:, :, 0] - bg_lab[:, :, 0]) * float(cfg.lightness_weight)
        da = np.abs(cur_lab[:, :, 1] - bg_lab[:, :, 1])
        db = np.abs(cur_lab[:, :, 2] - bg_lab[:, :, 2])
        diff_lab = np.sqrt(dl * dl + da * da + db * db)

        diff_bgr = np.max(
            np.abs(cur_blur.astype(np.float32) - bg_blur.astype(np.float32)), axis=2
        )
        score_map = np.maximum(diff_lab, 0.75 * diff_bgr).astype(np.float32)

        if cfg.use_otsu:
            vals_u8 = np.clip(score_map[active_region], 0.0, 255.0).astype(np.uint8)
            otsu_thr, _ = cv2.threshold(vals_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            eff_thr = max(float(otsu_thr), float(cfg.min_otsu_threshold))
        else:
            eff_thr = float(cfg.diff_threshold)

        raw_fg = (score_map >= eff_thr) & active_region

    elif cfg.strategy == "color_intensity":
        if int(cfg.blur_ksize) > 0:
            cur_blur = cv2.GaussianBlur(bgr, (int(cfg.blur_ksize), int(cfg.blur_ksize)), 0)
        else:
            cur_blur = bgr
        hsv = cv2.cvtColor(cur_blur, cv2.COLOR_BGR2HSV)
        s_ch = hsv[:, :, 1].astype(np.float32)
        v_ch = hsv[:, :, 2].astype(np.float32)

        bright_fg = v_ch >= float(cfg.min_hsv_value)
        colored_fg = (s_ch >= float(cfg.min_hsv_saturation)) & (
            v_ch >= float(cfg.min_value_for_saturated)
        )
        raw_fg = (bright_fg | colored_fg) & active_region
        score_map = np.maximum(v_ch, 0.85 * s_ch).astype(np.float32)

    else:  # manual_roi
        if resolved_roi is None:
            warnings.append(
                "Estratégia 'manual_roi' executada sem caixa ROI explícita; usando toda a área válida."
            )
        raw_fg = active_region.copy()
        score_map = np.where(active_region, 255.0, 0.0).astype(np.float32)

    if cfg.strategy == "manual_roi":
        visual_mask = raw_fg.copy()
        components = [
            ConnectedComponentInfo(
                label=1,
                area_px=int(np.count_nonzero(visual_mask)),
                bbox_xywh=resolved_roi if resolved_roi is not None else (0, 0, w, h),
                centroid_xy=(
                    float(np.mean(np.nonzero(visual_mask)[1])) if np.any(visual_mask) else 0.5 * w,
                    float(np.mean(np.nonzero(visual_mask)[0])) if np.any(visual_mask) else 0.5 * h,
                ),
                touches_border=False,
                solidity=1.0,
                centrality_score=1.0,
                contrast_score=1.0,
                composite_score=1.0,
                selected=True,
            )
        ]
        selected_labels = [1]
        is_ambiguous = False
    else:
        morphed = _apply_morphology(raw_fg, active_region, cfg)
        visual_mask, components, selected_labels, is_ambiguous, sel_warnings = _select_components(
            foreground_mask=morphed,
            score_map=score_map,
            active_region=active_region,
            cfg=cfg,
        )
        warnings.extend(sel_warnings)

    visual_area_px = int(np.count_nonzero(visual_mask))
    valid_img_area_px = max(1, int(np.count_nonzero(vm_left)))
    visual_area_pct = 100.0 * float(visual_area_px) / float(valid_img_area_px)

    if depth_mask_copy is not None:
        object_depth_mask = visual_mask & depth_mask_copy
        depth_valid_in_obj = int(np.count_nonzero(object_depth_mask))
        depth_coverage_pct = (
            100.0 * float(depth_valid_in_obj) / float(visual_area_px)
            if visual_area_px > 0
            else 0.0
        )
    else:
        object_depth_mask = None
        depth_valid_in_obj = 0
        depth_coverage_pct = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SegmentationResult(
        strategy_used=cfg.strategy,
        visual_mask=visual_mask,
        depth_valid_mask=depth_mask_copy,
        object_depth_mask=object_depth_mask,
        raw_foreground_mask=raw_fg,
        diff_or_score_map=score_map,
        roi_xywh=resolved_roi,
        components=components,
        selected_component_labels=selected_labels,
        visual_area_px=visual_area_px,
        valid_image_area_px=valid_img_area_px,
        visual_area_pct_valid=visual_area_pct,
        depth_valid_pixels_in_object=depth_valid_in_obj,
        depth_coverage_pct=depth_coverage_pct,
        is_ambiguous=is_ambiguous,
        warnings=warnings,
        background_compatibility=bg_compat,
        compute_time_ms=elapsed_ms,
    )


# ============================================================================
# Visualizações 2D de Segmentação e Cobertura
# ============================================================================


def render_segmentation_mask_image(result: SegmentationResult) -> np.ndarray:
    """Renderiza máscara visual selecionada (Teal) vs regiões brutas descartadas."""
    h, w = result.visual_mask.shape
    vis = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)
    discarded = result.raw_foreground_mask & ~result.visual_mask
    vis[discarded] = (71, 85, 105)
    vis[result.visual_mask] = (166, 184, 20)  # Teal BGR (#14B8A6)

    if result.roi_xywh is not None:
        x, y, rw, rh = result.roi_xywh
        cv2.rectangle(vis, (x, y), (x + rw - 1, y + rh - 1), (56, 189, 248), 2)

    cv2.putText(
        vis,
        f"Mascara visual ({result.visual_area_px} px)",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (241, 245, 249),
        2,
        cv2.LINE_AA,
    )
    return vis


def render_segmentation_overlay(
    left_rectified: np.ndarray,
    result: SegmentationResult,
) -> np.ndarray:
    """Sobrepõe a máscara visual selecionada e contornos sobre a imagem retificada."""
    base = _to_bgr(left_rectified, "left_rectified").copy()
    overlay = base.copy()
    overlay[result.visual_mask] = (166, 184, 20)
    blended = cv2.addWeighted(overlay, 0.42, base, 0.58, 0.0)

    mask_u8 = (result.visual_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (166, 184, 20), 2, cv2.LINE_AA)

    for comp in result.components:
        cx, cy = int(round(comp.centroid_xy[0])), int(round(comp.centroid_xy[1]))
        bx, by, bw, bh = comp.bbox_xywh
        if comp.selected:
            cv2.circle(blended, (cx, cy), 5, (248, 189, 56), -1, cv2.LINE_AA)
        else:
            cv2.rectangle(blended, (bx, by), (bx + bw - 1, by + bh - 1), (68, 158, 245), 1)

    if result.roi_xywh is not None:
        x, y, rw, rh = result.roi_xywh
        cv2.rectangle(blended, (x, y), (x + rw - 1, y + rh - 1), (248, 189, 56), 2)

    return blended


def render_visual_vs_depth_mask(result: SegmentationResult) -> np.ndarray:
    """Compara máscara visual vs profundidade válida (evidenciando buracos sem preenchimento)."""
    h, w = result.visual_mask.shape
    vis = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)

    if result.depth_valid_mask is None:
        vis[result.visual_mask] = (166, 184, 20)
        return vis

    bg_depth = (~result.visual_mask) & result.depth_valid_mask
    obj_with_depth = result.visual_mask & result.depth_valid_mask
    obj_no_depth = result.visual_mask & ~result.depth_valid_mask

    vis[bg_depth] = (59, 41, 30)       # Azul-ardósia escuro: profundidade fora do objeto
    vis[obj_with_depth] = (129, 185, 16)  # Verde esmeralda BGR: objeto com Z válido
    vis[obj_no_depth] = (68, 68, 239)     # Vermelho coral BGR: objeto sem Z válido

    cov_txt = (
        f"Cobertura Z no objeto: {result.depth_coverage_pct:.1f}%"
        if result.depth_coverage_pct is not None
        else "Sem mapa de profundidade"
    )
    cv2.rectangle(vis, (8, 8), (470, 56), (9, 14, 23), -1)
    cv2.putText(vis, cov_txt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (241, 245, 249), 1, cv2.LINE_AA)
    cv2.putText(
        vis,
        "Verde: objeto+Z | Vermelho: objeto sem Z | Azul: fundo+Z",
        (16, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )
    return vis
