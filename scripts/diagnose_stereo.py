#!/usr/bin/env python3
"""Script de diagnóstico offline da Issue #3: Retificação, Disparidade e Profundidade.

Permite executar todo o pipeline estéreo offline sem conexão com as câmeras:
1. Selecionar par estéreo local (--pair ou --left/--right) e calibração (.npz).
2. Configurar parâmetros de retificação (alpha, CALIB_ZERO_DISPARITY),
   StereoSGBM e limites físicos de profundidade.
3. Comparar as calibrações Experiment B e Experiment D nos mesmos pares e configurações.
4. Separar estatísticas da imagem inteira, da região retificada válida e da ROI de diagnóstico.
5. Exportar visualizações (retificação com linhas epipolares, disparidade, profundidade Z)
   e resumo estruturado em JSON.
6. Executar a bateria completa de validação da Issue #3 (--run-suite).

Uso:
    python scripts/diagnose_stereo.py --run-suite
    python scripts/diagnose_stereo.py --pair capture_20261128_195053_261 --compare-b-d
    python scripts/diagnose_stereo.py --pair calib_20261128_202719_572 --lrc-check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import (
    ChessboardConfig,
    StereoCalibrationResult,
    compute_epipolar_errors,
    detect_stereo_corners,
    list_saved_calibration_pairs,
)
from src.depth import (
    DepthConfig,
    DepthResult,
    compute_depth_stats,
    estimate_depth,
    render_depth_visualization,
)
from src.disparity import (
    SGBM_MODES,
    DisparityRangeEstimate,
    DisparityResult,
    SGBMConfig,
    compute_disparity,
    compute_disparity_stats,
    estimate_disparity_range,
    render_disparity_visualization,
)
from src.rectification import (
    EpipolarAlignmentStats,
    RectificationConfig,
    RectificationMaps,
    RectificationResult,
    StereoRectifier,
    create_epipolar_comparison_image,
    evaluate_chessboard_rectification_alignment,
    evaluate_pair_chessboard_alignment,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("diagnose_stereo")

DEFAULT_CALIB_B = Path("data/calibration/experiment_B.npz")
DEFAULT_CALIB_D = Path("data/calibration/experiment_D.npz")
DEFAULT_ACTIVE_CALIB = Path("data/calibration/stereo_calibration.npz")
DEFAULT_CAPTURES_DIR = Path("data/captures")
DEFAULT_CALIB_PAIRS_DIR = Path("data/calibration/pairs")


def _fmt_opt(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def parse_arguments() -> argparse.Namespace:
    """Configura argumentos de linha de comando para diagnósticos offline."""
    parser = argparse.ArgumentParser(
        description="Diagnóstico offline de retificação, disparidade e profundidade (PackMeasure).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    grp_io = parser.add_argument_group("Entrada e Saída")
    grp_io.add_argument(
        "--pair",
        type=str,
        default=None,
        help="Identificador do par local (ex: capture_20261128_195053_261 ou calib_20261128_202719_572).",
    )
    grp_io.add_argument("--left", type=str, default=None, help="Caminho explícito da imagem esquerda.")
    grp_io.add_argument("--right", type=str, default=None, help="Caminho explícito da imagem direita.")
    grp_io.add_argument(
        "--calibration",
        "-c",
        type=str,
        default=str(DEFAULT_ACTIVE_CALIB),
        help="Arquivo .npz de calibração estéreo.",
    )
    grp_io.add_argument(
        "--compare-b-d",
        action="store_true",
        help="Executa comparação lado a lado entre experiment_B.npz e experiment_D.npz.",
    )
    grp_io.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="data/diagnostics/issue3",
        help="Diretório local para exportação de imagens e JSON de diagnóstico.",
    )
    grp_io.add_argument(
        "--run-suite",
        action="store_true",
        help="Executa toda a bateria comparativa e exportação de artefatos da Issue #3.",
    )
    grp_io.add_argument(
        "--run-consistent-validation",
        action="store_true",
        help="Reexecuta diagnósticos nos pares consistentes com a calibração, compara máscaras brutas vs conservadoras e valida disparidades negativas/Q.",
    )

    grp_rect = parser.add_argument_group("Retificação Estéreo")
    grp_rect.add_argument("--alpha", type=float, default=1.0, help="Parâmetro alpha do stereoRectify (-1 ou 0..1).")
    grp_rect.add_argument(
        "--no-zero-disparity",
        action="store_true",
        help="Desativa cv2.CALIB_ZERO_DISPARITY (permite cx1 != cx2).",
    )
    grp_rect.add_argument("--line-step", type=int, default=40, help="Espaçamento vertical das linhas epipolares (px).")

    grp_sgbm = parser.add_argument_group("StereoSGBM")
    grp_sgbm.add_argument("--min-disparity", type=int, default=None, help="Disparidade mínima manual (sobrepõe estimativa geométrica).")
    grp_sgbm.add_argument("--num-disparities", type=int, default=None, help="Janela de disparidades múltipla de 16.")
    grp_sgbm.add_argument(
        "--auto-disparity-range",
        action="store_true",
        help="Força estimativa da faixa pela geometria retificada e limites de profundidade.",
    )
    grp_sgbm.add_argument("--range-min-z", type=float, default=0.25, help="Profundidade mínima (m) para estimativa da faixa SGBM.")
    grp_sgbm.add_argument("--range-max-z", type=float, default=1.50, help="Profundidade máxima (m) para estimativa da faixa SGBM.")
    grp_sgbm.add_argument("--max-num-disparities", type=int, default=512, help="Limite máximo de numDisparities na estimativa automática.")
    grp_sgbm.add_argument("--block-size", type=int, default=7, help="Tamanho de bloco SGBM (ímpar, 1..21).")
    grp_sgbm.add_argument("--p1", type=int, default=None, help="Penalidade P1 (padrão: 8*C*bs^2).")
    grp_sgbm.add_argument("--p2", type=int, default=None, help="Penalidade P2 (padrão: 32*C*bs^2).")
    grp_sgbm.add_argument("--disp12-max-diff", type=int, default=2, help="Diferença máxima L-R nativa do OpenCV.")
    grp_sgbm.add_argument("--uniqueness-ratio", type=int, default=10, help="Razão de unicidade SGBM.")
    grp_sgbm.add_argument("--speckle-window-size", type=int, default=100, help="Tamanho mínimo de região conectada.")
    grp_sgbm.add_argument("--speckle-range", type=int, default=2, help="Variação máxima de disparidade em speckle.")
    grp_sgbm.add_argument("--pre-filter-cap", type=int, default=31, help="Saturação do pré-filtro Sobel-X (1..63).")
    grp_sgbm.add_argument(
        "--mode",
        type=str,
        default="SGBM_3WAY",
        choices=list(SGBM_MODES.keys()),
        help="Modo de agregação do StereoSGBM.",
    )
    grp_sgbm.add_argument("--grayscale", action="store_true", help="Converte imagens para escala de cinza antes do SGBM.")
    grp_sgbm.add_argument(
        "--no-conservative-masks",
        action="store_true",
        help="Desativa erosão conservadora da vizinhança SGBM nas bordas retificadas.",
    )
    grp_sgbm.add_argument("--lrc-check", action="store_true", help="Avalia consistência esquerda-direita explícita (flip).")
    grp_sgbm.add_argument("--lrc-filter", action="store_true", help="Filtra pixels inconsistentes no LRC explícito.")
    grp_sgbm.add_argument("--lrc-threshold", type=float, default=1.5, help="Tolerância LRC em pixels.")

    grp_depth = parser.add_argument_group("Profundidade e ROI")
    grp_depth.add_argument("--min-depth", type=float, default=0.15, help="Profundidade mínima física válida (m).")
    grp_depth.add_argument("--max-depth", type=float, default=2.00, help="Profundidade máxima física válida (m).")
    grp_depth.add_argument(
        "--roi",
        type=str,
        default=None,
        help="ROI na imagem retificada no formato x,y,w,h para diagnóstico separado.",
    )

    return parser.parse_args()


def resolve_pair_paths(pair_id: Optional[str], left: Optional[str], right: Optional[str]) -> Tuple[str, Path, Path]:
    """Localiza o par estéreo em disco a partir de ``--pair`` ou ``--left``/``--right``."""
    if left and right:
        lp, rp = Path(left), Path(right)
        if not lp.exists() or not rp.exists():
            raise FileNotFoundError(f"Imagens não encontradas: {lp}, {rp}")
        pid = pair_id or lp.stem.replace("_left", "")
        return pid, lp, rp

    if not pair_id:
        raise ValueError("Informe --pair <id>, --left/--right ou --run-suite.")

    candidates = [
        (DEFAULT_CAPTURES_DIR / f"{pair_id}_left.png", DEFAULT_CAPTURES_DIR / f"{pair_id}_right.png"),
        (DEFAULT_CALIB_PAIRS_DIR / f"{pair_id}_left.png", DEFAULT_CALIB_PAIRS_DIR / f"{pair_id}_right.png"),
    ]
    for lp, rp in candidates:
        if lp.exists() and rp.exists():
            return pair_id, lp, rp

    raise FileNotFoundError(
        f"Par '{pair_id}' não encontrado em {DEFAULT_CAPTURES_DIR} nem em {DEFAULT_CALIB_PAIRS_DIR}."
    )


def build_rect_roi_from_orig_box(
    box_orig_xywh: Tuple[int, int, int, int],
    calibration: StereoCalibrationResult,
    maps: RectificationMaps,
) -> np.ndarray:
    """Projeta uma caixa retangular da imagem esquerda original para máscara na retificada."""
    x, y, w, h = box_orig_xywh
    pts_orig = np.array(
        [[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]],
        dtype=np.float64,
    )
    pts_rect = cv2.undistortPoints(
        pts_orig,
        calibration.left_camera.camera_matrix.astype(np.float64),
        calibration.left_camera.dist_coeffs.astype(np.float64),
        R=maps.R1,
        P=maps.P1,
    ).reshape(-1, 2)
    poly = np.rint(pts_rect).astype(np.int32)
    mask = np.zeros((maps.image_size[1], maps.image_size[0]), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    return (mask > 0) & maps.valid_mask_left


def parse_roi_mask(roi_str: Optional[str], image_size: Tuple[int, int]) -> Optional[np.ndarray]:
    """Converte string 'x,y,w,h' em máscara booleana (H, W)."""
    if not roi_str:
        return None
    parts = [int(p.strip()) for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI inválida '{roi_str}'. Esperado formato x,y,w,h.")
    x, y, w, h = parts
    img_w, img_h = image_size
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)
    mask = np.zeros((img_h, img_w), dtype=bool)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def run_single_pipeline(
    pair_id: str,
    left_img: np.ndarray,
    right_img: np.ndarray,
    calibration: StereoCalibrationResult,
    calib_label: str,
    rect_cfg: RectificationConfig,
    sgbm_cfg_template: SGBMConfig,
    depth_cfg: DepthConfig,
    use_auto_range: bool,
    range_min_z: float,
    range_max_z: float,
    max_num_disparities: int,
    roi_mask: Optional[np.ndarray] = None,
    roi_label: Optional[str] = None,
    rectifier: Optional[StereoRectifier] = None,
    export_prefix: Optional[Path] = None,
    line_step: int = 40,
) -> Dict[str, Any]:
    """Executa Retificação -> SGBM -> Profundidade e retorna relatório estruturado."""
    rec = rectifier if rectifier is not None else StereoRectifier()
    t_total0 = time.perf_counter()

    rect_res: RectificationResult = rec.rectify_pair(left_img, right_img, calibration, config=rect_cfg)
    maps = rect_res.maps

    range_est: Optional[DisparityRangeEstimate] = None
    sgbm_cfg = SGBMConfig(**asdict(sgbm_cfg_template))
    if use_auto_range:
        range_est = estimate_disparity_range(
            maps,
            min_depth_m=range_min_z,
            max_depth_m=range_max_z,
            max_num_disparities=max_num_disparities,
        )
        sgbm_cfg.min_disparity = range_est.min_disparity
        sgbm_cfg.num_disparities = range_est.num_disparities

    disp_res: DisparityResult = compute_disparity(
        rect_res.left_rectified,
        rect_res.right_rectified,
        config=sgbm_cfg,
        valid_mask_left=rect_res.valid_mask_left,
        valid_mask_right=rect_res.valid_mask_right,
    )

    depth_res: DepthResult = estimate_depth(disp_res, maps, config=depth_cfg)
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    # Se houver tabuleiro detectado no par, avalia alinhamento epipolar + Z nos cantos
    chess_align: Optional[EpipolarAlignmentStats] = None
    board_roi_stats: Optional[Dict[str, Any]] = None
    det = detect_stereo_corners(
        left_img, right_img, config=calibration.chessboard_config, pair_id=pair_id, prefer_sb=True, annotate=False
    )
    if det.is_valid and det.left.corners is not None and det.right.corners is not None:
        chess_align = evaluate_chessboard_rectification_alignment(
            [det.left.corners], [det.right.corners], calibration, maps, pair_ids=[pair_id]
        )
        # Projeta cantos para esquerda retificada e avalia erro de Z do SGBM vs triangulação dos cantos
        ul = cv2.undistortPoints(
            det.left.corners.reshape(-1, 1, 2).astype(np.float64),
            calibration.left_camera.camera_matrix.astype(np.float64),
            calibration.left_camera.dist_coeffs.astype(np.float64),
            R=maps.R1,
            P=maps.P1,
        ).reshape(-1, 2)
        ur = cv2.undistortPoints(
            det.right.corners.reshape(-1, 1, 2).astype(np.float64),
            calibration.right_camera.camera_matrix.astype(np.float64),
            calibration.right_camera.dist_coeffs.astype(np.float64),
            R=maps.R2,
            P=maps.P2,
        ).reshape(-1, 2)
        d_gt = ul[:, 0] - ur[:, 0]
        pts4 = np.stack([ul[:, 0], ul[:, 1], d_gt, np.ones_like(d_gt)], axis=1) @ maps.Q.T
        z_gt = pts4[:, 2] / pts4[:, 3]

        hull = cv2.convexHull(ul.astype(np.float32)).astype(np.int32)
        board_mask = np.zeros((maps.image_size[1], maps.image_size[0]), dtype=np.uint8)
        cv2.fillConvexPoly(board_mask, hull, 255)
        board_bool = (board_mask > 0) & maps.valid_mask_left
        board_disp_stats = compute_disparity_stats(disp_res.disparity_px, disp_res.valid_mask, reference_mask=board_bool)
        board_depth_stats = compute_depth_stats(
            depth_res.depth_z_m, depth_res.valid_mask, depth_res.euclidean_distance_m, reference_mask=board_bool
        )

        corner_errs_d: List[float] = []
        corner_errs_z: List[float] = []
        w_img, h_img = maps.image_size
        for (cx, cy), dg, zg in zip(ul, d_gt, z_gt):
            ix, iy = int(round(cx)), int(round(cy))
            if 0 <= ix < w_img and 0 <= iy < h_img and depth_res.valid_mask[iy, ix]:
                corner_errs_d.append(abs(float(disp_res.disparity_px[iy, ix]) - float(dg)))
                corner_errs_z.append(abs(float(depth_res.depth_z_m[iy, ix]) - float(zg)))

        board_roi_stats = {
            "roi_name": "Polígono do tabuleiro (cantos internos)",
            "board_z_gt_min_m": float(np.min(z_gt)),
            "board_z_gt_max_m": float(np.max(z_gt)),
            "board_z_gt_median_m": float(np.median(z_gt)),
            "disp_stats": asdict(board_disp_stats),
            "depth_stats": asdict(board_depth_stats),
            "corners_matched": len(corner_errs_z),
            "corners_total": len(z_gt),
            "corner_abs_disp_err_median_px": float(np.median(corner_errs_d)) if corner_errs_d else None,
            "corner_abs_z_err_median_m": float(np.median(corner_errs_z)) if corner_errs_z else None,
        }

    # ROI explícita adicional (ex.: caixa de filtros)
    custom_roi_stats: Optional[Dict[str, Any]] = None
    if roi_mask is not None:
        roi_disp = compute_disparity_stats(disp_res.disparity_px, disp_res.valid_mask, reference_mask=roi_mask)
        roi_depth = compute_depth_stats(
            depth_res.depth_z_m, depth_res.valid_mask, depth_res.euclidean_distance_m, reference_mask=roi_mask
        )
        custom_roi_stats = {
            "roi_name": roi_label or "ROI diagnóstica",
            "disp_stats": asdict(roi_disp),
            "depth_stats": asdict(roi_depth),
        }

    # Exportação visual opcional
    artifacts: Dict[str, str] = {}
    if export_prefix is not None:
        export_prefix.parent.mkdir(parents=True, exist_ok=True)
        epipolar_img = create_epipolar_comparison_image(
            rect_res.left_rectified,
            rect_res.right_rectified,
            line_step_px=line_step,
            draw_roi=True,
            roi_left=maps.roi_left,
            roi_right=maps.roi_right,
        )
        disp_vis = render_disparity_visualization(disp_res.disparity_px, disp_res.valid_mask)
        depth_vis = render_depth_visualization(
            depth_res.depth_z_m,
            depth_res.valid_mask,
            min_depth_m=depth_cfg.min_depth_m,
            max_depth_m=depth_cfg.max_depth_m,
        )

        p_epi = Path(f"{export_prefix}_epipolar.png")
        p_disp = Path(f"{export_prefix}_disparity.png")
        p_depth = Path(f"{export_prefix}_depth.png")
        cv2.imwrite(str(p_epi), epipolar_img)
        cv2.imwrite(str(p_disp), disp_vis)
        cv2.imwrite(str(p_depth), depth_vis)
        artifacts = {
            "epipolar_png": str(p_epi),
            "disparity_png": str(p_disp),
            "depth_png": str(p_depth),
        }

    return {
        "pair_id": pair_id,
        "calibration": calib_label,
        "rectification": {
            "alpha": maps.alpha,
            "zero_disparity": maps.zero_disparity,
            "focal_length_px": maps.focal_length_px,
            "baseline_rect_m": maps.baseline_rect_m,
            "cx_left": maps.cx_left,
            "cx_right": maps.cx_right,
            "cy": maps.cy_left,
            "principal_point_delta_x": maps.principal_point_delta_x,
            "roi_left": list(maps.roi_left),
            "roi_right": list(maps.roi_right),
            "common_roi": list(maps.common_roi),
            "valid_area_left_pct": maps.valid_area_left_pct,
            "valid_area_right_pct": maps.valid_area_right_pct,
            "valid_overlap_mask_pct": maps.valid_overlap_mask_pct,
            "common_roi_area_pct": maps.common_roi_area_pct,
            "epipolar_row_overlap_pct": maps.epipolar_row_overlap_pct,
            "map_compute_time_ms": maps.compute_time_ms,
            "remap_time_ms": rect_res.remap_time_ms,
            "maps_reused_from_cache": rect_res.was_cached,
        },
        "chessboard_alignment": asdict(chess_align) if chess_align is not None else None,
        "sgbm_config": {
            **asdict(sgbm_cfg),
            "resolved_p1": disp_res.resolved_p1,
            "resolved_p2": disp_res.resolved_p2,
            "resolved_mode": disp_res.resolved_mode_name,
        },
        "disparity_range_estimate": asdict(range_est) if range_est is not None else None,
        "searchable_area_pct": disp_res.searchable_area_pct,
        "border_margin_px": disp_res.border_margin_px,
        "disparity_full_stats": asdict(disp_res.stats_full),
        "disparity_searchable_stats": asdict(disp_res.stats_searchable) if disp_res.stats_searchable is not None else None,
        "disparity_compute_time_ms": disp_res.compute_time_ms,
        "lrc": {
            "checked_pixels": disp_res.lrc_result.checked_pixels,
            "consistent_pixels": disp_res.lrc_result.consistent_pixels,
            "consistent_ratio_pct": disp_res.lrc_result.consistent_ratio_pct,
            "median_abs_diff_px": disp_res.lrc_result.median_abs_diff_px,
            "p95_abs_diff_px": disp_res.lrc_result.p95_abs_diff_px,
            "lrc_time_ms": disp_res.lrc_time_ms,
        }
        if disp_res.lrc_result is not None
        else None,
        "depth_config": asdict(depth_cfg),
        "depth_formula": asdict(depth_res.formula_metadata),
        "depth_full_stats": asdict(depth_res.stats_full),
        "depth_searchable_stats": asdict(depth_res.stats_searchable) if depth_res.stats_searchable is not None else None,
        "depth_rejected_non_finite": depth_res.rejected_non_finite_count,
        "depth_rejected_non_physical": depth_res.rejected_non_physical_count,
        "depth_compute_time_ms": depth_res.compute_time_ms,
        "board_roi": board_roi_stats,
        "custom_roi": custom_roi_stats,
        "total_pipeline_time_ms": total_ms,
        "artifacts": artifacts,
    }


def print_pipeline_report(report: Dict[str, Any]) -> None:
    """Imprime relatório legível de uma execução completa no terminal."""
    r = report["rectification"]
    ds = report["disparity_full_stats"]
    ds_s = report.get("disparity_searchable_stats")
    zs = report["depth_full_stats"]
    zs_s = report.get("depth_searchable_stats")
    sc = report["sgbm_config"]
    rng = report.get("disparity_range_estimate")

    print("-" * 96)
    print(f"Par: {report['pair_id']} | Calibração: {report['calibration']}")
    print("  [Aviso] Resultados dependem da compatibilidade entre geometria da captura e calibração.")
    print(
        f"  Retificação: alpha={r['alpha']:.2f}, ZERO_DISP={r['zero_disparity']}, "
        f"f_rect={r['focal_length_px']:.1f} px, B={r['baseline_rect_m']:.4f} m, "
        f"dcx={r['principal_point_delta_x']:.1f} px"
    )
    print(
        f"  Regiões: valid_L={r['valid_area_left_pct']:.1f}%, valid_R={r['valid_area_right_pct']:.1f}%, "
        f"sobrep_mesma_coord(d=0)={r['valid_overlap_mask_pct']:.1f}%, "
        f"regiao_pesquisavel(SGBM)={_fmt_opt(report.get('searchable_area_pct'), 1, '%')}, "
        f"common_roi={r['common_roi_area_pct']:.1f}% (margem={report.get('border_margin_px', 0)} px)"
    )
    if rng is not None and rng.get("clipped_to_max_range") and rng.get("clipping_warning"):
        print(f"  [Aviso Faixa] {rng['clipping_warning']}")
    if report["chessboard_alignment"] is not None:
        ca = report["chessboard_alignment"]
        print(
            f"  Alinhamento Tabuleiro |yL-yR|: mean={ca['mean_abs_dy_px']:.3f} px, "
            f"med={ca['median_abs_dy_px']:.3f} px, p95={ca['p95_abs_dy_px']:.3f} px, "
            f"max={ca['max_abs_dy_px']:.3f} px (in_frame={ca['in_frame_pct']:.1f}%)"
        )
    print(
        f"  SGBM: mode={sc['resolved_mode']}, bs={sc['block_size']}, minD={sc['min_disparity']}, "
        f"numD={sc['num_disparities']}, cons_masks={sc.get('use_conservative_masks', True)}, "
        f"P1={sc['resolved_p1']}, P2={sc['resolved_p2']}, uniq={sc['uniqueness_ratio']}, d12={sc['disp12_max_diff']}"
    )
    disp_search_str = f" / pesquisável={ds_s['valid_pct_reference']:.1f}%" if ds_s is not None else ""
    print(
        f"  Disparidade (img / retif_L{'' if not disp_search_str else ' / pesq'}): "
        f"{ds['valid_pct_total']:.1f}% / {ds['valid_pct_reference']:.1f}%{disp_search_str} | "
        f"med={_fmt_opt(ds['median_px'], 1, ' px')} [P05={_fmt_opt(ds['p05_px'], 1)}, P95={_fmt_opt(ds['p95_px'], 1)}]"
    )
    if report["lrc"] is not None:
        lrc = report["lrc"]
        print(
            f"  LRC Explícito: consistentes={lrc['consistent_ratio_pct']:.1f}% "
            f"({lrc['consistent_pixels']}/{lrc['checked_pixels']}), "
            f"med|Δd|={_fmt_opt(lrc['median_abs_diff_px'], 3, ' px')}"
        )
    z_search_str = f" / pesquisável={zs_s['valid_pct_reference']:.1f}%" if zs_s is not None else ""
    print(
        f"  Profundidade Z (img / retif_L{'' if not z_search_str else ' / pesq'}): "
        f"{zs['valid_pct_total']:.1f}% / {zs['valid_pct_reference']:.1f}%{z_search_str} | "
        f"min={_fmt_opt(zs['min_m'], 3, 'm')}, med={_fmt_opt(zs['median_m'], 3, 'm')}, "
        f"P05={_fmt_opt(zs['p05_m'], 3, 'm')}, P95={_fmt_opt(zs['p95_m'], 3, 'm')}, max={_fmt_opt(zs['max_m'], 3, 'm')} | "
        f"dist_eucl_med={_fmt_opt(zs['euclidean_median_m'], 3, 'm')}"
    )
    if report["board_roi"] is not None:
        br = report["board_roi"]
        bds = br["depth_stats"]
        print(
            f"  ROI Tabuleiro: valid={bds['valid_pct_reference']:.1f}% | "
            f"Z_SGBM_med={_fmt_opt(bds['median_m'], 3, 'm')} vs Z_cantos_med={br['board_z_gt_median_m']:.3f}m | "
            f"cantos_matched={br['corners_matched']}/{br['corners_total']}, "
            f"errZ_med={_fmt_opt(br['corner_abs_z_err_median_m'] * 1000.0 if br['corner_abs_z_err_median_m'] is not None else None, 2, ' mm')}"
        )
    if report["custom_roi"] is not None:
        cr = report["custom_roi"]
        cds = cr["depth_stats"]
        cds_d = cr["disp_stats"]
        print(
            f"  {cr['roi_name']}: disp_valid={cds_d['valid_pct_reference']:.1f}% (med={_fmt_opt(cds_d['median_px'], 1, ' px')}) | "
            f"Z_valid={cds['valid_pct_reference']:.1f}% (min={_fmt_opt(cds['min_m'], 3, 'm')}, "
            f"med={_fmt_opt(cds['median_m'], 3, 'm')}, P05={_fmt_opt(cds['p05_m'], 3, 'm')}, P95={_fmt_opt(cds['p95_m'], 3, 'm')})"
        )
    print(
        f"  Tempos (ms): remap={r['remap_time_ms']:.1f} (cache={r['maps_reused_from_cache']}), "
        f"sgbm={report['disparity_compute_time_ms']:.1f}, depth={report['depth_compute_time_ms']:.1f}, "
        f"total={report['total_pipeline_time_ms']:.1f}"
    )


# ============================================================================
# Bateria Completa Offline da Issue #3 (--run-suite)
# ============================================================================


def _collect_common_calib_corners(
    calib_b: StereoCalibrationResult,
    calib_d: StereoCalibrationResult,
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    """Detecta cantos nos pares comuns utilizados nos Experimentos B e D."""
    common_ids = [pid for pid in calib_b.pair_ids if pid in set(calib_d.pair_ids)]
    cfg = calib_b.chessboard_config
    pair_lookup = {item["pair_id"]: item for item in list_saved_calibration_pairs(DEFAULT_CALIB_PAIRS_DIR)}

    pids: List[str] = []
    cl_list: List[np.ndarray] = []
    cr_list: List[np.ndarray] = []
    for pid in common_ids:
        item = pair_lookup.get(pid)
        if item is None:
            continue
        il = cv2.imread(str(item["left_path"]))
        ir = cv2.imread(str(item["right_path"]))
        if il is None or ir is None:
            continue
        res = detect_stereo_corners(il, ir, config=cfg, pair_id=pid, prefer_sb=True, annotate=False)
        if res.is_valid and res.left.corners is not None and res.right.corners is not None:
            pids.append(pid)
            cl_list.append(res.left.corners)
            cr_list.append(res.right.corners)
    return pids, cl_list, cr_list


def _measure_static_bg_shift(
    capture_prefix: Path,
    calib_ref_prefix: Path,
) -> Dict[str, Dict[str, float]]:
    """Mede deslocamento de características estáticas (fundo/cabo/controle remoto) via SIFT."""
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher()
    out: Dict[str, Dict[str, float]] = {}

    for side in ("left", "right"):
        im_cap = cv2.imread(f"{capture_prefix}_{side}.png", cv2.IMREAD_GRAYSCALE)
        im_cal = cv2.imread(f"{calib_ref_prefix}_{side}.png", cv2.IMREAD_GRAYSCALE)
        if im_cap is None or im_cal is None:
            continue
        kp1, des1 = sift.detectAndCompute(im_cap, None)
        kp2, des2 = sift.detectAndCompute(im_cal, None)
        if des1 is None or des2 is None:
            continue
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.7 * n.distance]
        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        # Região superior (parede/cabos) e canto direito (controle remoto RGB)
        mask_bg = (p1[:, 1] < 240) | (p1[:, 0] > 950)
        p1_bg, p2_bg = p1[mask_bg], p2[mask_bg]
        if len(p1_bg) >= 4:
            diff = p2_bg - p1_bg
            out[side] = {
                "bg_matches": int(len(p1_bg)),
                "median_dx_px": float(np.median(diff[:, 0])),
                "median_dy_px": float(np.median(diff[:, 1])),
            }
    return out


def run_issue3_suite(output_dir: Path, args: argparse.Namespace) -> int:
    """Executa bateria completa da Issue #3 e exporta gráficos e JSON."""
    if not DEFAULT_CALIB_B.exists() or not DEFAULT_CALIB_D.exists():
        logger.error("Arquivos experiment_B.npz ou experiment_D.npz não encontrados em data/calibration/.")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    calib_b = StereoCalibrationResult.load(DEFAULT_CALIB_B)
    calib_d = StereoCalibrationResult.load(DEFAULT_CALIB_D)
    rectifier = StereoRectifier()

    print("=" * 96)
    print("PACKMEASURE — SUÍTE DE DIAGNÓSTICO OFFLINE (ISSUE #3)")
    print("=" * 96)

    # 1. Comparação de retificação B vs D nos 24 pares comuns
    print("\n[1/4] VALIDAÇÃO DE RETIFICAÇÃO: EXPERIMENTO B vs D (24 pares comuns de calibração)")
    common_pids, cl_list, cr_list = _collect_common_calib_corners(calib_b, calib_d)
    print(f"Pares comuns detectados: {len(common_pids)}")

    rect_comparison: List[Dict[str, Any]] = []
    rect_configs = [
        RectificationConfig(alpha=0.0, zero_disparity=True),
        RectificationConfig(alpha=0.5, zero_disparity=True),
        RectificationConfig(alpha=1.0, zero_disparity=True),
        RectificationConfig(alpha=-1.0, zero_disparity=True),
        RectificationConfig(alpha=0.5, zero_disparity=False),
        RectificationConfig(alpha=1.0, zero_disparity=False),
    ]

    header = (
        f"{'Calib':<6} | {'alpha':>5} | {'ZERO_D':>6} | {'f_rect':>7} | {'dcx':>6} | "
        f"{'ov_mask':>7} | {'com_roi':>7} | {'in_frm':>6} | "
        f"{'med|dy|':>7} | {'mean|dy|':>8} | {'P95|dy|':>7} | {'max|dy|':>7}"
    )
    print(header)
    print("-" * len(header))

    for rcfg in rect_configs:
        for cal_label, cal_obj in [("Exp_B", calib_b), ("Exp_D", calib_d)]:
            maps, _ = rectifier.get_maps(cal_obj, rcfg)
            align = evaluate_chessboard_rectification_alignment(
                cl_list, cr_list, cal_obj, maps, pair_ids=common_pids
            )
            entry = {
                "calibration": cal_label,
                "alpha": rcfg.alpha,
                "zero_disparity": rcfg.zero_disparity,
                "focal_length_px": maps.focal_length_px,
                "baseline_rect_m": maps.baseline_rect_m,
                "principal_point_delta_x": maps.principal_point_delta_x,
                "valid_area_left_pct": maps.valid_area_left_pct,
                "valid_area_right_pct": maps.valid_area_right_pct,
                "valid_overlap_mask_pct": maps.valid_overlap_mask_pct,
                "common_roi_area_pct": maps.common_roi_area_pct,
                "epipolar_row_overlap_pct": maps.epipolar_row_overlap_pct,
                "in_frame_pct": align.in_frame_pct,
                "mean_abs_dy_px": align.mean_abs_dy_px,
                "median_abs_dy_px": align.median_abs_dy_px,
                "p95_abs_dy_px": align.p95_abs_dy_px,
                "max_abs_dy_px": align.max_abs_dy_px,
            }
            rect_comparison.append(entry)
            print(
                f"{cal_label:<6} | {rcfg.alpha:5.1f} | {str(rcfg.zero_disparity):>6} | "
                f"{maps.focal_length_px:7.1f} | {maps.principal_point_delta_x:6.1f} | "
                f"{maps.valid_overlap_mask_pct:6.1f}% | {maps.common_roi_area_pct:6.1f}% | "
                f"{align.in_frame_pct:5.1f}% | {align.median_abs_dy_px:7.3f} | "
                f"{align.mean_abs_dy_px:8.3f} | {align.p95_abs_dy_px:7.3f} | {align.max_abs_dy_px:7.3f}"
            )

    # 2. Verificação de consistência física das capturas 19:47-19:53 vs sessão 20:27-20:36
    print("\n[2/4] AUDITORIA GEOMÉTRICA: CAPTURAS (19:47–19:53) vs CALIBRAÇÃO (20:27–20:36)")
    cap_board_prefix = DEFAULT_CAPTURES_DIR / "capture_20261128_195349_950"
    cal_ref_prefix = DEFAULT_CALIB_PAIRS_DIR / "calib_20261128_202719_572"
    cap_board_l = cv2.imread(f"{cap_board_prefix}_left.png")
    cap_board_r = cv2.imread(f"{cap_board_prefix}_right.png")
    cap_board_det = detect_stereo_corners(
        cap_board_l, cap_board_r, config=calib_b.chessboard_config, pair_id="cap_board", prefer_sb=True, annotate=False
    )
    session_audit: Dict[str, Any] = {}
    if cap_board_det.is_valid and cap_board_det.left.corners is not None and cap_board_det.right.corners is not None:
        epi_cap, _, epi_cap_stats = compute_epipolar_errors(
            [cap_board_det.left.corners],
            [cap_board_det.right.corners],
            calib_b.F,
            calib_b.left_camera.camera_matrix,
            calib_b.left_camera.dist_coeffs,
            calib_b.right_camera.camera_matrix,
            calib_b.right_camera.dist_coeffs,
        )
        session_audit["capture_board_epipolar_exp_b"] = epi_cap_stats
        print(
            f"  • Tabuleiro 19:53:49 vs Matriz F (Exp B): erro epipolar médio={epi_cap:.3f} px "
            f"(med={epi_cap_stats['median']:.3f} px, max={epi_cap_stats['max']:.3f} px)"
        )
    bg_shift = _measure_static_bg_shift(
        DEFAULT_CAPTURES_DIR / "capture_20261128_195053_261",
        cal_ref_prefix,
    )
    session_audit["coffee_box_vs_calib_bg_shift"] = bg_shift
    for side, info in bg_shift.items():
        print(
            f"  • Deslocamento fundo estático ({side}, caixa 19:50 vs calib 20:27): "
            f"dx={info['median_dx_px']:+.1f} px, dy={info['median_dy_px']:+.1f} px (n={info['bg_matches']})"
        )

    # 3. Pipeline completo (Retificação -> SGBM -> Profundidade) comparando B vs D nos pares locais
    print("\n[3/4] PIPELINE COMPLETO (B vs D) EM PARES REPRESENTATIVOS (alpha=1.0, ZERO_DISPARITY)")
    rec_cfg = RectificationConfig(alpha=1.0, zero_disparity=True)
    depth_cfg = DepthConfig(min_depth_m=args.min_depth, max_depth_m=args.max_depth)
    sgbm_rec = SGBMConfig(
        block_size=7,
        disp12_max_diff=2,
        uniqueness_ratio=10,
        speckle_window_size=100,
        speckle_range=2,
        pre_filter_cap=31,
        mode="SGBM_3WAY",
        compute_lrc=True,
        apply_lrc_filter=False,
        lrc_max_diff_px=1.5,
    )

    suite_targets = [
        ("calib_20261128_202719_572", DEFAULT_CALIB_PAIRS_DIR / "calib_20261128_202719_572", "Par calibrado (tabuleiro)", None),
        ("capture_20261128_195053_261", DEFAULT_CAPTURES_DIR / "capture_20261128_195053_261", "Objeto prioritário: caixa de filtros", (470, 230, 370, 360)),
        ("capture_20261128_195349_950", DEFAULT_CAPTURES_DIR / "capture_20261128_195349_950", "Tabuleiro capturado (19:53)", None),
        ("capture_20261128_195119_911", DEFAULT_CAPTURES_DIR / "capture_20261128_195119_911", "Cenário desafiador: frasco transparente", None),
        ("capture_20261128_194807_920", DEFAULT_CAPTURES_DIR / "capture_20261128_194807_920", "Cenário desafiador: controle preto", None),
    ]

    pipeline_reports: List[Dict[str, Any]] = []
    for pid, prefix, desc, orig_roi_box in suite_targets:
        il = cv2.imread(f"{prefix}_left.png")
        ir = cv2.imread(f"{prefix}_right.png")
        if il is None or ir is None:
            logger.warning("Par ausente na suíte: %s", prefix)
            continue

        print(f"\n>>> Cenário: {desc} ({pid})")
        for cal_label, cal_obj in [("experiment_B", calib_b), ("experiment_D", calib_d)]:
            maps, _ = rectifier.get_maps(cal_obj, rec_cfg)
            roi_mask = (
                build_rect_roi_from_orig_box(orig_roi_box, cal_obj, maps)
                if orig_roi_box is not None
                else None
            )
            rep = run_single_pipeline(
                pair_id=pid,
                left_img=il,
                right_img=ir,
                calibration=cal_obj,
                calib_label=cal_label,
                rect_cfg=rec_cfg,
                sgbm_cfg_template=sgbm_rec,
                depth_cfg=depth_cfg,
                use_auto_range=True,
                range_min_z=args.range_min_z,
                range_max_z=args.range_max_z,
                max_num_disparities=args.max_num_disparities,
                roi_mask=roi_mask,
                roi_label="ROI aproximada da caixa de filtros" if orig_roi_box else None,
                rectifier=rectifier,
                export_prefix=output_dir / f"{pid}_{cal_label}",
                line_step=args.line_step,
            )
            pipeline_reports.append(rep)
            print_pipeline_report(rep)

    # Também exporta comparação alpha=0.5 para referência visual de sobreposição
    cal_ref_l = cv2.imread(f"{cal_ref_prefix}_left.png")
    cal_ref_r = cv2.imread(f"{cal_ref_prefix}_right.png")
    if cal_ref_l is not None and cal_ref_r is not None:
        rep_a05 = run_single_pipeline(
            pair_id="calib_20261128_202719_572_alpha05",
            left_img=cal_ref_l,
            right_img=cal_ref_r,
            calibration=calib_b,
            calib_label="experiment_B_alpha05",
            rect_cfg=RectificationConfig(alpha=0.5, zero_disparity=True),
            sgbm_cfg_template=sgbm_rec,
            depth_cfg=depth_cfg,
            use_auto_range=True,
            range_min_z=args.range_min_z,
            range_max_z=args.range_max_z,
            max_num_disparities=640,
            rectifier=rectifier,
            export_prefix=output_dir / "calib_20261128_202719_572_experiment_B_alpha05",
            line_step=args.line_step,
        )
        pipeline_reports.append(rep_a05)

    # 4. Comparação paramétrica do SGBM (blockSize, mode, uniquenessRatio)
    print("\n[4/4] COMPARAÇÃO DE CONFIGURAÇÕES SGBM (calib_20261128_202719_572 e caixa de filtros, Exp B)")
    sgbm_sweep: List[Dict[str, Any]] = []
    sweep_cases = [
        ("bs=5, SGBM_3WAY, uniq=10", 5, "SGBM_3WAY", 10, False),
        ("bs=7, SGBM_3WAY, uniq=8", 7, "SGBM_3WAY", 8, False),
        ("bs=7, SGBM_3WAY, uniq=10 (Rec)", 7, "SGBM_3WAY", 10, False),
        ("bs=7, SGBM_3WAY, uniq=10 + LRC_filter", 7, "SGBM_3WAY", 10, True),
        ("bs=7, SGBM_3WAY, uniq=15", 7, "SGBM_3WAY", 15, False),
        ("bs=7, SGBM, uniq=10", 7, "SGBM", 10, False),
        ("bs=7, HH, uniq=10", 7, "HH", 10, False),
        ("bs=9, SGBM_3WAY, uniq=10", 9, "SGBM_3WAY", 10, False),
    ]

    box_l = cv2.imread(str(DEFAULT_CAPTURES_DIR / "capture_20261128_195053_261_left.png"))
    box_r = cv2.imread(str(DEFAULT_CAPTURES_DIR / "capture_20261128_195053_261_right.png"))
    maps_b, _ = rectifier.get_maps(calib_b, rec_cfg)
    box_roi_b = build_rect_roi_from_orig_box((470, 230, 370, 360), calib_b, maps_b)

    for label_cfg, bs, mode_s, uniq, lrc_flt in sweep_cases:
        cfg_try = SGBMConfig(
            block_size=bs,
            mode=mode_s,
            uniqueness_ratio=uniq,
            disp12_max_diff=2,
            speckle_window_size=100,
            speckle_range=2,
            pre_filter_cap=31,
            compute_lrc=True,
            apply_lrc_filter=lrc_flt,
            lrc_max_diff_px=1.5,
        )
        rep_cal = run_single_pipeline(
            pair_id="calib_20261128_202719_572",
            left_img=cal_ref_l,
            right_img=cal_ref_r,
            calibration=calib_b,
            calib_label="experiment_B",
            rect_cfg=rec_cfg,
            sgbm_cfg_template=cfg_try,
            depth_cfg=depth_cfg,
            use_auto_range=True,
            range_min_z=args.range_min_z,
            range_max_z=args.range_max_z,
            max_num_disparities=args.max_num_disparities,
            rectifier=rectifier,
        )
        rep_box = run_single_pipeline(
            pair_id="capture_20261128_195053_261",
            left_img=box_l,
            right_img=box_r,
            calibration=calib_b,
            calib_label="experiment_B",
            rect_cfg=rec_cfg,
            sgbm_cfg_template=cfg_try,
            depth_cfg=depth_cfg,
            use_auto_range=True,
            range_min_z=args.range_min_z,
            range_max_z=args.range_max_z,
            max_num_disparities=args.max_num_disparities,
            roi_mask=box_roi_b,
            roi_label="ROI caixa",
            rectifier=rectifier,
        )
        cal_br = rep_cal["board_roi"]
        cal_err_mm = (
            cal_br["corner_abs_z_err_median_m"] * 1000.0
            if cal_br and cal_br["corner_abs_z_err_median_m"] is not None
            else None
        )
        row = {
            "config_label": label_cfg,
            "calib_sgbm_ms": rep_cal["disparity_compute_time_ms"],
            "calib_valid_ref_pct": rep_cal["depth_full_stats"]["valid_pct_reference"],
            "calib_board_valid_pct": cal_br["depth_stats"]["valid_pct_reference"] if cal_br else 0.0,
            "calib_corners_matched": cal_br["corners_matched"] if cal_br else 0,
            "calib_corner_err_z_med_mm": cal_err_mm,
            "box_valid_ref_pct": rep_box["depth_full_stats"]["valid_pct_reference"],
            "box_roi_valid_pct": rep_box["custom_roi"]["depth_stats"]["valid_pct_reference"],
            "box_roi_z_med_m": rep_box["custom_roi"]["depth_stats"]["median_m"],
        }
        sgbm_sweep.append(row)
        print(
            f"  {label_cfg:<38} | {row['calib_sgbm_ms']:6.1f} ms | "
            f"cal_ref={row['calib_valid_ref_pct']:4.1f}% | board={row['calib_board_valid_pct']:4.1f}% "
            f"({row['calib_corners_matched']:2d}/54, errZ={_fmt_opt(row['calib_corner_err_z_med_mm'], 2, 'mm')}) | "
            f"box_roi={row['box_roi_valid_pct']:4.1f}% (Zmed={_fmt_opt(row['box_roi_z_med_m'], 3, 'm')})"
        )

    summary_payload = {
        "rectification_comparison_24_pairs": rect_comparison,
        "session_consistency_audit": session_audit,
        "pipeline_reports": pipeline_reports,
        "sgbm_sweep": sgbm_sweep,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumo numérico exportado em: {summary_path}")
    print(f"Artefatos visuais exportados em: {output_dir}")
    return 0


def run_consistent_validation(output_dir: Path, args: argparse.Namespace) -> int:
    """Reexecuta diagnósticos nos pares consistentes com a calibração.

    Inclui:
    1. Validação de retificação B vs D nos 24 pares comuns.
    2. Comparação de cobertura antes (INTER_NEAREST sem erosão) vs depois
       (INTER_LINEAR + máscaras conservadoras de vizinhança SGBM).
    3. Diagnóstico pontual com disparidades negativas (zero_disparity=False) e
       verificação de coerência métrica da matriz Q contra zero_disparity=True.
    """
    if not DEFAULT_CALIB_B.exists() or not DEFAULT_CALIB_D.exists():
        logger.error("Arquivos experiment_B.npz ou experiment_D.npz não encontrados.")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    calib_b = StereoCalibrationResult.load(DEFAULT_CALIB_B)
    calib_d = StereoCalibrationResult.load(DEFAULT_CALIB_D)
    rectifier = StereoRectifier()

    print("=" * 96)
    print("PACKMEASURE — VALIDAÇÃO NOS PARES CONSISTENTES (REVISÃO ISSUE #3)")
    print("=" * 96)
    print("Nota: Pares de objetos capturados antes da calibração (19:47-19:53) não são")
    print("otimizados aqui devido à movimentação física documentada entre sessões.")

    # 1. Alinhamento em 24 pares comuns
    print("\n[1/3] RETIFICAÇÃO NOS 24 PARES COMUNS (B vs D)")
    common_pids, cl_list, cr_list = _collect_common_calib_corners(calib_b, calib_d)
    rect_configs = [
        RectificationConfig(alpha=0.5, zero_disparity=True),
        RectificationConfig(alpha=1.0, zero_disparity=True),
        RectificationConfig(alpha=1.0, zero_disparity=False),
    ]
    rect_summary: List[Dict[str, Any]] = []
    for rcfg in rect_configs:
        for cal_label, cal_obj in [("Exp_B", calib_b), ("Exp_D", calib_d)]:
            maps, _ = rectifier.get_maps(cal_obj, rcfg)
            align = evaluate_chessboard_rectification_alignment(
                cl_list, cr_list, cal_obj, maps, pair_ids=common_pids
            )
            item = {
                "calibration": cal_label,
                "alpha": rcfg.alpha,
                "zero_disparity": rcfg.zero_disparity,
                "focal_length_px": maps.focal_length_px,
                "baseline_rect_m": maps.baseline_rect_m,
                "principal_point_delta_x": maps.principal_point_delta_x,
                "valid_area_left_pct": maps.valid_area_left_pct,
                "valid_overlap_same_xy_pct": maps.valid_overlap_mask_pct,
                "in_frame_pct": align.in_frame_pct,
                "mean_abs_dy_px": align.mean_abs_dy_px,
                "median_abs_dy_px": align.median_abs_dy_px,
                "p95_abs_dy_px": align.p95_abs_dy_px,
                "max_abs_dy_px": align.max_abs_dy_px,
            }
            rect_summary.append(item)
            print(
                f"  {cal_label:<5} a={rcfg.alpha:4.1f} ZD={str(rcfg.zero_disparity):<5} | "
                f"valid_L={maps.valid_area_left_pct:5.1f}% ov(d=0)={maps.valid_overlap_mask_pct:5.1f}% | "
                f"med|dy|={align.median_abs_dy_px:.3f} p95={align.p95_abs_dy_px:.3f} max={align.max_abs_dy_px:.3f} px"
            )

    # 2. Comparação de cobertura antes vs depois + disparidades negativas e coerência Q
    consistent_pairs = [
        "calib_20261128_202719_572",
        "calib_20261128_202801_637",
    ]
    depth_cfg = DepthConfig(min_depth_m=float(args.min_depth), max_depth_m=float(args.max_depth))

    mask_comparison: List[Dict[str, Any]] = []
    negative_disp_checks: List[Dict[str, Any]] = []

    print("\n[2/3] COMPARAÇÃO DE COBERTURA: MÁSCARA BRUTA (ANTES) vs CONSERVADORA (DEPOIS)")
    for pid in consistent_pairs:
        lp = DEFAULT_CALIB_PAIRS_DIR / f"{pid}_left.png"
        rp = DEFAULT_CALIB_PAIRS_DIR / f"{pid}_right.png"
        il = cv2.imread(str(lp))
        ir = cv2.imread(str(rp))
        if il is None or ir is None:
            continue

        for cal_label, cal_obj in [("experiment_B", calib_b), ("experiment_D", calib_d)]:
            # Antes: INTER_NEAREST + sem erosão SGBM
            rcfg_before = RectificationConfig(alpha=1.0, zero_disparity=True, interpolation=cv2.INTER_NEAREST)
            sgbm_before = SGBMConfig(
                block_size=7, disp12_max_diff=2, uniqueness_ratio=10,
                speckle_window_size=100, speckle_range=2, pre_filter_cap=31,
                mode="SGBM_3WAY", use_conservative_masks=False, compute_lrc=False,
            )
            rep_before = run_single_pipeline(
                pid, il, ir, cal_obj, f"{cal_label}_antes",
                rcfg_before, sgbm_before, depth_cfg,
                use_auto_range=True, range_min_z=args.range_min_z, range_max_z=args.range_max_z,
                max_num_disparities=args.max_num_disparities, rectifier=rectifier,
            )

            # Depois: INTER_LINEAR + máscaras conservadoras (bs//2 + 1)
            rcfg_after = RectificationConfig(alpha=1.0, zero_disparity=True, interpolation=cv2.INTER_LINEAR)
            sgbm_after = SGBMConfig(
                block_size=7, disp12_max_diff=2, uniqueness_ratio=10,
                speckle_window_size=100, speckle_range=2, pre_filter_cap=31,
                mode="SGBM_3WAY", use_conservative_masks=True, compute_lrc=True,
            )
            rep_after = run_single_pipeline(
                pid, il, ir, cal_obj, f"{cal_label}_depois",
                rcfg_after, sgbm_after, depth_cfg,
                use_auto_range=True, range_min_z=args.range_min_z, range_max_z=args.range_max_z,
                max_num_disparities=args.max_num_disparities, rectifier=rectifier,
                export_prefix=output_dir / f"{pid}_{cal_label}_conservadora",
            )

            br_b = rep_before["board_roi"]
            br_a = rep_after["board_roi"]
            comp_entry = {
                "pair_id": pid,
                "calibration": cal_label,
                "before_valid_L_pct": rep_before["rectification"]["valid_area_left_pct"],
                "after_valid_L_pct": rep_after["rectification"]["valid_area_left_pct"],
                "before_searchable_pct": rep_before["searchable_area_pct"],
                "after_searchable_pct": rep_after["searchable_area_pct"],
                "before_z_valid_total_pct": rep_before["depth_full_stats"]["valid_pct_total"],
                "after_z_valid_total_pct": rep_after["depth_full_stats"]["valid_pct_total"],
                "before_z_valid_searchable_pct": rep_before["depth_searchable_stats"]["valid_pct_reference"],
                "after_z_valid_searchable_pct": rep_after["depth_searchable_stats"]["valid_pct_reference"],
                "before_board_z_med_m": br_b["depth_stats"]["median_m"] if br_b else None,
                "after_board_z_med_m": br_a["depth_stats"]["median_m"] if br_a else None,
                "before_corner_err_z_mm": br_b["corner_abs_z_err_median_m"] * 1000.0 if (br_b and br_b["corner_abs_z_err_median_m"] is not None) else None,
                "after_corner_err_z_mm": br_a["corner_abs_z_err_median_m"] * 1000.0 if (br_a and br_a["corner_abs_z_err_median_m"] is not None) else None,
            }
            mask_comparison.append(comp_entry)
            print(
                f"  {pid} ({cal_label}) | "
                f"Antes: pesq={comp_entry['before_searchable_pct']:.2f}%, Z_tot={comp_entry['before_z_valid_total_pct']:.2f}%, "
                f"Z/pesq={comp_entry['before_z_valid_searchable_pct']:.2f}%, errZ={_fmt_opt(comp_entry['before_corner_err_z_mm'], 2, 'mm')} | "
                f"Depois: pesq={comp_entry['after_searchable_pct']:.2f}%, Z_tot={comp_entry['after_z_valid_total_pct']:.2f}%, "
                f"Z/pesq={comp_entry['after_z_valid_searchable_pct']:.2f}%, errZ={_fmt_opt(comp_entry['after_corner_err_z_mm'], 2, 'mm')}"
            )

    print("\n[3/3] DIAGNÓSTICO DE DISPARIDADES NEGATIVAS (zero_disparity=False) E COERÊNCIA DA MATRIZ Q")
    for pid in consistent_pairs:
        lp = DEFAULT_CALIB_PAIRS_DIR / f"{pid}_left.png"
        rp = DEFAULT_CALIB_PAIRS_DIR / f"{pid}_right.png"
        il = cv2.imread(str(lp))
        ir = cv2.imread(str(rp))
        if il is None or ir is None:
            continue

        for cal_label, cal_obj in [("experiment_B", calib_b), ("experiment_D", calib_d)]:
            rcfg_pos = RectificationConfig(alpha=1.0, zero_disparity=True)
            rcfg_neg = RectificationConfig(alpha=1.0, zero_disparity=False)
            sgbm_tpl = SGBMConfig(
                block_size=7, disp12_max_diff=2, uniqueness_ratio=10,
                speckle_window_size=100, speckle_range=2, pre_filter_cap=31,
                mode="SGBM_3WAY", use_conservative_masks=True, compute_lrc=True,
            )
            rep_pos = run_single_pipeline(
                pid, il, ir, cal_obj, f"{cal_label}_ZD_True",
                rcfg_pos, sgbm_tpl, depth_cfg,
                use_auto_range=True, range_min_z=args.range_min_z, range_max_z=args.range_max_z,
                max_num_disparities=args.max_num_disparities, rectifier=rectifier,
            )
            rep_neg = run_single_pipeline(
                pid, il, ir, cal_obj, f"{cal_label}_ZD_False_neg_disp",
                rcfg_neg, sgbm_tpl, depth_cfg,
                use_auto_range=True, range_min_z=args.range_min_z, range_max_z=args.range_max_z,
                max_num_disparities=args.max_num_disparities, rectifier=rectifier,
                export_prefix=output_dir / f"{pid}_{cal_label}_neg_disp",
            )
            neg_entry = {
                "pair_id": pid,
                "calibration": cal_label,
                "dcx_px": rep_neg["rectification"]["principal_point_delta_x"],
                "q33": rep_neg["depth_formula"]["q33"],
                "min_disparity": rep_neg["sgbm_config"]["min_disparity"],
                "max_disparity_inclusive": rep_neg["disparity_range_estimate"]["max_disparity_inclusive"],
                "disp_p05_px": rep_neg["disparity_full_stats"]["p05_px"],
                "disp_median_px": rep_neg["disparity_full_stats"]["median_px"],
                "disp_p95_px": rep_neg["disparity_full_stats"]["p95_px"],
                "searchable_pct": rep_neg["searchable_area_pct"],
                "overlap_same_xy_pct": rep_neg["rectification"]["valid_overlap_mask_pct"],
                "z_valid_total_pct": rep_neg["depth_full_stats"]["valid_pct_total"],
                "z_valid_searchable_pct": rep_neg["depth_searchable_stats"]["valid_pct_reference"],
                "z_med_pos_zd_m": rep_pos["depth_full_stats"]["median_m"],
                "z_med_neg_zd_m": rep_neg["depth_full_stats"]["median_m"],
                "board_z_gt_pos_m": rep_pos["board_roi"]["board_z_gt_median_m"] if rep_pos["board_roi"] else None,
                "board_z_gt_neg_m": rep_neg["board_roi"]["board_z_gt_median_m"] if rep_neg["board_roi"] else None,
                "board_z_sgbm_pos_m": rep_pos["board_roi"]["depth_stats"]["median_m"] if rep_pos["board_roi"] else None,
                "board_z_sgbm_neg_m": rep_neg["board_roi"]["depth_stats"]["median_m"] if rep_neg["board_roi"] else None,
                "neg_corners_matched": rep_neg["board_roi"]["corners_matched"] if rep_neg["board_roi"] else 0,
                "neg_corner_err_z_mm": (
                    rep_neg["board_roi"]["corner_abs_z_err_median_m"] * 1000.0
                    if (rep_neg["board_roi"] and rep_neg["board_roi"]["corner_abs_z_err_median_m"] is not None)
                    else None
                ),
            }
            negative_disp_checks.append(neg_entry)
            print(
                f"  {pid} ({cal_label}) | dcx={neg_entry['dcx_px']:.1f} px, Q33={neg_entry['q33']:.1f}, "
                f"busca=[{neg_entry['min_disparity']}, {neg_entry['max_disparity_inclusive']}], "
                f"d_med={_fmt_opt(neg_entry['disp_median_px'], 1, ' px')} | "
                f"Z_tab_pos={_fmt_opt(neg_entry['board_z_sgbm_pos_m'], 3, 'm')} vs "
                f"Z_tab_neg={_fmt_opt(neg_entry['board_z_sgbm_neg_m'], 3, 'm')} "
                f"(cantos={neg_entry['neg_corners_matched']}/54, errZ={_fmt_opt(neg_entry['neg_corner_err_z_mm'], 2, 'mm')})"
            )

    out_json = output_dir / "consistent_validation_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "rectification_24_pairs": rect_summary,
                "mask_coverage_before_vs_after": mask_comparison,
                "negative_disparity_and_Q_coherence": negative_disp_checks,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nResumo da validação consistente exportado em: {out_json}")
    return 0


def main() -> int:
    args = parse_arguments()
    output_dir = Path(args.output_dir)

    if args.run_consistent_validation:
        return run_consistent_validation(output_dir, args)

    if args.run_suite:
        return run_issue3_suite(output_dir, args)

    pair_id, lp, rp = resolve_pair_paths(args.pair, args.left, args.right)
    left_img = cv2.imread(str(lp))
    right_img = cv2.imread(str(rp))
    if left_img is None or right_img is None:
        logger.error("Falha ao ler imagens: %s | %s", lp, rp)
        return 1

    rect_cfg = RectificationConfig(
        alpha=float(args.alpha),
        zero_disparity=not args.no_zero_disparity,
    )
    depth_cfg = DepthConfig(
        min_depth_m=float(args.min_depth),
        max_depth_m=float(args.max_depth),
    )

    use_auto = bool(args.auto_disparity_range) or (
        args.min_disparity is None or args.num_disparities is None
    )
    sgbm_cfg = SGBMConfig(
        min_disparity=int(args.min_disparity) if args.min_disparity is not None else 80,
        num_disparities=int(args.num_disparities) if args.num_disparities is not None else 448,
        block_size=int(args.block_size),
        p1=args.p1,
        p2=args.p2,
        disp12_max_diff=int(args.disp12_max_diff),
        uniqueness_ratio=int(args.uniqueness_ratio),
        speckle_window_size=int(args.speckle_window_size),
        speckle_range=int(args.speckle_range),
        pre_filter_cap=int(args.pre_filter_cap),
        mode=args.mode,
        use_grayscale=bool(args.grayscale),
        use_conservative_masks=not bool(args.no_conservative_masks),
        compute_lrc=bool(args.lrc_check or args.lrc_filter),
        apply_lrc_filter=bool(args.lrc_filter),
        lrc_max_diff_px=float(args.lrc_threshold),
    )

    calibrations: List[Tuple[str, Path]] = []
    if args.compare_b_d:
        calibrations.append(("experiment_B", DEFAULT_CALIB_B))
        calibrations.append(("experiment_D", DEFAULT_CALIB_D))
    else:
        cal_path = Path(args.calibration)
        calibrations.append((cal_path.stem, cal_path))

    rectifier = StereoRectifier()
    reports: List[Dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for label, cal_path in calibrations:
        calib = StereoCalibrationResult.load(cal_path)
        roi_mask = parse_roi_mask(args.roi, calib.image_size)
        rep = run_single_pipeline(
            pair_id=pair_id,
            left_img=left_img,
            right_img=right_img,
            calibration=calib,
            calib_label=label,
            rect_cfg=rect_cfg,
            sgbm_cfg_template=sgbm_cfg,
            depth_cfg=depth_cfg,
            use_auto_range=use_auto,
            range_min_z=float(args.range_min_z),
            range_max_z=float(args.range_max_z),
            max_num_disparities=int(args.max_num_disparities),
            roi_mask=roi_mask,
            roi_label="ROI manual (--roi)" if roi_mask is not None else None,
            rectifier=rectifier,
            export_prefix=output_dir / f"{pair_id}_{label}",
            line_step=int(args.line_step),
        )
        reports.append(rep)
        print_pipeline_report(rep)

    out_json = output_dir / f"{pair_id}_diagnosis.json"
    out_json.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDiagnóstico exportado em: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
