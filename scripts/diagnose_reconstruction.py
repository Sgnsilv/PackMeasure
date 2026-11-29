#!/usr/bin/env python3
"""Script de diagnóstico offline da Issue #4: Segmentação e Reconstrução 3D.

Valida isoladamente os componentes da Issue #4 em dois blocos claramente separados:
    A) Pares reais consistentes com a calibração provisória ativa (Experimento B),
       utilizando pares do tabuleiro já validados na Issue #3 (sem validar precisão
       dimensional física nem usar objetos antigos incompatíveis).
    B) Cenários geométricos sintéticos controlados gerados localmente com NumPy
       (explicitamente identificados como SINTÉTICOS), com plano conhecido, objeto
       tridimensional, ruído controlado, outliers, regiões sem profundidade, plano
       inclinado, armadilha de face do objeto e cenário insuficiente.

Uso:
    .venv/bin/python scripts/diagnose_reconstruction.py --run-suite
    .venv/bin/python scripts/diagnose_reconstruction.py --pair calib_20261128_202719_572
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import StereoCalibrationResult, detect_stereo_corners
from src.depth import DepthConfig, DepthFormulaMetadata, DepthResult, compute_depth_stats, estimate_depth
from src.disparity import SGBMConfig, compute_disparity, estimate_disparity_range
from src.plane import (
    PLANE_REFERENCE_USAGE_DIAGNOSTIC,
    PLANE_REFERENCE_USAGE_PHYSICAL,
    ChessboardPlaneConfig,
    IncompatiblePlaneReferenceError,
    PlaneEstimationResult,
    PlanePersistenceError,
    RansacPlaneConfig,
    SupportPlane,
    compare_planes,
    create_plane_reference,
    estimate_plane_from_chessboard,
    estimate_plane_ransac,
    invalidate_plane_reference,
    load_and_validate_plane_reference,
    save_plane_reference,
)
from src.pointcloud import (
    PointCloud,
    PointCloudBounds,
    PointCloudFilterConfig,
    build_point_cloud,
    create_point_cloud_plotly_figure,
    filter_object_point_cloud,
)
from src.reconstruction import (
    ReconstructionConfig,
    run_reconstruction_pipeline,
)
from src.rectification import (
    RectificationConfig,
    RectificationMaps,
    RectificationResult,
    StereoRectifier,
)
from src.segmentation import (
    BG_COMPAT_CONFIRMED_METADATA,
    BG_COMPAT_KNOWN_INCOMPATIBLE,
    BG_COMPAT_UNKNOWN_PHYSICAL,
    SegmentationConfig,
    render_segmentation_mask_image,
    render_segmentation_overlay,
    render_visual_vs_depth_mask,
    segment_object,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("diagnose_reconstruction")

DEFAULT_CALIB_B = Path("data/calibration/stereo_calibration.npz")
DEFAULT_CALIB_D = Path("data/calibration/experiment_D.npz")
DEFAULT_CALIB_PAIRS_DIR = Path("data/calibration/pairs")
DEFAULT_OUTPUT_DIR = Path("data/diagnostics/issue4")
REAL_CONSISTENT_PAIRS = [
    "calib_20261128_202719_572",
    "calib_20261128_202801_637",
    "calib_20261128_203533_412",
]


# ============================================================================
# Helpers de Visualização 2D (Projeções e Resumos)
# ============================================================================


def _render_cloud_xz_projection(
    raw_cloud: PointCloud,
    filtered_cloud: PointCloud,
    plane: Optional[SupportPlane] = None,
    gt_plane: Optional[SupportPlane] = None,
    title: str = "Projecao XZ",
) -> np.ndarray:
    """Gera projeção 2D ortográfica X-Z (OpenCV) comparando nuvem bruta vs filtrada."""
    w, h = 920, 480
    canvas = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)

    all_pts = []
    if not raw_cloud.is_empty:
        all_pts.append(raw_cloud.points_xyz)
    if not filtered_cloud.is_empty:
        all_pts.append(filtered_cloud.points_xyz)
    if not all_pts:
        cv2.putText(canvas, "Nuvem vazia", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (248, 113, 113), 2)
        return canvas

    stacked = np.vstack(all_pts)
    x_min, x_max = float(np.min(stacked[:, 0])), float(np.max(stacked[:, 0]))
    z_min, z_max = float(np.min(stacked[:, 2])), float(np.max(stacked[:, 2]))
    pad_x = max(0.03, 0.12 * (x_max - x_min))
    pad_z = max(0.03, 0.12 * (z_max - z_min))
    x0, x1 = x_min - pad_x, x_max + pad_x
    z0, z1 = z_min - pad_z, z_max + pad_z

    margin_l, margin_r, margin_t, margin_b = 65, 30, 55, 45
    pw = w - margin_l - margin_r
    ph = h - margin_t - margin_b

    def to_px(x_val: float, z_val: float) -> Tuple[int, int]:
        px = int(round(margin_l + ((x_val - x0) / max(x1 - x0, 1e-6)) * pw))
        py = int(round(margin_t + ph - ((z_val - z0) / max(z1 - z0, 1e-6)) * ph))
        return int(np.clip(px, 0, w - 1)), int(np.clip(py, 0, h - 1))

    cv2.rectangle(canvas, (margin_l, margin_t), (w - margin_r, h - margin_b), (51, 65, 85), 1)

    # Desenha pontos brutos (cinza/vermelho suave) e filtrados (Teal)
    for pt in raw_cloud.points_xyz[:: max(1, len(raw_cloud.points_xyz) // 4000)]:
        cv2.circle(canvas, to_px(float(pt[0]), float(pt[2])), 2, (100, 116, 139), -1)
    for pt in filtered_cloud.points_xyz[:: max(1, len(filtered_cloud.points_xyz) // 4000)]:
        cv2.circle(canvas, to_px(float(pt[0]), float(pt[2])), 2, (166, 184, 20), -1)

    def draw_plane_trace(pl: SupportPlane, color: Tuple[int, int, int]) -> None:
        # Interseção aproximada no Y médio
        y_ref = float(pl.centroid[1])
        nx, ny, nz = float(pl.normal[0]), float(pl.normal[1]), float(pl.normal[2])
        if abs(nz) > 1e-4:
            z_a = -(nx * x0 + ny * y_ref + pl.d) / nz
            z_b = -(nx * x1 + ny * y_ref + pl.d) / nz
            cv2.line(canvas, to_px(x0, z_a), to_px(x1, z_b), color, 2, cv2.LINE_AA)

    if gt_plane is not None:
        draw_plane_trace(gt_plane, (16, 185, 129))
    if plane is not None:
        draw_plane_trace(plane, (56, 189, 248))

    cv2.putText(canvas, title, (margin_l, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (241, 245, 249), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Cinza: antes ({raw_cloud.size}) | Teal: depois ({filtered_cloud.size}) | Azul: plano est. | Verde: plano GT",
        (margin_l, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"X: [{x0:.2f}, {x1:.2f}] m   |   Z: [{z0:.2f}, {z1:.2f}] m",
        (margin_l, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _build_synthetic_maps_and_rect(
    width: int = 640,
    height: int = 480,
    fx: float = 650.0,
    baseline_m: float = 0.22,
    scene_bgr: Optional[np.ndarray] = None,
) -> RectificationResult:
    """Cria estrutura mínima válida de ``RectificationResult`` para cenários sintéticos."""
    cx, cy = 0.5 * width, 0.5 * height
    P1 = np.array([[fx, 0.0, cx, 0.0], [0.0, fx, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    P2 = np.array([[fx, 0.0, cx, -fx * baseline_m], [0.0, fx, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    Q = np.array(
        [
            [1.0, 0.0, 0.0, -cx],
            [0.0, 1.0, 0.0, -cy],
            [0.0, 0.0, 0.0, fx],
            [0.0, 0.0, 1.0 / baseline_m, 0.0],
        ],
        dtype=np.float64,
    )
    valid = np.ones((height, width), dtype=bool)
    empty_map = np.zeros((height, width), dtype=np.float32)
    maps = RectificationMaps(
        R1=np.eye(3, dtype=np.float64),
        R2=np.eye(3, dtype=np.float64),
        P1=P1,
        P2=P2,
        Q=Q,
        roi_left=(0, 0, width, height),
        roi_right=(0, 0, width, height),
        common_roi=(0, 0, width, height),
        map1_left=empty_map,
        map2_left=empty_map,
        map1_right=empty_map,
        map2_right=empty_map,
        valid_mask_left=valid,
        valid_mask_right=valid,
        image_size=(width, height),
        alpha=1.0,
        zero_disparity=True,
        interpolation=cv2.INTER_LINEAR,
        focal_length_px=fx,
        baseline_rect_m=baseline_m,
        cx_left=cx,
        cy_left=cy,
        cx_right=cx,
        cy_right=cy,
        principal_point_delta_x=0.0,
        valid_area_left_pct=100.0,
        valid_area_right_pct=100.0,
        valid_overlap_mask_pct=100.0,
        common_roi_area_pct=100.0,
        epipolar_row_overlap_pct=100.0,
        cache_key="synthetic_rect_key_v1",
        compute_time_ms=0.0,
    )
    img = (
        scene_bgr
        if scene_bgr is not None
        else np.full((height, width, 3), (20, 20, 20), dtype=np.uint8)
    )
    return RectificationResult(
        left_rectified=img,
        right_rectified=img.copy(),
        valid_mask_left=valid,
        valid_mask_right=valid,
        maps=maps,
        was_cached=True,
        remap_time_ms=0.0,
    )


def _build_synthetic_depth_result(
    points_3d_grid: np.ndarray,
    valid_mask: np.ndarray,
    maps: RectificationMaps,
    min_depth_m: float = 0.15,
    max_depth_m: float = 2.00,
) -> DepthResult:
    """Empacota uma grade ``(H, W, 3)`` sintética em ``DepthResult`` compatível."""
    pts = np.where(valid_mask[:, :, None], points_3d_grid, np.nan).astype(np.float32)
    z_map = pts[:, :, 2].copy()
    with np.errstate(invalid="ignore"):
        r_map = np.where(valid_mask, np.linalg.norm(pts, axis=2), np.nan).astype(np.float32)
    cfg = DepthConfig(min_depth_m=min_depth_m, max_depth_m=max_depth_m)
    stats = compute_depth_stats(z_map, valid_mask, euclidean_distance_m=r_map)
    meta = DepthFormulaMetadata(
        focal_length_px=maps.focal_length_px,
        baseline_m=maps.baseline_rect_m,
        principal_point_delta_x=0.0,
        q32=float(maps.Q[3, 2]),
        q33=0.0,
        simple_formula_valid=True,
        formula_description="Z = f*B / d [SINTETICO]",
    )
    return DepthResult(
        depth_z_m=z_map,
        euclidean_distance_m=r_map,
        points_3d_m=pts,
        valid_mask=valid_mask.astype(bool),
        rejected_non_finite_count=0,
        rejected_non_physical_count=0,
        config=cfg,
        formula_metadata=meta,
        stats_full=stats,
        compute_time_ms=0.0,
    )


# ============================================================================
# Bloco A: Diagnóstico em Pares Reais Consistentes (Experimento B)
# ============================================================================


def diagnose_real_chessboard_pair(
    pair_id: str,
    calib_b: StereoCalibrationResult,
    calib_d: Optional[StereoCalibrationResult],
    output_dir: Path,
) -> Dict[str, Any]:
    """Valida plano por tabuleiro, persistência/invalidação, nuvem 3D e RANSAC na ROI real."""
    lp = DEFAULT_CALIB_PAIRS_DIR / f"{pair_id}_left.png"
    rp = DEFAULT_CALIB_PAIRS_DIR / f"{pair_id}_right.png"
    img_l = cv2.imread(str(lp))
    img_r = cv2.imread(str(rp))
    if img_l is None or img_r is None:
        raise FileNotFoundError(f"Par real não encontrado: {lp}, {rp}")

    rectifier = StereoRectifier()
    rect_cfg = RectificationConfig(alpha=1.0, zero_disparity=True)
    rect_res = rectifier.rectify_pair(img_l, img_r, calib_b, config=rect_cfg)
    maps = rect_res.maps

    range_est = estimate_disparity_range(maps, min_depth_m=0.20, max_depth_m=1.50, max_num_disparities=512)
    sgbm_cfg = SGBMConfig(
        min_disparity=range_est.min_disparity,
        num_disparities=range_est.num_disparities,
        block_size=7,
        use_conservative_masks=True,
        compute_lrc=False,
    )
    disp_res = compute_disparity(
        rect_res.left_rectified,
        rect_res.right_rectified,
        config=sgbm_cfg,
        valid_mask_left=rect_res.valid_mask_left,
        valid_mask_right=rect_res.valid_mask_right,
    )
    depth_cfg = DepthConfig(min_depth_m=0.15, max_depth_m=2.00)
    depth_res = estimate_depth(disp_res, maps, config=depth_cfg)

    # 1. Estimação do plano pelo tabuleiro (sem e com espessura 5 mm)
    cb_plane_0 = estimate_plane_from_chessboard(
        img_l, img_r, calib_b, maps,
        config=ChessboardPlaneConfig(board_thickness_m=0.0),
        source_pair_id=pair_id,
    )
    cb_plane_5mm = estimate_plane_from_chessboard(
        img_l, img_r, calib_b, maps,
        config=ChessboardPlaneConfig(board_thickness_m=0.005),
        source_pair_id=pair_id,
    )
    if not cb_plane_0.success or cb_plane_0.plane is None or cb_plane_5mm.plane is None:
        raise RuntimeError(f"Falha no plano do tabuleiro em {pair_id}: {cb_plane_0.failure_reason}")

    thickness_shift_mm = float(abs(cb_plane_5mm.plane.d - cb_plane_0.plane.d) * 1000.0)

    # 2. Persistência e teste de guarda diagnóstico vs. físico / sessão / calibração D / invalidação
    diag_ref_path = output_dir / f"{pair_id}_diag_plane_ref.json"
    diag_ref_obj = create_plane_reference(
        cb_plane_5mm,
        calib_b,
        maps,
        setup_id="expB_rig",
        source_pair_id=pair_id,
        confirmed_resting_on_table=False,
        reference_usage=PLANE_REFERENCE_USAGE_DIAGNOSTIC,
    )
    save_plane_reference(diag_ref_obj, diag_ref_path)

    rejected_diagnostic_as_physical = False
    try:
        load_and_validate_plane_reference(
            calib_b,
            maps,
            filepath=diag_ref_path,
            expected_setup_id="expB_rig",
            require_physical_table_reference=True,
        )
    except IncompatiblePlaneReferenceError:
        rejected_diagnostic_as_physical = True

    ref_path = output_dir / f"{pair_id}_plane_ref.json"
    ref_obj = create_plane_reference(
        cb_plane_5mm,
        calib_b,
        maps,
        setup_id="expB_rig",
        source_pair_id=pair_id,
        confirmed_resting_on_table=True,
        reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
    )
    save_plane_reference(ref_obj, ref_path)

    _, compat_b = load_and_validate_plane_reference(
        calib_b,
        maps,
        filepath=ref_path,
        expected_setup_id="expB_rig",
        require_physical_table_reference=True,
    )
    rejected_wrong_setup = False
    try:
        load_and_validate_plane_reference(
            calib_b,
            maps,
            filepath=ref_path,
            expected_setup_id="other_rig",
            require_physical_table_reference=True,
        )
    except IncompatiblePlaneReferenceError:
        rejected_wrong_setup = True

    rejected_calib_d: Optional[bool] = None
    if calib_d is not None:
        maps_d, _ = StereoRectifier().get_maps(calib_d, config=rect_cfg)
        try:
            load_and_validate_plane_reference(
                calib_d,
                maps_d,
                filepath=ref_path,
                require_physical_table_reference=True,
            )
            rejected_calib_d = False
        except IncompatiblePlaneReferenceError:
            rejected_calib_d = True

    invalidate_plane_reference(ref_path, reason="Teste de invalidação em diagnóstico offline")
    rejected_after_invalidation = False
    try:
        load_and_validate_plane_reference(
            calib_b,
            maps,
            filepath=ref_path,
            expected_setup_id="expB_rig",
            require_physical_table_reference=True,
        )
    except IncompatiblePlaneReferenceError:
        rejected_after_invalidation = True

    # 3. ROI retangular projetada dos cantos do tabuleiro para testar nuvem + RANSAC
    corner_res = detect_stereo_corners(img_l, img_r, config=calib_b.chessboard_config, pair_id=pair_id)
    ul = cv2.undistortPoints(
        corner_res.left.corners.astype(np.float64),
        calib_b.left_camera.camera_matrix.astype(np.float64),
        calib_b.left_camera.dist_coeffs.astype(np.float64),
        R=maps.R1,
        P=maps.P1,
    ).reshape(-1, 2)
    x_min, y_min = np.floor(ul.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(ul.max(axis=0)).astype(int)
    roi_xywh = (int(x_min), int(y_min), int(max(10, x_max - x_min)), int(max(10, y_max - y_min)))

    seg_res = segment_object(
        rect_res.left_rectified,
        config=SegmentationConfig(strategy="manual_roi", roi_xywh=roi_xywh),
        valid_mask_left=rect_res.valid_mask_left,
        depth_valid_mask=depth_res.valid_mask,
    )

    bounds = PointCloudBounds(z_min_m=depth_cfg.min_depth_m, z_max_m=depth_cfg.max_depth_m)
    scene_cloud = build_point_cloud(depth_res, rect_res.left_rectified, bounds=bounds)
    roi_cloud = build_point_cloud(depth_res, rect_res.left_rectified, bounds=bounds, mask=seg_res.visual_mask)

    # Rastreabilidade exata 2D <-> 3D
    rebuilt_mask = roi_cloud.to_2d_mask()
    traceability_exact = (
        bool(np.array_equal(rebuilt_mask, seg_res.object_depth_mask))
        if roi_cloud.rejected_out_of_bounds_count == 0
        else bool(np.all(rebuilt_mask <= seg_res.object_depth_mask))
    )

    # RANSAC sobre a nuvem da ROI do tabuleiro para comparação geométrica com plano triangulado
    ransac_board = estimate_plane_ransac(
        scene_cloud=roi_cloud,
        object_mask=None,
        config=RansacPlaneConfig(
            distance_threshold_m=0.008,
            max_iterations=800,
            min_inliers=200,
            min_inlier_ratio=0.30,
            reject_object_face=False,
        ),
    )
    board_vs_ransac: Optional[Dict[str, float]] = None
    if ransac_board.success and ransac_board.plane is not None:
        board_vs_ransac = compare_planes(ransac_board.plane, cb_plane_0.plane)

    # Filtragem demonstrativa sobre a nuvem da ROI usando o plano do tabuleiro
    filt_res = filter_object_point_cloud(
        cloud=roi_cloud,
        plane=cb_plane_0.plane,
        config=PointCloudFilterConfig(
            bounds=bounds,
            reject_below_plane=True,
            below_plane_tolerance_m=0.005,
            remove_plane_points=True,
            plane_distance_threshold_m=0.004,
            enable_sor=True,
            enable_cluster_removal=False,
        ),
    )

    # Exportação de imagens e Plotly HTML
    cv2.imwrite(str(output_dir / f"real_{pair_id}_overlay.png"), render_segmentation_overlay(rect_res.left_rectified, seg_res))
    cv2.imwrite(str(output_dir / f"real_{pair_id}_visual_vs_depth.png"), render_visual_vs_depth_mask(seg_res))
    cv2.imwrite(
        str(output_dir / f"real_{pair_id}_xz_proj.png"),
        _render_cloud_xz_projection(
            roi_cloud,
            filt_res.filtered_cloud,
            plane=cb_plane_0.plane,
            title=f"[REAL - Exp B] {pair_id} (ROI tabuleiro vs plano triangulado)",
        ),
    )
    fig, _ = create_point_cloud_plotly_figure(
        primary_cloud=roi_cloud,
        primary_name="ROI Tabuleiro (SGBM)",
        plane=cb_plane_0.plane,
        show_plane=True,
        color_mode="height_above_plane",
        title=f"[REAL - Exp B] {pair_id} - Nuvem ROI + Plano Triangulado",
    )
    fig.write_html(str(output_dir / f"real_{pair_id}_cloud.html"), include_plotlyjs="cdn")

    return {
        "pair_id": pair_id,
        "dataset_type": "real_calibration_session_experiment_B",
        "note": "Par da sessao de calibracao (Exp B). Nao representa mesa definitiva nem validacao fisica.",
        "chessboard_plane": {
            "points_used": cb_plane_0.points_used,
            "normal": [round(float(v), 5) for v in cb_plane_0.plane.normal],
            "d_m": round(float(cb_plane_0.plane.d), 5),
            "rmse_mm": round(cb_plane_0.residuals.rmse_m * 1000.0, 3),
            "mae_mm": round(cb_plane_0.residuals.mae_m * 1000.0, 3),
            "max_residual_mm": round(cb_plane_0.residuals.max_abs_m * 1000.0, 3),
            "epipolar_median_abs_dy_px": round(float(cb_plane_0.extra_metrics["epipolar_median_abs_dy_px"]), 3),
            "corner_spacing_rmse_mm": round(float(cb_plane_0.extra_metrics["corner_spacing_rmse_mm"]), 3),
            "thickness_5mm_shift_measured_mm": round(thickness_shift_mm, 3),
        },
        "persistence_checks": {
            "diagnostic_ref_rejected_as_physical": bool(rejected_diagnostic_as_physical),
            "compatible_with_exp_B": bool(compat_b.compatible),
            "compatibility_status": compat_b.status,
            "physical_immobility_verified": bool(compat_b.physical_immobility_verified),
            "rejected_wrong_setup_id": bool(rejected_wrong_setup),
            "rejected_with_exp_D": rejected_calib_d,
            "rejected_after_invalidation": bool(rejected_after_invalidation),
        },
        "roi_cloud_metrics": {
            "scene_points": scene_cloud.size,
            "roi_visual_area_px": seg_res.visual_area_px,
            "roi_valid_depth_px": seg_res.depth_valid_pixels_in_object,
            "roi_depth_coverage_pct": round(float(seg_res.depth_coverage_pct or 0.0), 2),
            "roi_cloud_points": roi_cloud.size,
            "traceability_2d_3d_exact": traceability_exact,
            "filter_steps": [
                {
                    "step": s.step_name,
                    "in": s.input_count,
                    "out": s.output_count,
                    "removed": s.removed_count,
                }
                for s in filt_res.steps
            ],
        },
        "dense_ransac_vs_triangulated_board": (
            {
                "ransac_success": True,
                "ransac_inliers": ransac_board.points_used,
                "ransac_rmse_mm": round(ransac_board.residuals.rmse_m * 1000.0, 3),
                "normal_angle_error_deg": round(board_vs_ransac["normal_angle_error_deg"], 3),
                "centroid_distance_mm": round(board_vs_ransac["centroid_to_gt_distance_m"] * 1000.0, 3),
                "offset_diff_mm": round(board_vs_ransac["offset_diff_m"] * 1000.0, 3),
            }
            if board_vs_ransac is not None and ransac_board.residuals is not None
            else {"ransac_success": False, "failure_reason": ransac_board.failure_reason}
        ),
    }


# ============================================================================
# Bloco B: Cenários Geométricos Sintéticos Controlados ([SINTÉTICO])
# ============================================================================


def _project_box_and_plane_scene(
    gt_plane: SupportPlane,
    box_dims_m: Tuple[float, float, float],
    rng: np.random.Generator,
    noise_std_m: float = 0.0015,
    missing_hole: bool = True,
    add_outliers: bool = True,
    add_below_points: bool = True,
    add_spurious_cluster: bool = True,
) -> Dict[str, Any]:
    """Gera cena 3D + imagens retificadas sintéticas com plano e caixa conhecidos."""
    w, h = 640, 480
    fx = 650.0
    cx, cy = 0.5 * w, 0.5 * h

    # Base ortonormal do plano: u_vec, v_vec no plano, n_vec apontando para câmera
    u_vec, v_vec = gt_plane.tangent_basis()
    n_vec = gt_plane.normal
    origin = gt_plane.centroid.copy()

    # Gera raios por pixel (x_norm, y_norm, 1)
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(us - cx) / fx, (vs - cy) / fx, np.ones_like(us)], axis=2)  # (H, W, 3)

    # Interseção raio-plano da mesa: t = -(n · 0 + d) / (n · r) = -d / (n · r)
    denom = rays @ n_vec
    t_plane = np.where(np.abs(denom) > 1e-4, -gt_plane.d / denom, np.nan)
    pts_plane = rays * t_plane[:, :, None]

    # Coordenadas locais (u, v) sobre a mesa
    rel_plane = pts_plane - origin[None, None, :]
    coord_u = np.sum(rel_plane * u_vec[None, None, :], axis=2)
    coord_v = np.sum(rel_plane * v_vec[None, None, :], axis=2)

    lx, ly, lz = box_dims_m
    half_x, half_y = 0.5 * lx, 0.5 * ly

    # Interseção analítica com caixa fechada apoiada sobre o plano [0, lz] ao longo de +n
    # Coordenadas de qualquer ponto no referencial local (u, v, h)
    # Raio em coordenadas locais: r_local = (r·u, r·v, r·n), origem local = -(origin·u, origin·v, origin·n)
    o_local = np.array([-np.dot(origin, u_vec), -np.dot(origin, v_vec), -np.dot(origin, n_vec)])
    r_local = np.stack([rays @ u_vec, rays @ v_vec, rays @ n_vec], axis=2)

    box_min = np.array([-half_x, -half_y, 0.0])
    box_max = np.array([half_x, half_y, lz])

    t_near = np.full((h, w), -np.inf, dtype=np.float64)
    t_far = np.full((h, w), np.inf, dtype=np.float64)
    valid_ray = np.ones((h, w), dtype=bool)

    for ax in range(3):
        rd = r_local[:, :, ax]
        ro = o_local[ax]
        parallel = np.abs(rd) < 1e-9
        outside_p = parallel & ((ro < box_min[ax]) | (ro > box_max[ax]))
        valid_ray &= ~outside_p
        rd_safe = np.where(parallel, 1.0, rd)
        t1 = (box_min[ax] - ro) / rd_safe
        t2 = (box_max[ax] - ro) / rd_safe
        tmin_ax = np.minimum(t1, t2)
        tmax_ax = np.maximum(t1, t2)
        t_near = np.where(parallel, t_near, np.maximum(t_near, tmin_ax))
        t_far = np.where(parallel, t_far, np.minimum(t_far, tmax_ax))

    hit_box = valid_ray & (t_far >= np.maximum(t_near, 0.05)) & (t_near > 0.05)
    t_hit = np.where(hit_box, t_near, t_plane)
    pts_scene = (rays * t_hit[:, :, None]).astype(np.float64)

    # Imagens retificadas sintéticas (mesa preta vs caixa colorida)
    bg_img = np.full((h, w, 3), (18, 18, 20), dtype=np.uint8)
    # Textura leve na mesa para representar cena limpa
    noise_bg = rng.integers(-4, 5, size=(h, w, 3), dtype=np.int16)
    bg_img = np.clip(bg_img.astype(np.int16) + noise_bg, 0, 255).astype(np.uint8)

    scene_img = bg_img.copy()
    pts_box_only = pts_scene[hit_box]
    if len(pts_box_only) > 0:
        h_box = gt_plane.signed_distances(pts_box_only)
        # Topo em azul/teal, laterais em laranja para realismo visual
        top_mask_flat = h_box >= (lz - 0.004)
        ys_b, xs_b = np.nonzero(hit_box)
        scene_img[ys_b[top_mask_flat], xs_b[top_mask_flat]] = (180, 190, 45)
        scene_img[ys_b[~top_mask_flat], xs_b[~top_mask_flat]] = (60, 145, 225)

    # Máscara de profundidade válida (com região sem disparidade proposital)
    in_table = (np.abs(coord_u) <= 0.35) & (np.abs(coord_v) <= 0.30) & (t_plane > 0.25) & (t_plane < 1.20)
    valid_depth = (in_table | hit_box) & np.all(np.isfinite(pts_scene), axis=2)

    if missing_hole and np.any(hit_box):
        ys_h, xs_h = np.nonzero(hit_box)
        cy_b, cx_b = int(np.mean(ys_h)), int(np.mean(xs_h))
        hole = ((us - cx_b) ** 2 + (vs - cy_b) ** 2) <= (18 ** 2)
        valid_depth &= ~hole

    # Aplica ruído gaussiano controlado apenas em profundidade (ao longo do raio)
    if noise_std_m > 0.0:
        z_noise = rng.normal(0.0, noise_std_m, size=(h, w, 3))
        # Ruído predominante no eixo Z
        z_noise[:, :, 0] *= 0.25
        z_noise[:, :, 1] *= 0.25
        pts_scene = pts_scene + z_noise

    clean_pts_grid = pts_scene.copy()

    # Injeta imperfeições dentro da região do objeto para validar os filtros da Issue #4
    ys_box, xs_box = np.nonzero(hit_box & valid_depth)
    injected_outliers = 0
    injected_below = 0
    injected_cluster = 0

    if len(ys_box) > 100:
        if add_outliers:
            sel = rng.choice(len(ys_box), size=min(25, len(ys_box)), replace=False)
            for idx in sel:
                y_i, x_i = ys_box[idx], xs_box[idx]
                pts_scene[y_i, x_i] += n_vec * rng.uniform(0.09, 0.22)
                injected_outliers += 1
        if add_below_points:
            sel_b = rng.choice(len(ys_box), size=min(20, len(ys_box)), replace=False)
            for idx in sel_b:
                y_i, x_i = ys_box[idx], xs_box[idx]
                pts_scene[y_i, x_i] -= n_vec * rng.uniform(0.02, 0.06)
                injected_below += 1
        if add_spurious_cluster:
            # Pequeno agrupamento 3D desconectado (5x5 = 25 pts) dentro da silhueta do objeto,
            # deslocado +8 cm ao longo de +n para validar remocao de pequenos clusters
            cy_c = int(np.median(ys_box))
            cx_c = int(np.median(xs_box)) + 28
            c_pts = origin + 0.08 * u_vec + (lz + 0.08) * n_vec
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    py = max(0, min(h - 1, cy_c + dy))
                    px = max(0, min(w - 1, cx_c + dx))
                    pts_scene[py, px] = c_pts + np.array([dx * 0.001, dy * 0.001, 0.0]) + rng.normal(0.0, 0.0004, size=3)
                    valid_depth[py, px] = True
                    injected_cluster += 1

    return {
        "scene_img": scene_img,
        "bg_img": bg_img,
        "points_3d_grid": pts_scene,
        "clean_points_3d_grid": clean_pts_grid,
        "valid_depth": valid_depth,
        "gt_box_mask": hit_box,
        "injected_counts": {
            "outliers": injected_outliers,
            "below_plane": injected_below,
            "spurious_cluster": injected_cluster,
        },
    }


def run_synthetic_suite(output_dir: Path) -> Dict[str, Any]:
    """Executa todos os cenários sintéticos controlados (explicitamente rotulados)."""
    rng = np.random.default_rng(20261128)
    results: Dict[str, Any] = {}

    # ------------------------------------------------------------------------
    # S1: Plano conhecido + Caixa conhecida + Subtração de fundo + Filtros
    # ------------------------------------------------------------------------
    theta1 = np.radians(28.0)  # inclinação típica da câmera olhando para mesa abaixo
    n_s1 = np.array([0.0, -np.cos(theta1), -np.sin(theta1)], dtype=np.float64)
    c_s1 = np.array([0.0, 0.08, 0.58], dtype=np.float64)
    gt_plane_s1 = SupportPlane(normal=n_s1, d=-float(np.dot(n_s1, c_s1)), centroid=c_s1)

    s1_data = _project_box_and_plane_scene(
        gt_plane=gt_plane_s1,
        box_dims_m=(0.16, 0.12, 0.08),
        rng=rng,
        noise_std_m=0.0015,
        missing_hole=True,
    )
    rect_s1 = _build_synthetic_maps_and_rect(scene_bgr=s1_data["scene_img"])
    bg_rect_s1 = _build_synthetic_maps_and_rect(scene_bgr=s1_data["bg_img"])
    depth_s1 = _build_synthetic_depth_result(s1_data["points_3d_grid"], s1_data["valid_depth"], rect_s1.maps)

    cfg_s1 = ReconstructionConfig(
        bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
        segmentation=SegmentationConfig(strategy="background_subtraction", diff_threshold=20.0, min_area_px=300),
        plane_method="ransac",
        ransac_plane=RansacPlaneConfig(
            distance_threshold_m=0.006,
            max_iterations=800,
            min_inliers=500,
            min_inlier_ratio=0.20,
            random_seed=42,
        ),
        filtering=PointCloudFilterConfig(
            reject_below_plane=True,
            below_plane_tolerance_m=0.005,
            remove_plane_points=True,
            plane_distance_threshold_m=0.006,
            enable_sor=True,
            sor_k_neighbors=20,
            sor_std_ratio=2.5,
            preserve_extremities=True,
            enable_cluster_removal=True,
            cluster_radius_m=0.015,
            min_cluster_points=30,
        ),
    )
    res_s1 = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_s1,
        config=cfg_s1,
        background_rect_result=bg_rect_s1,
        current_setup_id="synth_session_1",
        background_setup_id="synth_session_1",
    )

    # Também valida segmentação alternativa color_intensity na mesma cena S1
    seg_color_s1 = segment_object(
        rect_s1.left_rectified,
        config=SegmentationConfig(strategy="color_intensity", min_hsv_value=50, min_area_px=300),
        valid_mask_left=rect_s1.valid_mask_left,
        depth_valid_mask=depth_s1.valid_mask,
    )

    cmp_s1 = compare_planes(res_s1.plane_result.plane, gt_plane_s1) if res_s1.plane_result.plane else {}
    # Preservação das dimensões limpas (sem outliers injetados e acima da margem do plano)
    clean_gt_mask = s1_data["gt_box_mask"] & s1_data["valid_depth"]
    clean_gt_pts_all = s1_data["clean_points_3d_grid"][clean_gt_mask]
    clean_gt_above = clean_gt_pts_all[gt_plane_s1.signed_distances(clean_gt_pts_all) > 0.006]
    gt_heights_mm = gt_plane_s1.signed_distances(clean_gt_above) * 1000.0
    filt_heights_mm = gt_plane_s1.signed_distances(res_s1.object_cloud_filtered.points_xyz) * 1000.0
    gt_span_mm = (np.max(clean_gt_above, axis=0) - np.min(clean_gt_above, axis=0)) * 1000.0
    filt_pts = res_s1.object_cloud_filtered.points_xyz
    filt_span_mm = (
        (np.max(filt_pts, axis=0) - np.min(filt_pts, axis=0)) * 1000.0
        if len(filt_pts) > 0
        else np.zeros(3)
    )

    cv2.imwrite(str(output_dir / "synthetic_S1_overlay.png"), render_segmentation_overlay(rect_s1.left_rectified, res_s1.segmentation))
    cv2.imwrite(str(output_dir / "synthetic_S1_visual_vs_depth.png"), render_visual_vs_depth_mask(res_s1.segmentation))
    cv2.imwrite(
        str(output_dir / "synthetic_S1_xz_proj.png"),
        _render_cloud_xz_projection(
            res_s1.object_cloud_raw,
            res_s1.object_cloud_filtered,
            plane=res_s1.plane_result.plane,
            gt_plane=gt_plane_s1,
            title="[SINTETICO S1] Caixa sobre plano conhecido - Antes vs Depois",
        ),
    )
    fig_s1, _ = create_point_cloud_plotly_figure(
        primary_cloud=res_s1.object_cloud_filtered,
        primary_name="Objeto Filtrado [SINTETICO]",
        secondary_cloud=res_s1.object_cloud_raw,
        secondary_name="Objeto Bruto [SINTETICO]",
        plane=res_s1.plane_result.plane,
        show_plane=True,
        color_mode="height_above_plane",
        title="[SINTETICO S1] Nuvem 3D + Plano Estimado vs Bruto",
    )
    fig_s1.write_html(str(output_dir / "synthetic_S1_cloud.html"), include_plotlyjs="cdn")

    results["S1_synthetic_box_and_plane"] = {
        "synthetic": True,
        "box_gt_m": [0.16, 0.12, 0.08],
        "noise_std_mm": 1.5,
        "injected_artifacts": s1_data["injected_counts"],
        "bg_sub_visual_area_px": res_s1.segmentation.visual_area_px,
        "bg_sub_depth_coverage_pct": round(float(res_s1.quality.object_depth_coverage_pct), 2),
        "color_intensity_visual_area_px": seg_color_s1.visual_area_px,
        "plane_comparison": {k: round(float(v), 4) for k, v in cmp_s1.items()},
        "plane_rmse_mm": round(float(res_s1.plane_result.residuals.rmse_m * 1000.0), 3),
        "initial_points": res_s1.quality.initial_point_count,
        "final_points": res_s1.quality.final_point_count,
        "removed_by_step": res_s1.quality.removed_by_step,
        "gt_max_height_mm": round(float(np.percentile(gt_heights_mm, 99.5)), 2),
        "filtered_max_height_mm": round(float(np.max(filt_heights_mm)) if len(filt_heights_mm) else 0.0, 2),
        "gt_xyz_span_mm": [round(float(v), 2) for v in gt_span_mm],
        "filtered_xyz_span_mm": [round(float(v), 2) for v in filt_span_mm],
        "eligibility_status": res_s1.eligibility.status,
        "eligible_for_measurement": res_s1.eligibility.eligible,
        "background_compatibility_status": (
            res_s1.background_compatibility.status
            if res_s1.background_compatibility is not None
            else None
        ),
    }

    # ------------------------------------------------------------------------
    # S2: Plano com inclinação conhecida diferente (25 deg X, 15 deg Y)
    # ------------------------------------------------------------------------
    rx, ry = np.radians(25.0), np.radians(15.0)
    n_s2_raw = np.array([np.sin(ry), -np.cos(ry) * np.cos(rx), -np.cos(ry) * np.sin(rx)], dtype=np.float64)
    n_s2 = n_s2_raw / np.linalg.norm(n_s2_raw)
    c_s2 = np.array([0.02, 0.06, 0.62], dtype=np.float64)
    gt_plane_s2 = SupportPlane(normal=n_s2, d=-float(np.dot(n_s2, c_s2)), centroid=c_s2)

    s2_data = _project_box_and_plane_scene(
        gt_plane=gt_plane_s2,
        box_dims_m=(0.14, 0.10, 0.07),
        rng=rng,
        noise_std_m=0.0018,
        missing_hole=True,
    )
    rect_s2 = _build_synthetic_maps_and_rect(scene_bgr=s2_data["scene_img"])
    depth_s2 = _build_synthetic_depth_result(s2_data["points_3d_grid"], s2_data["valid_depth"], rect_s2.maps)
    res_s2 = run_reconstruction_pipeline(
        rect_result=rect_s2,
        depth_result=depth_s2,
        config=ReconstructionConfig(
            bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
            segmentation=SegmentationConfig(strategy="color_intensity", min_hsv_value=50, min_area_px=300),
            plane_method="ransac",
            ransac_plane=RansacPlaneConfig(distance_threshold_m=0.007, max_iterations=800, min_inliers=500, random_seed=42),
            filtering=PointCloudFilterConfig(plane_distance_threshold_m=0.007),
        ),
    )
    cmp_s2 = compare_planes(res_s2.plane_result.plane, gt_plane_s2) if res_s2.plane_result.plane else {}
    cv2.imwrite(
        str(output_dir / "synthetic_S2_tilted_xz_proj.png"),
        _render_cloud_xz_projection(
            res_s2.object_cloud_raw,
            res_s2.object_cloud_filtered,
            plane=res_s2.plane_result.plane,
            gt_plane=gt_plane_s2,
            title="[SINTETICO S2] Plano inclinado conhecido (25deg X, 15deg Y)",
        ),
    )
    results["S2_synthetic_tilted_plane"] = {
        "synthetic": True,
        "gt_normal": [round(float(v), 5) for v in gt_plane_s2.normal],
        "est_normal": [round(float(v), 5) for v in res_s2.plane_result.plane.normal] if res_s2.plane_result.plane else None,
        "plane_comparison": {k: round(float(v), 4) for k, v in cmp_s2.items()},
        "plane_rmse_mm": round(float(res_s2.plane_result.residuals.rmse_m * 1000.0), 3),
        "initial_points": res_s2.quality.initial_point_count,
        "final_points": res_s2.quality.final_point_count,
        "removed_by_step": res_s2.quality.removed_by_step,
    }

    # ------------------------------------------------------------------------
    # S3: Armadilha de face do objeto (face superior densa competindo com mesa)
    # ------------------------------------------------------------------------
    # Cria nuvem sintética onde face superior do objeto tem 1800 pontos e mesa tem 900 pontos
    table_uv = rng.uniform([-0.25, -0.25], [0.25, 0.25], size=(900, 2))
    u1, v1 = gt_plane_s1.tangent_basis()
    pts_table_s3 = (
        gt_plane_s1.centroid[None, :]
        + table_uv[:, 0:1] * u1[None, :]
        + table_uv[:, 1:2] * v1[None, :]
        + rng.normal(0.0, 0.001, size=(900, 3))
    )
    top_uv = rng.uniform([-0.08, -0.06], [0.08, 0.06], size=(1800, 2))
    pts_top_s3 = (
        gt_plane_s1.centroid[None, :]
        + 0.12 * gt_plane_s1.normal[None, :]
        + top_uv[:, 0:1] * u1[None, :]
        + top_uv[:, 1:2] * v1[None, :]
        + rng.normal(0.0, 0.0005, size=(1800, 3))
    )
    # Adiciona também pontos da lateral do objeto abaixo da face superior (entre h=0 e h=0.12)
    side_pts_s3 = (
        gt_plane_s1.centroid[None, :]
        + rng.uniform(0.01, 0.11, size=(400, 1)) * gt_plane_s1.normal[None, :]
        + rng.uniform([-0.08, -0.06], [0.08, 0.06], size=(400, 2)) @ np.vstack([u1, v1])
    )
    all_s3 = np.vstack([pts_table_s3, pts_top_s3, side_pts_s3]).astype(np.float32)
    obj_s3 = np.vstack([pts_top_s3, side_pts_s3]).astype(np.float32)

    cloud_all_s3 = PointCloud(
        points_xyz=all_s3,
        colors_rgb=np.full((len(all_s3), 3), 180, dtype=np.uint8),
        pixels_uv=np.zeros((len(all_s3), 2), dtype=np.int32),
        image_shape=(480, 640),
    )
    cloud_obj_s3 = PointCloud(
        points_xyz=obj_s3,
        colors_rgb=np.full((len(obj_s3), 3), 200, dtype=np.uint8),
        pixels_uv=np.zeros((len(obj_s3), 2), dtype=np.int32),
        image_shape=(480, 640),
    )
    # Sem máscara de exclusão, o RANSAC inicialmente encontra o topo (1800 pts > 900 pts),
    # mas o guard reject_object_face detecta que parte do objeto ficou abaixo e rejeita/descasca para a mesa!
    ransac_s3 = estimate_plane_ransac(
        scene_cloud=cloud_all_s3,
        object_mask=None,
        object_cloud=cloud_obj_s3,
        config=RansacPlaneConfig(
            distance_threshold_m=0.005,
            max_iterations=600,
            min_inliers=300,
            min_inlier_ratio=0.15,
            reject_object_face=True,
            max_object_below_ratio=0.10,
            max_peel_attempts=2,
            random_seed=42,
        ),
    )
    cmp_s3 = compare_planes(ransac_s3.plane, gt_plane_s1) if ransac_s3.plane else {}
    results["S3_synthetic_object_face_trap"] = {
        "synthetic": True,
        "table_points": len(pts_table_s3),
        "object_top_face_points": len(pts_top_s3),
        "ransac_success": ransac_s3.success,
        "peel_attempt_used": ransac_s3.extra_metrics.get("peel_attempt"),
        "warnings": ransac_s3.warnings,
        "recovered_table_comparison": {k: round(float(v), 4) for k, v in cmp_s3.items()},
    }

    # ------------------------------------------------------------------------
    # S4: Pontos insuficientes e nuvem colinear degenerada
    # ------------------------------------------------------------------------
    sparse_pts = rng.uniform(-0.1, 0.1, size=(12, 3)).astype(np.float32)
    sparse_pts[:, 2] += 0.6
    cloud_sparse = PointCloud(
        points_xyz=sparse_pts,
        colors_rgb=np.full((12, 3), 200, dtype=np.uint8),
        pixels_uv=np.zeros((12, 2), dtype=np.int32),
        image_shape=(480, 640),
    )
    fail_sparse = estimate_plane_ransac(
        scene_cloud=cloud_sparse,
        config=RansacPlaneConfig(min_inliers=50, random_seed=42),
    )

    t_line = np.linspace(-0.2, 0.2, 400)[:, None]
    collinear_pts = np.hstack([t_line, 0.05 * np.ones_like(t_line), 0.60 * np.ones_like(t_line)]).astype(np.float32)
    cloud_collinear = PointCloud(
        points_xyz=collinear_pts,
        colors_rgb=np.full((400, 3), 200, dtype=np.uint8),
        pixels_uv=np.zeros((400, 2), dtype=np.int32),
        image_shape=(480, 640),
    )
    fail_collinear = estimate_plane_ransac(
        scene_cloud=cloud_collinear,
        config=RansacPlaneConfig(min_inliers=100, min_plane_span_m=0.03, random_seed=42),
    )

    results["S4_synthetic_insufficient_or_degenerate"] = {
        "synthetic": True,
        "sparse_12_pts": {
            "success": fail_sparse.success,
            "plane_is_none": fail_sparse.plane is None,
            "failure_reason": fail_sparse.failure_reason,
        },
        "collinear_400_pts": {
            "success": fail_collinear.success,
            "plane_is_none": fail_collinear.plane is None,
            "failure_reason": fail_collinear.failure_reason,
        },
    }

    # ------------------------------------------------------------------------
    # S5: Segmentação ambígua + artefato grande tocando a borda
    # ------------------------------------------------------------------------
    amb_img = np.full((480, 640, 3), (16, 16, 18), dtype=np.uint8)
    # Artefato grande tocando a borda esquerda (área ~14.000 px)
    cv2.rectangle(amb_img, (0, 20), (95, 170), (200, 200, 200), -1)
    # Objeto central principal (área ~9.600 px)
    cv2.rectangle(amb_img, (260, 180), (380, 260), (60, 175, 220), -1)
    # Segundo objeto competitivo (área ~6.400 px)
    cv2.rectangle(amb_img, (440, 200), (520, 280), (210, 150, 50), -1)

    seg_amb = segment_object(
        amb_img,
        config=SegmentationConfig(
            strategy="color_intensity",
            min_hsv_value=60,
            min_area_px=500,
            component_selection="best_score",
        ),
    )
    cv2.imwrite(str(output_dir / "synthetic_S5_ambiguous_overlay.png"), render_segmentation_overlay(amb_img, seg_amb))
    cv2.imwrite(str(output_dir / "synthetic_S5_ambiguous_mask.png"), render_segmentation_mask_image(seg_amb))

    selected_comp = next((c for c in seg_amb.components if c.selected), None)
    results["S5_synthetic_ambiguous_segmentation"] = {
        "synthetic": True,
        "num_candidates": len(seg_amb.components),
        "selected_area_px": selected_comp.area_px if selected_comp else 0,
        "selected_touches_border": selected_comp.touches_border if selected_comp else None,
        "largest_candidate_area_px": max(c.area_px for c in seg_amb.components) if seg_amb.components else 0,
        "rejected_largest_border_artifact": bool(
            selected_comp is not None and not selected_comp.touches_border
        ),
        "is_ambiguous": seg_amb.is_ambiguous,
        "warnings": seg_amb.warnings,
    }

    return results


# ============================================================================
# Bloco C: Verificações Pontuais da Revisão Externa
# ============================================================================


def run_review_security_checks(
    calib_b: StereoCalibrationResult,
    output_dir: Path,
) -> Dict[str, Any]:
    """Executa verificações pontuais para os 7 itens de segurança e integração."""
    checks: Dict[str, Any] = {}
    rng = np.random.default_rng(777)

    # 1. Compensação da espessura do tabuleiro (n·X + d = 0, d > 0 => d_table = d_board + t)
    n_test = np.array([0.0, -np.cos(np.radians(28.0)), -np.sin(np.radians(28.0))], dtype=np.float64)
    c_board = np.array([0.0, 0.05, 0.55], dtype=np.float64)
    d_board = -float(np.dot(n_test, c_board))
    plane_board = SupportPlane(normal=n_test, d=d_board, centroid=c_board)
    thickness_m = 0.006
    plane_table = plane_board.shift_along_normal(-thickness_m)

    board_pts = np.array([c_board, c_board + np.array([0.05, 0.0, 0.0])])
    table_pts = board_pts - thickness_m * plane_board.normal[None, :]
    checks["1_board_thickness_compensation"] = {
        "synthetic": True,
        "thickness_mm": 6.0,
        "d_board_m": round(float(plane_board.d), 6),
        "d_table_m": round(float(plane_table.d), 6),
        "d_table_minus_d_board_mm": round(float((plane_table.d - plane_board.d) * 1000.0), 4),
        "board_signed_height_above_table_mm": round(float(np.mean(plane_table.signed_distances(board_pts)) * 1000.0), 4),
        "table_signed_height_above_table_mm": round(float(np.mean(plane_table.signed_distances(table_pts)) * 1000.0), 4),
        "origin_positive_side_d_table_gt_d_board": bool(plane_table.d > plane_board.d > 0.0),
    }

    # 2. Referência de plano de outra sessão + guarda diagnóstico vs físico
    rectifier = StereoRectifier()
    maps_b, _ = rectifier.get_maps(calib_b, config=RectificationConfig(alpha=1.0, zero_disparity=True))
    pid = REAL_CONSISTENT_PAIRS[0]
    img_l = cv2.imread(str(DEFAULT_CALIB_PAIRS_DIR / f"{pid}_left.png"))
    img_r = cv2.imread(str(DEFAULT_CALIB_PAIRS_DIR / f"{pid}_right.png"))
    cb_est = estimate_plane_from_chessboard(
        img_l,
        img_r,
        calib_b,
        maps_b,
        config=ChessboardPlaneConfig(board_thickness_m=0.004, confirmed_resting_on_table=True),
        source_pair_id=pid,
    )

    unconfirmed_creation_blocked = False
    try:
        create_plane_reference(
            cb_est,
            calib_b,
            maps_b,
            setup_id="sessao_A",
            confirmed_resting_on_table=False,
            reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
        )
    except PlanePersistenceError:
        unconfirmed_creation_blocked = True

    sess_ref_path = output_dir / "review_session_plane_ref.json"
    save_plane_reference(
        create_plane_reference(
            cb_est,
            calib_b,
            maps_b,
            setup_id="sessao_A",
            source_pair_id=pid,
            confirmed_resting_on_table=True,
            reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
        ),
        sess_ref_path,
    )
    _, compat_same = load_and_validate_plane_reference(
        calib_b, maps_b, filepath=sess_ref_path, expected_setup_id="sessao_A"
    )
    rejected_other_session = False
    other_session_reason = ""
    try:
        load_and_validate_plane_reference(
            calib_b, maps_b, filepath=sess_ref_path, expected_setup_id="sessao_B"
        )
    except IncompatiblePlaneReferenceError as exc:
        rejected_other_session = True
        other_session_reason = str(exc)

    checks["2_plane_reference_other_session"] = {
        "unconfirmed_physical_creation_blocked": unconfirmed_creation_blocked,
        "accepted_same_session_status": compat_same.status,
        "physical_immobility_verified": compat_same.physical_immobility_verified,
        "rejected_other_session": rejected_other_session,
        "other_session_reason": other_session_reason,
    }

    # Cena sintética base reutilizada nos checks 3..7
    theta1 = np.radians(28.0)
    n_s1 = np.array([0.0, -np.cos(theta1), -np.sin(theta1)], dtype=np.float64)
    c_s1 = np.array([0.0, 0.08, 0.58], dtype=np.float64)
    gt_plane_s1 = SupportPlane(normal=n_s1, d=-float(np.dot(n_s1, c_s1)), centroid=c_s1)
    s1_data = _project_box_and_plane_scene(
        gt_plane=gt_plane_s1,
        box_dims_m=(0.16, 0.12, 0.08),
        rng=rng,
        noise_std_m=0.0015,
        missing_hole=True,
    )
    rect_s1 = _build_synthetic_maps_and_rect(scene_bgr=s1_data["scene_img"])
    bg_rect_s1 = _build_synthetic_maps_and_rect(scene_bgr=s1_data["bg_img"])
    depth_s1 = _build_synthetic_depth_result(s1_data["points_3d_grid"], s1_data["valid_depth"], rect_s1.maps)
    bg_depth_s1 = _build_synthetic_depth_result(s1_data["clean_points_3d_grid"], s1_data["valid_depth"], bg_rect_s1.maps)

    # 3. Fundo incompatível utilizado exclusivamente pelo RANSAC (segmentação por cor)
    bg_rect_diff_key = _build_synthetic_maps_and_rect(scene_bgr=s1_data["bg_img"])
    bg_rect_diff_key.maps.cache_key = "different_rectification_key"
    cfg_ransac_color = ReconstructionConfig(
        bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
        segmentation=SegmentationConfig(strategy="color_intensity", min_hsv_value=50, min_area_px=300),
        plane_method="ransac",
        ransac_plane=RansacPlaneConfig(distance_threshold_m=0.006, min_inliers=400, random_seed=42),
    )
    res_bg_diff_key = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_s1,
        config=cfg_ransac_color,
        background_rect_result=bg_rect_diff_key,
        background_depth_result=bg_depth_s1,
        current_setup_id="sessao_A",
        background_setup_id="sessao_A",
    )
    res_bg_diff_sess = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_s1,
        config=cfg_ransac_color,
        background_rect_result=bg_rect_s1,
        background_depth_result=bg_depth_s1,
        current_setup_id="sessao_B",
        background_setup_id="sessao_A",
    )
    res_bg_legacy = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_s1,
        config=cfg_ransac_color,
        background_rect_result=bg_rect_s1,
        background_depth_result=bg_depth_s1,
        current_setup_id="sessao_B",
        background_setup_id=None,
    )
    checks["3_incompatible_background_for_ransac"] = {
        "synthetic": True,
        "divergent_cache_key": {
            "bg_compat_status": res_bg_diff_key.background_compatibility.status if res_bg_diff_key.background_compatibility else None,
            "plane_success": res_bg_diff_key.plane_result.success,
            "eligible": res_bg_diff_key.eligibility.eligible,
            "blocking_codes": res_bg_diff_key.eligibility.blocking_codes,
        },
        "divergent_setup_id": {
            "bg_compat_status": res_bg_diff_sess.background_compatibility.status if res_bg_diff_sess.background_compatibility else None,
            "plane_success": res_bg_diff_sess.plane_result.success,
            "eligible": res_bg_diff_sess.eligibility.eligible,
            "blocking_codes": res_bg_diff_sess.eligibility.blocking_codes,
        },
        "legacy_without_setup_id": {
            "bg_compat_status": res_bg_legacy.background_compatibility.status if res_bg_legacy.background_compatibility else None,
            "plane_success": res_bg_legacy.plane_result.success,
            "eligible": res_bg_legacy.eligibility.eligible,
            "advisory_warnings_count": len(res_bg_legacy.eligibility.advisory_warnings),
        },
    }

    # 4. Segmentação ambígua -> bloqueada na elegibilidade, diagnóstico mantido
    amb_img = np.full((480, 640, 3), (16, 16, 18), dtype=np.uint8)
    cv2.rectangle(amb_img, (0, 20), (95, 170), (200, 200, 200), -1)
    cv2.rectangle(amb_img, (260, 180), (380, 260), (60, 175, 220), -1)
    cv2.rectangle(amb_img, (440, 200), (520, 280), (210, 150, 50), -1)
    rect_amb = _build_synthetic_maps_and_rect(scene_bgr=amb_img)
    res_amb = run_reconstruction_pipeline(
        rect_result=rect_amb,
        depth_result=depth_s1,
        config=cfg_ransac_color,
    )
    checks["4_ambiguous_segmentation_eligibility"] = {
        "synthetic": True,
        "is_ambiguous": res_amb.segmentation.is_ambiguous,
        "visual_mask_generated": res_amb.segmentation.visual_area_px > 0,
        "eligible": res_amb.eligibility.eligible,
        "blocking_codes": res_amb.eligibility.blocking_codes,
    }

    # 5. Ausência de plano -> bloqueada, nuvem e máscara disponíveis
    cfg_no_plane = ReconstructionConfig(
        bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
        segmentation=SegmentationConfig(strategy="color_intensity", min_hsv_value=50, min_area_px=300),
        plane_method="none",
    )
    res_no_plane = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_s1,
        config=cfg_no_plane,
    )
    checks["5_missing_plane_eligibility"] = {
        "synthetic": True,
        "plane_available": res_no_plane.quality.plane_available,
        "filtered_points_available": res_no_plane.object_cloud_filtered.size,
        "eligible": res_no_plane.eligibility.eligible,
        "blocking_codes": res_no_plane.eligibility.blocking_codes,
    }

    # 6. Nuvem insuficiente e cobertura crítica -> bloqueada
    sparse_valid_mask = s1_data["valid_depth"].copy()
    # Remove profundidade da maior parte do objeto deixando apenas ~40 pixels esparsos
    ys_obj, xs_obj = np.nonzero(s1_data["gt_box_mask"])
    sparse_valid_mask[ys_obj, xs_obj] = False
    sparse_valid_mask[ys_obj[:40], xs_obj[:40]] = True
    depth_sparse = _build_synthetic_depth_result(s1_data["clean_points_3d_grid"], sparse_valid_mask, rect_s1.maps)
    res_sparse = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_sparse,
        config=cfg_ransac_color,
    )
    checks["6_insufficient_cloud_eligibility"] = {
        "synthetic": True,
        "final_points": res_sparse.object_cloud_filtered.size,
        "coverage_pct": round(float(res_sparse.quality.object_depth_coverage_pct), 2),
        "eligible": res_sparse.eligibility.eligible,
        "blocking_codes": res_sparse.eligibility.blocking_codes,
    }

    # 7. Cenário sintético válido -> elegível algoritmicamente (não validado fisicamente)
    cfg_valid = ReconstructionConfig(
        bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
        segmentation=SegmentationConfig(strategy="background_subtraction", diff_threshold=20.0, min_area_px=300),
        plane_method="ransac",
        ransac_plane=RansacPlaneConfig(distance_threshold_m=0.006, min_inliers=500, random_seed=42),
    )
    res_valid = run_reconstruction_pipeline(
        rect_result=rect_s1,
        depth_result=depth_s1,
        config=cfg_valid,
        background_rect_result=bg_rect_s1,
        background_depth_result=bg_depth_s1,
        current_setup_id="sessao_A",
        background_setup_id="sessao_A",
    )
    checks["7_valid_synthetic_eligibility"] = {
        "synthetic": True,
        "eligible": res_valid.eligibility.eligible,
        "status": res_valid.eligibility.status,
        "blocking_codes": res_valid.eligibility.blocking_codes,
        "dimensional_accuracy_validated": res_valid.eligibility.dimensional_accuracy_validated,
        "background_compat_status": res_valid.background_compatibility.status if res_valid.background_compatibility else None,
        "final_points": res_valid.object_cloud_filtered.size,
    }

    return checks


# ============================================================================
# CLI Principal
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnóstico offline de segmentação e reconstrução 3D (Issue #4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-suite", action="store_true", help="Executa toda a bateria real (Exp B) + sintética.")
    parser.add_argument("--pair", type=str, default=None, help="Executa apenas um par real de calibração.")
    parser.add_argument("--calibration", type=str, default=str(DEFAULT_CALIB_B), help="Arquivo .npz da calibração.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Diretório de saída.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib_b = StereoCalibrationResult.load(args.calibration)
    calib_d = StereoCalibrationResult.load(DEFAULT_CALIB_D) if DEFAULT_CALIB_D.exists() else None

    if args.pair and not args.run_suite:
        res_pair = diagnose_real_chessboard_pair(args.pair, calib_b, calib_d, out_dir)
        summary = {"real_pairs_experiment_B": [res_pair]}
    else:
        real_results = []
        for pid in REAL_CONSISTENT_PAIRS:
            logger.info("Diagnosticando par real consistente (Exp B): %s", pid)
            real_results.append(diagnose_real_chessboard_pair(pid, calib_b, calib_d, out_dir))

        logger.info("Executando bateria de cenários geométricos sintéticos [SINTETICO]...")
        synth_results = run_synthetic_suite(out_dir)

        logger.info("Executando verificações pontuais da revisão externa...")
        review_checks = run_review_security_checks(calib_b, out_dir)

        summary = {
            "experimental_context": {
                "active_calibration": str(args.calibration),
                "baseline_cm": round(float(calib_b.baseline_cm), 4),
                "old_object_captures_used": False,
                "dimensional_accuracy_validated": False,
                "physical_validation_pending_issue": 8,
            },
            "real_pairs_experiment_B": real_results,
            "synthetic_scenarios": synth_results,
            "review_security_checks": review_checks,
        }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    logger.info("Diagnóstico concluído. Resumo salvo em %s", summary_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
