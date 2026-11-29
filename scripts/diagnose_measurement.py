#!/usr/bin/env python3
"""Script de diagnóstico offline da Issue #5: Bounding Box 3D e Estimativa de Dimensões.

Valida a matemática geométrica, invariância à rotação, planos inclinados,
robustez a ruído/outliers, objetos irregulares, oclusão parcial, bloqueios de
elegibilidade, integração com o PackageRecommender (Issue #6) e projeção 3D->2D
(retificada e original) usando cenários sintéticos controlados e diagnóstico
geométrico auxiliar sobre par consistente do tabuleiro (Experimento B).

Uso:
    .venv/bin/python scripts/diagnose_measurement.py
    .venv/bin/python scripts/diagnose_measurement.py --output-dir data/diagnostics/issue5
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import StereoCalibrationResult
from src.depth import DepthConfig, DepthFormulaMetadata, DepthResult, compute_depth_stats
from src.measurement import (
    BoundingBoxProjectionResult,
    MeasurementConfig,
    MeasurementQualityStatus,
    MeasurementResult,
    OrientedBoundingBox3D,
    PackagingParams,
    build_plane_coordinate_frame,
    estimate_oriented_bounding_box,
    measure_object_from_reconstruction,
    project_bounding_box_to_original_left,
    project_bounding_box_to_rectified_left,
    render_bounding_box_projection,
    render_plane_projection_image,
)
from src.packaging import PackageRecommender
from src.plane import (
    ChessboardPlaneConfig,
    PlaneEstimationResult,
    RansacPlaneConfig,
    SupportPlane,
    estimate_plane_from_chessboard,
)
from src.pointcloud import (
    PointCloud,
    PointCloudBounds,
    PointCloudFilterConfig,
    create_point_cloud_plotly_figure,
)
from src.reconstruction import (
    MeasurementEligibility,
    ReconstructionConfig,
    ReconstructionQuality,
    ReconstructionResult,
    evaluate_measurement_eligibility,
    run_reconstruction_pipeline,
)
from src.rectification import (
    RectificationConfig,
    RectificationMaps,
    RectificationResult,
    StereoRectifier,
)
from src.segmentation import SegmentationConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("diagnose_measurement")

DEFAULT_CALIB_B = Path("data/calibration/stereo_calibration.npz")
DEFAULT_CALIB_PAIRS_DIR = Path("data/calibration/pairs")
DEFAULT_OUTPUT_DIR = Path("data/diagnostics/issue5")
REAL_CONSISTENT_PAIR = "calib_20261128_202719_572"


# ============================================================================
# Geradores Sintéticos Controlados (Explicitamente SINTÉTICOS)
# ============================================================================


def _build_synthetic_maps_and_rect(
    width: int = 640,
    height: int = 480,
    fx: float = 650.0,
    baseline_m: float = 0.2188,
    scene_bgr: Optional[np.ndarray] = None,
) -> RectificationResult:
    """Constrói ``RectificationResult`` sintético compatível com o pipeline."""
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
        cache_key="synthetic_issue5_rect_key",
        compute_time_ms=0.0,
    )
    img = (
        scene_bgr
        if scene_bgr is not None
        else np.full((height, width, 3), (18, 18, 20), dtype=np.uint8)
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
    """Empacota grade 3D sintética em ``DepthResult``."""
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


def _raycast_axis_aligned_boxes_on_plane(
    gt_plane: SupportPlane,
    local_boxes: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    yaw_deg: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    noise_std_m: float = 0.0,
    missing_hole: bool = False,
    add_outliers: bool = False,
    add_below_points: bool = False,
    add_spurious_cluster: bool = False,
) -> Dict[str, Any]:
    """Projeta por ray-casting um ou mais blocos apoiados sobre ``gt_plane`` com rotação ``yaw_deg``."""
    rng = rng if rng is not None else np.random.default_rng(42)
    w, h = 640, 480
    fx = 650.0
    cx, cy = 0.5 * w, 0.5 * h

    frame = build_plane_coordinate_frame(gt_plane)
    th = np.radians(float(yaw_deg))
    c_th, s_th = np.cos(th), np.sin(th)
    e_l = c_th * frame.u_axis + s_th * frame.v_axis
    e_w = -s_th * frame.u_axis + c_th * frame.v_axis
    e_h = frame.n_axis
    origin = frame.origin

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(us - cx) / fx, (vs - cy) / fx, np.ones_like(us)], axis=2)

    denom = rays @ e_h
    t_plane = np.where(np.abs(denom) > 1e-4, -gt_plane.d / denom, np.nan)
    pts_plane = rays * t_plane[:, :, None]
    rel_plane = pts_plane - origin[None, None, :]
    coord_u = np.sum(rel_plane * frame.u_axis[None, None, :], axis=2)
    coord_v = np.sum(rel_plane * frame.v_axis[None, None, :], axis=2)

    o_local = np.array([-np.dot(origin, e_l), -np.dot(origin, e_w), -np.dot(origin, e_h)])
    r_local = np.stack([rays @ e_l, rays @ e_w, rays @ e_h], axis=2)

    t_box_best = np.full((h, w), np.inf, dtype=np.float64)
    hit_box = np.zeros((h, w), dtype=bool)
    max_z_box = max(bmax[2] for _, bmax in local_boxes)

    for bmin, bmax in local_boxes:
        t_near = np.full((h, w), -np.inf, dtype=np.float64)
        t_far = np.full((h, w), np.inf, dtype=np.float64)
        valid_ray = np.ones((h, w), dtype=bool)
        for ax in range(3):
            rd = r_local[:, :, ax]
            ro = o_local[ax]
            parallel = np.abs(rd) < 1e-9
            outside_p = parallel & ((ro < bmin[ax]) | (ro > bmax[ax]))
            valid_ray &= ~outside_p
            rd_safe = np.where(parallel, 1.0, rd)
            t1 = (bmin[ax] - ro) / rd_safe
            t2 = (bmax[ax] - ro) / rd_safe
            t_near = np.where(parallel, t_near, np.maximum(t_near, np.minimum(t1, t2)))
            t_far = np.where(parallel, t_far, np.minimum(t_far, np.maximum(t1, t2)))
        hit_this = valid_ray & (t_far >= np.maximum(t_near, 0.05)) & (t_near > 0.05)
        better = hit_this & (t_near < t_box_best)
        t_box_best = np.where(better, t_near, t_box_best)
        hit_box |= hit_this

    t_hit = np.where(hit_box, t_box_best, t_plane)
    pts_scene = (rays * t_hit[:, :, None]).astype(np.float64)

    bg_img = np.full((h, w, 3), (18, 18, 20), dtype=np.uint8)
    noise_bg = rng.integers(-3, 4, size=(h, w, 3), dtype=np.int16)
    bg_img = np.clip(bg_img.astype(np.int16) + noise_bg, 0, 255).astype(np.uint8)
    scene_img = bg_img.copy()

    if np.any(hit_box):
        pts_box_only = pts_scene[hit_box]
        h_box = gt_plane.signed_distances(pts_box_only)
        top_mask_flat = h_box >= (max_z_box - 0.004)
        ys_b, xs_b = np.nonzero(hit_box)
        scene_img[ys_b[top_mask_flat], xs_b[top_mask_flat]] = (180, 190, 45)
        scene_img[ys_b[~top_mask_flat], xs_b[~top_mask_flat]] = (60, 145, 225)

    in_table = (np.abs(coord_u) <= 0.35) & (np.abs(coord_v) <= 0.30) & (t_plane > 0.20) & (t_plane < 1.50)
    valid_depth = (in_table | hit_box) & np.all(np.isfinite(pts_scene), axis=2)

    if missing_hole and np.any(hit_box):
        ys_h, xs_h = np.nonzero(hit_box)
        cy_b, cx_b = int(np.mean(ys_h)), int(np.mean(xs_h))
        hole = ((us - cx_b) ** 2 + (vs - cy_b) ** 2) <= (16 ** 2)
        valid_depth &= ~hole

    if noise_std_m > 0.0:
        z_noise = rng.normal(0.0, noise_std_m, size=(h, w, 3))
        z_noise[:, :, 0] *= 0.25
        z_noise[:, :, 1] *= 0.25
        pts_scene = pts_scene + z_noise

    clean_pts_grid = pts_scene.copy()
    ys_box, xs_box = np.nonzero(hit_box & valid_depth)
    injected = {"outliers": 0, "below_plane": 0, "spurious_cluster": 0}
    if len(ys_box) > 100:
        if add_outliers:
            sel = rng.choice(len(ys_box), size=min(25, len(ys_box)), replace=False)
            for idx in sel:
                pts_scene[ys_box[idx], xs_box[idx]] += e_h * rng.uniform(0.09, 0.22)
                injected["outliers"] += 1
        if add_below_points:
            sel_b = rng.choice(len(ys_box), size=min(20, len(ys_box)), replace=False)
            for idx in sel_b:
                pts_scene[ys_box[idx], xs_box[idx]] -= e_h * rng.uniform(0.02, 0.06)
                injected["below_plane"] += 1
        if add_spurious_cluster:
            cy_c = int(np.median(ys_box))
            cx_c = int(np.median(xs_box)) + 26
            c_pts = origin + 0.08 * e_l + (max_z_box + 0.08) * e_h
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    py = max(0, min(h - 1, cy_c + dy))
                    px = max(0, min(w - 1, cx_c + dx))
                    pts_scene[py, px] = c_pts + np.array([dx * 0.001, dy * 0.001, 0.0]) + rng.normal(0.0, 0.0004, size=3)
                    valid_depth[py, px] = True
                    injected["spurious_cluster"] += 1

    return {
        "scene_img": scene_img,
        "bg_img": bg_img,
        "points_3d_grid": pts_scene,
        "clean_points_3d_grid": clean_pts_grid,
        "valid_depth": valid_depth,
        "gt_box_mask": hit_box,
        "injected_counts": injected,
    }


def _default_recon_config(
    plane_dist_m: float = 0.004,
    seg_strategy: str = "background_subtraction",
    plane_method: str = "ransac",
) -> ReconstructionConfig:
    return ReconstructionConfig(
        bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
        segmentation=SegmentationConfig(
            strategy=seg_strategy,
            diff_threshold=20.0,
            min_hsv_value=50,
            min_area_px=300,
        ),
        plane_method=plane_method,
        ransac_plane=RansacPlaneConfig(
            distance_threshold_m=0.006,
            max_iterations=800,
            min_inliers=400,
            min_inlier_ratio=0.15,
            random_seed=42,
        ),
        filtering=PointCloudFilterConfig(
            reject_below_plane=True,
            below_plane_tolerance_m=0.005,
            remove_plane_points=True,
            plane_distance_threshold_m=plane_dist_m,
            enable_sor=True,
            sor_k_neighbors=20,
            sor_std_ratio=2.5,
            preserve_extremities=True,
            enable_cluster_removal=True,
            cluster_radius_m=0.015,
            min_cluster_points=30,
        ),
    )


def _format_scenario_metrics(
    name: str,
    gt_dims_cm: Tuple[float, float, float],
    meas: MeasurementResult,
    synthetic: bool = True,
) -> Dict[str, Any]:
    """Extrai métricas padronizadas separando erros sintéticos e indicadores cegos."""
    gt_sorted = tuple(sorted((float(gt_dims_cm[0]), float(gt_dims_cm[1])), reverse=True)) + (float(gt_dims_cm[2]),)
    gt_vol_cm3 = gt_sorted[0] * gt_sorted[1] * gt_sorted[2]
    gt_vol_l = gt_vol_cm3 / 1000.0

    readiness = meas.recommendation_readiness
    entry: Dict[str, Any] = {
        "scenario": name,
        "synthetic": bool(synthetic),
        "status": meas.status,
        "success": bool(meas.success),
        "quality_status": meas.quality_status.value,
        "automatic_recommendation_allowed": (
            bool(readiness.automatic_recommendation_allowed) if readiness is not None else False
        ),
        "requires_operator_review": (
            bool(readiness.requires_operator_review) if readiness is not None else True
        ),
        "review_codes": list(meas.quality.review_codes),
        "review_reasons": list(meas.quality.review_reasons),
        "informational_warnings": list(meas.quality.informational_warnings),
        "boundary_truncation": dict(meas.quality.boundary_truncation),
        "incomplete_coverage_indicators": list(meas.quality.incomplete_coverage_indicators),
        "known_dimensions_cm": [round(v, 3) for v in gt_sorted],
        "known_bounding_volume_cm3": round(gt_vol_cm3, 2),
        "known_bounding_volume_liters": round(gt_vol_l, 4),
        "points_used": int(meas.quality.points_used),
        "warnings": list(meas.warnings),
        "blocking_reasons": list(meas.blocking_reasons),
        "compute_time_ms": round(float(meas.compute_time_ms), 3),
    }

    if meas.success and meas.bounding_box is not None:
        obb = meas.bounding_box
        est = obb.dimensions_cm
        abs_err_mm = [abs(e - g) * 10.0 for e, g in zip(est, gt_sorted)]
        rel_err_pct = [100.0 * abs(e - g) / max(g, 1e-9) for e, g in zip(est, gt_sorted)]
        entry.update({
            "estimated_dimensions_cm": [round(v, 3) for v in est],
            "abs_error_mm": [round(v, 3) for v in abs_err_mm],
            "rel_error_pct": [round(v, 2) for v in rel_err_pct],
            "estimated_bounding_volume_cm3": round(obb.bounding_volume_cm3, 2),
            "estimated_bounding_volume_liters": round(obb.bounding_volume_liters, 4),
            "orientation_deg": round(obb.orientation_deg, 2),
            "orientation_deg_mod90": round(obb.orientation_deg_mod90, 2),
            "is_nearly_square": bool(obb.is_nearly_square),
            "coherence_ok": bool(obb.coherence_checks.get("is_coherent", False)),
            "recommendation_id": (
                meas.recommendation.recommended.package.id
                if meas.recommendation is not None and meas.recommendation.recommended is not None
                else None
            ),
            "recommendation_context": meas.recommendation_context,
        })
    else:
        entry.update({
            "estimated_dimensions_cm": None,
            "abs_error_mm": None,
            "rel_error_pct": None,
            "estimated_bounding_volume_cm3": None,
            "estimated_bounding_volume_liters": None,
            "orientation_deg": None,
            "coherence_ok": None,
            "recommendation_id": None,
            "recommendation_context": meas.recommendation_context,
        })
    return entry


def _run_synthetic_box_pipeline(
    gt_plane: SupportPlane,
    dims_m: Tuple[float, float, float],
    yaw_deg: float,
    rng: np.random.Generator,
    recommender: PackageRecommender,
    noise_std_m: float = 0.0,
    missing_hole: bool = False,
    add_outliers: bool = False,
    add_below_points: bool = False,
    add_spurious_cluster: bool = False,
    plane_dist_m: float = 0.002,
    seg_strategy: str = "background_subtraction",
) -> Tuple[ReconstructionResult, MeasurementResult, RectificationResult, Dict[str, Any]]:
    lx, ly, lz = dims_m
    box = [((-0.5 * lx, -0.5 * ly, 0.0), (0.5 * lx, 0.5 * ly, lz))]
    scene_data = _raycast_axis_aligned_boxes_on_plane(
        gt_plane=gt_plane,
        local_boxes=box,
        yaw_deg=yaw_deg,
        rng=rng,
        noise_std_m=noise_std_m,
        missing_hole=missing_hole,
        add_outliers=add_outliers,
        add_below_points=add_below_points,
        add_spurious_cluster=add_spurious_cluster,
    )
    rect_res = _build_synthetic_maps_and_rect(scene_bgr=scene_data["scene_img"])
    bg_rect_res = _build_synthetic_maps_and_rect(scene_bgr=scene_data["bg_img"])
    depth_res = _build_synthetic_depth_result(scene_data["points_3d_grid"], scene_data["valid_depth"], rect_res.maps)
    cfg = _default_recon_config(plane_dist_m=plane_dist_m, seg_strategy=seg_strategy)
    recon = run_reconstruction_pipeline(
        rect_result=rect_res,
        depth_result=depth_res,
        config=cfg,
        background_rect_result=bg_rect_res if seg_strategy == "background_subtraction" else None,
        current_setup_id="synth_session",
        background_setup_id="synth_session" if seg_strategy == "background_subtraction" else None,
    )
    meas = measure_object_from_reconstruction(
        reconstruction=recon,
        measurement_config=MeasurementConfig(),
        recommender=recommender,
        packaging_params=PackagingParams(),
        run_recommendation=True,
        is_synthetic=True,
    )
    return recon, meas, rect_res, scene_data


# ============================================================================
# Cenários S1 a S9
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnóstico offline da Issue #5 (OBB 3D e Dimensões).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)
    recommender = PackageRecommender()

    # Plano padrão típico da bancada (~28° de inclinação olhando para baixo)
    theta1 = np.radians(28.0)
    n_std = np.array([0.0, -np.cos(theta1), -np.sin(theta1)], dtype=np.float64)
    c_std = np.array([0.0, 0.08, 0.58], dtype=np.float64)
    plane_std = SupportPlane(normal=n_std, d=-float(np.dot(n_std, c_std)), centroid=c_std)

    summary: Dict[str, Any] = {
        "issue": "#5 - Bounding Box 3D e estimativa de dimensoes",
        "disclaimer": (
            "Resultados gerados offline com cenarios SINTETICOS controlados e diagnostico geometrico auxiliar. "
            "NAO comprovam precisao dimensional fisica da bancada definitiva (Issue #8)."
        ),
        "scenarios": {},
    }

    # ------------------------------------------------------------------------
    # S1 — Caixa alinhada (16 x 12 x 8 cm)
    # ------------------------------------------------------------------------
    logger.info("Executando S1 — Caixa alinhada (16 x 12 x 8 cm)...")
    recon_s1, meas_s1, rect_s1, _ = _run_synthetic_box_pipeline(
        plane_std, (0.16, 0.12, 0.08), yaw_deg=0.0, rng=rng, recommender=recommender,
        noise_std_m=0.0, plane_dist_m=0.002,
    )
    if meas_s1.bounding_box is not None:
        proj_s1 = project_bounding_box_to_rectified_left(
            meas_s1.bounding_box, rect_s1.maps.P1, rect_s1.maps.image_size
        )
        vis_s1 = render_bounding_box_projection(
            rect_s1.left_rectified, meas_s1.bounding_box, proj_s1, tag_text="[SINTETICO S1] Caixa alinhada"
        )
        cv2.imwrite(str(out_dir / "synthetic_S1_obb_proj.png"), vis_s1)
        cv2.imwrite(
            str(out_dir / "synthetic_S1_plane_2d.png"),
            render_plane_projection_image(
                recon_s1.object_cloud_filtered, meas_s1.bounding_box,
                title="[SINTETICO S1] Projecao 2D no Plano de Apoio",
            ),
        )
        fig_s1, _ = create_point_cloud_plotly_figure(
            primary_cloud=recon_s1.object_cloud_filtered,
            primary_name="Objeto filtrado [SINTETICO]",
            plane=recon_s1.plane_result.plane,
            bounding_box=meas_s1.bounding_box,
            color_mode="height_above_plane",
            title="[SINTETICO S1] Nuvem 3D + OBB + Plano",
        )
        fig_s1.write_html(str(out_dir / "synthetic_S1_cloud_obb.html"), include_plotlyjs="cdn")
    summary["scenarios"]["S1_aligned_box"] = _format_scenario_metrics("S1_aligned_box", (16.0, 12.0, 8.0), meas_s1)

    # ------------------------------------------------------------------------
    # S2 — Caixa rotacionada (0, 30, 45, 60, 90 deg) + Base quadrada
    # ------------------------------------------------------------------------
    logger.info("Executando S2 — Caixa rotacionada e base quadrada...")
    s2_runs: List[Dict[str, Any]] = []
    for ang in (0.0, 30.0, 45.0, 60.0, 90.0):
        recon_r, meas_r, rect_r, _ = _run_synthetic_box_pipeline(
            plane_std, (0.16, 0.12, 0.08), yaw_deg=ang, rng=rng, recommender=recommender,
            noise_std_m=0.0, plane_dist_m=0.002,
        )
        m_dict = _format_scenario_metrics(f"S2_yaw_{int(ang)}deg", (16.0, 12.0, 8.0), meas_r)
        m_dict["yaw_input_deg"] = ang
        s2_runs.append(m_dict)
        if ang in (30.0, 45.0) and meas_r.bounding_box is not None:
            proj_r = project_bounding_box_to_rectified_left(
                meas_r.bounding_box, rect_r.maps.P1, rect_r.maps.image_size
            )
            cv2.imwrite(
                str(out_dir / f"synthetic_S2_rot_{int(ang)}.png"),
                render_bounding_box_projection(
                    rect_r.left_rectified, meas_r.bounding_box, proj_r,
                    tag_text=f"[SINTETICO S2] Yaw={int(ang)} deg",
                ),
            )
            if ang == 45.0:
                cv2.imwrite(
                    str(out_dir / "synthetic_S2_plane_2d_45deg.png"),
                    render_plane_projection_image(
                        recon_r.object_cloud_filtered, meas_r.bounding_box,
                        title="[SINTETICO S2] Projecao 2D no Plano (Yaw=45 deg)",
                    ),
                )

    square_runs: List[Dict[str, Any]] = []
    for ang in (0.0, 45.0):
        _, meas_sq, _, _ = _run_synthetic_box_pipeline(
            plane_std, (0.12, 0.12, 0.08), yaw_deg=ang, rng=rng, recommender=recommender,
            noise_std_m=0.0, plane_dist_m=0.002,
        )
        sq_dict = _format_scenario_metrics(f"S2_square_{int(ang)}deg", (12.0, 12.0, 8.0), meas_sq)
        sq_dict["yaw_input_deg"] = ang
        square_runs.append(sq_dict)

    l_vals = [r["estimated_dimensions_cm"][0] for r in s2_runs if r["estimated_dimensions_cm"]]
    w_vals = [r["estimated_dimensions_cm"][1] for r in s2_runs if r["estimated_dimensions_cm"]]
    h_vals = [r["estimated_dimensions_cm"][2] for r in s2_runs if r["estimated_dimensions_cm"]]
    summary["scenarios"]["S2_rotated_box"] = {
        "synthetic": True,
        "rotations": s2_runs,
        "square_base": square_runs,
        "invariance_spread_mm": {
            "length_span_mm": round((max(l_vals) - min(l_vals)) * 10.0, 3) if l_vals else None,
            "width_span_mm": round((max(w_vals) - min(w_vals)) * 10.0, 3) if w_vals else None,
            "height_span_mm": round((max(h_vals) - min(h_vals)) * 10.0, 3) if h_vals else None,
        },
    }

    # ------------------------------------------------------------------------
    # S3 — Plano inclinado (25 deg X, 18 deg Y) vs AABB da câmera
    # ------------------------------------------------------------------------
    logger.info("Executando S3 — Plano inclinado (25° X, 18° Y)...")
    rx, ry = np.radians(25.0), np.radians(18.0)
    n_s3 = np.array([np.sin(ry), -np.cos(ry) * np.cos(rx), -np.cos(ry) * np.sin(rx)], dtype=np.float64)
    n_s3 /= np.linalg.norm(n_s3)
    c_s3 = np.array([0.02, 0.06, 0.62], dtype=np.float64)
    plane_s3 = SupportPlane(normal=n_s3, d=-float(np.dot(n_s3, c_s3)), centroid=c_s3)
    recon_s3, meas_s3, rect_s3, _ = _run_synthetic_box_pipeline(
        plane_s3, (0.16, 0.12, 0.08), yaw_deg=25.0, rng=rng, recommender=recommender,
        noise_std_m=0.0, plane_dist_m=0.002, seg_strategy="color_intensity",
    )
    pts_s3 = recon_s3.object_cloud_filtered.points_xyz
    cam_aabb_cm = (np.max(pts_s3, axis=0) - np.min(pts_s3, axis=0)) * 100.0 if len(pts_s3) else np.zeros(3)
    s3_entry = _format_scenario_metrics("S3_tilted_plane", (16.0, 12.0, 8.0), meas_s3)
    s3_entry["camera_axis_aabb_cm"] = [round(float(v), 2) for v in cam_aabb_cm]
    s3_entry["camera_z_span_cm"] = round(float(cam_aabb_cm[2]), 2)
    summary["scenarios"]["S3_tilted_plane"] = s3_entry
    if meas_s3.bounding_box is not None:
        proj_s3 = project_bounding_box_to_rectified_left(
            meas_s3.bounding_box, rect_s3.maps.P1, rect_s3.maps.image_size
        )
        cv2.imwrite(
            str(out_dir / "synthetic_S3_tilted_proj.png"),
            render_bounding_box_projection(
                rect_s3.left_rectified, meas_s3.bounding_box, proj_s3,
                tag_text="[SINTETICO S3] Plano inclinado (25X, 18Y)",
            ),
        )
        fig_s3, _ = create_point_cloud_plotly_figure(
            primary_cloud=recon_s3.object_cloud_filtered,
            primary_name="Objeto filtrado [SINTETICO]",
            plane=recon_s3.plane_result.plane,
            bounding_box=meas_s3.bounding_box,
            color_mode="height_above_plane",
            title="[SINTETICO S3] Plano Inclinado + OBB Alinhada",
        )
        fig_s3.write_html(str(out_dir / "synthetic_S3_tilted_cloud.html"), include_plotlyjs="cdn")

    # ------------------------------------------------------------------------
    # S4 — Ruído e outliers: Antes vs Depois da filtragem da Issue #4
    # ------------------------------------------------------------------------
    logger.info("Executando S4 — Ruído e outliers (antes vs depois da filtragem)...")
    recon_s4, meas_s4_after, rect_s4, s4_data = _run_synthetic_box_pipeline(
        plane_std, (0.16, 0.12, 0.08), yaw_deg=20.0, rng=rng, recommender=recommender,
        noise_std_m=0.0015, missing_hole=True, add_outliers=True,
        add_below_points=True, add_spurious_cluster=True, plane_dist_m=0.006,
    )
    recon_s4_raw = ReconstructionResult(
        segmentation=recon_s4.segmentation,
        plane_result=recon_s4.plane_result,
        scene_cloud=recon_s4.scene_cloud,
        object_cloud_raw=recon_s4.object_cloud_raw,
        filter_result=recon_s4.filter_result,
        object_cloud_filtered=recon_s4.object_cloud_raw,
        quality=recon_s4.quality,
        total_time_ms=0.0,
        eligibility=recon_s4.eligibility,
        background_compatibility=recon_s4.background_compatibility,
        plane_compatibility=recon_s4.plane_compatibility,
    )
    meas_s4_before = measure_object_from_reconstruction(
        recon_s4_raw, MeasurementConfig(), recommender, PackagingParams(), is_synthetic=True
    )
    s4_before_metrics = _format_scenario_metrics("S4_before_filtering", (16.0, 12.0, 8.0), meas_s4_before)
    s4_after_metrics = _format_scenario_metrics("S4_after_filtering", (16.0, 12.0, 8.0), meas_s4_after)
    s4_before_metrics["robust_comparison"] = (
        meas_s4_before.quality.robust_comparison.to_dict()
        if meas_s4_before.quality.robust_comparison
        else None
    )
    s4_after_metrics["robust_comparison"] = (
        meas_s4_after.quality.robust_comparison.to_dict()
        if meas_s4_after.quality.robust_comparison
        else None
    )
    summary["scenarios"]["S4_noise_and_outliers"] = {
        "synthetic": True,
        "noise_std_mm": 1.5,
        "injected_artifacts": s4_data["injected_counts"],
        "before_filtering": s4_before_metrics,
        "after_filtering": s4_after_metrics,
    }
    if meas_s4_after.bounding_box is not None:
        proj_s4 = project_bounding_box_to_rectified_left(
            meas_s4_after.bounding_box, rect_s4.maps.P1, rect_s4.maps.image_size
        )
        cv2.imwrite(
            str(out_dir / "synthetic_S4_filtered_proj.png"),
            render_bounding_box_projection(
                rect_s4.left_rectified, meas_s4_after.bounding_box, proj_s4,
                tag_text="[SINTETICO S4] Pos-filtragem SOR+Cluster",
            ),
        )

    # ------------------------------------------------------------------------
    # S5 — Objeto irregular (bloco em L, envelope 18 x 12 x 9 cm)
    # ------------------------------------------------------------------------
    logger.info("Executando S5 — Objeto irregular (bloco em L)...")
    # Braço 1: [-0.09, +0.09] x [-0.06, -0.02] x [0, 0.09] -> 18 x 4 x 9 cm (648 cm³)
    # Braço 2: [-0.09, -0.01] x [-0.02, +0.06] x [0, 0.09] -> 8 x 8 x 9 cm (576 cm³)
    # Volume físico real do L = 1224 cm³ (1.224 L); envelope OBB = 18 x 12 x 9 cm = 1944 cm³ (1.944 L)
    l_boxes = [
        ((-0.09, -0.06, 0.0), (0.09, -0.02, 0.09)),
        ((-0.09, -0.02, 0.0), (-0.01, 0.06, 0.09)),
    ]
    s5_data = _raycast_axis_aligned_boxes_on_plane(
        gt_plane=plane_std, local_boxes=l_boxes, yaw_deg=22.0, rng=rng, noise_std_m=0.0,
    )
    rect_s5 = _build_synthetic_maps_and_rect(scene_bgr=s5_data["scene_img"])
    bg_rect_s5 = _build_synthetic_maps_and_rect(scene_bgr=s5_data["bg_img"])
    depth_s5 = _build_synthetic_depth_result(s5_data["points_3d_grid"], s5_data["valid_depth"], rect_s5.maps)
    recon_s5 = run_reconstruction_pipeline(
        rect_result=rect_s5, depth_result=depth_s5,
        config=_default_recon_config(plane_dist_m=0.002),
        background_rect_result=bg_rect_s5,
        current_setup_id="synth_s5", background_setup_id="synth_s5",
    )
    meas_s5 = measure_object_from_reconstruction(
        recon_s5, MeasurementConfig(), recommender, PackagingParams(), is_synthetic=True
    )
    s5_entry = _format_scenario_metrics("S5_irregular_L_object", (18.0, 12.0, 9.0), meas_s5)
    s5_entry["true_physical_volume_cm3"] = 1224.0
    s5_entry["true_physical_volume_liters"] = 1.224
    s5_entry["note"] = "Volume estimado refere-se ao volume delimitador da OBB (1.944 L), nao ao volume fisico real do L (1.224 L)."
    summary["scenarios"]["S5_irregular_object"] = s5_entry
    if meas_s5.bounding_box is not None:
        proj_s5 = project_bounding_box_to_rectified_left(
            meas_s5.bounding_box, rect_s5.maps.P1, rect_s5.maps.image_size
        )
        cv2.imwrite(
            str(out_dir / "synthetic_S5_irregular_proj.png"),
            render_bounding_box_projection(
                rect_s5.left_rectified, meas_s5.bounding_box, proj_s5,
                tag_text="[SINTETICO S5] Bloco em L (OBB envelope)",
            ),
        )
        cv2.imwrite(
            str(out_dir / "synthetic_S5_irregular_plane_2d.png"),
            render_plane_projection_image(
                recon_s5.object_cloud_filtered, meas_s5.bounding_box,
                title="[SINTETICO S5] Bloco em L - Projecao 2D no Plano",
            ),
        )
        fig_s5, _ = create_point_cloud_plotly_figure(
            primary_cloud=recon_s5.object_cloud_filtered,
            primary_name="Bloco em L [SINTETICO]",
            plane=recon_s5.plane_result.plane,
            bounding_box=meas_s5.bounding_box,
            color_mode="height_above_plane",
            title="[SINTETICO S5] Objeto Irregular em L + OBB Envelope",
        )
        fig_s5.write_html(str(out_dir / "synthetic_S5_irregular_cloud.html"), include_plotlyjs="cdn")

    # ------------------------------------------------------------------------
    # S6 — Oclusão parcial (lateral interna, base inferior, topo, truncamento borda)
    # ------------------------------------------------------------------------
    logger.info("Executando S6 — Oclusão parcial...")
    recon_base_s6, meas_full_s6, _, _ = _run_synthetic_box_pipeline(
        plane_std, (0.16, 0.12, 0.08), yaw_deg=30.0, rng=rng, recommender=recommender,
        noise_std_m=0.0, plane_dist_m=0.002,
    )
    pts_full_s6 = recon_base_s6.object_cloud_filtered
    frame_s6 = build_plane_coordinate_frame(plane_std)
    local_s6 = frame_s6.world_to_local(pts_full_s6.points_xyz)
    assert meas_full_s6.bounding_box is not None
    proj_l_s6 = (
        pts_full_s6.points_xyz.astype(np.float64) - meas_full_s6.bounding_box.center_3d_m[None, :]
    ) @ meas_full_s6.bounding_box.axis_length
    l_max_s6 = float(np.max(proj_l_s6))

    def _run_occluded_subset(
        keep_mask: np.ndarray,
        label: str,
        detectability_note: str,
    ) -> Dict[str, Any]:
        sub_cloud = pts_full_s6.subset_by_indices(keep_mask)
        recon_sub = ReconstructionResult(
            segmentation=recon_base_s6.segmentation,
            plane_result=recon_base_s6.plane_result,
            scene_cloud=recon_base_s6.scene_cloud,
            object_cloud_raw=sub_cloud,
            filter_result=recon_base_s6.filter_result,
            object_cloud_filtered=sub_cloud,
            quality=recon_base_s6.quality,
            total_time_ms=0.0,
            eligibility=recon_base_s6.eligibility,
            background_compatibility=recon_base_s6.background_compatibility,
            plane_compatibility=recon_base_s6.plane_compatibility,
        )
        meas_o = measure_object_from_reconstruction(
            recon_sub, MeasurementConfig(), recommender, PackagingParams(), is_synthetic=True
        )
        raw_d = _format_scenario_metrics(label, (16.0, 12.0, 8.0), meas_o)
        return {
            "scenario": label,
            "synthetic": True,
            "known_synthetic_errors": {
                "known_dimensions_cm": raw_d["known_dimensions_cm"],
                "estimated_dimensions_cm": raw_d["estimated_dimensions_cm"],
                "abs_error_mm": raw_d["abs_error_mm"],
                "rel_error_pct": raw_d["rel_error_pct"],
            },
            "blind_detectable_indicators": {
                "quality_status": raw_d["quality_status"],
                "automatic_recommendation_allowed": raw_d["automatic_recommendation_allowed"],
                "requires_operator_review": raw_d["requires_operator_review"],
                "review_codes": raw_d["review_codes"],
                "review_reasons": raw_d["review_reasons"],
                "informational_warnings": raw_d["informational_warnings"],
                "incomplete_coverage_indicators": raw_d["incomplete_coverage_indicators"],
                "boundary_truncation": raw_d["boundary_truncation"],
                "base_gap_mm": round(float((meas_o.quality.base_gap_m or 0.0) * 1000.0), 2),
                "warnings": raw_d["warnings"],
                "recommendation_id": raw_d["recommendation_id"],
                "recommendation_context": raw_d["recommendation_context"],
            },
            "detectability_limitation_note": detectability_note,
        }

    # S6d: Objeto tocando a borda direita da imagem (truncamento espacial detectável sem ground truth)
    s6d_box = [((0.18, -0.06, 0.0), (0.34, 0.06, 0.08))]
    s6d_data = _raycast_axis_aligned_boxes_on_plane(
        gt_plane=plane_std, local_boxes=s6d_box, yaw_deg=0.0, rng=rng, noise_std_m=0.0
    )
    rect_s6d = _build_synthetic_maps_and_rect(scene_bgr=s6d_data["scene_img"])
    bg_s6d = _build_synthetic_maps_and_rect(scene_bgr=s6d_data["bg_img"])
    depth_s6d = _build_synthetic_depth_result(s6d_data["points_3d_grid"], s6d_data["valid_depth"], rect_s6d.maps)
    recon_s6d = run_reconstruction_pipeline(
        rect_s6d, depth_s6d, config=_default_recon_config(plane_dist_m=0.002),
        background_rect_result=bg_s6d, current_setup_id="s6d", background_setup_id="s6d",
    )
    meas_s6d = measure_object_from_reconstruction(
        recon_s6d, MeasurementConfig(), recommender, PackagingParams(), is_synthetic=True
    )
    s6d_raw = _format_scenario_metrics("S6d_border_truncation", (16.0, 12.0, 8.0), meas_s6d)

    summary["scenarios"]["S6_partial_occlusion"] = {
        "synthetic": True,
        "S6a_lateral_cut_35mm": _run_occluded_subset(
            proj_l_s6 <= (l_max_s6 - 0.035),
            "S6a_lateral_cut_35mm",
            "Oclusao interna limpa sem borda esparca nem contato com limite da imagem: "
            "nao detectavel sem ground truth (parece uma caixa menor integra de 12.5x12.0x8.0 cm).",
        ),
        "S6b_base_occluded_30mm": _run_occluded_subset(
            local_s6[:, 2] >= 0.030,
            "S6b_base_occluded_30mm",
            "Detecta lacuna_na_base_junto_ao_plano (30 mm) como aviso informativo; nao bloqueia nem exige revisao "
            "porque o plano valido ancora h=0 e preserva a altura de 8.0 cm.",
        ),
        "S6c_top_occluded_above_55mm": _run_occluded_subset(
            local_s6[:, 2] <= 0.055,
            "S6c_top_occluded_above_55mm",
            "Oclusao limpa de topo sem ground truth: o algoritmo observa parede vertical bem amostrada ate 5.5 cm "
            "sem sinal de anomalia cega; documenta-se como limitacao inerente a visao monocular/estereo sem referencia.",
        ),
        "S6d_border_truncation": {
            "scenario": "S6d_border_truncation",
            "synthetic": True,
            "known_synthetic_errors": {
                "known_dimensions_cm": s6d_raw["known_dimensions_cm"],
                "estimated_dimensions_cm": s6d_raw["estimated_dimensions_cm"],
                "abs_error_mm": s6d_raw["abs_error_mm"],
                "rel_error_pct": s6d_raw["rel_error_pct"],
            },
            "blind_detectable_indicators": {
                "quality_status": s6d_raw["quality_status"],
                "automatic_recommendation_allowed": s6d_raw["automatic_recommendation_allowed"],
                "requires_operator_review": s6d_raw["requires_operator_review"],
                "review_codes": s6d_raw["review_codes"],
                "review_reasons": s6d_raw["review_reasons"],
                "informational_warnings": s6d_raw["informational_warnings"],
                "incomplete_coverage_indicators": s6d_raw["incomplete_coverage_indicators"],
                "boundary_truncation": s6d_raw["boundary_truncation"],
                "warnings": s6d_raw["warnings"],
                "recommendation_id": s6d_raw["recommendation_id"],
                "recommendation_context": s6d_raw["recommendation_context"],
            },
            "detectability_limitation_note": "Detectado automaticamente via contato da mascara visual com a borda da imagem.",
        },
    }

    # ------------------------------------------------------------------------
    # S7 — Dados degenerados ou bloqueados
    # ------------------------------------------------------------------------
    logger.info("Executando S7 — Dados degenerados e bloqueios de elegibilidade...")
    empty_cloud = PointCloud.empty((480, 640))
    dummy_rect = _build_synthetic_maps_and_rect()
    dummy_depth = _build_synthetic_depth_result(
        np.full((480, 640, 3), np.nan, dtype=np.float32),
        np.zeros((480, 640), dtype=bool),
        dummy_rect.maps,
    )
    # S7a: Nuvem vazia
    recon_s7a = run_reconstruction_pipeline(
        dummy_rect, dummy_depth, config=_default_recon_config(seg_strategy="color_intensity", plane_method="none")
    )
    meas_s7a = measure_object_from_reconstruction(recon_s7a, recommender=recommender, is_synthetic=True)

    # S7b: Pontos colineares 1D sobre plano válido
    t_line = np.linspace(-0.08, 0.08, 80)
    col_local = np.column_stack([t_line, 0.5 * t_line, np.full_like(t_line, 0.05)])
    col_world = frame_s6.local_to_world(col_local).astype(np.float32)
    col_cloud = PointCloud(
        points_xyz=col_world,
        colors_rgb=np.full((len(col_world), 3), 200, dtype=np.uint8),
        pixels_uv=np.column_stack([np.arange(len(col_world)) + 100, np.full(len(col_world), 200, dtype=np.int32)]),
        image_shape=(480, 640),
    )
    elig_ok_dummy = MeasurementEligibility(eligible=True, status="eligible_algorithmic")
    recon_s7b = ReconstructionResult(
        segmentation=recon_base_s6.segmentation,
        plane_result=PlaneEstimationResult(
            success=True, method="synthetic", plane=plane_std, is_physical_table_reference=True
        ),
        scene_cloud=col_cloud,
        object_cloud_raw=col_cloud,
        filter_result=recon_base_s6.filter_result,
        object_cloud_filtered=col_cloud,
        quality=recon_base_s6.quality,
        total_time_ms=0.0,
        eligibility=elig_ok_dummy,
    )
    meas_s7b = measure_object_from_reconstruction(recon_s7b, recommender=recommender, is_synthetic=True)

    # S7c: Ausência de plano (plane_method="none" sobre cena S1)
    s7c_data = _raycast_axis_aligned_boxes_on_plane(plane_std, [((-0.08, -0.06, 0.0), (0.08, 0.06, 0.08))], rng=rng)
    rect_s7c = _build_synthetic_maps_and_rect(scene_bgr=s7c_data["scene_img"])
    bg_s7c = _build_synthetic_maps_and_rect(scene_bgr=s7c_data["bg_img"])
    depth_s7c = _build_synthetic_depth_result(s7c_data["points_3d_grid"], s7c_data["valid_depth"], rect_s7c.maps)
    recon_s7c = run_reconstruction_pipeline(
        rect_s7c, depth_s7c, config=_default_recon_config(plane_method="none"),
        background_rect_result=bg_s7c, current_setup_id="s7c", background_setup_id="s7c",
    )
    meas_s7c = measure_object_from_reconstruction(recon_s7c, recommender=recommender, is_synthetic=True)

    # S7d: Segmentação ambígua (dois objetos idênticos competitivos)
    amb_img = np.full((480, 640, 3), (18, 18, 20), dtype=np.uint8)
    cv2.rectangle(amb_img, (110, 170), (230, 290), (40, 180, 220), -1)
    cv2.rectangle(amb_img, (390, 170), (510, 290), (40, 180, 220), -1)
    rect_s7d = _build_synthetic_maps_and_rect(scene_bgr=amb_img)
    depth_s7d = _build_synthetic_depth_result(s7c_data["points_3d_grid"], s7c_data["valid_depth"], rect_s7d.maps)
    cfg_s7d = _default_recon_config(seg_strategy="color_intensity", plane_method="none")
    cfg_s7d.segmentation.component_selection = "best_score"
    recon_s7d = run_reconstruction_pipeline(rect_s7d, depth_s7d, config=cfg_s7d)
    meas_s7d = measure_object_from_reconstruction(recon_s7d, recommender=recommender, is_synthetic=True)

    # S7e: Cobertura de profundidade crítica (< 20%) + plano diagnóstico não confirmado
    sparse_mask = s7c_data["valid_depth"].copy()
    ys_sp, xs_sp = np.nonzero(s7c_data["gt_box_mask"])
    sparse_mask[ys_sp, xs_sp] = False
    sparse_mask[ys_sp[::15], xs_sp[::15]] = True
    depth_s7e = _build_synthetic_depth_result(s7c_data["points_3d_grid"], sparse_mask, rect_s7c.maps)
    recon_s7e = run_reconstruction_pipeline(
        rect_s7c, depth_s7e, config=_default_recon_config(plane_method="ransac"),
        background_rect_result=bg_s7c, current_setup_id="s7e", background_setup_id="s7e",
    )
    # Força plano diagnóstico não confirmado na mesa para validar também esse bloqueio
    recon_s7e.plane_result.is_physical_table_reference = False
    recon_s7e.eligibility = evaluate_measurement_eligibility(
        recon_s7e.segmentation, recon_s7e.plane_result, recon_s7e.object_cloud_filtered,
        _default_recon_config(plane_method="ransac"),
    )
    meas_s7e = measure_object_from_reconstruction(recon_s7e, recommender=recommender, is_synthetic=True)

    def _s7_summary(m: MeasurementResult) -> Dict[str, Any]:
        return {
            "success": m.success,
            "status": m.status,
            "bounding_box_is_none": m.bounding_box is None,
            "recommendation_is_none": m.recommendation is None,
            "blocking_codes": m.blocking_codes,
            "blocking_reasons": m.blocking_reasons,
        }

    summary["scenarios"]["S7_degenerate_and_blocked"] = {
        "synthetic": True,
        "S7a_empty_cloud": _s7_summary(meas_s7a),
        "S7b_collinear_points": _s7_summary(meas_s7b),
        "S7c_missing_plane": _s7_summary(meas_s7c),
        "S7d_ambiguous_segmentation": _s7_summary(meas_s7d),
        "S7e_ineligible_low_coverage_unconfirmed_plane": _s7_summary(meas_s7e),
    }

    # ------------------------------------------------------------------------
    # S8 — Integração com recomendador de embalagens
    # ------------------------------------------------------------------------
    logger.info("Executando S8 — Integração com PackageRecommender...")

    def _make_synthetic_box_cloud(dims_m: Tuple[float, float, float]) -> PointCloud:
        lx, ly, lz = dims_m
        grid_x, grid_y, grid_z = np.meshgrid(
            np.linspace(-0.5 * lx, 0.5 * lx, 20),
            np.linspace(-0.5 * ly, 0.5 * ly, 16),
            np.linspace(0.0, lz, 8),
        )
        pts_loc = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        pts_w = frame_s6.local_to_world(pts_loc).astype(np.float32)
        return PointCloud(
            points_xyz=pts_w,
            colors_rgb=np.full((len(pts_w), 3), 180, dtype=np.uint8),
            pixels_uv=np.zeros((len(pts_w), 2), dtype=np.int32),
            image_shape=(480, 640),
        )

    def _run_s8_case(dims_m: Tuple[float, float, float], label: str) -> Dict[str, Any]:
        c_pts = _make_synthetic_box_cloud(dims_m)
        recon_tmp = ReconstructionResult(
            segmentation=recon_base_s6.segmentation,
            plane_result=PlaneEstimationResult(
                success=True, method="synthetic", plane=plane_std, is_physical_table_reference=True
            ),
            scene_cloud=c_pts,
            object_cloud_raw=c_pts,
            filter_result=recon_base_s6.filter_result,
            object_cloud_filtered=c_pts,
            quality=recon_base_s6.quality,
            total_time_ms=0.0,
            eligibility=elig_ok_dummy,
        )
        m_res = measure_object_from_reconstruction(
            recon_tmp,
            measurement_config=MeasurementConfig(compute_robust_comparison=False),
            recommender=recommender,
            packaging_params=PackagingParams(margin_per_face_cm=0.5, wall_thickness_cm=0.4),
            run_recommendation=True,
            is_synthetic=True,
        )
        rec = m_res.recommendation
        return {
            "case": label,
            "input_m": list(dims_m),
            "estimated_cm": [round(v, 3) for v in m_res.bounding_box.dimensions_cm] if m_res.bounding_box else None,
            "quality_status": m_res.quality_status.value,
            "has_compatible": rec.has_compatible if rec else None,
            "recommended_id": rec.recommended.package.id if (rec and rec.recommended) else None,
            "recommended_price_brl": rec.recommended.package.price if (rec and rec.recommended) else None,
            "required_dimensions_cm": [round(v, 3) for v in rec.required_dimensions] if rec else None,
            "orientation_description": (
                rec.recommended.orientation.description if (rec and rec.recommended) else None
            ),
            "recommendation_context": m_res.recommendation_context,
        }

    summary["scenarios"]["S8_packaging_integration"] = {
        "synthetic": True,
        "S8a_fits_caixa_p": _run_s8_case((0.18, 0.12, 0.05), "fits_caixa_p"),
        "S8b_requires_rotation_caixa_m": _run_s8_case((0.11, 0.10, 0.25), "requires_rotation_caixa_m"),
        "S8c_single_margin_boundary_caixa_p": _run_s8_case((0.220, 0.140, 0.060), "single_margin_boundary_caixa_p"),
        "S8d_incompatible_all": _run_s8_case((0.55, 0.42, 0.35), "incompatible_all"),
    }

    # ------------------------------------------------------------------------
    # S9 — Projeção geométrica (Retificada vs Original + Pontos Inválidos + Par Real Exp B)
    # ------------------------------------------------------------------------
    logger.info("Executando S9 — Projeção geométrica (Exp B retificada e original)...")
    calib_b = StereoCalibrationResult.load(DEFAULT_CALIB_B)
    maps_b, _ = StereoRectifier().get_maps(calib_b, config=RectificationConfig(alpha=1.0, zero_disparity=True))

    # Caixa sintética no referencial retificado da calibração B (1280x720)
    plane_b = SupportPlane(normal=n_std, d=-float(np.dot(n_std, np.array([0.0, 0.08, 0.65]))), centroid=np.array([0.0, 0.08, 0.65]))
    frame_b = build_plane_coordinate_frame(plane_b)
    gx, gy, gz = np.meshgrid(
        np.linspace(-0.08, 0.08, 8), np.linspace(-0.06, 0.06, 8), np.linspace(0.0, 0.08, 5)
    )
    pts_b_w = frame_b.local_to_world(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])).astype(np.float32)
    cloud_b = PointCloud(
        points_xyz=pts_b_w,
        colors_rgb=np.full((len(pts_b_w), 3), 200, dtype=np.uint8),
        pixels_uv=np.zeros((len(pts_b_w), 2), dtype=np.int32),
        image_shape=(maps_b.image_size[1], maps_b.image_size[0]),
    )
    obb_s9, _, _ = estimate_oriented_bounding_box(cloud_b, plane_b)
    assert obb_s9 is not None

    proj_rect_s9 = project_bounding_box_to_rectified_left(obb_s9, maps_b.P1, maps_b.image_size)
    proj_orig_s9 = project_bounding_box_to_original_left(
        obb_s9,
        R1=maps_b.R1,
        K_left=calib_b.left_camera.camera_matrix,
        D_left=calib_b.left_camera.dist_coeffs,
        image_size=maps_b.image_size,
        edge_samples=24,
    )
    # Round-trip numérico: original -> undistortPoints(R1, P1) deve coincidir com retificada
    undist_rt = cv2.undistortPoints(
        proj_orig_s9.vertices_2d.reshape(-1, 1, 2),
        calib_b.left_camera.camera_matrix.astype(np.float64),
        calib_b.left_camera.dist_coeffs.astype(np.float64),
        R=maps_b.R1,
        P=maps_b.P1,
    ).reshape(-1, 2)
    rt_err_px = float(np.max(np.linalg.norm(undist_rt - proj_rect_s9.vertices_2d, axis=1)))

    # Contraste: projeção errônea sem R1^T
    proj_no_r1, _ = cv2.projectPoints(
        obb_s9.vertices_3d_m.reshape(-1, 1, 3),
        np.zeros((3, 1)),
        np.zeros((3, 1)),
        calib_b.left_camera.camera_matrix.astype(np.float64),
        calib_b.left_camera.dist_coeffs.astype(np.float64),
    )
    err_without_r1_px = float(np.max(np.linalg.norm(proj_no_r1.reshape(-1, 2) - proj_orig_s9.vertices_2d, axis=1)))

    def _measure_polyline_chord_deviation_px(proj_res: BoundingBoxProjectionResult) -> Tuple[float, float]:
        max_dev = 0.0
        devs: List[float] = []
        for ed in proj_res.edges:
            if not ed.valid or ed.sampled_points_2d is None or len(ed.sampled_points_2d) < 3:
                continue
            pts = ed.sampled_points_2d
            if not np.all(np.isfinite(pts)):
                continue
            p0, p1 = pts[0], pts[-1]
            chord = p1 - p0
            clen = float(np.linalg.norm(chord))
            if clen <= 1e-9:
                continue
            for p in pts[1:-1]:
                d_perp = abs(float(chord[0] * (p[1] - p0[1]) - chord[1] * (p[0] - p0[0]))) / clen
                devs.append(d_perp)
                if d_perp > max_dev:
                    max_dev = d_perp
        mean_dev = float(np.mean(devs)) if devs else 0.0
        return float(max_dev), mean_dev

    # Comparação reta (2 amostras) vs polilinha (24 amostras) na periferia com calibração Exp B
    plane_periph = SupportPlane(
        normal=n_std,
        d=-float(np.dot(n_std, np.array([0.24, -0.04, 0.58]))),
        centroid=np.array([0.24, -0.04, 0.58]),
    )
    frame_periph = build_plane_coordinate_frame(plane_periph)
    gx_p, gy_p, gz_p = np.meshgrid(
        np.linspace(-0.10, 0.10, 8), np.linspace(-0.08, 0.08, 8), np.linspace(0.0, 0.08, 5)
    )
    pts_periph = frame_periph.local_to_world(np.column_stack([gx_p.ravel(), gy_p.ravel(), gz_p.ravel()])).astype(np.float32)
    cloud_periph = PointCloud(
        points_xyz=pts_periph,
        colors_rgb=np.full((len(pts_periph), 3), 200, dtype=np.uint8),
        pixels_uv=np.zeros((len(pts_periph), 2), dtype=np.int32),
        image_shape=(maps_b.image_size[1], maps_b.image_size[0]),
    )
    obb_periph, _, _ = estimate_oriented_bounding_box(cloud_periph, plane_periph)
    assert obb_periph is not None
    proj_expb_poly = project_bounding_box_to_original_left(
        obb_periph, maps_b.R1, calib_b.left_camera.camera_matrix, calib_b.left_camera.dist_coeffs,
        maps_b.image_size, edge_samples=24,
    )
    expb_max_dev_px, expb_mean_dev_px = _measure_polyline_chord_deviation_px(proj_expb_poly)

    # Teste com distorção radial acentuada [SINTÉTICO] vs sem distorção (D = 0)
    strong_dist = np.array([[-0.35, 0.12, 0.0, 0.0, 0.0]], dtype=np.float64)
    zero_dist = np.zeros((1, 5), dtype=np.float64)
    proj_strong_straight = project_bounding_box_to_original_left(
        obb_periph, maps_b.R1, calib_b.left_camera.camera_matrix, strong_dist,
        maps_b.image_size, edge_samples=2,
    )
    proj_strong_poly = project_bounding_box_to_original_left(
        obb_periph, maps_b.R1, calib_b.left_camera.camera_matrix, strong_dist,
        maps_b.image_size, edge_samples=24,
    )
    strong_max_dev_px, strong_mean_dev_px = _measure_polyline_chord_deviation_px(proj_strong_poly)

    proj_nodist_poly = project_bounding_box_to_original_left(
        obb_periph, maps_b.R1, calib_b.left_camera.camera_matrix, zero_dist,
        maps_b.image_size, edge_samples=24,
    )
    nodist_max_dev_px, nodist_mean_dev_px = _measure_polyline_chord_deviation_px(proj_nodist_poly)

    # Imagem comparativa S9: reta (D!=0) vs polilinha (D!=0) vs sem distorção
    canvas_s9_base = np.full((maps_b.image_size[1], maps_b.image_size[0], 3), (15, 23, 42), dtype=np.uint8)
    vis_straight = render_bounding_box_projection(
        canvas_s9_base, obb_periph, proj_strong_straight,
        show_labels=False, tag_text="[SINTETICO] Arestas retas (samples=2, k1=-0.35)",
    )
    vis_poly = render_bounding_box_projection(
        canvas_s9_base, obb_periph, proj_strong_poly,
        show_labels=False, tag_text="[SINTETICO] Polilinhas (samples=24, k1=-0.35)",
    )
    cv2.imwrite(str(out_dir / "synthetic_S9_straight_vs_polyline.png"), np.hstack([vis_straight, vis_poly]))

    # Teste de pontos inválidos (Z < 0, Z ~ 0, NaN, fora do quadro) e imutabilidade da imagem
    obb_invalid = OrientedBoundingBox3D(
        length_m=obb_s9.length_m, width_m=obb_s9.width_m, height_m=obb_s9.height_m,
        length_cm=obb_s9.length_cm, width_cm=obb_s9.width_cm, height_cm=obb_s9.height_cm,
        bounding_volume_m3=obb_s9.bounding_volume_m3, bounding_volume_cm3=obb_s9.bounding_volume_cm3,
        bounding_volume_liters=obb_s9.bounding_volume_liters,
        center_3d_m=obb_s9.center_3d_m, base_center_3d_m=obb_s9.base_center_3d_m,
        orientation_rad=obb_s9.orientation_rad, orientation_deg=obb_s9.orientation_deg,
        orientation_deg_mod90=obb_s9.orientation_deg_mod90, is_nearly_square=obb_s9.is_nearly_square,
        axes_3d=obb_s9.axes_3d,
        vertices_3d_m=np.array([
            [-0.1, -0.1, -0.5],   # atrás da câmera
            [0.1, -0.1, 1e-6],    # profundidade ~0
            [0.1, 0.1, np.nan],   # não finito
            [-0.1, 0.1, 0.8],     # válido dentro
            [-0.1, -0.1, 0.8],    # válido dentro
            [2.0, -0.1, 0.8],     # válido fora do quadro (clipping)
            [0.1, 0.1, 0.8],      # válido dentro
            [-0.1, 0.1, 0.9],     # válido dentro
        ], dtype=np.float64),
        edges=obb_s9.edges,
        plane=obb_s9.plane,
        plane_frame=obb_s9.plane_frame,
        hull_vertices_2d_m=obb_s9.hull_vertices_2d_m,
        rect_corners_2d_m=obb_s9.rect_corners_2d_m,
    )
    proj_inv_rect = project_bounding_box_to_rectified_left(obb_invalid, maps_b.P1, maps_b.image_size)
    proj_inv_orig = project_bounding_box_to_original_left(
        obb_invalid, maps_b.R1, calib_b.left_camera.camera_matrix, calib_b.left_camera.dist_coeffs,
        maps_b.image_size, edge_samples=24,
    )
    blank_img = np.zeros((maps_b.image_size[1], maps_b.image_size[0], 3), dtype=np.uint8)
    blank_before = blank_img.copy()
    _ = render_bounding_box_projection(blank_img, obb_invalid, proj_inv_rect)
    _ = render_bounding_box_projection(blank_img, obb_invalid, proj_inv_orig)
    input_immutable = bool(np.array_equal(blank_img, blank_before))

    # Diagnóstico geométrico auxiliar sobre par real consistente do tabuleiro (Experimento B)
    real_diag_info: Dict[str, Any] = {"executed": False}
    lp = DEFAULT_CALIB_PAIRS_DIR / f"{REAL_CONSISTENT_PAIR}_left.png"
    rp = DEFAULT_CALIB_PAIRS_DIR / f"{REAL_CONSISTENT_PAIR}_right.png"
    if lp.is_file() and rp.is_file():
        img_l_real = cv2.imread(str(lp))
        img_r_real = cv2.imread(str(rp))
        if img_l_real is not None and img_r_real is not None:
            rect_real = StereoRectifier().rectify_pair(
                img_l_real, img_r_real, calib_b, config=RectificationConfig(alpha=1.0, zero_disparity=True)
            )
            cb_plane_res = estimate_plane_from_chessboard(
                img_l_real, img_r_real, calib_b, rect_real.maps,
                config=ChessboardPlaneConfig(board_thickness_m=0.0, confirmed_resting_on_table=False),
                source_pair_id=REAL_CONSISTENT_PAIR,
            )
            if cb_plane_res.success and cb_plane_res.plane is not None:
                fr_real = build_plane_coordinate_frame(cb_plane_res.plane)
                gx_r, gy_r, gz_r = np.meshgrid(
                    np.linspace(-0.08, 0.08, 6), np.linspace(-0.06, 0.06, 6), np.linspace(0.0, 0.08, 4)
                )
                pts_r_w = fr_real.local_to_world(np.column_stack([gx_r.ravel(), gy_r.ravel(), gz_r.ravel()])).astype(np.float32)
                cloud_r = PointCloud(
                    points_xyz=pts_r_w,
                    colors_rgb=np.full((len(pts_r_w), 3), 200, dtype=np.uint8),
                    pixels_uv=np.zeros((len(pts_r_w), 2), dtype=np.int32),
                    image_shape=(maps_b.image_size[1], maps_b.image_size[0]),
                )
                obb_r, _, _ = estimate_oriented_bounding_box(cloud_r, cb_plane_res.plane)
                if obb_r is not None:
                    pr_rect = project_bounding_box_to_rectified_left(obb_r, rect_real.maps.P1, rect_real.maps.image_size)
                    pr_orig = project_bounding_box_to_original_left(
                        obb_r, rect_real.maps.R1, calib_b.left_camera.camera_matrix,
                        calib_b.left_camera.dist_coeffs, rect_real.maps.image_size, edge_samples=24,
                    )
                    cv2.imwrite(
                        str(out_dir / f"real_diag_S9_{REAL_CONSISTENT_PAIR}_rect.png"),
                        render_bounding_box_projection(
                            rect_real.left_rectified, obb_r, pr_rect,
                            tag_text="[DIAG GEOM REAL] OBB virtual retificada",
                        ),
                    )
                    orig_before = img_l_real.copy()
                    orig_annot = render_bounding_box_projection(
                        img_l_real, obb_r, pr_orig,
                        tag_text="[DIAG GEOM REAL] OBB virtual original (polilinhas)",
                    )
                    input_immutable = input_immutable and bool(np.array_equal(img_l_real, orig_before))
                    cv2.imwrite(str(out_dir / f"real_diag_S9_{REAL_CONSISTENT_PAIR}_orig.png"), orig_annot)
                    real_diag_info = {
                        "executed": True,
                        "pair_id": REAL_CONSISTENT_PAIR,
                        "note": "Diagnostico geometrico de projecao (OBB virtual sobre plano do tabuleiro Exp B). Nao e medicao fisica.",
                        "rect_drawn_edges": pr_rect.drawn_edge_count,
                        "orig_drawn_edges": pr_orig.drawn_edge_count,
                        "orig_edge_samples": pr_orig.edge_samples,
                    }

    summary["scenarios"]["S9_geometric_projection"] = {
        "synthetic": True,
        "calibration_used": str(DEFAULT_CALIB_B),
        "roundtrip_rect_vs_orig_max_error_px": round(rt_err_px, 6),
        "error_if_R1T_omitted_px": round(err_without_r1_px, 2),
        "straight_vs_polyline_comparison": {
            "exp_b_peripheral_box_24_samples": {
                "max_chord_deviation_px": round(expb_max_dev_px, 4),
                "mean_chord_deviation_px": round(expb_mean_dev_px, 4),
            },
            "synthetic_strong_distortion_k1_neg035_24_samples": {
                "max_chord_deviation_px": round(strong_max_dev_px, 4),
                "mean_chord_deviation_px": round(strong_mean_dev_px, 4),
            },
            "zero_distortion_D0_24_samples": {
                "max_chord_deviation_px": round(nodist_max_dev_px, 10),
                "mean_chord_deviation_px": round(nodist_mean_dev_px, 10),
            },
        },
        "invalid_vertices_test_rect": {
            "valid_vertices": proj_inv_rect.valid_vertex_count,
            "in_frame_vertices": proj_inv_rect.in_frame_vertex_count,
            "drawn_edges": proj_inv_rect.drawn_edge_count,
            "clipped_edges": proj_inv_rect.clipped_edge_count,
            "invalid_edges": proj_inv_rect.invalid_edge_count,
        },
        "invalid_vertices_test_orig": {
            "valid_vertices": proj_inv_orig.valid_vertex_count,
            "in_frame_vertices": proj_inv_orig.in_frame_vertex_count,
            "drawn_edges": proj_inv_orig.drawn_edge_count,
            "clipped_edges": proj_inv_orig.clipped_edge_count,
            "invalid_edges": proj_inv_orig.invalid_edge_count,
            "edge_samples": proj_inv_orig.edge_samples,
        },
        "input_image_immutable": input_immutable,
        "real_pair_projection_diagnostic": real_diag_info,
    }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    logger.info("Diagnósticos salvos com sucesso em %s", out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
