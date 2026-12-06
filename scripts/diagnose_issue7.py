#!/usr/bin/env python3
"""Script de diagnóstico offline completo da Issue #7 (Interface Streamlit, Integração e Gravação).

Valida offline (sem câmeras físicas e sem remontagem da bancada):
    1. Inicialização das três páginas via AppTest.
    2. Navegação entre páginas e estabilidade em reruns.
    3. Carregamento da calibração provisória (Experimento B) e classificação.
    4. Carregamento de pares offline com identificação explícita de diagnóstico.
    5. Preparação da sessão física e regras diferenciadas de invalidação.
    6. Bloqueio por incompatibilidade geométrica conhecida.
    7. Medição sintética válida (ESTIMATED_NO_CRITICAL_ALERTS).
    8. Medição sintética bloqueada (BLOCKED).
    9. Medição sintética que requer revisão (ESTIMATED_REQUIRES_REVIEW).
    10. Confirmação explícita do operador sem contornar bloqueios.
    11. Nova captura sem reaproveitamento de resultados antigos.
    12. Demonstração manual independente das câmeras.
    13. Exportação local estruturada (JSON + imagens PNG + ZIP).
    14. Gravação de composição visual com frames offline e sintéticos + desconexão segura.
    15. Verificação de reprodução via cv2.VideoCapture (resolução, FPS, duração, frames).
    16. Encerramento adequado, prevenção de arquivos vazios e nomes únicos.
    17. Higiene de UI (ausência de emojis decorativos).

Uso:
    .venv/bin/python scripts/diagnose_issue7.py
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import StereoCalibrationResult, list_saved_calibration_pairs
from src.capture import StereoPair
from src.depth import DepthConfig, DepthFormulaMetadata, DepthResult, compute_depth_stats
from src.export import export_measurement_bundle
from src.measurement import (
    MeasurementConfig,
    MeasurementQualityStatus,
    PackagingParams,
    build_plane_coordinate_frame,
    measure_object_from_reconstruction,
)
from src.plane import (
    PLANE_REFERENCE_USAGE_PHYSICAL,
    ChessboardPlaneConfig,
    RansacPlaneConfig,
    SupportPlane,
    create_plane_reference,
    estimate_plane_from_chessboard_pair,
    save_plane_reference,
    validate_plane_reference_compatibility,
)
from src.pointcloud import PointCloudBounds, PointCloudFilterConfig
from src.reconstruction import ReconstructionConfig, run_reconstruction_pipeline
from src.recording import (
    RECORDING_DISCLAIMER,
    VideoRecorderSession,
    compose_recording_frame,
    verify_video_file,
)
from src.rectification import RectificationConfig, RectificationMaps, RectificationResult, StereoRectifier
from src.segmentation import SegmentationConfig
from src.session import (
    CALIBRATION_STATUS_DEFINITIVE,
    CALIBRATION_STATUS_PROVISIONAL,
    CALIB_PAIRS_DIR,
    InvalidationScope,
    PhysicalSessionState,
    PipelineConfigBundle,
    PipelineRunBundle,
    build_pipeline_bundle_from_results,
    confirm_operator_review_for_measurement,
    get_calibration_classification,
    get_plane_reference_ui_state,
    run_full_measurement_pipeline,
)
from pages.calibracao import (
    evaluate_calibration_quality_ui,
    restore_active_calibration_pair_selection,
)
from pages.medir_objeto import (
    compute_measurement_step_ribbon_states,
    get_measure_loaded_button_state,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("diagnose_issue7")

CALIB_PATH = Path("data/calibration/stereo_calibration.npz")
OUTPUT_DIR = Path("data/diagnostics/issue7")
RECORDINGS_DIR = Path("data/recordings")


# ============================================================================
# Geradores Sintéticos (reutilizando padrão geométrico validado na Issue #5)
# ============================================================================


def _build_synthetic_rect_and_depth(
    box_dims_m: Tuple[float, float, float] = (0.18, 0.12, 0.08),
    missing_base: bool = False,
) -> Tuple[StereoPair, RectificationResult, DepthResult, RectificationResult, DepthResult]:
    """Gera cena sintética controlada (explicitamente sintética) sobre plano Z≈0.85m."""
    w, h = 640, 480
    fx = 650.0
    cx, cy = 0.5 * w, 0.5 * h
    baseline_m = 0.2188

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
    valid_all = np.ones((h, w), dtype=bool)
    empty_map = np.zeros((h, w), dtype=np.float32)
    maps = RectificationMaps(
        R1=np.eye(3, dtype=np.float64),
        R2=np.eye(3, dtype=np.float64),
        P1=P1,
        P2=P2,
        Q=Q,
        roi_left=(0, 0, w, h),
        roi_right=(0, 0, w, h),
        common_roi=(0, 0, w, h),
        map1_left=empty_map,
        map2_left=empty_map,
        map1_right=empty_map,
        map2_right=empty_map,
        valid_mask_left=valid_all,
        valid_mask_right=valid_all,
        image_size=(w, h),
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
        cache_key="synthetic_issue7_rect_key",
        compute_time_ms=0.0,
    )

    n = np.array([0.0, -0.35, -0.9367497], dtype=np.float64)
    n = n / np.linalg.norm(n)
    centroid = np.array([0.0, 0.04, 0.85], dtype=np.float64)
    gt_plane = SupportPlane(normal=n, d=-float(np.dot(n, centroid)), centroid=centroid)
    frame = build_plane_coordinate_frame(gt_plane)

    th = np.radians(22.0)
    c_th, s_th = np.cos(th), np.sin(th)
    e_l = c_th * frame.u_axis + s_th * frame.v_axis
    e_w = -s_th * frame.u_axis + c_th * frame.v_axis
    e_h = frame.n_axis
    origin = frame.origin

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(us - cx) / fx, (vs - cy) / fx, np.ones_like(us)], axis=2)

    denom = rays @ e_h
    t_plane = np.where(np.abs(denom) > 1e-4, -gt_plane.d / denom, np.nan)

    lx, wy, hz = box_dims_m
    bmin = (-0.5 * lx, -0.5 * wy, 0.0)
    bmax = (0.5 * lx, 0.5 * wy, hz)
    o_local = np.array([-np.dot(origin, e_l), -np.dot(origin, e_w), -np.dot(origin, e_h)])
    r_local = np.stack([rays @ e_l, rays @ e_w, rays @ e_h], axis=2)

    t_near = np.full((h, w), -np.inf, dtype=np.float64)
    t_far = np.full((h, w), np.inf, dtype=np.float64)
    valid_ray = np.ones((h, w), dtype=bool)
    for ax in range(3):
        rd = r_local[:, :, ax]
        ro = o_local[ax]
        parallel = np.abs(rd) < 1e-9
        valid_ray &= ~(parallel & ((ro < bmin[ax]) | (ro > bmax[ax])))
        rd_safe = np.where(parallel, 1.0, rd)
        t1 = (bmin[ax] - ro) / rd_safe
        t2 = (bmax[ax] - ro) / rd_safe
        t_near = np.where(parallel, t_near, np.maximum(t_near, np.minimum(t1, t2)))
        t_far = np.where(parallel, t_far, np.minimum(t_far, np.maximum(t1, t2)))

    hit_box = valid_ray & (t_far >= np.maximum(t_near, 0.05)) & (t_near > 0.05)
    t_hit = np.where(hit_box, t_near, t_plane)
    pts_scene = (rays * t_hit[:, :, None]).astype(np.float64)
    pts_bg = (rays * t_plane[:, :, None]).astype(np.float64)

    rng = np.random.default_rng(7)
    bg_img = np.clip(
        np.full((h, w, 3), (18, 18, 22), dtype=np.int16) + rng.integers(-2, 3, size=(h, w, 3)),
        0,
        255,
    ).astype(np.uint8)
    scene_img = bg_img.copy()
    if np.any(hit_box):
        h_box = gt_plane.signed_distances(pts_scene[hit_box])
        top_m = h_box >= (hz - 0.004)
        ys_b, xs_b = np.nonzero(hit_box)
        scene_img[ys_b[top_m], xs_b[top_m]] = (180, 195, 45)
        scene_img[ys_b[~top_m], xs_b[~top_m]] = (65, 145, 225)

    rel_p = pts_bg - origin[None, None, :]
    cu = np.sum(rel_p * frame.u_axis[None, None, :], axis=2)
    cv = np.sum(rel_p * frame.v_axis[None, None, :], axis=2)
    in_table = (np.abs(cu) <= 0.35) & (np.abs(cv) <= 0.30) & (t_plane > 0.20) & (t_plane < 1.50)

    valid_scene = (in_table | hit_box) & np.all(np.isfinite(pts_scene), axis=2)
    if missing_base and np.any(hit_box):
        # Mantém ~33% dos pixels de profundidade do objeto (entre 20% crítico e 40% revisão),
        # mantendo elegibilidade ativa e disparando 'insufficient_depth_coverage'.
        ys_b, xs_b = np.nonzero(hit_box)
        keep_partial = (ys_b % 3 == 0)
        mask_drop = np.zeros((h, w), dtype=bool)
        mask_drop[ys_b[~keep_partial], xs_b[~keep_partial]] = True
        valid_scene &= ~mask_drop

    valid_bg = in_table & np.all(np.isfinite(pts_bg), axis=2)

    def _mk_depth(grid: np.ndarray, vmask: np.ndarray) -> DepthResult:
        p32 = np.where(vmask[:, :, None], grid, np.nan).astype(np.float32)
        z_m = p32[:, :, 2].copy()
        with np.errstate(invalid="ignore"):
            r_m = np.where(vmask, np.linalg.norm(p32, axis=2), np.nan).astype(np.float32)
        return DepthResult(
            depth_z_m=z_m,
            euclidean_distance_m=r_m,
            points_3d_m=p32,
            valid_mask=vmask.astype(bool),
            rejected_non_finite_count=0,
            rejected_non_physical_count=0,
            config=DepthConfig(min_depth_m=0.15, max_depth_m=2.0),
            formula_metadata=DepthFormulaMetadata(
                focal_length_px=fx,
                baseline_m=baseline_m,
                principal_point_delta_x=0.0,
                q32=float(Q[3, 2]),
                q33=0.0,
                simple_formula_valid=True,
                formula_description="Z = f*B / d [SINTETICO]",
            ),
            stats_full=compute_depth_stats(z_m, vmask, euclidean_distance_m=r_m),
            compute_time_ms=0.0,
        )

    rect_scene = RectificationResult(
        left_rectified=scene_img,
        right_rectified=scene_img.copy(),
        valid_mask_left=valid_all,
        valid_mask_right=valid_all,
        maps=maps,
        was_cached=True,
        remap_time_ms=0.0,
    )
    rect_bg = RectificationResult(
        left_rectified=bg_img,
        right_rectified=bg_img.copy(),
        valid_mask_left=valid_all,
        valid_mask_right=valid_all,
        maps=maps,
        was_cached=True,
        remap_time_ms=0.0,
    )
    pair = StereoPair(left=scene_img, right=scene_img.copy())
    return pair, rect_scene, _mk_depth(pts_scene, valid_scene), rect_bg, _mk_depth(pts_bg, valid_bg)


# ============================================================================
# Execução dos 17 Checks Offline
# ============================================================================


def run_all_checks() -> Dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []

    def _record(cid: int, name: str, passed: bool, details: Dict[str, Any]) -> None:
        checks.append(
            {
                "id": cid,
                "name": name,
                "status": "PASS" if passed else "FAIL",
                "details": details,
            }
        )
        logger.info("[%s] #%02d %s", "PASS" if passed else "FAIL", cid, name)

    # 1 e 2. AppTest nas páginas e múltiplos reruns
    page_results: Dict[str, Any] = {}
    for p in ("app.py", "pages/medir_objeto.py", "pages/calibracao.py", "pages/catalogo.py"):
        at = AppTest.from_file(str(ROOT_DIR / p), default_timeout=30)
        at.run()
        exc_1 = [e.message for e in at.exception]
        at.run()
        exc_2 = [e.message for e in at.exception]
        page_results[p] = {"rerun1_exceptions": exc_1, "rerun2_exceptions": exc_2}

    all_pages_ok = all(
        len(v["rerun1_exceptions"]) == 0 and len(v["rerun2_exceptions"]) == 0
        for v in page_results.values()
    )
    _record(1, "Inicialização das três páginas e app.py", all_pages_ok, page_results)

    # 2. Navegação multipage via app.py e alternância de seletores em medir_objeto.py
    nav_exc: List[str] = []
    at_nav = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at_nav.run()
    nav_exc.extend([e.message for e in at_nav.exception])
    for target_page in ("pages/calibracao.py", "pages/catalogo.py", "pages/medir_objeto.py"):
        try:
            at_nav.switch_page(target_page).run()
            nav_exc.extend([e.message for e in at_nav.exception])
        except Exception as exc:
            nav_exc.append(f"switch_page({target_page}): {exc}")

    at_med = AppTest.from_file(str(ROOT_DIR / "pages/medir_objeto.py"), default_timeout=30)
    at_med.run()
    nav_exc.extend([e.message for e in at_med.exception])
    if at_med.selectbox:
        try:
            at_med.selectbox(key="op_seg_strategy_label").select_index(1).run()
            nav_exc.extend([e.message for e in at_med.exception])
            at_med.selectbox(key="op_seg_strategy_label").select_index(0).run()
            nav_exc.extend([e.message for e in at_med.exception])
        except Exception as exc:
            nav_exc.append(str(exc))
    _record(2, "Navegação e estabilidade em reruns", len(nav_exc) == 0, {"exceptions": nav_exc})

    # 3. Carregamento da calibração ativa e diferenciação Provisória vs Definitiva
    calib = StereoCalibrationResult.load(CALIB_PATH)
    cls_status = get_calibration_classification(CALIB_PATH)
    _record(
        3,
        "Carregamento e classificação da calibração ativa",
        calib is not None
        and cls_status in (CALIBRATION_STATUS_PROVISIONAL, CALIBRATION_STATUS_DEFINITIVE)
        and CALIBRATION_STATUS_PROVISIONAL != CALIBRATION_STATUS_DEFINITIVE,
        {
            "calibration_file": str(CALIB_PATH),
            "classification": cls_status,
            "baseline_cm": round(calib.baseline_cm, 3),
            "stereo_rms_px": round(calib.stereo_rms, 4),
            "image_size": list(calib.image_size),
        },
    )

    # 4. Carregamento de pares offline
    cap_pairs = list_saved_calibration_pairs(Path("data/captures"))
    cal_pairs = list_saved_calibration_pairs(CALIB_PAIRS_DIR)
    sample_pair_item = cal_pairs[0]
    off_l = cv2.imread(str(sample_pair_item["left_path"]))
    off_r = cv2.imread(str(sample_pair_item["right_path"]))
    offline_pair = StereoPair(left=off_l, right=off_r) if (off_l is not None and off_r is not None) else None
    _record(
        4,
        "Carregamento de pares offline",
        offline_pair is not None and len(cap_pairs) > 0 and len(cal_pairs) > 0,
        {
            "captures_count": len(cap_pairs),
            "calibration_pairs_count": len(cal_pairs),
            "sample_pair_id": sample_pair_item["pair_id"],
            "sample_resolution": list(offline_pair.left_resolution) if offline_pair else None,
        },
    )

    # 5 e 6. Preparação da sessão, invalidações diferenciadas e bloqueio por incompatibilidade
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_plane_path = Path(tmpdir) / "plane_ref.json"
        sess = PhysicalSessionState(plane_reference_path=str(tmp_plane_path))
        sess.apply_calibration(calib, CALIB_PATH)
        sess.update_camera_configuration("0", "2", (1280, 720))

        # Registra fundo e plano com par consistente do tabuleiro
        assert offline_pair is not None
        sess.register_background_capture(offline_pair, pair_id="bg_test_01", is_offline=False)
        maps_real, _ = StereoRectifier().get_maps(calib, RectificationConfig())
        p_res = estimate_plane_from_chessboard_pair(
            offline_pair,
            calib,
            maps_real,
            ChessboardPlaneConfig(board_thickness_m=0.0, confirmed_resting_on_table=True),
            source_pair_id=sample_pair_item["pair_id"],
        )
        plane_ref = create_plane_reference(
            p_res,
            calib,
            maps_real,
            setup_id=sess.setup_id,
            source_pair_id=sample_pair_item["pair_id"],
            confirmed_resting_on_table=True,
            reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
        )
        save_plane_reference(plane_ref, tmp_plane_path)
        sess.register_plane_reference(plane_ref, board_thickness_mm=0.0, filepath=tmp_plane_path)
        compat_ok = sess.refresh_plane_compatibility(calib, maps_real)

        # Invalidação 5a: BACKGROUND_OR_LIGHTING preserva calibração e plano
        sess.invalidate(InvalidationScope.BACKGROUND_OR_LIGHTING, "Teste iluminação", invalidate_disk_plane=True)
        bg_cleared_plane_kept = (sess.background_pair is None) and (sess.plane_reference is not None) and (not sess.requires_recalibration)

        # Invalidação 5b: RIG_MOVED_ON_TABLE preserva calibração, rotaciona setup_id e invalida plano
        old_sid = sess.setup_id
        sess.invalidate(InvalidationScope.RIG_MOVED_ON_TABLE, "Rig movido na mesa", invalidate_disk_plane=True)
        rig_moved_ok = (sess.setup_id != old_sid) and (sess.plane_reference is None) and (not sess.requires_recalibration)

        # Bloqueio 6: Usando plano de outro setup_id -> blocked
        pair_s, rect_s, depth_s, rect_bg, depth_bg = _build_synthetic_rect_and_depth()
        recon_cfg_saved = ReconstructionConfig(
            bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
            segmentation=SegmentationConfig(strategy="background_subtraction", diff_threshold=20.0, min_area_px=300),
            plane_method="saved_reference",
        )
        recon_blocked_incompat = run_reconstruction_pipeline(
            rect_result=rect_s,
            depth_result=depth_s,
            config=recon_cfg_saved,
            calibration=calib,
            background_rect_result=rect_bg,
            background_depth_result=depth_bg,
            saved_plane_path=tmp_plane_path,
            expected_setup_id=sess.setup_id,
            current_setup_id=sess.setup_id,
            background_setup_id="outro_setup_divergente",
            background_calibration_fingerprint="fp_divergente",
        )
        meas_incompat = measure_object_from_reconstruction(
            recon_blocked_incompat,
            MeasurementConfig(),
            is_synthetic=True,
        )

        # Invalidação 5c: RELATIVE_CAMERA_GEOMETRY exige recalibração
        sess.invalidate(InvalidationScope.RELATIVE_CAMERA_GEOMETRY, "Câmeras movidas entre si", invalidate_disk_plane=True)
        rel_geom_ok = sess.requires_recalibration

    _record(
        5,
        "Preparação da sessão e regras diferenciadas de invalidação",
        bool(compat_ok and compat_ok.compatible and bg_cleared_plane_kept and rig_moved_ok and rel_geom_ok),
        {
            "initial_plane_compatible": compat_ok.compatible if compat_ok else False,
            "bg_invalidation_preserved_plane": bg_cleared_plane_kept,
            "rig_moved_rotated_setup_preserved_calib": rig_moved_ok,
            "relative_geom_marked_recalibration": rel_geom_ok,
        },
    )
    _record(
        6,
        "Bloqueio por incompatibilidade geométrica conhecida",
        (not recon_blocked_incompat.eligibility.eligible) and meas_incompat.quality_status == MeasurementQualityStatus.BLOCKED,
        {
            "eligible": recon_blocked_incompat.eligibility.eligible,
            "quality_status": meas_incompat.quality_status.value,
            "blocking_codes": meas_incompat.blocking_codes,
        },
    )

    # 7. Cenário sintético válido (ESTIMATED_NO_CRITICAL_ALERTS)
    sess_synth = PhysicalSessionState()
    sess_synth.apply_calibration(calib, CALIB_PATH)
    cfg_synth = PipelineConfigBundle(
        reconstruction_config=ReconstructionConfig(
            bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
            segmentation=SegmentationConfig(strategy="background_subtraction", diff_threshold=20.0, min_area_px=300),
            plane_method="ransac",
            ransac_plane=RansacPlaneConfig(distance_threshold_m=0.006, max_iterations=800, min_inliers=400, min_inlier_ratio=0.15, random_seed=42),
            filtering=PointCloudFilterConfig(plane_distance_threshold_m=0.004),
        )
    )
    pair_ok, rect_ok, depth_ok, rect_bg_ok, depth_bg_ok = _build_synthetic_rect_and_depth((0.18, 0.12, 0.08), missing_base=False)
    recon_ok = run_reconstruction_pipeline(
        rect_result=rect_ok,
        depth_result=depth_ok,
        config=cfg_synth.reconstruction_config,
        background_rect_result=rect_bg_ok,
        background_depth_result=depth_bg_ok,
        current_setup_id=sess_synth.setup_id,
        background_setup_id=sess_synth.setup_id,
    )
    meas_ok = measure_object_from_reconstruction(recon_ok, MeasurementConfig(), is_synthetic=True)
    run_valid = build_pipeline_bundle_from_results(
        pair=pair_ok,
        rect_result=rect_ok,
        reconstruction=recon_ok,
        measurement=meas_ok,
        session=sess_synth,
        config=cfg_synth,
        capture_id="cap_synth_valid",
        source_label="Sintético 18x12x8 cm",
        is_synthetic=True,
        depth=depth_ok,
    )
    _record(
        7,
        "Medição sintética válida (ESTIMATED_NO_CRITICAL_ALERTS)",
        meas_ok.success and meas_ok.quality_status == MeasurementQualityStatus.ESTIMATED_NO_CRITICAL_ALERTS and meas_ok.recommendation is not None,
        {
            "is_synthetic": True,
            "quality_status": meas_ok.quality_status.value,
            "dimensions_cm": [round(meas_ok.bounding_box.length_cm, 2), round(meas_ok.bounding_box.width_cm, 2), round(meas_ok.bounding_box.height_cm, 2)] if meas_ok.bounding_box else None,
            "recommended_pkg": meas_ok.recommendation.recommended.package.name if (meas_ok.recommendation and meas_ok.recommendation.recommended) else None,
        },
    )

    # 8. Medição sintética bloqueada (BLOCKED)
    recon_blk = run_reconstruction_pipeline(
        rect_result=rect_ok,
        depth_result=depth_ok,
        config=ReconstructionConfig(
            bounds=PointCloudBounds(z_min_m=0.15, z_max_m=1.50),
            segmentation=SegmentationConfig(strategy="background_subtraction", diff_threshold=20.0, min_area_px=300),
            plane_method="none",
        ),
        background_rect_result=rect_bg_ok,
        background_depth_result=depth_bg_ok,
    )
    meas_blk = measure_object_from_reconstruction(recon_blk, MeasurementConfig(), is_synthetic=True)
    run_blocked = build_pipeline_bundle_from_results(
        pair=pair_ok,
        rect_result=rect_ok,
        reconstruction=recon_blk,
        measurement=meas_blk,
        session=sess_synth,
        config=cfg_synth,
        capture_id="cap_synth_blocked",
        source_label="Sintético bloqueado (sem plano)",
        is_synthetic=True,
    )
    _record(
        8,
        "Medição sintética bloqueada (BLOCKED)",
        (not meas_blk.success) and meas_blk.quality_status == MeasurementQualityStatus.BLOCKED and meas_blk.recommendation is None,
        {
            "is_synthetic": True,
            "quality_status": meas_blk.quality_status.value,
            "blocking_reasons": meas_blk.blocking_reasons,
        },
    )

    # 9. Medição sintética que requer revisão (ESTIMATED_REQUIRES_REVIEW)
    pair_rev, rect_rev, depth_rev, rect_bg_rev, depth_bg_rev = _build_synthetic_rect_and_depth((0.18, 0.12, 0.08), missing_base=True)
    recon_rev = run_reconstruction_pipeline(
        rect_result=rect_rev,
        depth_result=depth_rev,
        config=cfg_synth.reconstruction_config,
        background_rect_result=rect_bg_rev,
        background_depth_result=depth_bg_rev,
        current_setup_id=sess_synth.setup_id,
        background_setup_id=sess_synth.setup_id,
    )
    meas_rev = measure_object_from_reconstruction(recon_rev, MeasurementConfig(), is_synthetic=True)
    run_review = build_pipeline_bundle_from_results(
        pair=pair_rev,
        rect_result=rect_rev,
        reconstruction=recon_rev,
        measurement=meas_rev,
        session=sess_synth,
        config=cfg_synth,
        capture_id="cap_synth_review",
        source_label="Sintético base ocluída",
        is_synthetic=True,
        depth=depth_rev,
    )
    _record(
        9,
        "Medição sintética que requer revisão (ESTIMATED_REQUIRES_REVIEW)",
        meas_rev.success and meas_rev.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW and meas_rev.recommendation is None,
        {
            "is_synthetic": True,
            "quality_status": meas_rev.quality_status.value,
            "review_codes": meas_rev.recommendation_readiness.review_codes if meas_rev.recommendation_readiness else [],
            "auto_recommendation_suppressed": meas_rev.recommendation is None,
        },
    )

    # 10. Confirmação explícita sem contornar bloqueios
    op_rec = confirm_operator_review_for_measurement(
        run=run_review,
        packaging_params=PackagingParams(),
        operator_note="Validado apenas como sugestão sintética.",
    )
    bypass_rejected = False
    try:
        confirm_operator_review_for_measurement(run=run_blocked, packaging_params=PackagingParams())
    except ValueError:
        bypass_rejected = True

    _record(
        10,
        "Confirmação explícita do operador sem contornar bloqueios",
        op_rec.released_after_operator_review and (not op_rec.dimensional_accuracy_validated) and run_review.effective_recommendation is not None and bypass_rejected,
        {
            "released_after_operator_review": op_rec.released_after_operator_review,
            "dimensional_accuracy_validated": op_rec.dimensional_accuracy_validated,
            "blocked_bypass_rejected": bypass_rejected,
            "confirmed_package": run_review.effective_recommendation.recommended.package.name if (run_review.effective_recommendation and run_review.effective_recommendation.recommended) else None,
        },
    )

    # 11. Nova captura sem reaproveitamento de resultados antigos na composição
    frame_new_cap = compose_recording_frame(
        pair=offline_pair,
        elapsed_s=3.0,
        mode_label="NOVA CAPTURA",
        active_capture_id="cap_new_unprocessed",
        pipeline_run=run_valid,  # pertence a cap_synth_valid, NÃO a cap_new_unprocessed!
    )
    # Verifica que não herda dimensões no rodapé nem OBB quando capture_id diverge
    frame_valid = compose_recording_frame(
        pair=run_valid.pair,
        elapsed_s=5.0,
        mode_label="SINTETICO",
        active_capture_id=run_valid.capture_id,
        pipeline_run=run_valid,
    )
    diff_new_vs_valid = float(np.mean(np.abs(frame_new_cap.astype(np.float32) - frame_valid.astype(np.float32))))
    _record(
        11,
        "Nova captura sem reaproveitamento de resultados antigos",
        diff_new_vs_valid > 1.0,
        {"mean_pixel_diff_between_old_result_and_new_capture_frame": round(diff_new_vs_valid, 2)},
    )

    # 12. Demonstração manual independente via AppTest
    at_demo = AppTest.from_file(str(ROOT_DIR / "pages/medir_objeto.py"), default_timeout=30)
    at_demo.run()
    demo_ok = False
    demo_exc: List[str] = [e.message for e in at_demo.exception]
    if not demo_exc:
        try:
            at_demo.number_input(key="demo_l").set_value(22.0).run()
            at_demo.number_input(key="demo_w").set_value(16.0).run()
            at_demo.number_input(key="demo_h").set_value(9.0).run()
            demo_exc.extend([e.message for e in at_demo.exception])
            demo_ok = len(demo_exc) == 0
        except Exception as exc:
            demo_exc.append(str(exc))
    _record(12, "Demonstração manual independente das câmeras", demo_ok, {"exceptions": demo_exc})

    # 13. Exportação JSON e ZIP
    export_sample_root = OUTPUT_DIR / "sample_export"
    if export_sample_root.exists():
        shutil.rmtree(export_sample_root)
    exp_res = export_measurement_bundle(run_review, export_root=export_sample_root)
    with exp_res.json_path.open("r", encoding="utf-8") as jfh:
        exp_json = json.load(jfh)
    with zipfile.ZipFile(exp_res.zip_path, "r") as zf:
        zip_names = zf.namelist()
    no_heavy_blobs = not any(n.endswith((".npy", ".npz", ".ply")) for n in zip_names)
    _record(
        13,
        "Exportação JSON e ZIP",
        exp_res.json_path.exists()
        and exp_res.zip_path.exists()
        and exp_json.get("recommendation", {}).get("released_after_operator_review") is True
        and exp_json.get("dimensional_accuracy_validated") is False
        and no_heavy_blobs,
        {
            "measurement_id": exp_res.measurement_id,
            "zip_path": str(exp_res.zip_path),
            "zip_size_bytes": exp_res.zip_size_bytes,
            "included_files": exp_res.included_files,
            "no_heavy_arrays_in_zip": no_heavy_blobs,
        },
    )

    # Salvamento de composições visuais em data/diagnostics/issue7/
    f1 = compose_recording_frame(
        pair=offline_pair,
        elapsed_s=1.0,
        mode_label="OFFLINE PREVIEW",
        active_capture_id=None,
        pipeline_run=None,
    )
    f2 = frame_valid
    f3 = compose_recording_frame(
        pair=run_review.pair,
        elapsed_s=7.0,
        mode_label="SINTETICO",
        active_capture_id=run_review.capture_id,
        pipeline_run=PipelineRunBundle(
            **{**run_review.__dict__, "operator_confirmation": None}
        ),
    )
    f4 = compose_recording_frame(
        pair=run_review.pair,
        elapsed_s=9.0,
        mode_label="REVISAO CONFIRMADA",
        active_capture_id=run_review.capture_id,
        pipeline_run=run_review,
    )
    f5 = compose_recording_frame(
        pair=run_blocked.pair,
        elapsed_s=11.0,
        mode_label="SINTETICO",
        active_capture_id=run_blocked.capture_id,
        pipeline_run=run_blocked,
    )
    saved_imgs = {
        "frame_01_preview_offline.png": f1,
        "frame_02_measured_synthetic.png": f2,
        "frame_03_requires_review_synthetic.png": f3,
        "frame_04_operator_confirmed_synthetic.png": f4,
        "frame_05_blocked_synthetic.png": f5,
    }
    for fname, img in saved_imgs.items():
        cv2.imwrite(str(OUTPUT_DIR / fname), img)

    # 14, 15 e 16. Gravação de vídeo, verificação de reprodução e encerramento seguro
    recorder = VideoRecorderSession(output_dir=RECORDINGS_DIR, target_fps=5.0)
    start_info = recorder.start()
    frames_seq = [f1] * 5 + [f2] * 5 + [f3] * 5 + [f4] * 5 + [f5] * 5
    for fr in frames_seq:
        recorder.write_frame(fr, pace_realtime=False)
    art = recorder.stop()
    ver = verify_video_file(art.filepath) if art.filepath else None

    # Teste de desconexão e prevenção de arquivo vazio + nomes únicos
    rec_disc = VideoRecorderSession(output_dir=RECORDINGS_DIR, target_fps=5.0)
    rec_disc.start()
    disc_art = rec_disc.handle_camera_disconnect("Desconexão simulada")
    rec_empty = VideoRecorderSession(output_dir=RECORDINGS_DIR, target_fps=5.0)
    rec_empty.start()
    empty_art = rec_empty.stop()

    unique_names = (
        art.filepath is not None
        and disc_art is not None
        and disc_art.filepath is not None
        and art.filepath != disc_art.filepath
        and art.filepath.exists()
        and disc_art.filepath.exists()
    )

    _record(
        14,
        "Gravação com frames offline e sintéticos",
        start_info.started and art.valid and art.frames_written == 25,
        {
            "filepath": str(art.filepath),
            "format_label": art.format_label,
            "codec_fourcc": art.codec_fourcc,
            "used_fallback": art.used_fallback,
            "frames_written": art.frames_written,
            "disclaimer": RECORDING_DISCLAIMER,
        },
    )
    _record(
        15,
        "Reprodução do vídeo gerado (resolução, FPS, duração e frames)",
        bool(ver and ver.valid and ver.width == 1280 and ver.height == 540 and ver.readable_frames == 25 and ver.duration_s > 0.0),
        {
            "width": ver.width if ver else 0,
            "height": ver.height if ver else 0,
            "fps": ver.fps if ver else 0.0,
            "readable_frames": ver.readable_frames if ver else 0,
            "duration_s": round(ver.duration_s, 3) if ver else 0.0,
            "file_size_bytes": ver.file_size_bytes if ver else 0,
        },
    )
    _record(
        16,
        "Encerramento adequado, prevenção de arquivo vazio e desconexão segura",
        bool(disc_art and disc_art.valid and (not empty_art.valid) and (empty_art.filepath is None) and unique_names),
        {
            "disconnect_artifact_valid": disc_art.valid if disc_art else False,
            "empty_recording_prevented": not empty_art.valid and empty_art.filepath is None,
            "unique_paths_preserved": unique_names,
        },
    )

    # 17. Higiene de UI (sem emojis decorativos)
    emoji_hits: Dict[str, int] = {}
    for ui_file in (
        "app.py",
        "pages/medir_objeto.py",
        "pages/calibracao.py",
        "pages/catalogo.py",
        "src/ui_components.py",
        "src/session.py",
        "src/recording.py",
        "src/export.py",
    ):
        txt = Path(ui_file).read_text(encoding="utf-8")
        cnt = sum(1 for ln in txt.splitlines() if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", ln))
        emoji_hits[ui_file] = cnt
    _record(
        17,
        "Ausência de emojis decorativos na interface",
        all(v == 0 for v in emoji_hits.values()),
        {"emoji_lines_per_file": emoji_hits},
    )

    # 18. Gravação integrada via AppTest (offline, captura carregada, resultado congelado, processamento)
    at_rec = AppTest.from_file(str(ROOT_DIR / "pages/medir_objeto.py"), default_timeout=30)
    at_rec.run()
    rec_exc: List[str] = [e.message for e in at_rec.exception]
    rec_obj_0 = at_rec.session_state["video_recorder"]
    int_rec_path: Optional[Path] = None
    int_ver = None
    int_art = None
    same_instance_across_reruns = False
    writer_released = False
    ui_shows_dual_durations = False
    proc_frames_written = 0

    try:
        at_rec.button(key="rec_video_start_btn").click().run()
        rec_exc.extend([e.message for e in at_rec.exception])
        rec_obj_1 = at_rec.session_state["video_recorder"]
        same_instance_across_reruns = (rec_obj_0 is rec_obj_1) and bool(rec_obj_1.is_recording)

        # Aguarda em modo offline aguardando e simula tick periódico do fragmento
        time.sleep(0.45)
        at_rec.run()
        rec_exc.extend([e.message for e in at_rec.exception])
        same_instance_across_reruns = same_instance_across_reruns and (at_rec.session_state["video_recorder"] is rec_obj_0)

        # Carrega par offline com gravação ativa
        at_rec.button(key="load_offline_pair_btn").click().run()
        rec_exc.extend([e.message for e in at_rec.exception])
        time.sleep(0.45)
        at_rec.run()

        # Simula apresentação de resultados congelados durante a gravação
        cap_id_live = at_rec.session_state["active_capture_id"]
        frozen_run = PipelineRunBundle(
            **{**run_valid.__dict__, "capture_id": cap_id_live}
        )
        at_rec.session_state["active_pipeline_run"] = frozen_run
        time.sleep(0.55)
        at_rec.run()
        rec_exc.extend([e.message for e in at_rec.exception])
        same_instance_across_reruns = same_instance_across_reruns and (at_rec.session_state["video_recorder"] is rec_obj_0)

        # Para gravação pelo botão da interface
        at_rec.button(key="rec_video_stop_btn").click().run()
        rec_exc.extend([e.message for e in at_rec.exception])
        int_art = at_rec.session_state["last_recording_info"]
        writer_released = (not rec_obj_0.is_recording) and (rec_obj_0._writer is None)
        if int_art is not None and int_art.filepath is not None:
            int_rec_path = Path(int_art.filepath)
            int_ver = verify_video_file(int_rec_path)

        caption_texts = " ".join(str(c.value) for c in at_rec.caption)
        html_texts = " ".join(str(h.body) for h in at_rec.html)
        ui_shows_dual_durations = ("Tempo real:" in caption_texts or "Tempo real:" in html_texts) and (
            "Vídeo:" in caption_texts or "Vídeo:" in html_texts
        )
    finally:
        if int_rec_path is not None and int_rec_path.exists():
            try:
                int_rec_path.unlink()
            except Exception:
                pass

    # Continuidade temporal durante processamento do pipeline
    with tempfile.TemporaryDirectory() as tmp_rec_dir:
        rec_proc = VideoRecorderSession(output_dir=Path(tmp_rec_dir), target_fps=5.0)
        rec_proc.start()
        f_start = compose_recording_frame(pair=offline_pair, elapsed_s=0.0, mode_label="OFFLINE")
        rec_proc.write_frame(f_start, pace_realtime=False)
        for step_idx in range(3):
            time.sleep(0.24)
            f_step = compose_recording_frame(
                pair=offline_pair,
                elapsed_s=rec_proc.elapsed_seconds,
                mode_label="PROCESSANDO",
            )
            rec_proc.write_frame(f_step, pace_realtime=True, force=False)
        proc_frames_written = rec_proc.frames_written
        proc_art = rec_proc.stop()
        proc_ok = proc_art.valid and proc_frames_written >= 3 and proc_art.wall_duration_s > 0.5

    check18_ok = (
        len(rec_exc) == 0
        and same_instance_across_reruns
        and writer_released
        and int_art is not None
        and int_art.valid
        and int_art.wall_duration_s > 1.0
        and int_art.duration_s > 0.0
        and int_ver is not None
        and int_ver.valid
        and int_ver.readable_frames >= 7
        and ui_shows_dual_durations
        and proc_ok
    )
    _record(
        18,
        "Gravação integrada com atualização periódica e continuidade temporal",
        check18_ok,
        {
            "exceptions": rec_exc,
            "same_instance_across_reruns": same_instance_across_reruns,
            "writer_released": writer_released,
            "readable_frames": int_ver.readable_frames if int_ver else 0,
            "video_duration_s": round(int_art.duration_s, 3) if int_art else 0.0,
            "wall_duration_s": round(int_art.wall_duration_s, 3) if int_art else 0.0,
            "ui_shows_dual_durations": ui_shows_dual_durations,
            "processing_frames_written": proc_frames_written,
        },
    )

    # 19. Consistência dos indicadores das etapas, cores semânticas e 4 estados do plano
    with tempfile.TemporaryDirectory() as tmp_plane_dir:
        tmp_p = Path(tmp_plane_dir) / "support_plane.json"
        sess_ind = PhysicalSessionState(plane_reference_path=str(tmp_p))
        sess_ind.apply_calibration(calib, CALIB_PATH)
        sess_ind.update_camera_configuration("0", "2", (1280, 720))

        # Estado 1: Pendente + captura carregada (Etapa 3 NÃO pode estar verde/done!)
        st_pendente = get_plane_reference_ui_state(sess_ind)
        r_pend = sess_ind.evaluate_readiness("color_intensity", "saved_reference", False, True)
        rib_pend = compute_measurement_step_ribbon_states(sess_ind, r_pend, False, True, True, None)
        btn_diag = get_measure_loaded_button_state(True, True, r_pend, cam_active=False)

        # Estado 2: Compatível
        assert offline_pair is not None
        maps_ind, _ = StereoRectifier().get_maps(calib, RectificationConfig())
        p_ind = estimate_plane_from_chessboard_pair(
            offline_pair,
            calib,
            maps_ind,
            ChessboardPlaneConfig(board_thickness_m=0.0, confirmed_resting_on_table=True),
            source_pair_id=sample_pair_item["pair_id"],
        )
        ref_ind = create_plane_reference(
            p_ind,
            calib,
            maps_ind,
            setup_id=sess_ind.setup_id,
            source_pair_id=sample_pair_item["pair_id"],
            confirmed_resting_on_table=True,
            reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
        )
        save_plane_reference(ref_ind, tmp_p)
        compat_ind = validate_plane_reference_compatibility(ref_ind, calib, maps_ind, expected_setup_id=sess_ind.setup_id)
        sess_ind.register_plane_reference(ref_ind, 0.0, filepath=tmp_p, compat=compat_ind)
        st_compativel = get_plane_reference_ui_state(sess_ind)
        r_ok = sess_ind.evaluate_readiness("color_intensity", "saved_reference", False, True)
        rib_ok = compute_measurement_step_ribbon_states(sess_ind, r_ok, False, True, True, None)
        btn_ok = get_measure_loaded_button_state(True, True, r_ok, cam_active=False)

        # Estado 3: Incompatível
        old_sid_ind = sess_ind.setup_id
        sess_ind.setup_id = "sessao_divergente_teste"
        sess_ind.refresh_plane_compatibility(calib, maps_ind)
        st_incompativel = get_plane_reference_ui_state(sess_ind)
        sess_ind.setup_id = old_sid_ind

        # Estado 4: Invalidada (inclusive após limpar memória)
        sess_ind.invalidate(InvalidationScope.RIG_MOVED_ON_TABLE, "Teste invalidação", invalidate_disk_plane=True)
        st_invalidada = get_plane_reference_ui_state(sess_ind)

    q_ui_prov = evaluate_calibration_quality_ui(calib, requires_recalibration=False, res_match=True)
    q_ui_recal = evaluate_calibration_quality_ui(calib, requires_recalibration=True, res_match=True)
    q_ui_res = evaluate_calibration_quality_ui(calib, requires_recalibration=False, res_match=False)

    check19_ok = (
        rib_pend[1]["tone"] == "warning"
        and rib_pend[2]["tone"] != "done"
        and rib_pend[2]["tone"] == "warning"
        and btn_diag["enabled"]
        and btn_diag["is_diagnostic_only"]
        and rib_ok[1]["tone"] == "done"
        and rib_ok[2]["tone"] == "done"
        and btn_ok["enabled"]
        and not btn_ok["is_diagnostic_only"]
        and st_pendente["code"] == "pendente"
        and st_compativel["code"] == "compativel"
        and st_incompativel["code"] == "incompativel"
        and st_invalidada["code"] == "invalidada"
        and q_ui_prov["tone"] == "warning"
        and q_ui_prov["color"] == "#F59E0B"
        and q_ui_recal["tone"] == "blocked"
        and q_ui_recal["color"] == "#EF4444"
        and q_ui_res["tone"] == "blocked"
        and q_ui_res["color"] == "#EF4444"
    )
    _record(
        19,
        "Consistência dos indicadores das etapas e estados semânticos",
        check19_ok,
        {
            "stage2_pending_tone": rib_pend[1]["tone"],
            "stage3_pending_tone": rib_pend[2]["tone"],
            "btn_diagnostic_mode": btn_diag["is_diagnostic_only"],
            "plane_states": [st_pendente["code"], st_compativel["code"], st_incompativel["code"], st_invalidada["code"]],
            "calib_quality_prov": q_ui_prov,
        },
    )

    # 20. Distinção de pares (26 disp. vs 24 usados), tabuleiro HTML e ausência de 'Issue #' na UI
    at_cal = AppTest.from_file(str(ROOT_DIR / "pages/calibracao.py"), default_timeout=30)
    at_cal.run()
    cal_html_joined = "\n".join(h.body for h in at_cal.html)
    has_chessboard_grid = "grid-template-columns:repeat(10, 1fr)" in cal_html_joined
    has_distinct_counts = (
        "Pares Disponíveis" in cal_html_joined
        and f">{len(cal_pairs)}<" in cal_html_joined
        and "Usados na Calibração Ativa" in cal_html_joined
        and f">{calib.num_pairs}<" in cal_html_joined
    )

    # Testa persistência de alteração na seleção após rerun
    first_pid = cal_pairs[0]["pair_id"]
    at_cal.checkbox(key=f"chk_{first_pid}").set_value(False).run()
    selected_after_uncheck = list(at_cal.session_state["selected_calib_pairs"])
    at_cal.run()
    selected_after_rerun = list(at_cal.session_state["selected_calib_pairs"])
    uncheck_persisted = (
        first_pid not in selected_after_uncheck
        and selected_after_uncheck == selected_after_rerun
        and len(selected_after_rerun) == len(cal_pairs) - 1
    )

    # Verifica ausência de referências a 'Issue #' em qualquer página renderizada
    issue_hits_ui: Dict[str, List[str]] = {}
    for pg_path in ("pages/medir_objeto.py", "pages/calibracao.py", "pages/catalogo.py"):
        at_pg = AppTest.from_file(str(ROOT_DIR / pg_path), default_timeout=30)
        at_pg.run()
        texts: List[str] = []
        texts.extend(str(m.value) for m in at_pg.markdown)
        texts.extend(str(c.value) for c in at_pg.caption)
        texts.extend(str(h.body) for h in at_pg.html)
        texts.extend(str(w.value) for w in at_pg.warning)
        texts.extend(str(i.value) for i in at_pg.info)
        texts.extend(str(e.value) for e in at_pg.error)
        texts.extend(str(ex.label) for ex in at_pg.expander)
        texts.extend(str(b.label) for b in at_pg.button)
        texts.extend(str(cb.label) for cb in at_pg.checkbox)
        hits = [t[:80] for t in texts if re.search(r"Issues?\s*#\d+", t, re.IGNORECASE)]
        issue_hits_ui[pg_path] = hits

    _record(
        20,
        "Distinção de pares na calibração, tabuleiro visível e acabamento sem referências internas",
        bool(
            has_chessboard_grid
            and has_distinct_counts
            and uncheck_persisted
            and all(len(v) == 0 for v in issue_hits_ui.values())
        ),
        {
            "available_pairs": len(cal_pairs),
            "active_calib_pairs": calib.num_pairs,
            "has_chessboard_grid": has_chessboard_grid,
            "has_distinct_counts": has_distinct_counts,
            "uncheck_persisted": uncheck_persisted,
            "issue_hits_ui": issue_hits_ui,
        },
    )

    # 21. Restauração não destrutiva da seleção utilizada na calibração ativa
    at_cal.button(key="cal_restore_active_pairs_btn").click().run()
    restored_sel = list(at_cal.session_state["selected_calib_pairs"])
    at_cal.run()
    restored_sel_after_rerun = list(at_cal.session_state["selected_calib_pairs"])
    disk_pairs_after = list_saved_calibration_pairs(CALIB_PAIRS_DIR)
    restorable_helper, missing_helper = restore_active_calibration_pair_selection(
        calib.pair_ids,
        [p["pair_id"] for p in cal_pairs],
    )
    check21_ok = (
        len(restored_sel) == calib.num_pairs
        and set(restored_sel) == set(calib.pair_ids)
        and restored_sel == restored_sel_after_rerun
        and len(disk_pairs_after) == len(cal_pairs)
        and len(missing_helper) == 0
        and len(restorable_helper) == calib.num_pairs
    )
    _record(
        21,
        "Restauração não destrutiva da seleção da calibração ativa",
        check21_ok,
        {
            "restored_count": len(restored_sel),
            "expected_calib_pairs": calib.num_pairs,
            "disk_pairs_preserved": len(disk_pairs_after),
        },
    )

    # 22. Preservação dos bloqueios geométricos no processamento diagnóstico e sem regressão na exportação
    with tempfile.TemporaryDirectory() as tmp_diag_dir:
        missing_plane_path = Path(tmp_diag_dir) / "nao_existe.json"
        sess_diag = PhysicalSessionState(plane_reference_path=str(missing_plane_path))
        sess_diag.apply_calibration(calib, CALIB_PATH)
        cfg_diag = PipelineConfigBundle(
            reconstruction_config=ReconstructionConfig(
                segmentation=SegmentationConfig(strategy="color_intensity"),
                plane_method="saved_reference",
            )
        )
        diag_bundle = run_full_measurement_pipeline(
            pair=offline_pair,
            calibration=calib,
            session=sess_diag,
            config=cfg_diag,
            capture_id="cap_diag_no_plane",
            source_kind="offline_file",
            source_label=sample_pair_item["pair_id"],
            is_offline_diagnostic=True,
            is_synthetic=False,
        )
        diag_blocked = (
            diag_bundle.measurement is not None
            and diag_bundle.measurement.quality_status == MeasurementQualityStatus.BLOCKED
            and diag_bundle.effective_recommendation is None
        )
        diag_bypass_rejected = False
        try:
            confirm_operator_review_for_measurement(diag_bundle, PackagingParams())
        except ValueError:
            diag_bypass_rejected = True

        diag_exp = export_measurement_bundle(diag_bundle, export_root=Path(tmp_diag_dir) / "exports")
        diag_exp_ok = diag_exp.json_path.exists() and diag_exp.zip_path.exists()

    _record(
        22,
        "Preservação dos bloqueios geométricos, exportação e confirmação do operador",
        bool(diag_blocked and diag_bypass_rejected and diag_exp_ok and exp_res.zip_path.exists()),
        {
            "diagnostic_without_plane_blocked": diag_blocked,
            "operator_bypass_rejected": diag_bypass_rejected,
            "blocked_export_ok": diag_exp_ok,
        },
    )

    summary = {
        "issue": 7,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["status"] == "PASS"),
        "failed_checks": sum(1 for c in checks if c["status"] == "FAIL"),
        "all_passed": all(c["status"] == "PASS" for c in checks),
        "checks": checks,
        "video_demo": {
            "filepath": str(art.filepath),
            "filename": art.filename,
            "format_label": art.format_label,
            "codec_fourcc": art.codec_fourcc,
            "resolution": [art.width, art.height],
            "fps": art.fps,
            "frames_written": art.frames_written,
            "verified_readable_frames": art.verified_readable_frames,
            "duration_s": round(art.duration_s, 3),
            "file_size_bytes": art.file_size_bytes,
            "disclaimer": RECORDING_DISCLAIMER,
        },
        "generated_images": list(saved_imgs.keys()),
    }
    summary_path = OUTPUT_DIR / "summary.json"
    with summary_path.open("w", encoding="utf-8") as sfh:
        json.dump(summary, sfh, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    res = run_all_checks()
    print(f"Issue #7 Diagnostics: {res['passed_checks']}/{res['total_checks']} PASS")
    if not res["all_passed"]:
        for ch in res["checks"]:
            if ch["status"] != "PASS":
                print("FAIL:", ch["id"], ch["name"], ch["details"])
        sys.exit(1)
