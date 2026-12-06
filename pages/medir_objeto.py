"""Página principal do PackMeasure — Medição tridimensional e recomendação de embalagens."""

from __future__ import annotations

import html
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.calibration import StereoCalibrationResult, list_saved_calibration_pairs
from src.capture import CameraConfig, StereoCameraCapture, StereoPair
from src.depth import DepthConfig, render_depth_visualization
from src.disparity import SGBM_MODES, SGBMConfig, render_disparity_visualization
from src.export import ExportBundleResult, export_measurement_bundle
from src.measurement import (
    MeasurementConfig,
    MeasurementQualityStatus,
    PackagingParams,
    create_plane_projection_plotly_figure,
)
from src.packaging import (
    DEFAULT_MARGIN_PER_FACE,
    DEFAULT_MIN_OCCUPANCY_THRESHOLD,
    DEFAULT_WALL_THICKNESS,
    PackageRecommender,
    RecommendationResult,
)
from src.plane import (
    PLANE_REFERENCE_DEFAULT_PATH,
    PLANE_REFERENCE_USAGE_PHYSICAL,
    ChessboardPlaneConfig,
    RansacPlaneConfig,
    create_plane_reference,
    estimate_plane_from_chessboard_pair,
    save_plane_reference,
    validate_plane_reference_compatibility,
)
from src.pointcloud import (
    PointCloudBounds,
    PointCloudFilterConfig,
    create_point_cloud_plotly_figure,
)
from src.reconstruction import ReconstructionConfig
from src.recording import (
    RECORDING_DISCLAIMER,
    RecordingArtifactInfo,
    VideoRecorderSession,
    compose_recording_frame,
)
from src.rectification import (
    RectificationConfig,
    StereoRectifier,
    create_epipolar_comparison_image,
    evaluate_pair_chessboard_alignment,
)
from src.segmentation import (
    COMPONENT_SELECTION_MODES,
    SegmentationConfig,
    render_segmentation_mask_image,
    render_segmentation_overlay,
    render_visual_vs_depth_mask,
)
from src.session import (
    CALIBRATION_DIR,
    CALIB_PAIRS_DIR,
    CAPTURES_DIR,
    InvalidationScope,
    PhysicalSessionState,
    PipelineConfigBundle,
    PipelineRunBundle,
    SessionReadiness,
    confirm_operator_review_for_measurement,
    ensure_app_session_state,
    generate_capture_id,
    get_calibration_classification_label,
    get_plane_reference_ui_state,
    list_calibration_files,
    run_full_measurement_pipeline,
)
from src.ui_components import (
    format_dim,
    format_liters,
    format_ptbr_num,
    inject_global_styles,
    render_camera_viewport_placeholder,
    render_comparison_table_custom,
    render_header,
    render_html,
    render_metric_card,
    render_recommended_card_refactored,
    render_semantic_banner,
    render_sidebar_hardware_and_params,
    render_step_ribbon,
    sanitize_user_facing_text,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Helpers de Hardware (preservados para sidebar e página de calibração)
# ============================================================================


def get_resolution_dimensions(res_label: str) -> Tuple[int, int]:
    """Mapeia o rótulo de resolução para largura e altura em pixels."""
    mapping = {
        "1280 × 720 (HD)": (1280, 720),
        "640 × 480 (VGA)": (640, 480),
        "1920 × 1080 (FHD)": (1920, 1080),
    }
    return mapping.get(res_label, (1280, 720))


def stop_cameras() -> None:
    """Libera os recursos das câmeras, fecha gravação ativa se houver e zera os estados."""
    recorder: Optional[VideoRecorderSession] = st.session_state.get("video_recorder")
    if recorder is not None and recorder.is_recording:
        info = recorder.handle_camera_disconnect("Câmeras desconectadas pelo operador.")
        if info is not None:
            st.session_state["last_recording_info"] = info

    cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
    if cam is not None:
        try:
            cam.release()
        except Exception as exc:
            logger.warning("Erro ao liberar câmeras: %s", exc)
        st.session_state["stereo_camera"] = None

    st.session_state["camera_streaming"] = False
    st.session_state["last_live_pair"] = None
    st.session_state["live_frame_timestamps"] = []
    st.session_state["live_fps_estimate"] = 0.0


def start_cameras(left_src: str, right_src: str, width: int, height: int) -> Tuple[bool, str]:
    """Inicializa as câmeras estéreo."""
    stop_cameras()

    try:
        left_cfg = CameraConfig(
            source=left_src,
            width=width,
            height=height,
            fps=30,
            fourcc="MJPG",
            buffer_size=1,
        )
        right_cfg = CameraConfig(
            source=right_src,
            width=width,
            height=height,
            fps=30,
            fourcc=None,
            buffer_size=1,
        )

        stereo = StereoCameraCapture(
            left_config=left_cfg,
            right_config=right_cfg,
        )
        stereo.open()

        st.session_state["stereo_camera"] = stereo
        st.session_state["camera_streaming"] = True
        st.session_state["camera_error"] = None
        return True, "Câmeras conectadas com sucesso."
    except Exception as exc:
        st.session_state["stereo_camera"] = None
        st.session_state["camera_streaming"] = False
        st.session_state["camera_error"] = str(exc)
        return False, str(exc)


# ============================================================================
# Helpers Offline e Gravação
# ============================================================================


def _fmt_pt_opt(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{format_ptbr_num(val, decimals)}{suffix}"


def _list_offline_pairs(source_dir: Path) -> Dict[str, Dict[str, Path]]:
    """Retorna dicionário ``{pair_id: {'left_path': Path, 'right_path': Path}}``."""
    items = list_saved_calibration_pairs(source_dir)
    return {
        item["pair_id"]: {
            "left_path": item["left_path"],
            "right_path": item["right_path"],
        }
        for item in items
    }


def _load_offline_stereo_pair(source_dir: Path, pair_id: str) -> Optional[StereoPair]:
    pairs = _list_offline_pairs(source_dir)
    if pair_id not in pairs:
        return None
    paths = pairs[pair_id]
    img_l = cv2.imread(str(paths["left_path"]))
    img_r = cv2.imread(str(paths["right_path"]))
    if img_l is None or img_r is None:
        return None
    return StereoPair(left=img_l, right=img_r)


def _load_optional_pair_session_metadata(
    source_dir: Path,
    pair_id: str,
) -> Tuple[Optional[str], Optional[str]]:
    meta_path = source_dir / f"{pair_id}_meta.json"
    if not meta_path.exists():
        return None, None
    try:
        with meta_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        setup_id = payload.get("setup_id")
        calib_fp = payload.get("calibration_fingerprint")
        return (
            str(setup_id).strip() if setup_id else None,
            str(calib_fp).strip() if calib_fp else None,
        )
    except Exception:
        return None, None


def _clear_active_capture_and_results() -> None:
    """Limpa captura atual e resultados anteriores sem apagar calibração, plano ou fundo."""
    st.session_state["captured_pair"] = None
    st.session_state["captured_pair_label"] = "Par capturado"
    st.session_state["captured_pair_source_kind"] = "none"
    st.session_state["captured_pair_is_offline"] = False
    st.session_state["active_capture_id"] = None
    st.session_state["active_pipeline_run"] = None
    st.session_state["last_export_bundle"] = None


def _resolve_recording_context() -> Tuple[Optional[StereoPair], str]:
    """Determina o par de imagens e o rótulo de estado atuais para gravação contínua."""
    captured_pair: Optional[StereoPair] = st.session_state.get("captured_pair")
    is_offline = bool(st.session_state.get("captured_pair_is_offline", False))
    cam_active = (
        st.session_state.get("stereo_camera") is not None
        and st.session_state.get("camera_streaming", False)
    )
    active_run: Optional[PipelineRunBundle] = st.session_state.get("active_pipeline_run")
    active_cap_id = st.session_state.get("active_capture_id")

    if captured_pair is not None:
        if (
            active_run is not None
            and active_cap_id is not None
            and active_run.capture_id == active_cap_id
            and active_run.recommendation_is_operator_confirmed
        ):
            return captured_pair, "REVISAO CONFIRMADA"
        if is_offline:
            return captured_pair, "OFFLINE"
        return captured_pair, "CAPTURA CONGELADA"

    if cam_active:
        return st.session_state.get("last_live_pair"), "AO VIVO"

    return None, "OFFLINE AGUARDANDO"


def _record_current_state_frame(
    pair: Optional[StereoPair],
    mode_label: str,
    pace_realtime: bool = False,
    force: bool = True,
    max_dup_frames: int = 15,
) -> int:
    """Escreve frame na gravação ativa sem sobrepor resultados de capturas antigas."""
    recorder: Optional[VideoRecorderSession] = st.session_state.get("video_recorder")
    if recorder is None or not recorder.is_recording:
        return 0

    session: Optional[PhysicalSessionState] = st.session_state.get("physical_session")
    left_id = session.left_camera_source if session else st.session_state.get("left_camera_index", "0")
    right_id = session.right_camera_source if session else st.session_state.get("right_camera_index", "2")
    active_cap_id = st.session_state.get("active_capture_id")
    active_run: Optional[PipelineRunBundle] = st.session_state.get("active_pipeline_run")

    frame = compose_recording_frame(
        pair=pair,
        left_source_id=str(left_id),
        right_source_id=str(right_id),
        elapsed_s=recorder.elapsed_seconds,
        mode_label=mode_label,
        active_capture_id=active_cap_id,
        pipeline_run=active_run,
    )
    return recorder.write_frame(
        frame,
        pace_realtime=pace_realtime,
        max_dup_frames=max_dup_frames,
        force=force,
    )


def _tick_active_recording(force: bool = False, max_dup_frames: int = 15) -> int:
    """Atualiza gravação ativa com base no estado corrente (ao vivo, offline ou resultado)."""
    recorder: Optional[VideoRecorderSession] = st.session_state.get("video_recorder")
    if recorder is None or not recorder.is_recording:
        return 0
    pair, mode_label = _resolve_recording_context()
    return _record_current_state_frame(
        pair=pair,
        mode_label=mode_label,
        pace_realtime=True,
        force=force,
        max_dup_frames=max_dup_frames,
    )


# ============================================================================
# Feed de Câmeras Não Bloqueante (Fragment)
# ============================================================================


@st.fragment(run_every="0.25s")
def _render_live_stream_fragment() -> None:
    """Atualiza periodicamente o preview ao vivo quando as câmeras estão conectadas."""
    cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
    is_streaming = st.session_state.get("camera_streaming", False)
    session: Optional[PhysicalSessionState] = st.session_state.get("physical_session")

    col_l, col_r = st.columns(2)

    if cam is not None and is_streaming:
        try:
            pair = cam.read(flush_buffer=False)
            st.session_state["last_live_pair"] = pair

            now = time.monotonic()
            ts_list: List[float] = list(st.session_state.get("live_frame_timestamps", []))
            ts_list.append(now)
            if len(ts_list) > 15:
                ts_list = ts_list[-15:]
            st.session_state["live_frame_timestamps"] = ts_list
            fps_approx = 0.0
            if len(ts_list) >= 2:
                dt = ts_list[-1] - ts_list[0]
                if dt > 1e-3:
                    fps_approx = (len(ts_list) - 1) / dt
            st.session_state["live_fps_estimate"] = fps_approx

            # Grava preview ao vivo somente se não há captura congelada no momento
            if st.session_state.get("captured_pair") is None:
                _record_current_state_frame(pair=pair, mode_label="AO VIVO", pace_realtime=True, force=False)

            rgb_l = cv2.cvtColor(pair.left, cv2.COLOR_BGR2RGB)
            rgb_r = cv2.cvtColor(pair.right, cv2.COLOR_BGR2RGB)

            res_l = f"{pair.left_resolution[0]} × {pair.left_resolution[1]}"
            res_r = f"{pair.right_resolution[0]} × {pair.right_resolution[1]}"
            fps_txt = f"{format_ptbr_num(fps_approx, 1)} FPS" if fps_approx > 0 else "medindo FPS"
            dev_l = session.left_camera_source if session else st.session_state.get("left_camera_index", "0")
            dev_r = session.right_camera_source if session else st.session_state.get("right_camera_index", "2")

            with col_l:
                render_html(f"""
                <div class="pm-cam-header">
                    <span class="pm-cam-header-title">Câmera Esquerda (Ref. · dev:{html.escape(str(dev_l))})</span>
                    <span class="pm-cam-header-badge" style="color:#10B981;">Conectada ({res_l} · {fps_txt})</span>
                </div>
                """)
                st.image(rgb_l, width="stretch")

            with col_r:
                render_html(f"""
                <div class="pm-cam-header">
                    <span class="pm-cam-header-title">Câmera Direita (Aux. · dev:{html.escape(str(dev_r))})</span>
                    <span class="pm-cam-header-badge" style="color:#10B981;">Conectada ({res_r} · {fps_txt})</span>
                </div>
                """)
                st.image(rgb_r, width="stretch")

        except Exception as exc:
            recorder: Optional[VideoRecorderSession] = st.session_state.get("video_recorder")
            if recorder is not None and recorder.is_recording:
                info = recorder.handle_camera_disconnect(f"Falha na leitura: {exc}")
                if info is not None:
                    st.session_state["last_recording_info"] = info
            st.session_state["camera_streaming"] = False
            st.session_state["camera_error"] = str(exc)

            with col_l:
                render_html(render_camera_viewport_placeholder("Câmera Esquerda", f"Erro na leitura: {exc}"))
            with col_r:
                render_html(render_camera_viewport_placeholder("Câmera Direita", f"Erro na leitura: {exc}"))


def render_live_camera_pair() -> None:
    """Renderiza visualização das câmeras (ao vivo com fragmento ou placeholder desconectado)."""
    cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
    is_streaming = st.session_state.get("camera_streaming", False)

    if cam is not None and is_streaming:
        _render_live_stream_fragment()
        return

    col_l, col_r = st.columns(2)
    with col_l:
        render_html("""
        <div class="pm-cam-header">
            <span class="pm-cam-header-title">Câmera Esquerda (Referência)</span>
            <span class="pm-cam-header-badge" style="color:#64748B;">Desconectada</span>
        </div>
        """)
        render_html(render_camera_viewport_placeholder("Câmera Esquerda", "Conecte as câmeras na barra lateral ou carregue um par offline"))

    with col_r:
        render_html("""
        <div class="pm-cam-header">
            <span class="pm-cam-header-title">Câmera Direita (Auxiliar)</span>
            <span class="pm-cam-header-badge" style="color:#64748B;">Desconectada</span>
        </div>
        """)
        render_html(render_camera_viewport_placeholder("Câmera Direita", "Conecte as câmeras na barra lateral ou carregue um par offline"))


# ============================================================================
# Construção de Configuração do Pipeline (Defaults + Avançado)
# ============================================================================


def _build_pipeline_config_from_state(
    img_width: int,
    img_height: int,
    seg_strategy: str,
    plane_method: str,
    use_bg_for_ransac: bool,
    board_thickness_mm: float,
    confirm_on_table: bool,
) -> PipelineConfigBundle:
    """Monta ``PipelineConfigBundle`` lendo chaves avançadas do ``session_state`` com defaults seguros."""
    ss = st.session_state

    alpha_str = str(ss.get("cv_rect_alpha_mode", "1.0 (preserva campo útil)"))
    try:
        alpha_val = float(alpha_str.split(" ")[0])
    except Exception:
        alpha_val = 1.0

    rect_cfg = RectificationConfig(
        alpha=alpha_val,
        zero_disparity=bool(ss.get("cv_rect_zero_disp", True)),
    )

    use_auto_disp = bool(ss.get("cv_auto_disp", True))
    range_min_z = float(ss.get("cv_rng_min_z", 0.25))
    range_max_z = float(ss.get("cv_rng_max_z", 1.50))

    auto_penalties = bool(ss.get("cv_auto_p", True))
    p1_manual = None if auto_penalties else int(ss.get("cv_p1", 1176))
    p2_manual = None if auto_penalties else int(ss.get("cv_p2", 4704))

    sgbm_cfg = SGBMConfig(
        min_disparity=int(ss.get("cv_min_disp", 80)),
        num_disparities=int(ss.get("cv_num_disp", 448)),
        block_size=int(ss.get("cv_bs", 7)),
        p1=p1_manual,
        p2=p2_manual,
        disp12_max_diff=int(ss.get("cv_d12", 2)),
        uniqueness_ratio=int(ss.get("cv_uniq", 10)),
        speckle_window_size=int(ss.get("cv_spk_win", 100)),
        speckle_range=int(ss.get("cv_spk_rng", 2)),
        pre_filter_cap=int(ss.get("cv_prefilt", 31)),
        mode=str(ss.get("cv_mode", "SGBM_3WAY")),
        use_grayscale=bool(ss.get("cv_gray", False)),
        use_conservative_masks=bool(ss.get("cv_cons_masks", True)),
        compute_lrc=bool(ss.get("cv_lrc_chk", True)),
        apply_lrc_filter=bool(ss.get("cv_lrc_flt", False)),
        lrc_max_diff_px=float(ss.get("cv_lrc_thr", 1.5)),
    )

    depth_cfg = DepthConfig(
        min_depth_m=float(ss.get("cv_min_z", 0.15)),
        max_depth_m=float(ss.get("cv_max_z", 2.00)),
    )

    use_roi = seg_strategy == "manual_roi" or bool(ss.get("rec_use_roi", False))
    roi_tuple = (
        (
            int(ss.get("rec_roi_x", img_width // 4)),
            int(ss.get("rec_roi_y", img_height // 4)),
            int(ss.get("rec_roi_w", max(20, img_width // 2))),
            int(ss.get("rec_roi_h", max(20, img_height // 2))),
        )
        if use_roi
        else None
    )

    seg_cfg = SegmentationConfig(
        strategy=seg_strategy,
        roi_xywh=roi_tuple,
        diff_threshold=float(ss.get("rec_diff_thr", 22.0)),
        use_otsu=bool(ss.get("rec_use_otsu", False)),
        min_hsv_value=int(ss.get("rec_hsv_v", 60)),
        min_hsv_saturation=int(ss.get("rec_hsv_s", 50)),
        morph_open_ksize=int(ss.get("rec_morph_open", 5)),
        morph_close_ksize=int(ss.get("rec_morph_close", 9)),
        min_area_px=int(ss.get("rec_min_area", 500)),
        component_selection=str(ss.get("rec_comp_sel", "best_score")),
    )

    cb_cfg = ChessboardPlaneConfig(
        board_thickness_m=float(board_thickness_mm) / 1000.0,
        confirmed_resting_on_table=bool(confirm_on_table),
    )

    ransac_cfg = RansacPlaneConfig(
        distance_threshold_m=float(ss.get("rec_ransac_thr", 8.0)) / 1000.0,
        max_iterations=int(ss.get("rec_ransac_iters", 1000)),
        min_inliers=int(ss.get("rec_ransac_inl", 300)),
        reject_object_face=bool(ss.get("rec_reject_face", True)),
    )

    filter_cfg = PointCloudFilterConfig(
        reject_below_plane=bool(ss.get("rec_rej_below", True)),
        below_plane_tolerance_m=float(ss.get("rec_below_tol_mm", 5.0)) / 1000.0,
        remove_plane_points=bool(ss.get("rec_rm_plane", True)),
        plane_distance_threshold_m=float(ss.get("rec_plane_rm_mm", 8.0)) / 1000.0,
        enable_sor=bool(ss.get("rec_enable_sor", True)),
        sor_k_neighbors=int(ss.get("rec_sor_k", 20)),
        sor_std_ratio=float(ss.get("rec_sor_std", 2.5)),
        preserve_extremities=bool(ss.get("rec_preserve_ext", True)),
        enable_cluster_removal=bool(ss.get("rec_enable_clust", True)),
        cluster_radius_m=float(ss.get("rec_clust_rad_mm", 15.0)) / 1000.0,
        min_cluster_points=int(ss.get("rec_min_clust", 30)),
    )

    recon_cfg = ReconstructionConfig(
        bounds=PointCloudBounds(),
        segmentation=seg_cfg,
        plane_method=plane_method,
        chessboard_plane=cb_cfg,
        ransac_plane=ransac_cfg,
        filtering=filter_cfg,
    )

    pkg_params = PackagingParams(
        margin_per_face_cm=float(ss.get("margin_per_face", DEFAULT_MARGIN_PER_FACE)),
        wall_thickness_cm=float(ss.get("wall_thickness", DEFAULT_WALL_THICKNESS)),
        min_occupancy_threshold_pct=float(ss.get("min_occupancy_threshold", DEFAULT_MIN_OCCUPANCY_THRESHOLD)),
    )

    proj_lbl = str(ss.get("cv_proj_space", "Imagem esquerda original"))
    proj_space = "rectified_left" if proj_lbl.startswith("Imagem esquerda retificada") else "original_left"

    return PipelineConfigBundle(
        rect_config=rect_cfg,
        use_auto_disparity=use_auto_disp,
        range_min_z_m=range_min_z,
        range_max_z_m=range_max_z,
        sgbm_config=sgbm_cfg,
        depth_config=depth_cfg,
        reconstruction_config=recon_cfg,
        measurement_config=MeasurementConfig(),
        packaging_params=pkg_params,
        use_bg_for_ransac=bool(use_bg_for_ransac),
        max_display_points=int(ss.get("rec_max_disp", 15000)),
        projection_space=proj_space,
    )


# ============================================================================
# Painéis de Sessão Física, Consistência de Etapas e Gravação
# ============================================================================


def compute_measurement_step_ribbon_states(
    session: PhysicalSessionState,
    readiness: SessionReadiness,
    cam_active: bool,
    captured_pair_present: bool,
    captured_pair_is_offline: bool,
    active_run: Optional[PipelineRunBundle],
) -> List[Dict[str, str]]:
    """Calcula estados coerentes da barra de etapas diferenciando captura de preparação."""
    plane_ui = get_plane_reference_ui_state(session)
    bg_ok = (not readiness.background_required) or readiness.background_ready
    calib_ok = readiness.calibration_ready and readiness.calibration_resolution_match
    area_ok = readiness.plane_ready and bg_ok and calib_ok

    # Etapa 1: Câmeras e Calibração
    if not readiness.calibration_ready:
        s1_tone = "blocked"
        s1_sub = "Recalibrar" if session.requires_recalibration else "Calibração pendente"
    elif not readiness.calibration_resolution_match:
        s1_tone = "blocked"
        s1_sub = "Resolução diverge"
    elif cam_active:
        s1_tone = "done"
        s1_sub = "Câmeras conectadas"
    elif captured_pair_present:
        s1_tone = "active"
        s1_sub = "Par offline carregado" if captured_pair_is_offline else "Captura carregada"
    else:
        s1_tone = "active"
        s1_sub = "Aguardando conexão"

    # Etapa 2: Área de medição (plano + fundo)
    if readiness.plane_required and plane_ui["code"] in ("invalidada", "incompativel"):
        s2_tone = "blocked"
        s2_sub = f"Plano {plane_ui['label'].lower()}"
    elif not readiness.plane_required and not bg_ok:
        s2_tone = "warning"
        s2_sub = "Fundo pendente"
    elif area_ok:
        s2_tone = "done"
        s2_sub = "Preparação concluída"
    else:
        s2_tone = "warning"
        s2_sub = "Preparação pendente"

    # Etapa 3: Posicionar objeto (nunca concluída em verde se a preparação estiver pendente)
    if area_ok and captured_pair_present:
        s3_tone = "done"
        s3_sub = "Captura disponível"
    elif area_ok:
        s3_tone = "active"
        s3_sub = "Posicionar e capturar"
    elif captured_pair_present:
        s3_tone = "warning"
        s3_sub = "Captura (prep. pendente)"
    else:
        s3_tone = "pending"
        s3_sub = "Aguarda preparação"

    # Etapa 4: Capturar e medir
    if active_run is not None:
        meas = active_run.measurement
        if active_run.error_message is not None or (
            meas is not None and meas.quality_status == MeasurementQualityStatus.BLOCKED
        ):
            s4_tone = "blocked"
            s4_sub = "Processado (bloqueado)"
        elif meas is not None and meas.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW:
            s4_tone = "warning"
            s4_sub = "Processado (revisão)"
        else:
            s4_tone = "done"
            s4_sub = "Medição executada"
    elif readiness.ready_for_measurement:
        s4_tone = "active"
        s4_sub = "Pronto para medir"
    elif captured_pair_present and calib_ok:
        s4_tone = "warning"
        s4_sub = "Somente diagnóstico"
    else:
        s4_tone = "pending"
        s4_sub = "Aguarda preparação"

    # Etapa 5: Resultado
    if active_run is None:
        s5_tone = "pending"
        s5_sub = "Pendente"
    else:
        meas = active_run.measurement
        if active_run.error_message is not None or (
            meas is not None and meas.quality_status == MeasurementQualityStatus.BLOCKED
        ):
            s5_tone = "blocked"
            s5_sub = "Bloqueado"
        elif meas is not None and meas.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW:
            s5_tone = "warning"
            s5_sub = (
                "Confirmado (revisão)"
                if active_run.recommendation_is_operator_confirmed
                else "Requer revisão"
            )
        else:
            s5_tone = "done"
            s5_sub = "Estimativa disponível"

    return [
        {"step": "Etapa 1", "title": "Preparar câmeras", "subtitle": s1_sub, "tone": s1_tone},
        {"step": "Etapa 2", "title": "Área de medição", "subtitle": s2_sub, "tone": s2_tone},
        {"step": "Etapa 3", "title": "Posicionar objeto", "subtitle": s3_sub, "tone": s3_tone},
        {"step": "Etapa 4", "title": "Capturar e medir", "subtitle": s4_sub, "tone": s4_tone},
        {"step": "Etapa 5", "title": "Resultado", "subtitle": s5_sub, "tone": s5_tone},
    ]


def get_measure_loaded_button_state(
    captured_pair_present: bool,
    calibration_present: bool,
    readiness: SessionReadiness,
    cam_active: bool,
) -> Dict[str, Any]:
    """Define habilitação, rótulo e modo diagnóstico do botão para o par carregado."""
    base_ok = (
        captured_pair_present
        and calibration_present
        and readiness.calibration_ready
        and readiness.calibration_resolution_match
    )
    if not base_ok:
        return {
            "enabled": False,
            "label": "Medir par atual",
            "button_type": "secondary",
            "is_diagnostic_only": False,
            "help": "Carregue um par compatível com a calibração ativa para processar.",
        }
    if readiness.ready_for_measurement:
        return {
            "enabled": True,
            "label": "Medir par atual",
            "button_type": "primary" if not cam_active else "secondary",
            "is_diagnostic_only": False,
            "help": "Executa o pipeline completo de medição sobre o par atual.",
        }
    return {
        "enabled": True,
        "label": "Processar diagnóstico (sem medição válida)",
        "button_type": "secondary",
        "is_diagnostic_only": True,
        "help": (
            "Não existe preparação operacional completa (ex.: plano de apoio válido). "
            "Executa apenas processamento diagnóstico; dimensões e recomendação permanecerão bloqueadas."
        ),
    }


@st.fragment(run_every="0.25s")
def _render_active_recording_fragment() -> None:
    """Atualiza gravação ativa periodicamente em modo ao vivo ou offline, com ou sem resultados."""
    recorder: Optional[VideoRecorderSession] = st.session_state.get("video_recorder")
    if recorder is None or not recorder.is_recording:
        return

    _tick_active_recording(force=False)

    el_sec = int(round(recorder.elapsed_seconds))
    mm, ss_rem = divmod(el_sec, 60)
    vid_dur = format_ptbr_num(recorder.estimated_video_duration_s, 1)
    fname = recorder.filepath.name if recorder.filepath else "gravando..."

    render_html(f"""
    <div class="pm-card-subtle" style="border-left: 4px solid #EF4444; margin-bottom: 0.45rem;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:4px;">
            <span style="font-weight:700; font-size:0.86rem; color:#F87171;">
                REC · Tempo real: {mm:02d}:{ss_rem:02d}
            </span>
            <span style="font-size:0.75rem; color:#CBD5E1;">
                Vídeo: {vid_dur} s ({recorder.frames_written} frames)
            </span>
        </div>
        <div style="font-size:0.74rem; color:#94A3B8; margin-top:4px;">
            Arquivo: <code>{html.escape(fname)}</code> ({html.escape(recorder.format_label)})
        </div>
    </div>
    """)

    rc1, rc2 = st.columns(2)
    with rc1:
        st.button(
            "Iniciar gravação",
            width="stretch",
            disabled=True,
            key="rec_video_start_btn_active",
        )
    with rc2:
        if st.button(
            "Parar gravação",
            width="stretch",
            type="primary",
            key="rec_video_stop_btn",
        ):
            _tick_active_recording(force=(recorder.frames_written == 0), max_dup_frames=4)
            art = recorder.stop()
            st.session_state["last_recording_info"] = art
            st.rerun()


def _render_session_and_recording_bar(
    session: PhysicalSessionState,
    readiness: SessionReadiness,
    captured_pair: Optional[StereoPair],
) -> None:
    """Renderiza faixa compacta de gerenciamento da sessão física e controles de gravação."""
    col_sess, col_rec = st.columns([1.35, 1.15])

    with col_sess:
        cls_lbl = get_calibration_classification_label(session.calibration_status)
        calib_txt = f"{session.calibration_name or 'Nenhuma'} ({cls_lbl})"
        tone_color = (
            "#10B981"
            if readiness.status_code == "pronta"
            else ("#EF4444" if readiness.status_code == "requer_recalibracao" else "#F59E0B")
        )
        bg_txt = (
            f"Disponível ({session.background_pair_id})"
            if session.background_pair is not None
            else ("Opcional" if not readiness.background_required else "Pendente")
        )
        plane_ui = get_plane_reference_ui_state(session)
        plane_txt = (
            plane_ui["label"]
            if readiness.plane_required
            else "Opcional (RANSAC)"
        )
        plane_color = plane_ui["color"] if readiness.plane_required else "#94A3B8"

        render_html(f"""
        <div class="pm-card-subtle" style="border-left: 4px solid {tone_color}; margin-bottom: 0.45rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                <span style="font-weight:700; font-size:0.88rem; color:#F1F5F9;">
                    Sessão Física: <code>{html.escape(session.setup_id)}</code>
                </span>
                <span style="font-size:0.78rem; font-weight:700; color:{tone_color};">
                    {html.escape(readiness.status_label)}
                </span>
            </div>
            <div style="font-size:0.76rem; color:#94A3B8; margin-top:4px; line-height:1.45;">
                <strong>Calibração:</strong> {html.escape(calib_txt)} |
                <strong>Resolução:</strong> {session.resolution[0]}×{session.resolution[1]}<br/>
                <strong>Fundo:</strong> {html.escape(bg_txt)} |
                <strong>Plano de apoio:</strong> <span style="color:{plane_color}; font-weight:600;">{html.escape(plane_txt)}</span>
            </div>
        </div>
        """)

        with st.expander("Informar movimentação das câmeras ou alteração de cenário", expanded=False):
            st.caption(
                "Metadados da sessão não detectam movimentação física automaticamente. "
                "Informe abaixo apenas o que foi alterado na bancada:"
            )
            ci1, ci2, ci3 = st.columns(3)
            with ci1:
                if st.button(
                    "Câmeras movidas entre si",
                    width="stretch",
                    help="Alterou a geometria relativa entre esquerda e direita: exige recalibração e invalida plano, fundo e resultados.",
                    key="inv_rel_geom_btn",
                ):
                    msg = session.invalidate(
                        InvalidationScope.RELATIVE_CAMERA_GEOMETRY,
                        "Operador informou movimentação relativa entre as câmeras.",
                    )
                    _clear_active_capture_and_results()
                    st.session_state["session_notice"] = msg
                    st.rerun()
            with ci2:
                if st.button(
                    "Conjunto movido na mesa",
                    width="stretch",
                    help="Moveu o suporte inteiro em relação à mesa: preserva a calibração estéreo, mas invalida plano, fundo e resultados.",
                    key="inv_rig_table_btn",
                ):
                    msg = session.invalidate(
                        InvalidationScope.RIG_MOVED_ON_TABLE,
                        "Operador informou movimentação do conjunto estéreo sobre a mesa.",
                    )
                    _clear_active_capture_and_results()
                    st.session_state["session_notice"] = msg
                    st.rerun()
            with ci3:
                if st.button(
                    "Fundo ou luz alterados",
                    width="stretch",
                    help="Alterou fundo ou iluminação: preserva calibração e plano de apoio, limpando apenas a referência do fundo e resultados.",
                    key="inv_bg_light_btn",
                ):
                    msg = session.invalidate(
                        InvalidationScope.BACKGROUND_OR_LIGHTING,
                        "Operador informou alteração de fundo ou iluminação.",
                    )
                    st.session_state["active_pipeline_run"] = None
                    st.session_state["last_export_bundle"] = None
                    st.session_state["session_notice"] = msg
                    st.rerun()

    with col_rec:
        recorder: Optional[VideoRecorderSession] = st.session_state.get("video_recorder")
        if recorder is None:
            recorder = VideoRecorderSession()
            st.session_state["video_recorder"] = recorder

        is_rec = bool(recorder.is_recording)
        last_rec: Optional[RecordingArtifactInfo] = st.session_state.get("last_recording_info")

        if is_rec:
            _render_active_recording_fragment()
        else:
            rec_sub = (
                f"Último vídeo: {last_rec.filename} — Vídeo: {format_ptbr_num(last_rec.duration_s, 1)} s | "
                f"Tempo real: {format_ptbr_num(last_rec.wall_duration_s, 1)} s ({last_rec.verified_readable_frames} frames)"
                if (last_rec is not None and last_rec.valid)
                else "Gera composição visual com as câmeras, bounding box, dimensões e recomendação (sem áudio)."
            )
            render_html(f"""
            <div class="pm-card-subtle" style="border-left: 4px solid #334155; margin-bottom: 0.45rem;">
                <div style="font-weight:700; font-size:0.86rem; color:#F1F5F9;">
                    Gravação da Demonstração (Composição da Aplicação)
                </div>
                <div style="font-size:0.74rem; color:#94A3B8; margin-top:4px;">
                    {html.escape(rec_sub)}
                </div>
            </div>
            """)

            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button(
                    "Iniciar gravação",
                    width="stretch",
                    key="rec_video_start_btn",
                ):
                    start_res = recorder.start()
                    if start_res.started:
                        initial_pair, mode_lbl = _resolve_recording_context()
                        _record_current_state_frame(
                            pair=initial_pair,
                            mode_label=mode_lbl,
                            pace_realtime=False,
                            force=True,
                        )
                        if start_res.used_fallback:
                            st.session_state["session_notice"] = (
                                f"Gravação iniciada com codec alternativo: {start_res.format_label}."
                            )
                        st.rerun()
                    else:
                        st.error(start_res.error_message or "Falha ao iniciar gravação de vídeo.")
            with rc2:
                st.button(
                    "Parar gravação",
                    width="stretch",
                    disabled=True,
                    key="rec_video_stop_btn_idle",
                )

        if (not is_rec) and last_rec is not None:
            if last_rec.valid and last_rec.filepath is not None and last_rec.filepath.exists():
                dl_col1, dl_col2 = st.columns([1.4, 1.0])
                with dl_col1:
                    st.caption(
                        f"{last_rec.format_label} | {last_rec.width}×{last_rec.height} | "
                        f"{format_ptbr_num(last_rec.fps, 1)} FPS | Vídeo: {format_ptbr_num(last_rec.duration_s, 1)} s | "
                        f"Tempo real: {format_ptbr_num(last_rec.wall_duration_s, 1)} s ({last_rec.verified_readable_frames} frames)"
                    )
                with dl_col2:
                    mime = "video/mp4" if last_rec.filepath.suffix.lower() == ".mp4" else "application/octet-stream"
                    with last_rec.filepath.open("rb") as fh:
                        st.download_button(
                            "Baixar vídeo",
                            data=fh.read(),
                            file_name=last_rec.filename,
                            mime=mime,
                            width="stretch",
                            key="rec_video_download_btn",
                        )
                st.caption(RECORDING_DISCLAIMER)
            elif last_rec.error_message:
                st.warning(f"Gravação encerrada sem arquivo válido: {last_rec.error_message}")


# ============================================================================
# Etapa 1 e Etapa 2 (Preparação de Câmeras, Fundo e Plano de Apoio)
# ============================================================================


def _render_stage1_cameras_and_offline(
    session: PhysicalSessionState,
    captured_pair: Optional[StereoPair],
    active_run: Optional[PipelineRunBundle],
) -> None:
    """Renderiza Etapa 1: calibração rápida, viewports e carregamento offline opcional."""
    st.markdown("### Etapa 1 — Preparar câmeras")

    calib_files = list_calibration_files(CALIBRATION_DIR)
    if not calib_files:
        st.error("Nenhum arquivo de calibração (.npz) encontrado em data/calibration/.")
    else:
        calib_names = [p.name for p in calib_files]
        active_name = session.calibration_name if session.calibration_name in calib_names else calib_names[0]
        c_cal1, c_cal2 = st.columns([2.0, 2.2])
        with c_cal1:
            sel_calib = st.selectbox(
                "Calibração estéreo da sessão:",
                options=calib_names,
                index=calib_names.index(active_name),
                key="m_stage1_calib_select",
            )
            sel_path = CALIBRATION_DIR / sel_calib
            if sel_calib != session.calibration_name:
                try:
                    loaded = StereoCalibrationResult.load(sel_path)
                    actions = session.apply_calibration(loaded, sel_path)
                    st.session_state["calibration_result"] = loaded
                    st.session_state["active_calibration_path"] = str(sel_path)
                    st.session_state["active_pipeline_run"] = None
                    if actions:
                        st.session_state["session_notice"] = " ".join(actions)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Falha ao carregar calibração '{sel_calib}': {exc}")
        with c_cal2:
            cls_lbl = get_calibration_classification_label(session.calibration_status)
            calib_res: Optional[StereoCalibrationResult] = st.session_state.get("calibration_result")
            if calib_res is not None:
                st.caption(
                    f"Classificação: **{cls_lbl}** | Baseline: **{format_ptbr_num(calib_res.baseline_cm, 2)} cm** | "
                    f"RMS estéreo: **{format_ptbr_num(calib_res.stereo_rms, 3)} px** | "
                    f"Resolução esperada: **{calib_res.image_size[0]}×{calib_res.image_size[1]}**"
                )

    # Viewports lado a lado
    if captured_pair is None:
        render_live_camera_pair()
    else:
        pair_label = st.session_state.get("captured_pair_label", "Par capturado")
        is_offline = bool(st.session_state.get("captured_pair_is_offline", False))
        proj_space = active_run.params_snapshot.get("projection_space", "original_left") if active_run else "original_left"

        left_show = captured_pair.left
        left_tag = "Offline · Original" if is_offline else "Captura · Original"
        left_col_hex = "#38BDF8"
        right_show = captured_pair.right
        right_tag = "Offline · Original" if is_offline else "Captura · Original"

        if active_run is not None and active_run.capture_id == st.session_state.get("active_capture_id"):
            meas = active_run.measurement
            if meas is not None and meas.success:
                if proj_space == "rectified_left" and active_run.left_annotated_rectified_bgr is not None:
                    left_show = active_run.left_annotated_rectified_bgr
                    left_tag = "OBB 3D · Retificada" + (" · Offline" if is_offline else "")
                    if active_run.rectification is not None:
                        right_show = active_run.rectification.right_rectified
                        right_tag = "Retificada" + (" · Offline" if is_offline else "")
                elif active_run.left_annotated_original_bgr is not None:
                    left_show = active_run.left_annotated_original_bgr
                    left_tag = "OBB 3D · Original" + (" · Offline" if is_offline else "")
                left_col_hex = "#F59E0B" if meas.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW else "#10B981"
            elif meas is not None:
                left_tag = "Bloqueada · Offline" if is_offline else "Bloqueada"
                left_col_hex = "#EF4444"

        col_l, col_r = st.columns(2)
        with col_l:
            res_l = f"{left_show.shape[1]} × {left_show.shape[0]}"
            render_html(f"""
            <div class="pm-cam-header">
                <span class="pm-cam-header-title">Câmera Esquerda (Referência)</span>
                <span class="pm-cam-header-badge" style="color:{left_col_hex};">{html.escape(left_tag)} ({res_l})</span>
            </div>
            """)
            st.image(cv2.cvtColor(left_show, cv2.COLOR_BGR2RGB), width="stretch")
        with col_r:
            res_r = f"{right_show.shape[1]} × {right_show.shape[0]}"
            render_html(f"""
            <div class="pm-cam-header">
                <span class="pm-cam-header-title">Câmera Direita (Auxiliar)</span>
                <span class="pm-cam-header-badge" style="color:#38BDF8;">{html.escape(right_tag)} ({res_r})</span>
            </div>
            """)
            st.image(cv2.cvtColor(right_show, cv2.COLOR_BGR2RGB), width="stretch")

        active_cap_id = st.session_state.get("active_capture_id") or "—"
        orig_lbl = "Diagnóstico offline" if is_offline else "Captura da sessão"
        st.caption(f"Captura ativa: `{pair_label}` | Origem: {orig_lbl} | ID: `{active_cap_id}`")

    with st.expander("Carregar par estéreo local (modo diagnóstico offline)", expanded=False):
        st.caption(
            "Pares carregados offline permanecem identificados como diagnósticos offline "
            "com compatibilidade física desconhecida, nunca como medição física validada."
        )
        col_src, col_pid, col_btn = st.columns([1.4, 2.2, 1.2])
        with col_src:
            offline_src = st.selectbox(
                "Origem offline:",
                options=["Capturas (data/captures)", "Calibração (data/calibration/pairs)"],
                index=0,
                key="offline_pair_source",
            )
        src_dir = CAPTURES_DIR if offline_src.startswith("Capturas") else CALIB_PAIRS_DIR
        available_pairs = _list_offline_pairs(src_dir)
        pair_ids = list(available_pairs.keys())

        with col_pid:
            chosen_pid = st.selectbox(
                "Par estéreo local:",
                options=pair_ids if pair_ids else ["(nenhum par encontrado)"],
                index=0,
                disabled=not pair_ids,
                key="offline_pair_id",
            )
        with col_btn:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            if st.button("Carregar par offline", width="stretch", disabled=not pair_ids, key="load_offline_pair_btn"):
                loaded_pair = _load_offline_stereo_pair(src_dir, chosen_pid)
                if loaded_pair is None:
                    st.error(f"Falha ao carregar imagens do par {chosen_pid}.")
                else:
                    _clear_active_capture_and_results()
                    st.session_state["captured_pair"] = loaded_pair
                    st.session_state["captured_pair_label"] = chosen_pid
                    st.session_state["captured_pair_source_kind"] = "offline_file"
                    st.session_state["captured_pair_is_offline"] = True
                    st.session_state["active_capture_id"] = generate_capture_id("offline")
                    _record_current_state_frame(pair=loaded_pair, mode_label="OFFLINE", pace_realtime=True, force=True)
                    st.rerun()


def _render_stage2_area_preparation(
    session: PhysicalSessionState,
    calibration: Optional[StereoCalibrationResult],
) -> Tuple[str, str, bool, Optional[StereoPair], float, bool]:
    """Renderiza Etapa 2: preparação do fundo (quando necessário) e do plano de apoio."""
    st.markdown("### Etapa 2 — Preparar a área de medição")

    seg_options = {
        "Contraste sobre mesa escura (não exige fundo prévio)": "color_intensity",
        "Subtração de fundo (cenário vazio prévio)": "background_subtraction",
        "Região manual (ROI)": "manual_roi",
    }
    plane_options = {
        "Tabuleiro apoiado na mesa (recomendado)": "saved_reference",
        "Estimativa automática da cena (RANSAC)": "ransac",
        "Tabuleiro direto no pipeline (diagnóstico)": "chessboard",
    }

    c_m1, c_m2 = st.columns(2)
    with c_m1:
        seg_label = st.selectbox(
            "Como destacar o objeto:",
            options=list(seg_options.keys()),
            index=0,
            key="op_seg_strategy_label",
        )
        seg_strategy = seg_options[seg_label]
    with c_m2:
        plane_label = st.selectbox(
            "Como definir o plano da mesa:",
            options=list(plane_options.keys()),
            index=0,
            key="op_plane_method_label",
        )
        plane_method = plane_options[plane_label]

    use_bg_for_ransac = False
    if plane_method == "ransac" and seg_strategy != "background_subtraction":
        use_bg_for_ransac = st.checkbox(
            "Opcional: usar captura da mesa vazia para auxiliar o RANSAC",
            value=False,
            key="op_use_bg_for_ransac",
        )

    cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
    cam_active = cam is not None and st.session_state.get("camera_streaming", False)

    # Subseção A: Captura de fundo (exibida apenas quando necessária/opcionalmente solicitada)
    needs_bg = (seg_strategy == "background_subtraction") or (plane_method == "ransac" and use_bg_for_ransac)
    if needs_bg:
        with st.container(border=True):
            st.markdown("**Referência do fundo vazio (sem objeto)**")
            cb1, cb2, cb3 = st.columns([1.3, 1.8, 1.1])
            with cb1:
                if st.button(
                    "Capturar fundo sem objeto",
                    width="stretch",
                    disabled=not cam_active,
                    key="stage2_capture_bg_btn",
                ):
                    if cam is not None and cam_active:
                        try:
                            bg_pair = cam.read(flush_buffer=True)
                            bg_left_path, _ = cam.save_pair(pair=bg_pair, directory=str(CAPTURES_DIR), prefix="bg")
                            pid = bg_left_path.stem[:-5] if bg_left_path.stem.endswith("_left") else bg_left_path.stem
                            session.register_background_capture(bg_pair, pair_id=pid, is_offline=False)
                            st.session_state["active_pipeline_run"] = None
                            st.session_state["session_notice"] = f"Fundo vazio '{pid}' capturado e vinculado à sessão."
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Falha ao capturar fundo: {exc}")
            with cb2:
                off_bg_pairs = _list_offline_pairs(CAPTURES_DIR)
                off_bg_ids = list(off_bg_pairs.keys())
                sel_off_bg = st.selectbox(
                    "Ou selecionar captura local de fundo:",
                    options=off_bg_ids if off_bg_ids else ["(nenhuma captura)"],
                    index=0,
                    disabled=not off_bg_ids,
                    key="stage2_offline_bg_id",
                )
            with cb3:
                st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
                if st.button("Usar fundo local", width="stretch", disabled=not off_bg_ids, key="stage2_use_off_bg_btn"):
                    bg_pair = _load_offline_stereo_pair(CAPTURES_DIR, sel_off_bg)
                    if bg_pair is not None:
                        b_sid, b_fp = _load_optional_pair_session_metadata(CAPTURES_DIR, sel_off_bg)
                        session.register_background_capture(
                            bg_pair,
                            pair_id=sel_off_bg,
                            is_offline=True,
                            setup_id_override=b_sid,
                            calib_fp_override=b_fp,
                        )
                        st.session_state["active_pipeline_run"] = None
                        st.rerun()

            if session.background_pair is not None:
                st.caption(
                    f"Fundo ativo: `{session.background_pair_id}` | capturado em: `{session.background_captured_at}` | "
                    f"origem: `{'offline' if session.background_is_offline else 'sessão atual'}`."
                )
            else:
                st.warning("Nenhuma imagem de fundo capturada para esta sessão.")
    else:
        st.caption("Segmentação selecionada não exige captura prévia do fundo vazio.")

    # Subseção B: Plano de apoio via tabuleiro
    board_thickness_mm = float(st.session_state.get("stage2_board_thickness_mm", session.plane_board_thickness_mm or 0.0))
    confirm_on_table = bool(st.session_state.get("stage2_confirm_on_table", False))
    chessboard_pair: Optional[StereoPair] = None

    if plane_method in ("saved_reference", "chessboard"):
        with st.container(border=True):
            st.markdown("**Plano de apoio com tabuleiro de calibração sobre a mesa**")
            cp1, cp2 = st.columns([1.2, 2.0])
            with cp1:
                board_thickness_mm = st.number_input(
                    "Distância tabuleiro -> mesa (mm):",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(board_thickness_mm),
                    step=0.5,
                    help="Espessura física do suporte do tabuleiro apoiado sobre a mesa.",
                    key="stage2_board_thickness_mm",
                )
            with cp2:
                st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
                confirm_on_table = st.checkbox(
                    "Confirmo que o tabuleiro está apoiado horizontalmente sobre a mesa.",
                    value=confirm_on_table,
                    help=f"A referência será vinculada à sessão física atual ({session.setup_id}).",
                    key="stage2_confirm_on_table",
                )

            ca1, ca2, ca3 = st.columns([1.4, 1.8, 1.3])
            with ca1:
                if st.button(
                    "Capturar tabuleiro e salvar plano",
                    type="primary",
                    width="stretch",
                    disabled=(not cam_active or not confirm_on_table or calibration is None),
                    key="stage2_capture_save_plane_btn",
                ):
                    if cam is not None and cam_active and calibration is not None:
                        try:
                            cb_pair = cam.read(flush_buffer=True)
                            cb_left_path, _ = cam.save_pair(pair=cb_pair, directory=str(CAPTURES_DIR), prefix="plane_cb")
                            cb_pid = cb_left_path.stem[:-5] if cb_left_path.stem.endswith("_left") else cb_left_path.stem
                            maps, _ = StereoRectifier().get_maps(calibration, RectificationConfig())
                            p_res = estimate_plane_from_chessboard_pair(
                                pair=cb_pair,
                                calibration=calibration,
                                maps=maps,
                                config=ChessboardPlaneConfig(
                                    board_thickness_m=float(board_thickness_mm) / 1000.0,
                                    confirmed_resting_on_table=True,
                                ),
                                source_pair_id=cb_pid,
                            )
                            if not p_res.success or p_res.plane is None:
                                st.error(p_res.failure_reason or "Falha ao estimar o plano a partir do tabuleiro.")
                            else:
                                ref = create_plane_reference(
                                    plane_result=p_res,
                                    calibration=calibration,
                                    maps=maps,
                                    setup_id=session.setup_id,
                                    source_pair_id=cb_pid,
                                    confirmed_resting_on_table=True,
                                    reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
                                )
                                saved_p = save_plane_reference(ref, PLANE_REFERENCE_DEFAULT_PATH)
                                compat = validate_plane_reference_compatibility(
                                    ref,
                                    calibration,
                                    maps,
                                    expected_setup_id=session.setup_id,
                                )
                                session.register_plane_reference(
                                    ref=ref,
                                    board_thickness_mm=board_thickness_mm,
                                    filepath=saved_p,
                                    compat=compat,
                                )
                                st.session_state["active_pipeline_run"] = None
                                st.session_state["plane_just_saved"] = True
                                st.rerun()
                        except Exception as exc:
                            st.error(f"Erro ao estimar plano do tabuleiro: {exc}")

            with ca2:
                cb_src_lbl = st.selectbox(
                    "Par offline de tabuleiro (diagnóstico):",
                    options=["Capturas (data/captures)", "Calibração (data/calibration/pairs)"],
                    index=0,
                    key="stage2_cb_off_src",
                )
                cb_dir = CAPTURES_DIR if cb_src_lbl.startswith("Capturas") else CALIB_PAIRS_DIR
                cb_pairs = _list_offline_pairs(cb_dir)
                cb_ids = list(cb_pairs.keys())
                chosen_cb_id = st.selectbox(
                    "Selecionar par do tabuleiro:",
                    options=cb_ids if cb_ids else ["(nenhum par encontrado)"],
                    index=0,
                    disabled=not cb_ids,
                    key="stage2_cb_off_id",
                )
                if cb_ids:
                    chessboard_pair = _load_offline_stereo_pair(cb_dir, chosen_cb_id)
            with ca3:
                st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
                if st.button(
                    "Estimar com par local",
                    width="stretch",
                    disabled=(chessboard_pair is None or not confirm_on_table or calibration is None),
                    key="stage2_save_off_plane_btn",
                ):
                    if chessboard_pair is not None and calibration is not None:
                        try:
                            maps, _ = StereoRectifier().get_maps(calibration, RectificationConfig())
                            p_res = estimate_plane_from_chessboard_pair(
                                pair=chessboard_pair,
                                calibration=calibration,
                                maps=maps,
                                config=ChessboardPlaneConfig(
                                    board_thickness_m=float(board_thickness_mm) / 1000.0,
                                    confirmed_resting_on_table=True,
                                ),
                                source_pair_id=chosen_cb_id,
                            )
                            if not p_res.success or p_res.plane is None:
                                st.error(p_res.failure_reason or "Falha ao detectar cantos do tabuleiro.")
                            else:
                                ref = create_plane_reference(
                                    plane_result=p_res,
                                    calibration=calibration,
                                    maps=maps,
                                    setup_id=session.setup_id,
                                    source_pair_id=chosen_cb_id,
                                    confirmed_resting_on_table=True,
                                    reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
                                )
                                saved_p = save_plane_reference(ref, PLANE_REFERENCE_DEFAULT_PATH)
                                compat = validate_plane_reference_compatibility(
                                    ref,
                                    calibration,
                                    maps,
                                    expected_setup_id=session.setup_id,
                                )
                                session.register_plane_reference(
                                    ref=ref,
                                    board_thickness_mm=board_thickness_mm,
                                    filepath=saved_p,
                                    compat=compat,
                                )
                                st.session_state["active_pipeline_run"] = None
                                st.session_state["plane_just_saved"] = True
                                st.rerun()
                        except Exception as exc:
                            st.error(f"Erro ao estimar plano com par local: {exc}")

            if st.session_state.pop("plane_just_saved", False):
                render_html(
                    render_semantic_banner(
                        title="Plano de apoio salvo — retire o tabuleiro",
                        body=(
                            "Referência da mesa estimada e salva com sucesso. "
                            "Retire o tabuleiro de calibração da área de medição antes de posicionar e capturar o objeto."
                        ),
                        level="success",
                    )
                )

            plane_ui = get_plane_reference_ui_state(session)
            if session.plane_reference is not None:
                m = session.plane_reference.metadata
                st.caption(
                    f"Referência salva: par `{m.source_pair_id}` | sessão `{m.setup_id}` | "
                    f"espessura `{format_ptbr_num(m.board_thickness_m * 1000.0, 1)} mm` | "
                    f"status: **{plane_ui['label']}** ({plane_ui['subtext']})."
                )
            elif plane_ui["code"] == "invalidada":
                st.caption(
                    f"Referência do plano: **Invalidada** ({plane_ui['subtext']}). "
                    "Estime e salve uma nova referência nesta etapa."
                )
            else:
                st.caption("Referência do plano: **Pendente** — estime e salve o plano antes de medir.")

    return seg_strategy, plane_method, use_bg_for_ransac, chessboard_pair, board_thickness_mm, confirm_on_table


# ============================================================================
# Etapa 5 — Apresentação dos Resultados, Revisão do Operador e Exportação
# ============================================================================


def _render_stage5_results(
    run: Optional[PipelineRunBundle],
    session: PhysicalSessionState,
    captured_pair: Optional[StereoPair],
) -> None:
    """Renderiza Etapa 5 respeitando elegibilidade, status de qualidade e confirmação."""
    st.markdown("### Etapa 5 — Resultado da medição")

    if captured_pair is None or run is None:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_html(render_metric_card("Comprimento", "—", "aguardando captura"))
        with c2:
            render_html(render_metric_card("Largura", "—", "aguardando captura"))
        with c3:
            render_html(render_metric_card("Altura", "—", "aguardando captura"))
        with c4:
            render_html(render_metric_card("Volume Delimitador", "—", "caixa delimitadora 3D"))
        return

    if run.error_message is not None:
        render_html(
            render_semantic_banner(
                title="Falha no processamento da captura",
                body=run.error_message,
                level="error",
            )
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_html(render_metric_card("Comprimento", "—", "erro no pipeline"))
        with c2:
            render_html(render_metric_card("Largura", "—", "erro no pipeline"))
        with c3:
            render_html(render_metric_card("Altura", "—", "erro no pipeline"))
        with c4:
            render_html(render_metric_card("Volume Delimitador", "—", "erro no pipeline"))
        return

    meas = run.measurement
    if meas is None or not meas.success or meas.bounding_box is None or meas.quality_status == MeasurementQualityStatus.BLOCKED:
        reasons = [sanitize_user_facing_text(r) for r in (meas.blocking_reasons if meas is not None else ["Resultado de medição indisponível."])]
        render_html(
            render_semantic_banner(
                title="Medição automática bloqueada",
                body=(
                    "As dimensões não podem ser exibidas como resultado válido e a recomendação de embalagem "
                    "foi bloqueada. Realize uma nova captura ou corrija a preparação da sessão na Etapa 2."
                ),
                level="error",
                items=reasons,
                footer="Resultados de capturas anteriores não são reutilizados quando a medição atual é bloqueada.",
            )
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_html(render_metric_card("Comprimento", "—", "medição bloqueada"))
        with c2:
            render_html(render_metric_card("Largura", "—", "medição bloqueada"))
        with c3:
            render_html(render_metric_card("Altura", "—", "medição bloqueada"))
        with c4:
            render_html(render_metric_card("Volume Delimitador", "—", "medição bloqueada"))

        if run.reconstruction is not None and not run.reconstruction.object_cloud_filtered.is_empty:
            st.markdown("#### Nuvem de Pontos 3D (Diagnóstico)")
            fig_blk, _ = create_point_cloud_plotly_figure(
                primary_cloud=run.reconstruction.object_cloud_filtered,
                primary_name="Objeto filtrado (diagnóstico)",
                plane=run.reconstruction.plane_result.plane if run.reconstruction.plane_result.success else None,
                show_plane=run.reconstruction.plane_result.success,
                color_mode="height_above_plane" if run.reconstruction.plane_result.success else "rgb",
                max_display_points=15000,
                title="Nuvem 3D Diagnóstica (medição bloqueada)",
            )
            st.plotly_chart(fig_blk, width="stretch", key="top_cloud_3d_blocked")
        return

    obb = meas.bounding_box
    readiness = meas.recommendation_readiness
    requires_review = meas.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW
    is_confirmed = run.recommendation_is_operator_confirmed

    # Banner de estado de qualidade
    ctx_parts = []
    if run.is_synthetic:
        ctx_parts.append("Cenário sintético")
    elif run.is_offline_diagnostic:
        ctx_parts.append("Diagnóstico offline")
    else:
        ctx_parts.append("Sessão de bancada")
    if session.calibration_status == "provisoria":
        ctx_parts.append("calibração provisória")
    ctx_parts.append("medição estimada — pendente de validação experimental")
    ctx_str = " | ".join(ctx_parts)

    if requires_review:
        raw_rev = readiness.review_reasons if readiness is not None else meas.quality.review_reasons
        rev_reasons = [sanitize_user_facing_text(r) for r in raw_rev]
        render_html(
            render_semantic_banner(
                title="Medição estimada — REQUER REVISÃO do operador",
                body=(
                    "Foram detectados indícios de cobertura parcial ou incerteza geométrica nesta captura. "
                    "Recomenda-se prioritariamente realizar uma nova captura com melhor enquadramento ou iluminação. "
                    "Caso deseje apenas consultar uma sugestão de embalagem com base nesta estimativa, "
                    "confirme explicitamente a revisão abaixo."
                ),
                level="warning",
                items=rev_reasons,
                footer=ctx_str,
            )
        )
    else:
        render_html(
            render_semantic_banner(
                title="Medição estimada sem alertas críticos",
                body=sanitize_user_facing_text(meas.disclaimer),
                level="teal",
                footer=f"{ctx_str} | Compatibilidade física declarada: {meas.physical_compatibility_status}",
            )
        )

    # Cards dimensionais
    sub_lbl = "estimativa (requer revisão)" if requires_review else "estimativa OBB 3D"
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_html(render_metric_card("Comprimento", format_dim(obb.length_cm), f"{sub_lbl} · maior eixo na base"))
    with c2:
        render_html(render_metric_card("Largura", format_dim(obb.width_cm), f"{sub_lbl} · menor eixo na base"))
    with c3:
        render_html(render_metric_card("Altura", format_dim(obb.height_cm), f"{sub_lbl} · perpendicular à mesa"))
    with c4:
        render_html(
            render_metric_card(
                "Volume Delimitador",
                format_liters(obb.bounding_volume_liters),
                f"{format_ptbr_num(obb.bounding_volume_cm3, 0)} cm³ (OBB 3D)",
            )
        )

    for warn in meas.warnings:
        st.warning(sanitize_user_facing_text(warn))

    # Fluxo de revisão explícita do operador quando requires_review
    if requires_review and not is_confirmed:
        can_confirm = (
            meas.eligibility.eligible
            and meas.physical_compatibility_status != "known_incompatible"
        )
        with st.container(border=True):
            st.markdown("**Revisão do operador**")
            if not can_confirm:
                st.error(
                    "Esta captura possui incompatibilidade geométrica conhecida e não permite "
                    "liberar sugestão de embalagem."
                )
            else:
                st.caption(
                    "Priorize uma nova captura. Se desejar consultar a sugestão de embalagem apenas como "
                    "referência estimada, confirme que revisou os alertas acima:"
                )
                ack = st.checkbox(
                    "Confirmo que revisei os alertas e compreendo que trata-se de estimativa não validada fisicamente.",
                    value=False,
                    key=f"op_ack_{run.measurement_id}",
                )
                op_note = st.text_input(
                    "Observação do operador (opcional):",
                    value="",
                    key=f"op_note_{run.measurement_id}",
                )
                if st.button(
                    "Confirmar revisão e consultar sugestão de embalagem",
                    disabled=not ack,
                    key=f"op_confirm_btn_{run.measurement_id}",
                ):
                    try:
                        pkg_cfg = PackagingParams(
                            margin_per_face_cm=float(st.session_state.get("margin_per_face", DEFAULT_MARGIN_PER_FACE)),
                            wall_thickness_cm=float(st.session_state.get("wall_thickness", DEFAULT_WALL_THICKNESS)),
                            min_occupancy_threshold_pct=float(
                                st.session_state.get("min_occupancy_threshold", DEFAULT_MIN_OCCUPANCY_THRESHOLD)
                            ),
                        )
                        confirm_operator_review_for_measurement(
                            run=run,
                            packaging_params=pkg_cfg,
                            operator_note=op_note,
                        )
                        _record_current_state_frame(
                            pair=run.pair,
                            mode_label="REVISAO CONFIRMADA",
                            pace_realtime=True,
                            force=True,
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Não foi possível liberar a sugestão: {exc}")

    # Recomendação de embalagem (automática OU liberada após revisão do operador)
    eff_rec: Optional[RecommendationResult] = run.effective_recommendation
    if eff_rec is not None:
        st.markdown("#### Recomendação de Embalagem")
        if is_confirmed and run.operator_confirmation is not None:
            render_html(
                render_semantic_banner(
                    title="Sugestão liberada após revisão do operador",
                    body=sanitize_user_facing_text(run.operator_confirmation.disclaimer),
                    level="warning",
                    footer=(
                        f"Confirmado em {run.operator_confirmation.confirmed_at}"
                        + (f" | Nota: {run.operator_confirmation.operator_note}" if run.operator_confirmation.operator_note else "")
                    ),
                )
            )
        else:
            st.caption(
                f"Baseada nas dimensões estimadas da OBB 3D (contexto: `{meas.recommendation_context}` — "
                "não constitui medição física validada)."
            )

        render_recommended_card_refactored(eff_rec.recommended, eff_rec.has_compatible)
        st.markdown("#### Comparação com as Demais Embalagens")
        render_comparison_table_custom(eff_rec.evaluations)
        render_html(f"""
        <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 0.35rem; line-height: 1.4;">
            Espaço interno útil estimado deduzindo {format_ptbr_num(eff_rec.wall_thickness)} cm por parede.
            Margem configurada: {format_ptbr_num(eff_rec.margin_per_face)} cm por face.
            Preços unitários de referência avulsos não incluem tarifas de postagem.
        </div>
        """)

    # Nuvem 3D interativa
    if run.reconstruction is not None and not run.reconstruction.object_cloud_filtered.is_empty:
        st.markdown("#### Nuvem de Pontos 3D, Bounding Box e Plano de Apoio")
        fig_top, _ = create_point_cloud_plotly_figure(
            primary_cloud=run.reconstruction.object_cloud_filtered,
            primary_name="Objeto filtrado",
            plane=run.reconstruction.plane_result.plane if run.reconstruction.plane_result.success else None,
            show_plane=run.reconstruction.plane_result.success,
            color_mode="height_above_plane" if run.reconstruction.plane_result.success else "rgb",
            max_display_points=15000,
            title="Nuvem 3D + Bounding Box 3D + Plano de Apoio (m)",
            bounding_box=obb,
            show_bounding_box=True,
        )
        st.plotly_chart(fig_top, width="stretch", key="top_cloud_3d_measured")


# ============================================================================
# Expansor Técnico Organizado (10 Abas + Configurações Avançadas)
# ============================================================================


def _render_advanced_cv_settings(img_width: int, img_height: int) -> bool:
    """Renderiza configurações avançadas dos algoritmos fora do fluxo principal."""
    with st.expander("Configurações avançadas dos algoritmos", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("**Retificação e Profundidade**")
            st.selectbox(
                "Parâmetro alpha:",
                options=["1.0 (preserva campo útil)", "0.5 (intermediário)", "0.0 (recorte válido)", "-1.0 (automático OpenCV)"],
                index=0,
                key="cv_rect_alpha_mode",
            )
            st.checkbox("CALIB_ZERO_DISPARITY", value=True, key="cv_rect_zero_disp")
            st.selectbox(
                "Espaço de projeção 3D->2D:",
                options=["Imagem esquerda original", "Imagem esquerda retificada"],
                index=0,
                key="cv_proj_space",
            )
            st.slider("Espaço linhas epipolares (px):", 20, 100, 40, 10, key="cv_line_step")
            st.number_input("Profundidade mín. Z (m):", 0.05, 1.50, 0.15, 0.05, key="cv_min_z")
            st.number_input("Profundidade máx. Z (m):", 0.30, 5.00, 2.00, 0.10, key="cv_max_z")

        with c2:
            st.markdown("**StereoSGBM**")
            auto_d = st.checkbox("Faixa SGBM automática", value=True, key="cv_auto_disp")
            st.number_input("Z mín. busca SGBM (m):", 0.10, 1.50, 0.25, 0.05, disabled=not auto_d, key="cv_rng_min_z")
            st.number_input("Z máx. busca SGBM (m):", 0.30, 5.00, 1.50, 0.10, disabled=not auto_d, key="cv_rng_max_z")
            st.number_input("minDisparity manual:", -640, 640, 80, 16, disabled=auto_d, key="cv_min_disp")
            st.number_input("numDisparities manual:", 16, 640, 448, 16, disabled=auto_d, key="cv_num_disp")
            st.select_slider("blockSize:", options=[3, 5, 7, 9, 11, 13, 15], value=7, key="cv_bs")
            st.selectbox("Modo SGBM:", options=list(SGBM_MODES.keys()), index=list(SGBM_MODES.keys()).index("SGBM_3WAY"), key="cv_mode")
            st.slider("uniquenessRatio:", 0, 30, 10, 1, key="cv_uniq")
            st.number_input("disp12MaxDiff:", -1, 50, 2, 1, key="cv_d12")
            st.number_input("speckleWindowSize:", 0, 500, 100, 10, key="cv_spk_win")
            st.number_input("speckleRange:", 0, 32, 2, 1, key="cv_spk_rng")
            st.slider("preFilterCap:", 1, 63, 31, 1, key="cv_prefilt")
            st.checkbox("Escala de cinza", value=False, key="cv_gray")
            st.checkbox("Máscaras conservadoras", value=True, key="cv_cons_masks")
            lrc_chk = st.checkbox("Avaliar LRC (flip L<->R)", value=True, key="cv_lrc_chk")
            st.checkbox("Filtrar LRC", value=False, disabled=not lrc_chk, key="cv_lrc_flt")
            st.number_input("Limiar LRC (px):", 0.5, 5.0, 1.5, 0.25, disabled=not lrc_chk, key="cv_lrc_thr")
            auto_p = st.checkbox("Penalidades P1/P2 padrão", value=True, key="cv_auto_p")
            if not auto_p:
                st.number_input("P1:", 0, 50000, 1176, 50, key="cv_p1")
                st.number_input("P2 (> P1):", 1, 200000, 4704, 100, key="cv_p2")

        with c3:
            st.markdown("**Segmentação 2D e RANSAC**")
            st.checkbox("Usar ROI manual", value=False, key="rec_use_roi")
            st.number_input("ROI x (px):", 0, max(0, img_width - 1), img_width // 4, 10, key="rec_roi_x")
            st.number_input("ROI y (px):", 0, max(0, img_height - 1), img_height // 4, 10, key="rec_roi_y")
            st.number_input("ROI largura (px):", 10, max(10, img_width), max(20, img_width // 2), 10, key="rec_roi_w")
            st.number_input("ROI altura (px):", 10, max(10, img_height), max(20, img_height // 2), 10, key="rec_roi_h")
            st.slider("Limiar dif. fundo:", 5, 100, 22, 1, key="rec_diff_thr")
            st.checkbox("Otsu automático", value=False, key="rec_use_otsu")
            st.slider("HSV V mínimo:", 10, 200, 60, 5, key="rec_hsv_v")
            st.slider("HSV S mínimo:", 10, 200, 50, 5, key="rec_hsv_s")
            st.selectbox("Seleção componente:", options=list(COMPONENT_SELECTION_MODES), index=0, key="rec_comp_sel")
            st.select_slider("Abertura morfológica:", options=[0, 3, 5, 7, 9, 11], value=5, key="rec_morph_open")
            st.select_slider("Fechamento morfológico:", options=[0, 3, 5, 7, 9, 11, 15], value=9, key="rec_morph_close")
            st.number_input("Área mín. (px):", 50, 50000, 500, 100, key="rec_min_area")
            st.number_input("RANSAC limiar (mm):", 1.0, 50.0, 8.0, 1.0, key="rec_ransac_thr")
            st.number_input("RANSAC iterações:", 100, 5000, 1000, 100, key="rec_ransac_iters")
            st.number_input("RANSAC mín. inliers:", 20, 10000, 300, 50, key="rec_ransac_inl")
            st.checkbox("Evitar face do objeto no RANSAC", value=True, key="rec_reject_face")

        with c4:
            st.markdown("**Filtragem 3D e Visualização**")
            st.checkbox("Remover pontos do plano", value=True, key="rec_rm_plane")
            st.number_input("Margem plano (mm):", 1.0, 50.0, 8.0, 1.0, key="rec_plane_rm_mm")
            st.checkbox("Rejeitar abaixo do plano", value=True, key="rec_rej_below")
            st.number_input("Tolerância abaixo (mm):", 0.0, 30.0, 5.0, 1.0, key="rec_below_tol_mm")
            st.checkbox("Filtro SOR", value=True, key="rec_enable_sor")
            st.number_input("SOR k vizinhos:", 4, 100, 20, 2, key="rec_sor_k")
            st.number_input("SOR std_ratio:", 0.5, 6.0, 2.5, 0.25, key="rec_sor_std")
            st.checkbox("Preservar extremidades", value=True, key="rec_preserve_ext")
            st.checkbox("Remover pequenos clusters", value=True, key="rec_enable_clust")
            st.number_input("Raio cluster (mm):", 3.0, 100.0, 15.0, 1.0, key="rec_clust_rad_mm")
            st.number_input("Mín. pts cluster:", 5, 1000, 30, 5, key="rec_min_clust")
            st.number_input("Máx. pontos Plotly:", 2000, 50000, 15000, 1000, key="rec_max_disp")

        return st.button("Aplicar configurações avançadas e reprocessar", key="apply_adv_reprocess_btn")


def _render_technical_details_expander(
    run: Optional[PipelineRunBundle],
    session: PhysicalSessionState,
    calibration: Optional[StereoCalibrationResult],
    img_width: int,
    img_height: int,
) -> bool:
    """Renderiza expansor técnico organizado em 10 abas coerentes e configurações avançadas."""
    reprocess_requested = False
    with st.expander("Detalhes técnicos e diagnósticos", expanded=False):
        reprocess_requested = _render_advanced_cv_settings(img_width, img_height)

        if run is None:
            st.info("Execute uma medição (Etapa 4) para inspecionar os dados técnicos de cada estágio do pipeline.")
            return reprocess_requested

        tabs = st.tabs(
            [
                "Calibração e Geometria",
                "Retificação",
                "Disparidade",
                "Profundidade",
                "Segmentação",
                "Plano de Apoio",
                "Reconstrução e Filtragem",
                "Bounding Box",
                "Qualidade Dimensional",
                "Tempos de Processamento",
            ]
        )

        # 1. Calibração e Geometria
        with tabs[0]:
            st.markdown("#### Calibração e Geometria Estéreo")
            if calibration is not None:
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    render_html(render_metric_card("Classificação", get_calibration_classification_label(session.calibration_status), session.calibration_name or ""))
                with c2:
                    render_html(render_metric_card("RMS Estéreo", f"{format_ptbr_num(calibration.stereo_rms, 3)} px", f"Esq={format_ptbr_num(calibration.left_camera.rms, 3)} | Dir={format_ptbr_num(calibration.right_camera.rms, 3)}"))
                with c3:
                    render_html(render_metric_card("Baseline", f"{format_ptbr_num(calibration.baseline_cm, 2)} cm", f"||T|| = {format_ptbr_num(calibration.baseline_meters, 4)} m"))
                with c4:
                    render_html(render_metric_card("Erro Epipolar Médio", f"{format_ptbr_num(calibration.mean_epipolar_error, 3)} px", f"P95: {format_ptbr_num(calibration.p95_epipolar_error, 3)} px"))
            st.json(run.session_snapshot)

        # 2. Retificação
        with tabs[1]:
            st.markdown("#### Retificação Epipolar")
            if run.rectification is None:
                st.warning("Retificação indisponível.")
            else:
                rect_res = run.rectification
                maps = rect_res.maps
                epi_cmp = create_epipolar_comparison_image(
                    rect_res.left_rectified,
                    rect_res.right_rectified,
                    line_step_px=int(st.session_state.get("cv_line_step", 40)),
                )
                st.image(cv2.cvtColor(epi_cmp, cv2.COLOR_BGR2RGB), caption="Par retificado com linhas epipolares", width="stretch")
                r1, r2, r3, r4 = st.columns(4)
                with r1:
                    render_html(render_metric_card("Foco retificado", f"{format_ptbr_num(maps.focal_length_px, 1)} px", f"alpha={format_ptbr_num(maps.alpha, 2)}"))
                with r2:
                    render_html(render_metric_card("Sobrep. válida (d=0)", f"{format_ptbr_num(maps.valid_overlap_mask_pct, 1)}%", f"ROI comum: {format_ptbr_num(maps.common_roi_area_pct, 1)}%"))
                with r3:
                    render_html(render_metric_card("Δcx", f"{format_ptbr_num(maps.principal_point_delta_x, 2)} px", f"zero_disp={maps.zero_disparity}"))
                with r4:
                    render_html(render_metric_card("Cache retificação", "Sim" if rect_res.was_cached else "Não", f"tempo: {format_ptbr_num(rect_res.remap_time_ms, 1)} ms"))
                if calibration is not None:
                    try:
                        align = evaluate_pair_chessboard_alignment(
                            run.pair.left,
                            run.pair.right,
                            calibration,
                            maps,
                        )
                        if align is not None:
                            st.caption(
                                f"Alinhamento epipolar no tabuleiro ({align.total_corners} cantos): "
                                f"|Δy| mediano={format_ptbr_num(align.median_abs_dy_px, 3)} px | P95={format_ptbr_num(align.p95_abs_dy_px, 3)} px"
                            )
                    except Exception:
                        pass
                st.code(np.array2string(maps.Q, precision=4, suppress_small=True), language="text")

        # 3. Disparidade
        with tabs[2]:
            st.markdown("#### Mapa de Disparidade (StereoSGBM)")
            if run.disparity is None:
                st.warning("Disparidade indisponível.")
            else:
                disp_res = run.disparity
                disp_vis = render_disparity_visualization(
                    disp_res.disparity_px,
                    disp_res.valid_mask,
                )
                st.image(cv2.cvtColor(disp_vis, cv2.COLOR_BGR2RGB), caption="Disparidade em pixels", width="stretch")
                ds = disp_res.stats_full
                d1, d2, d3, d4 = st.columns(4)
                with d1:
                    render_html(render_metric_card("Disparidade válida", f"{format_ptbr_num(ds.valid_pct_total, 1)}%", f"pesquisável: {_fmt_pt_opt(disp_res.searchable_area_pct, 1, '%')}"))
                with d2:
                    render_html(render_metric_card("Mediana d", _fmt_pt_opt(ds.median_px, 1, " px"), f"média: {_fmt_pt_opt(ds.mean_px, 1, ' px')}"))
                with d3:
                    render_html(render_metric_card("Faixa P05–P95", f"{_fmt_pt_opt(ds.p05_px, 1)} – {_fmt_pt_opt(ds.p95_px, 1)} px", f"minD={disp_res.config.min_disparity} | numD={disp_res.config.num_disparities}"))
                with d4:
                    lrc_str = (
                        f"{format_ptbr_num(disp_res.lrc_result.consistent_ratio_pct, 1)}%"
                        if disp_res.lrc_result is not None
                        else "Desativado"
                    )
                    render_html(render_metric_card("Consistência LRC", lrc_str, f"modo: {disp_res.resolved_mode_name}"))

        # 4. Profundidade
        with tabs[3]:
            st.markdown("#### Mapa de Profundidade Métrica (Z via Matriz Q)")
            if run.depth is None:
                st.warning("Profundidade indisponível.")
            else:
                depth_res = run.depth
                depth_vis = render_depth_visualization(
                    depth_res.depth_z_m,
                    depth_res.valid_mask,
                    min_depth_m=depth_res.config.min_depth_m,
                    max_depth_m=depth_res.config.max_depth_m,
                )
                st.image(cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB), caption="Profundidade Z (metros)", width="stretch")
                zs = depth_res.stats_full
                z1, z2, z3, z4 = st.columns(4)
                with z1:
                    render_html(render_metric_card("Profundidade válida", f"{format_ptbr_num(zs.valid_pct_total, 1)}%", f"rejeitados Z: {depth_res.rejected_non_physical_count}"))
                with z2:
                    render_html(render_metric_card("Mediana Z", _fmt_pt_opt(zs.median_m, 3, " m"), f"dist. euclidiana: {_fmt_pt_opt(zs.euclidean_median_m, 3, ' m')}"))
                with z3:
                    render_html(render_metric_card("Faixa P05–P95 (Z)", f"{_fmt_pt_opt(zs.p05_m, 3)} – {_fmt_pt_opt(zs.p95_m, 3)} m", ""))
                with z4:
                    render_html(render_metric_card("Mín / Máx Z", f"{_fmt_pt_opt(zs.min_m, 3)} / {_fmt_pt_opt(zs.max_m, 3)} m", ""))

        # 5. Segmentação
        with tabs[4]:
            st.markdown("#### Segmentação 2D (Visual vs Profundidade Válida)")
            if run.reconstruction is None or run.rectification is None:
                st.warning("Segmentação indisponível.")
            else:
                seg = run.reconstruction.segmentation
                cs1, cs2, cs3 = st.columns(3)
                with cs1:
                    st.image(cv2.cvtColor(render_segmentation_mask_image(seg), cv2.COLOR_BGR2RGB), caption="Máscara visual", width="stretch")
                with cs2:
                    st.image(cv2.cvtColor(render_segmentation_overlay(run.rectification.left_rectified, seg), cv2.COLOR_BGR2RGB), caption="Sobreposição na retificada", width="stretch")
                with cs3:
                    st.image(cv2.cvtColor(render_visual_vs_depth_mask(seg), cv2.COLOR_BGR2RGB), caption="Visual vs Z válido", width="stretch")
                st.caption(
                    f"Estratégia: `{seg.strategy_used}` | Área visual: `{seg.visual_area_px} px` | "
                    f"Cobertura Z no objeto: `{_fmt_pt_opt(seg.depth_coverage_pct, 1, '%')}` | "
                    f"Componentes: `{len(seg.components)}` | Ambígua: `{seg.is_ambiguous}`"
                )

        # 6. Plano de Apoio
        with tabs[5]:
            st.markdown("#### Estimação e Validação do Plano de Apoio")
            if run.reconstruction is None:
                st.warning("Dados do plano indisponíveis.")
            else:
                pr = run.reconstruction.plane_result
                if pr.success and pr.plane is not None and pr.residuals is not None:
                    nx, ny, nz = pr.plane.normal
                    st.code(
                        f"Método: {pr.method} | Qualidade: {pr.quality_status} | Inliers: {pr.points_used}\n"
                        f"Equação: {nx:+.4f}*X {ny:+.4f}*Y {nz:+.4f}*Z + ({pr.plane.d:+.4f}) = 0 (m)\n"
                        f"Resíduos: RMSE={format_ptbr_num(pr.residuals.rmse_m * 1000, 3)} mm | Máx={format_ptbr_num(pr.residuals.max_abs_m * 1000, 3)} mm",
                        language="text",
                    )
                else:
                    st.warning(pr.failure_reason or "Plano de apoio não disponível.")
                if run.reconstruction.plane_compatibility is not None:
                    pc = run.reconstruction.plane_compatibility
                    st.caption(f"Compatibilidade da referência: `{pc.status}` | compatível=`{pc.compatible}`")

        # 7. Reconstrução e Filtragem
        with tabs[6]:
            st.markdown("#### Reconstrução 3D e Filtragem")
            if run.reconstruction is None:
                st.warning("Reconstrução indisponível.")
            else:
                recon = run.reconstruction
                rows_html = []
                for step in recon.filter_result.steps:
                    rows_html.append(
                        f"<tr><td><b>{html.escape(step.step_name)}</b></td>"
                        f"<td>{'Ativa' if step.enabled else 'Inativa'}</td>"
                        f"<td>{step.input_count}</td><td>{step.output_count}</td>"
                        f"<td>{step.removed_count} ({format_ptbr_num(step.removed_pct, 1)}%)</td>"
                        f"<td style='color:#94A3B8; font-size:0.8rem;'>{html.escape(step.details)}</td></tr>"
                    )
                render_html(
                    "<div style='overflow-x:auto;'><table class='pm-table'>"
                    "<thead><tr><th>Etapa</th><th>Estado</th><th>Entrada</th><th>Saída</th><th>Removidos</th><th>Detalhes</th></tr></thead>"
                    f"<tbody>{''.join(rows_html)}</tbody></table></div>"
                )
                if not recon.object_cloud_filtered.is_empty:
                    fig_cmp, _ = create_point_cloud_plotly_figure(
                        primary_cloud=recon.object_cloud_filtered,
                        primary_name="Objeto filtrado",
                        secondary_cloud=recon.object_cloud_raw,
                        secondary_name="Objeto bruto",
                        plane=recon.plane_result.plane if recon.plane_result.success else None,
                        show_plane=recon.plane_result.success,
                        color_mode="rgb",
                        max_display_points=15000,
                        title="Comparação Antes vs Depois da Filtragem 3D",
                    )
                    st.plotly_chart(fig_cmp, width="stretch", key="tech_cloud_cmp")

        # 8. Bounding Box
        with tabs[7]:
            st.markdown("#### Bounding Box 3D Orientada (OBB)")
            meas = run.measurement
            if meas is None or not meas.success or meas.bounding_box is None or run.reconstruction is None:
                st.info("Bounding Box 3D não calculada para esta captura.")
            else:
                obb = meas.bounding_box
                fig_2d = create_plane_projection_plotly_figure(cloud=run.reconstruction.object_cloud_filtered, obb=obb)
                st.plotly_chart(fig_2d, width="stretch", key="tech_plane_proj_2d")
                st.code(
                    f"Dimensões: C={format_ptbr_num(obb.length_cm, 2)} cm | L={format_ptbr_num(obb.width_cm, 2)} cm | A={format_ptbr_num(obb.height_cm, 2)} cm\n"
                    f"Volume OBB: {format_ptbr_num(obb.bounding_volume_liters, 3)} L ({format_ptbr_num(obb.bounding_volume_cm3, 1)} cm³)\n"
                    f"Orientação na mesa: {format_ptbr_num(obb.orientation_deg, 2)}° (mod 90: {format_ptbr_num(obb.orientation_deg_mod90, 2)}°)",
                    language="text",
                )
                if run.projection_original is not None:
                    st.caption(
                        f"Projeção original: {run.projection_original.valid_vertex_count}/8 vértices válidos | "
                        f"{run.projection_original.drawn_edge_count}/12 arestas desenhadas."
                    )

        # 9. Qualidade Dimensional
        with tabs[8]:
            st.markdown("#### Qualidade Dimensional e Elegibilidade")
            if run.reconstruction is not None:
                elig = run.reconstruction.eligibility
                st.caption(f"Elegibilidade da reconstrução 3D: `{elig.status}` (eligible=`{elig.eligible}`)")
                for r in elig.blocking_reasons:
                    st.error(sanitize_user_facing_text(r))
            if run.measurement is not None:
                mq = run.measurement.quality
                st.caption(
                    f"Status qualidade: `{run.measurement.quality_status.value}` | "
                    f"Pontos OBB: `{mq.points_used}` | Octantes: `{mq.occupied_octants_count}/8` | "
                    f"Lacuna base: `{_fmt_pt_opt((mq.base_gap_m or 0.0) * 1000.0, 1, ' mm')}`"
                )
                if mq.robust_comparison is not None:
                    rc = mq.robust_comparison
                    st.caption(
                        f"Comparação robusta P{rc.lower_percentile:.0f}-P{rc.upper_percentile:.0f}: "
                        f"Δ=[{format_ptbr_num(rc.abs_diff_mm[0], 1)}, {format_ptbr_num(rc.abs_diff_mm[1], 1)}, {format_ptbr_num(rc.abs_diff_mm[2], 1)}] mm"
                    )

        # 10. Tempos de Processamento
        with tabs[9]:
            st.markdown("#### Tempos de Processamento por Estágio")
            if run.timings_ms:
                rows_t = "".join(
                    f"<tr><td><b>{html.escape(k)}</b></td><td>{format_ptbr_num(v, 2)} ms</td></tr>"
                    for k, v in run.timings_ms.items()
                )
                render_html(
                    "<table class='pm-table'><thead><tr><th>Estágio</th><th>Duração</th></tr></thead>"
                    f"<tbody>{rows_t}</tbody></table>"
                )
            else:
                st.caption("Sem métricas de tempo registradas.")

    return reprocess_requested


# ============================================================================
# Página Principal
# ============================================================================


def render_measure_page() -> None:
    """Renderiza a página principal de medição tridimensional e demonstração manual."""
    inject_global_styles()
    session = ensure_app_session_state()
    render_sidebar_hardware_and_params(show_advanced=True)

    render_header(
        title="Medição tridimensional",
        subtitle="Fluxo operacional integrado para captura estéreo, medição 3D e recomendação de embalagens",
    )

    if st.session_state.get("session_notice"):
        st.info(st.session_state.pop("session_notice"))

    tab_cam, tab_demo = st.tabs(
        [
            "Medição Estéreo",
            "Demonstração Manual",
        ]
    )

    # ------------------------------------------------------------------------
    # ABA 1: Medição Estéreo (5 Etapas + Gravação + Exportação + Técnico)
    # ------------------------------------------------------------------------
    with tab_cam:
        cam_active = (
            st.session_state.get("stereo_camera") is not None
            and st.session_state.get("camera_streaming", False)
        )
        captured_pair: Optional[StereoPair] = st.session_state.get("captured_pair")
        active_run: Optional[PipelineRunBundle] = st.session_state.get("active_pipeline_run")
        calibration: Optional[StereoCalibrationResult] = st.session_state.get("calibration_result")

        # Mantém compatibilidade de plano atualizada
        if calibration is not None and session.plane_reference is not None and session.plane_compatibility is None:
            session.refresh_plane_compatibility(calibration)

        # Contêiner para o ribbon e barra de sessão/gravação (preenchido após leitura dos modos da Etapa 2)
        ribbon_slot = st.container()

        # Etapa 1: Preparar câmeras
        _render_stage1_cameras_and_offline(session=session, captured_pair=captured_pair, active_run=active_run)

        # Etapa 2: Preparar área de medição
        seg_strategy, plane_method, use_bg_for_ransac, chessboard_pair, board_thickness_mm, confirm_on_table = (
            _render_stage2_area_preparation(session=session, calibration=calibration)
        )

        # Avalia prontidão da sessão com os modos atuais
        readiness = session.evaluate_readiness(
            segmentation_strategy=seg_strategy,
            plane_method=plane_method,
            has_live_cameras=cam_active,
            has_loaded_pair=(captured_pair is not None),
            use_bg_for_ransac=use_bg_for_ransac,
        )

        # Preenche ribbon e barra superior de sessão/gravação
        with ribbon_slot:
            ribbon_steps = compute_measurement_step_ribbon_states(
                session=session,
                readiness=readiness,
                cam_active=cam_active,
                captured_pair_present=(captured_pair is not None),
                captured_pair_is_offline=bool(st.session_state.get("captured_pair_is_offline", False)),
                active_run=active_run,
            )
            render_html(render_step_ribbon(ribbon_steps))
            _render_session_and_recording_bar(session=session, readiness=readiness, captured_pair=captured_pair)

        # Etapa 3: Posicionar o objeto
        st.markdown("### Etapa 3 — Posicionar o objeto")
        render_html("""
        <div class="pm-card-subtle" style="border-left: 3px solid #14B8A6;">
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:6px 14px; font-size:0.81rem; color:#E2E8F0; line-height:1.45;">
                <div><strong>1. Objeto único:</strong> posicione apenas um objeto na mesa (retire o tabuleiro).</div>
                <div><strong>2. Enquadramento:</strong> mantenha o objeto totalmente visível nas duas câmeras.</div>
                <div><strong>3. Estabilidade:</strong> evite movimentação durante a captura.</div>
                <div><strong>4. Superfície e luz:</strong> prefira objetos opacos com iluminação uniforme.</div>
                <div><strong>5. Sem oclusões:</strong> evite sombras fortes ou contato com as bordas.</div>
            </div>
        </div>
        """)

        # Etapa 4: Capturar e medir
        st.markdown("### Etapa 4 — Capturar e medir")
        for item in readiness.blocking_items:
            st.warning(item)

        img_w, img_h = (
            (captured_pair.left.shape[1], captured_pair.left.shape[0])
            if captured_pair is not None
            else session.resolution
        )
        cfg_bundle = _build_pipeline_config_from_state(
            img_width=img_w,
            img_height=img_h,
            seg_strategy=seg_strategy,
            plane_method=plane_method,
            use_bg_for_ransac=use_bg_for_ransac,
            board_thickness_mm=board_thickness_mm,
            confirm_on_table=confirm_on_table,
        )

        btn_loaded_state = get_measure_loaded_button_state(
            captured_pair_present=(captured_pair is not None),
            calibration_present=(calibration is not None),
            readiness=readiness,
            cam_active=cam_active,
        )

        act1, act2, act3 = st.columns([1.5, 1.7, 1.2])
        with act1:
            can_live_measure = cam_active and calibration is not None and readiness.ready_for_measurement
            btn_capture_measure = st.button(
                "Capturar e medir",
                type="primary",
                width="stretch",
                disabled=not can_live_measure,
                key="stage4_capture_measure_btn",
            )
        with act2:
            btn_measure_loaded = st.button(
                btn_loaded_state["label"],
                type=btn_loaded_state["button_type"],
                width="stretch",
                disabled=not btn_loaded_state["enabled"],
                help=btn_loaded_state["help"],
                key="stage4_measure_loaded_btn",
            )
        with act3:
            if st.button(
                "Nova medição",
                width="stretch",
                disabled=(captured_pair is None and active_run is None),
                key="stage4_new_meas_btn",
            ):
                _clear_active_capture_and_results()
                st.rerun()

        if btn_loaded_state["is_diagnostic_only"]:
            st.caption(
                "Modo diagnóstico: sem plano de apoio válido ou preparação completa, "
                "o processamento serve apenas para inspeção técnica e bloqueará dimensões e recomendação."
            )

        def _execute_pipeline_on_pair(
            pair_to_run: StereoPair,
            cap_id: str,
            src_kind: str,
            src_label: str,
            is_offline: bool,
        ) -> None:
            if calibration is None:
                st.error("Nenhuma calibração estéreo ativa carregada.")
                return
            pbar = st.progress(0.0, text="Iniciando pipeline de medição...")

            def _on_prog(frac: float, msg: str) -> None:
                pbar.progress(min(1.0, max(0.0, frac)), text=msg)
                _record_current_state_frame(
                    pair=pair_to_run,
                    mode_label="PROCESSANDO",
                    pace_realtime=True,
                    force=False,
                )

            run_bundle = run_full_measurement_pipeline(
                pair=pair_to_run,
                calibration=calibration,
                session=session,
                config=cfg_bundle,
                capture_id=cap_id,
                source_kind=src_kind,
                source_label=src_label,
                is_offline_diagnostic=is_offline,
                is_synthetic=False,
                chessboard_pair=chessboard_pair,
                progress_callback=_on_prog,
            )
            pbar.empty()
            st.session_state["active_pipeline_run"] = run_bundle
            st.session_state["last_export_bundle"] = None
            _record_current_state_frame(
                pair=pair_to_run,
                mode_label="OFFLINE" if is_offline else "CAPTURA CONGELADA",
                pace_realtime=True,
                force=True,
            )
            st.rerun()

        if btn_capture_measure:
            cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
            if cam is not None and cam_active:
                try:
                    new_pair = cam.read(flush_buffer=True)
                    meas_left_path, _ = cam.save_pair(pair=new_pair, directory=str(CAPTURES_DIR), prefix="meas")
                    saved_pid = meas_left_path.stem[:-5] if meas_left_path.stem.endswith("_left") else meas_left_path.stem
                    _clear_active_capture_and_results()
                    new_cap_id = generate_capture_id("live")
                    st.session_state["captured_pair"] = new_pair
                    st.session_state["captured_pair_label"] = saved_pid
                    st.session_state["captured_pair_source_kind"] = "live_capture"
                    st.session_state["captured_pair_is_offline"] = False
                    st.session_state["active_capture_id"] = new_cap_id
                    _execute_pipeline_on_pair(
                        pair_to_run=new_pair,
                        cap_id=new_cap_id,
                        src_kind="live_capture",
                        src_label=saved_pid,
                        is_offline=False,
                    )
                except Exception as exc:
                    st.error(f"Falha ao capturar par estéreo: {exc}")

        if btn_measure_loaded and captured_pair is not None:
            cap_id = st.session_state.get("active_capture_id") or generate_capture_id("cap")
            st.session_state["active_capture_id"] = cap_id
            lbl = st.session_state.get("captured_pair_label", "Par carregado")
            is_off = bool(st.session_state.get("captured_pair_is_offline", False))
            src_kind = st.session_state.get("captured_pair_source_kind", "offline_file" if is_off else "live_capture")
            _execute_pipeline_on_pair(
                pair_to_run=captured_pair,
                cap_id=cap_id,
                src_kind=src_kind,
                src_label=lbl,
                is_offline=is_off,
            )

        # Etapa 5: Apresentar resultado + Exportação
        _render_stage5_results(run=active_run, session=session, captured_pair=captured_pair)

        if active_run is not None:
            st.markdown("#### Ações sobre a Medição Atual")
            ex_c1, ex_c2, ex_c3 = st.columns([1.3, 1.3, 1.6])
            with ex_c1:
                if st.button("Realizar nova medição", width="stretch", key="stage5_new_meas_btn"):
                    _clear_active_capture_and_results()
                    st.rerun()
            with ex_c2:
                if st.button("Exportar resultado (JSON + ZIP)", width="stretch", key="stage5_export_btn"):
                    try:
                        exp_res = export_measurement_bundle(active_run)
                        st.session_state["last_export_bundle"] = exp_res
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Falha na exportação: {exc}")
            with ex_c3:
                exp_bundle: Optional[ExportBundleResult] = st.session_state.get("last_export_bundle")
                if (
                    exp_bundle is not None
                    and exp_bundle.measurement_id == active_run.measurement_id
                    and exp_bundle.zip_path.exists()
                ):
                    with exp_bundle.zip_path.open("rb") as zfh:
                        st.download_button(
                            f"Baixar pacote ZIP ({exp_bundle.zip_path.name})",
                            data=zfh.read(),
                            file_name=exp_bundle.zip_path.name,
                            mime="application/zip",
                            type="primary",
                            width="stretch",
                            key="stage5_download_zip_btn",
                        )
                    st.caption(
                        f"Salvo localmente em `{exp_bundle.export_dir}` ({len(exp_bundle.included_files)} arquivos)."
                    )

        # Detalhes Técnicos Organizados e Configurações Avançadas
        reprocess = _render_technical_details_expander(
            run=active_run,
            session=session,
            calibration=calibration,
            img_width=img_w,
            img_height=img_h,
        )
        if reprocess and captured_pair is not None:
            cap_id = st.session_state.get("active_capture_id") or generate_capture_id("cap")
            lbl = st.session_state.get("captured_pair_label", "Par atual")
            is_off = bool(st.session_state.get("captured_pair_is_offline", False))
            src_kind = st.session_state.get("captured_pair_source_kind", "offline_file" if is_off else "live_capture")
            cfg_re = _build_pipeline_config_from_state(
                img_width=img_w,
                img_height=img_h,
                seg_strategy=seg_strategy,
                plane_method=plane_method,
                use_bg_for_ransac=use_bg_for_ransac,
                board_thickness_mm=board_thickness_mm,
                confirm_on_table=confirm_on_table,
            )
            if calibration is not None:
                def _on_reproc_prog(frac: float, msg: str) -> None:
                    _record_current_state_frame(
                        pair=captured_pair,
                        mode_label="PROCESSANDO",
                        pace_realtime=True,
                        force=False,
                    )

                run_bundle = run_full_measurement_pipeline(
                    pair=captured_pair,
                    calibration=calibration,
                    session=session,
                    config=cfg_re,
                    capture_id=cap_id,
                    source_kind=src_kind,
                    source_label=lbl,
                    is_offline_diagnostic=is_off,
                    is_synthetic=False,
                    chessboard_pair=chessboard_pair,
                    progress_callback=_on_reproc_prog,
                )
                st.session_state["active_pipeline_run"] = run_bundle
                st.session_state["last_export_bundle"] = None
                _record_current_state_frame(
                    pair=captured_pair,
                    mode_label="OFFLINE" if is_off else "CAPTURA CONGELADA",
                    pace_realtime=True,
                    force=True,
                )
                st.rerun()

    # ------------------------------------------------------------------------
    # ABA 2: Demonstração Manual (independente de câmeras)
    # ------------------------------------------------------------------------
    with tab_demo:
        render_html("""
        <div class="pm-card-subtle" style="margin-bottom: 1.25rem;">
            <div style="font-weight: 600; font-size: 0.88rem; color: #F1F5F9;">Simulação dimensional manual</div>
            <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 2px;">
                Os valores informados abaixo são inseridos manualmente para teste do algoritmo de recomendação,
                espaço interno útil e ocupação volumétrica, não representando medições automáticas das câmeras.
            </div>
        </div>
        """)

        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            in_l = st.number_input("Comprimento (cm):", min_value=0.1, max_value=200.0, value=20.0, step=0.5, key="demo_l")
        with col_in2:
            in_w = st.number_input("Largura (cm):", min_value=0.1, max_value=200.0, value=15.0, step=0.5, key="demo_w")
        with col_in3:
            in_h = st.number_input("Altura (cm):", min_value=0.1, max_value=200.0, value=8.0, step=0.5, key="demo_h")

        try:
            recommender = PackageRecommender()
            res: RecommendationResult = recommender.recommend(
                length=in_l,
                width=in_w,
                height=in_h,
                margin_per_face=st.session_state.get("margin_per_face", DEFAULT_MARGIN_PER_FACE),
                wall_thickness=st.session_state.get("wall_thickness", DEFAULT_WALL_THICKNESS),
                min_occupancy_threshold=st.session_state.get("min_occupancy_threshold", DEFAULT_MIN_OCCUPANCY_THRESHOLD),
            )

            render_html("<div style='margin-top: 16px;'></div>")
            st.markdown("### Indicadores do Objeto Analisado")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_html(render_metric_card("Comprimento", format_dim(in_l), "dimensão manual"))
            with m2:
                render_html(render_metric_card("Largura", format_dim(in_w), "dimensão manual"))
            with m3:
                render_html(render_metric_card("Altura", format_dim(in_h), "dimensão manual"))
            with m4:
                vol_l = res.bounding_box_volume / 1000.0
                render_html(render_metric_card("Volume Delimitador", format_liters(vol_l), "caixa delimitadora"))

            render_html("<div style='margin-top: 20px;'></div>")
            st.markdown("### Recomendação de Embalagem")
            render_recommended_card_refactored(res.recommended, res.has_compatible)

            render_html("<div style='margin-top: 20px;'></div>")
            st.markdown("### Comparação de Todas as Embalagens")
            render_comparison_table_custom(res.evaluations)

            render_html(f"""
            <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 0.85rem; line-height: 1.4;">
                Espaço interno útil estimado deduzindo {format_ptbr_num(res.wall_thickness)} cm por parede (chapa típica de papelão).
                Margem de segurança configurada: {format_ptbr_num(res.margin_per_face)} cm por face.
                Preços de referência avulsos oficiais não incluem tarifas de postagem.
            </div>
            """)

        except Exception as exc:
            st.error(f"Falha no processamento da recomendação: {exc}")


if __name__ == "__main__":
    render_measure_page()
