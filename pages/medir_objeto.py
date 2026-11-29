"""Página principal do PackMeasure — Medição tridimensional e recomendação de embalagens."""

from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.calibration import StereoCalibrationResult, list_saved_calibration_pairs
from src.capture import CameraConfig, StereoCameraCapture, StereoPair
from src.depth import (
    DepthConfig,
    DepthResult,
    estimate_depth,
    render_depth_visualization,
)
from src.disparity import (
    SGBM_MODES,
    DisparityResult,
    SGBMConfig,
    compute_disparity,
    estimate_disparity_range,
    render_disparity_visualization,
)
from src.measurement import (
    BoundingBoxProjectionResult,
    MeasurementConfig,
    MeasurementQualityStatus,
    MeasurementResult,
    PackagingParams,
    create_plane_projection_plotly_figure,
    measure_object_from_reconstruction,
    project_bounding_box_to_original_left,
    project_bounding_box_to_rectified_left,
    render_bounding_box_projection,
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
    invalidate_plane_reference,
    load_plane_reference,
    save_plane_reference,
)
from src.pointcloud import (
    PointCloudBounds,
    PointCloudFilterConfig,
    create_point_cloud_plotly_figure,
)
from src.reconstruction import (
    ReconstructionConfig,
    ReconstructionResult,
    run_reconstruction_pipeline,
)
from src.rectification import (
    RectificationConfig,
    RectificationResult,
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
    render_sidebar_hardware_and_params,
)

logger = logging.getLogger(__name__)

CALIBRATION_DIR = Path("data/calibration")
CAPTURES_DIR = Path("data/captures")
CALIB_PAIRS_DIR = Path("data/calibration/pairs")


# ============================================================================
# Helpers de Gerenciamento de Hardware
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
    """Libera os recursos das câmeras e zera os estados ativos."""
    cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
    if cam is not None:
        try:
            cam.release()
        except Exception as exc:
            logger.warning("Erro ao liberar câmeras: %s", exc)
        st.session_state["stereo_camera"] = None

    st.session_state["camera_streaming"] = False
    st.session_state["last_live_pair"] = None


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
# Helpers Offline (Pares Locais e Arquivos de Calibração)
# ============================================================================


def _list_available_calibration_files() -> List[Path]:
    """Lista arquivos .npz de calibração (exclui legado pickle por padrão)."""
    if not CALIBRATION_DIR.exists():
        return []
    files = [
        p for p in sorted(CALIBRATION_DIR.glob("*.npz"))
        if "legacy" not in p.name.lower()
    ]
    # Prioriza a calibração ativa no topo
    files.sort(key=lambda p: (0 if p.name == "stereo_calibration.npz" else 1, p.name))
    return files


def _list_offline_pairs(source_dir: Path) -> Dict[str, Dict[str, Path]]:
    """Retorna dicionário {pair_id: {'left_path': Path, 'right_path': Path}}."""
    items = list_saved_calibration_pairs(source_dir)
    return {
        item["pair_id"]: {
            "left_path": item["left_path"],
            "right_path": item["right_path"],
        }
        for item in items
    }


def _fmt_pt_opt(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{format_ptbr_num(val, decimals)}{suffix}"


def _load_offline_stereo_pair(source_dir: Path, pair_id: str) -> Optional[StereoPair]:
    """Carrega um par estéreo local por ID sem alterar o estado principal da captura."""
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
    """Lê metadados opcionais de sessão (``<pair_id>_meta.json``) sem alterar capturas."""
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


def _rotate_setup_id(current_setup_id: str) -> str:
    """Gera novo identificador de sessão após invalidação explícita da montagem."""
    base = (current_setup_id or "sessao_montagem").strip() or "sessao_montagem"
    match = re.match(r"^(.*)_rev(\d+)$", base)
    if match:
        return f"{match.group(1)}_rev{int(match.group(2)) + 1}"
    return f"{base}_rev2"


# ============================================================================
# Feed de Câmeras Não Bloqueante (Fragment)
# ============================================================================


@st.fragment(run_every="0.25s")
def render_live_camera_pair() -> None:
    """Renderiza os painéis de visualização em proporção 16:9 contínua."""
    cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
    is_streaming = st.session_state.get("camera_streaming", False)

    col_l, col_r = st.columns(2)

    if cam is not None and is_streaming:
        try:
            pair = cam.read(flush_buffer=False)
            st.session_state["last_live_pair"] = pair

            rgb_l = cv2.cvtColor(pair.left, cv2.COLOR_BGR2RGB)
            rgb_r = cv2.cvtColor(pair.right, cv2.COLOR_BGR2RGB)

            res_l = f"{pair.left_resolution[0]} × {pair.left_resolution[1]}"
            res_r = f"{pair.right_resolution[0]} × {pair.right_resolution[1]}"

            with col_l:
                render_html(f"""
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                    <span style="font-weight:600;">Câmera Esquerda (Referência)</span>
                    <span style="color:#10B981; font-weight:600;">● Ao vivo ({res_l})</span>
                </div>
                """)
                st.image(rgb_l, width="stretch")

            with col_r:
                render_html(f"""
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                    <span style="font-weight:600;">Câmera Direita (Auxiliar)</span>
                    <span style="color:#10B981; font-weight:600;">● Ao vivo ({res_r})</span>
                </div>
                """)
                st.image(rgb_r, width="stretch")

        except Exception as exc:
            with col_l:
                render_html(render_camera_viewport_placeholder("Câmera Esquerda", f"Erro: {exc}"))
            with col_r:
                render_html(render_camera_viewport_placeholder("Câmera Direita", f"Erro: {exc}"))
    else:
        with col_l:
            render_html("""
            <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                <span style="font-weight:600;">Câmera Esquerda (Referência)</span>
                <span style="color:#64748B;">Desconectada</span>
            </div>
            """)
            render_html(render_camera_viewport_placeholder("Câmera Esquerda", "Aguardando conexão"))

        with col_r:
            render_html("""
            <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                <span style="font-weight:600;">Câmera Direita (Auxiliar)</span>
                <span style="color:#64748B;">Desconectada</span>
            </div>
            """)
            render_html(render_camera_viewport_placeholder("Câmera Direita", "Aguardando conexão"))


# ============================================================================
# Helpers da Issue #4 (Controles e Abas de Segmentação / Nuvem 3D / Qualidade)
# ============================================================================


def _render_issue4_controls(
    img_width: int,
    img_height: int,
) -> Tuple[
    ReconstructionConfig,
    Optional[StereoPair],
    Optional[str],
    Optional[str],
    Optional[StereoPair],
    bool,
    str,
    int,
]:
    """Renderiza controles de sessão física, segmentação, plano de apoio e filtragem 3D."""
    st.markdown("#### Segmentação e Reconstrução 3D (Issue #4)")

    if "active_setup_id" not in st.session_state:
        st.session_state["active_setup_id"] = "sessao_provisoria_expB"
    if "rec_setup_id_input" not in st.session_state:
        st.session_state["rec_setup_id_input"] = st.session_state["active_setup_id"]

    if st.session_state.get("rec_invalidation_notice"):
        st.info(st.session_state.pop("rec_invalidation_notice"))

    col_sid, col_inv = st.columns([2.2, 1.5])
    with col_sid:
        active_setup_id = st.text_input(
            "Sessão física da montagem (setup_id):",
            key="rec_setup_id_input",
            help="Identificador declarado da sessão física atual da bancada. Alterar ou invalidar bloqueia referências de sessões anteriores.",
        ).strip()
        st.session_state["active_setup_id"] = active_setup_id
    with col_inv:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button(
            "Invalidar referências (câmera movida / bancada remontada)",
            width="stretch",
            key="rec_invalidate_refs_btn",
        ):
            new_sid = _rotate_setup_id(active_setup_id)
            inv_msg = f"Sessão rotacionada para `{new_sid}`."
            if PLANE_REFERENCE_DEFAULT_PATH.exists():
                try:
                    invalidate_plane_reference(
                        PLANE_REFERENCE_DEFAULT_PATH,
                        reason=f"Invalidação explícita pelo usuário a partir da sessão '{active_setup_id}'.",
                    )
                    inv_msg = (
                        f"Referência salva em `{PLANE_REFERENCE_DEFAULT_PATH}` marcada como invalidada "
                        f"e sessão atualizada para `{new_sid}`."
                    )
                except Exception as exc:
                    inv_msg = f"Sessão atualizada para `{new_sid}` (aviso ao invalidar arquivo: {exc})."
            st.session_state["active_setup_id"] = new_sid
            st.session_state["rec_setup_id_input"] = new_sid
            st.session_state["rec_invalidation_notice"] = inv_msg
            st.rerun()

    st.caption(
        "Nota de segurança: `setup_id` e assinaturas de calibração registram apenas a identidade declarada da sessão "
        "e **não** detectam automaticamente movimentações físicas das câmeras."
    )

    col_seg, col_plane = st.columns(2)

    seg_label_map = {
        "Cor / Intensidade (mesa escura)": "color_intensity",
        "Subtração de fundo": "background_subtraction",
        "ROI manual": "manual_roi",
    }
    plane_label_map = {
        "RANSAC (nuvem 3D)": "ransac",
        "Tabuleiro de referência": "chessboard",
        "Referência salva local": "saved_reference",
        "Sem plano (apenas nuvem)": "none",
    }

    with col_seg:
        seg_label = st.selectbox(
            "Estratégia de segmentação:",
            options=list(seg_label_map.keys()),
            index=0,
            key="rec_seg_strategy",
        )
        seg_strategy = seg_label_map[seg_label]

    with col_plane:
        plane_label = st.selectbox(
            "Estimação do plano de apoio:",
            options=list(plane_label_map.keys()),
            index=0,
            key="rec_plane_method",
        )
        plane_method = plane_label_map[plane_label]

    bg_pair: Optional[StereoPair] = None
    bg_setup_id: Optional[str] = None
    bg_calib_fp: Optional[str] = None
    chessboard_pair: Optional[StereoPair] = None
    save_plane_clicked = False
    confirm_on_table = False

    use_bg_for_ransac = False
    if plane_method == "ransac" and seg_strategy != "background_subtraction":
        use_bg_for_ransac = st.checkbox(
            "Usar captura de cenário vazio como base do RANSAC",
            value=False,
            key="rec_use_bg_for_ransac",
        )

    if seg_strategy == "background_subtraction" or use_bg_for_ransac:
        c_bg1, c_bg2 = st.columns([1.3, 2.2])
        with c_bg1:
            bg_src_label = st.selectbox(
                "Origem do fundo vazio:",
                options=["Capturas (data/captures)", "Calibração (data/calibration/pairs)"],
                index=0,
                key="rec_bg_source",
            )
        bg_dir = CAPTURES_DIR if bg_src_label.startswith("Capturas") else CALIB_PAIRS_DIR
        bg_pairs = _list_offline_pairs(bg_dir)
        bg_ids = list(bg_pairs.keys())
        with c_bg2:
            chosen_bg_id = st.selectbox(
                "Par de cenário vazio (fundo):",
                options=bg_ids if bg_ids else ["(nenhum par encontrado)"],
                index=0,
                disabled=not bg_ids,
                key="rec_bg_pair_id",
            )
        if bg_ids:
            bg_pair = _load_offline_stereo_pair(bg_dir, chosen_bg_id)
            bg_setup_id, bg_calib_fp = _load_optional_pair_session_metadata(bg_dir, chosen_bg_id)
            if bg_setup_id is None:
                st.caption(
                    f"Fundo `{chosen_bg_id}`: captura offline sem metadados de sessão (`setup_id`) — "
                    "compatibilidade física desconhecida."
                )
            else:
                st.caption(f"Fundo `{chosen_bg_id}` vinculado à sessão `{bg_setup_id}`.")

    board_thickness_mm = 0.0
    if plane_method == "chessboard":
        c_cb1, c_cb2, c_cb3, c_cb4 = st.columns([1.4, 1.8, 1.0, 1.2])
        with c_cb1:
            cb_src_label = st.selectbox(
                "Origem do tabuleiro:",
                options=[
                    "Capturas (data/captures)",
                    "Calibração (data/calibration/pairs) — apenas diagnóstico",
                ],
                index=0,
                key="rec_cb_source",
            )
        cb_is_calib_dataset = cb_src_label.startswith("Calibração")
        cb_dir = CALIB_PAIRS_DIR if cb_is_calib_dataset else CAPTURES_DIR
        cb_pairs = _list_offline_pairs(cb_dir)
        cb_ids = list(cb_pairs.keys())
        with c_cb2:
            chosen_cb_id = st.selectbox(
                "Par do tabuleiro:",
                options=cb_ids if cb_ids else ["(nenhum par encontrado)"],
                index=0,
                disabled=not cb_ids,
                key="rec_cb_pair_id",
            )
        with c_cb3:
            board_thickness_mm = st.number_input(
                "Espessura suporte (mm):",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.5,
                key="rec_cb_thickness_mm",
            )
        confirm_on_table = st.checkbox(
            f"Confirmo que este par captura o tabuleiro apoiado horizontalmente sobre a mesa da montagem ativa (`{active_setup_id or '—'}`).",
            value=False,
            key="rec_cb_confirm_on_table",
        )
        with c_cb4:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            save_plane_clicked = st.button(
                "Salvar referência local",
                width="stretch",
                disabled=(not cb_ids or not confirm_on_table or not active_setup_id),
                key="rec_save_plane_btn",
            )
        if cb_is_calib_dataset:
            st.warning(
                "Pares do dataset de calibração (`data/calibration/pairs`) não representam "
                "automaticamente a mesa da montagem; mantenha-os apenas para diagnóstico."
            )
        if cb_ids:
            chessboard_pair = _load_offline_stereo_pair(cb_dir, chosen_cb_id)

    elif plane_method == "saved_reference":
        if PLANE_REFERENCE_DEFAULT_PATH.exists():
            try:
                saved_ref = load_plane_reference(PLANE_REFERENCE_DEFAULT_PATH)
                m = saved_ref.metadata
                inv_txt = " | INVALIDADA" if m.invalidated else ""
                st.caption(
                    f"Referência local `{PLANE_REFERENCE_DEFAULT_PATH}`: sessão=`{m.setup_id}`, "
                    f"par=`{m.source_pair_id}`, uso=`{m.reference_usage}`, espessura={m.board_thickness_m * 1000:.1f} mm{inv_txt}."
                )
            except Exception as exc:
                st.warning(f"Falha ao ler metadados de `{PLANE_REFERENCE_DEFAULT_PATH}`: {exc}")
        else:
            st.warning(
                f"Nenhuma referência salva encontrada em `{PLANE_REFERENCE_DEFAULT_PATH}`. "
                "Estime via 'Tabuleiro de referência' com confirmação explícita e clique em 'Salvar referência local'."
            )

    with st.expander("Configurações avançadas (Segmentação, Plano e Filtragem 3D)", expanded=False):
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            use_roi = st.checkbox(
                "Delimitar ROI manual",
                value=(seg_strategy == "manual_roi"),
                key="rec_use_roi",
            )
            default_w = max(20, img_width // 2)
            default_h = max(20, img_height // 2)
            roi_x = st.number_input("ROI x (px):", 0, max(0, img_width - 1), img_width // 4, 10, disabled=not use_roi, key="rec_roi_x")
            roi_y = st.number_input("ROI y (px):", 0, max(0, img_height - 1), img_height // 4, 10, disabled=not use_roi, key="rec_roi_y")
            roi_w = st.number_input("ROI largura (px):", 10, img_width, default_w, 10, disabled=not use_roi, key="rec_roi_w")
            roi_h = st.number_input("ROI altura (px):", 10, img_height, default_h, 10, disabled=not use_roi, key="rec_roi_h")

        with r2:
            diff_thr = st.slider("Limiar diferença fundo:", 5, 100, 22, 1, key="rec_diff_thr")
            use_otsu = st.checkbox("Limiar automático Otsu", value=False, key="rec_use_otsu")
            min_hsv_v = st.slider("HSV V mínimo (mesa preta):", 10, 200, 60, 5, key="rec_hsv_v")
            min_hsv_s = st.slider("HSV S mínimo (cor):", 10, 200, 50, 5, key="rec_hsv_s")
            comp_sel = st.selectbox(
                "Seleção componente:",
                options=list(COMPONENT_SELECTION_MODES),
                index=0,
                key="rec_comp_sel",
            )

        with r3:
            morph_open = st.select_slider("Abertura morfológica:", options=[0, 3, 5, 7, 9, 11], value=5, key="rec_morph_open")
            morph_close = st.select_slider("Fechamento morfológico:", options=[0, 3, 5, 7, 9, 11, 15], value=9, key="rec_morph_close")
            min_area_px = st.number_input("Área mín. componente (px):", 50, 50000, 500, 100, key="rec_min_area")
            ransac_thr_mm = st.number_input("RANSAC limiar (mm):", 1.0, 50.0, 8.0, 1.0, key="rec_ransac_thr")
            ransac_iters = st.number_input("RANSAC iterações:", 100, 5000, 1000, 100, key="rec_ransac_iters")
            ransac_min_inl = st.number_input("RANSAC mín. inliers:", 20, 10000, 300, 50, key="rec_ransac_inl")
            reject_obj_face = st.checkbox("Evitar face do objeto no RANSAC", value=True, key="rec_reject_face")

        with r4:
            rm_plane = st.checkbox("Remover pontos do plano", value=True, key="rec_rm_plane")
            plane_rm_mm = st.number_input("Margem plano (mm):", 1.0, 50.0, 8.0, 1.0, disabled=not rm_plane, key="rec_plane_rm_mm")
            rej_below = st.checkbox("Rejeitar abaixo do plano", value=True, key="rec_rej_below")
            below_tol_mm = st.number_input("Tolerância abaixo (mm):", 0.0, 30.0, 5.0, 1.0, disabled=not rej_below, key="rec_below_tol_mm")
            enable_sor = st.checkbox("Filtro estatístico SOR", value=True, key="rec_enable_sor")
            sor_k = st.number_input("SOR k vizinhos:", 4, 100, 20, 2, disabled=not enable_sor, key="rec_sor_k")
            sor_std = st.number_input("SOR desvios (std_ratio):", 0.5, 6.0, 2.5, 0.25, disabled=not enable_sor, key="rec_sor_std")
            preserve_ext = st.checkbox("Preservar extremidades", value=True, disabled=not enable_sor, key="rec_preserve_ext")
            enable_clust = st.checkbox("Remover pequenos clusters", value=True, key="rec_enable_clust")
            clust_rad_mm = st.number_input("Raio cluster (mm):", 3.0, 100.0, 15.0, 1.0, disabled=not enable_clust, key="rec_clust_rad_mm")
            min_clust_pts = st.number_input("Mín. pts cluster:", 5, 1000, 30, 5, disabled=not enable_clust, key="rec_min_clust")
            max_disp_pts = st.number_input("Máx. pontos Plotly (visual):", 2000, 50000, 15000, 1000, key="rec_max_disp")

    roi_tuple = (
        (int(roi_x), int(roi_y), int(roi_w), int(roi_h))
        if (use_roi or seg_strategy == "manual_roi")
        else None
    )

    seg_cfg = SegmentationConfig(
        strategy=seg_strategy,
        roi_xywh=roi_tuple,
        diff_threshold=float(diff_thr),
        use_otsu=bool(use_otsu),
        min_hsv_value=int(min_hsv_v),
        min_hsv_saturation=int(min_hsv_s),
        morph_open_ksize=int(morph_open),
        morph_close_ksize=int(morph_close),
        min_area_px=int(min_area_px),
        component_selection=str(comp_sel),
    )
    cb_cfg = ChessboardPlaneConfig(
        board_thickness_m=float(board_thickness_mm) / 1000.0,
        confirmed_resting_on_table=bool(confirm_on_table),
    )
    ransac_cfg = RansacPlaneConfig(
        distance_threshold_m=float(ransac_thr_mm) / 1000.0,
        max_iterations=int(ransac_iters),
        min_inliers=int(ransac_min_inl),
        reject_object_face=bool(reject_obj_face),
    )
    filter_cfg = PointCloudFilterConfig(
        reject_below_plane=bool(rej_below),
        below_plane_tolerance_m=float(below_tol_mm) / 1000.0,
        remove_plane_points=bool(rm_plane),
        plane_distance_threshold_m=float(plane_rm_mm) / 1000.0,
        enable_sor=bool(enable_sor),
        sor_k_neighbors=int(sor_k),
        sor_std_ratio=float(sor_std),
        preserve_extremities=bool(preserve_ext),
        enable_cluster_removal=bool(enable_clust),
        cluster_radius_m=float(clust_rad_mm) / 1000.0,
        min_cluster_points=int(min_clust_pts),
    )

    recon_cfg = ReconstructionConfig(
        segmentation=seg_cfg,
        plane_method=plane_method,
        chessboard_plane=cb_cfg,
        ransac_plane=ransac_cfg,
        filtering=filter_cfg,
    )
    return (
        recon_cfg,
        bg_pair,
        bg_setup_id,
        bg_calib_fp,
        chessboard_pair,
        save_plane_clicked,
        active_setup_id,
        int(max_disp_pts),
    )


def _render_issue4_tabs(
    sub_seg: Any,
    sub_cloud: Any,
    sub_obb: Any,
    sub_qual: Any,
    rect_res: RectificationResult,
    recon_res: Optional[ReconstructionResult],
    meas_res: Optional[MeasurementResult],
    proj_res: Optional[BoundingBoxProjectionResult],
    recon_error_msg: Optional[str],
    max_display_points: int,
) -> None:
    """Renderiza as abas de segmentação, nuvem 3D interativa, OBB 3D e qualidade."""
    if recon_res is None:
        msg = recon_error_msg or "Reconstrução 3D indisponível para a configuração atual."
        for tab in (sub_seg, sub_cloud, sub_obb, sub_qual):
            with tab:
                st.warning(msg)
        return

    seg = recon_res.segmentation
    qual = recon_res.quality
    plane_res = recon_res.plane_result
    elig = recon_res.eligibility

    with sub_seg:
        if not elig.eligible:
            st.info(
                f"Medição automática bloqueada ({len(elig.blocking_reasons)} motivo(s)); "
                "visualizações diagnósticas permanecem disponíveis abaixo."
            )
        c_s1, c_s2, c_s3 = st.columns(3)
        with c_s1:
            mask_vis = render_segmentation_mask_image(seg)
            st.image(cv2.cvtColor(mask_vis, cv2.COLOR_BGR2RGB), caption="Máscara visual do objeto (2D)", width="stretch")
        with c_s2:
            overlay_vis = render_segmentation_overlay(rect_res.left_rectified, seg)
            st.image(cv2.cvtColor(overlay_vis, cv2.COLOR_BGR2RGB), caption="Sobreposição na imagem esquerda retificada", width="stretch")
        with c_s3:
            vs_depth_vis = render_visual_vs_depth_mask(seg)
            st.image(cv2.cvtColor(vs_depth_vis, cv2.COLOR_BGR2RGB), caption="Máscara visual vs profundidade válida (sem preenchimento)", width="stretch")

        sm1, sm2, sm3, sm4 = st.columns(4)
        with sm1:
            render_html(render_metric_card("Área máscara visual", f"{qual.visual_mask_area_px} px", f"{format_ptbr_num(qual.visual_mask_area_pct_valid, 1)}% da área retificada"))
        with sm2:
            render_html(render_metric_card("Pixels c/ Z válido", f"{qual.object_valid_depth_pixels} px", "dentro da máscara visual"))
        with sm3:
            render_html(render_metric_card("Cobertura Z no objeto", f"{format_ptbr_num(qual.object_depth_coverage_pct, 1)}%", f"estratégia: {seg.strategy_used}"))
        with sm4:
            amb_txt = "Sim (ambígua)" if seg.is_ambiguous else "Não"
            render_html(render_metric_card("Componentes candidatas", str(len(seg.components)), f"ambiguidade: {amb_txt}"))

        for warn in seg.warnings:
            st.warning(warn)

    with sub_cloud:
        if not elig.eligible:
            st.info(
                f"Medição automática bloqueada ({len(elig.blocking_reasons)} motivo(s)); "
                "visualização 3D permanece disponível para diagnóstico."
            )
        c_p1, c_p2, c_p3, c_p4 = st.columns([1.4, 1.4, 1.0, 1.0])
        with c_p1:
            view_mode = st.selectbox(
                "Exibição da nuvem:",
                options=["Depois da filtragem", "Antes da filtragem", "Antes vs Depois", "Cena completa + Objeto"],
                index=0,
                key="rec_cloud_view_mode",
            )
        with c_p2:
            color_options = ["rgb", "depth_z"]
            if qual.plane_available:
                color_options.insert(1, "height_above_plane")
            color_mode = st.selectbox(
                "Coloração dos pontos:",
                options=color_options,
                index=0,
                key="rec_cloud_color_mode",
            )
        with c_p3:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            show_plane = st.checkbox(
                "Exibir plano de apoio",
                value=qual.plane_available,
                disabled=not qual.plane_available,
                key="rec_show_plane",
            )
        with c_p4:
            obb_available = bool(meas_res is not None and meas_res.success and meas_res.bounding_box is not None)
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            show_obb = st.checkbox(
                "Exibir Bounding Box 3D",
                value=obb_available,
                disabled=not obb_available,
                key="rec_show_obb",
            )

        active_plane = plane_res.plane if (plane_res.success and show_plane) else None
        active_obb = meas_res.bounding_box if (obb_available and show_obb and meas_res is not None) else None
        if view_mode == "Antes da filtragem":
            prim = recon_res.object_cloud_raw
            sec = None
            p_name, s_name = "Objeto bruto", ""
        elif view_mode == "Antes vs Depois":
            prim = recon_res.object_cloud_filtered
            sec = recon_res.object_cloud_raw
            p_name, s_name = "Objeto filtrado", "Objeto antes da filtragem"
        elif view_mode == "Cena completa + Objeto":
            prim = recon_res.object_cloud_filtered
            sec = recon_res.scene_cloud
            p_name, s_name = "Objeto filtrado", "Cenário completo"
        else:
            prim = recon_res.object_cloud_filtered
            sec = None
            p_name, s_name = "Objeto filtrado", ""

        if prim.is_empty and (sec is None or sec.is_empty):
            st.info("Nenhum ponto 3D válido disponível para visualização neste modo.")
        else:
            fig, was_subsampled = create_point_cloud_plotly_figure(
                primary_cloud=prim,
                primary_name=p_name,
                secondary_cloud=sec,
                secondary_name=s_name,
                plane=active_plane,
                show_plane=bool(show_plane and active_plane is not None),
                color_mode=color_mode,
                max_display_points=max_display_points,
                title=f"Reconstrução 3D — {view_mode} (referencial esquerdo retificado, m)",
                bounding_box=active_obb,
                show_bounding_box=bool(active_obb is not None),
            )
            st.plotly_chart(fig, width="stretch", key="exp_cloud_3d_chart")
            if was_subsampled:
                st.caption(
                    f"Exibição subamostrada para até {max_display_points} pontos por traço por desempenho visual; "
                    "todo o processamento utilizou a nuvem completa."
                )

    with sub_obb:
        _render_issue5_obb_tab(recon_res=recon_res, meas_res=meas_res, proj_res=proj_res)

    with sub_qual:
        st.markdown("#### Elegibilidade para Medição Automática (Issue #5)")
        elig_border = "#10B981" if elig.eligible else "#EF4444"
        elig_title = (
            "Elegível algoritmicamente para Issue #5 (aguardando validação física na Issue #8)"
            if elig.eligible
            else "Medição automática bloqueada"
        )
        reasons_html = ""
        if elig.blocking_reasons:
            items = "".join(f"<li>{html.escape(r)}</li>" for r in elig.blocking_reasons)
            reasons_html = f"<ul style='margin:0.4rem 0 0 1.2rem; color:#FCA5A5; font-size:0.82rem;'>{items}</ul>"
        render_html(f"""
        <div class="pm-card" style="border-left: 4px solid {elig_border}; margin-bottom: 1rem;">
            <div style="font-weight: 700; color: #F1F5F9; font-size: 0.95rem;">
                {html.escape(elig_title)}
            </div>
            <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 0.25rem;">
                Status: <code>{html.escape(elig.status)}</code> | Precisão dimensional validada fisicamente: <strong>Não (Issue #8)</strong>
            </div>
            {reasons_html}
            <div style="font-size: 0.78rem; color: #CBD5E1; margin-top: 0.45rem;">
                {html.escape(elig.disclaimer)}
            </div>
        </div>
        """)

        if recon_res.background_compatibility is not None:
            bgc = recon_res.background_compatibility
            st.caption(
                f"Compatibilidade do fundo vazio: `{bgc.status}` | "
                f"Imobilidade física comprovada por metadados: `Não`"
            )

        st.markdown("#### Indicadores de Qualidade da Reconstrução")
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_html(render_metric_card("Pontos iniciais (objeto)", str(qual.initial_point_count), f"cena completa: {qual.scene_point_count} pts"))
        with q2:
            render_html(render_metric_card("Pontos finais (filtrados)", str(qual.final_point_count), f"{format_ptbr_num(qual.retained_point_pct, 1)}% retidos"))
        with q3:
            if qual.plane_available and qual.plane_rmse_m is not None:
                render_html(
                    render_metric_card(
                        f"Plano ({qual.plane_method})",
                        f"{format_ptbr_num(qual.plane_rmse_m * 1000.0, 2)} mm",
                        f"status: {qual.plane_quality_status} | inliers: {qual.plane_inlier_count}",
                    )
                )
            else:
                render_html(render_metric_card("Plano de apoio", "Indisponível", f"método: {qual.plane_method}"))
        with q4:
            render_html(render_metric_card("Tempo Issue #4", f"{format_ptbr_num(recon_res.total_time_ms, 1)} ms", "seg + plano + filtros"))

        if qual.plane_available and qual.plane_normal is not None and qual.plane_d is not None:
            nx, ny, nz = qual.plane_normal
            st.code(
                f"Equação do plano: {nx:+.4f}*X {ny:+.4f}*Y {nz:+.4f}*Z + ({qual.plane_d:+.4f}) = 0 (m)\n"
                f"Resíduos: RMSE={_fmt_pt_opt(qual.plane_rmse_m * 1000.0 if qual.plane_rmse_m is not None else None, 3, ' mm')} | "
                f"Máx={_fmt_pt_opt(qual.plane_max_residual_m * 1000.0 if qual.plane_max_residual_m is not None else None, 3, ' mm')} | "
                f"Inliers={qual.plane_inlier_count}",
                language="text",
            )
        elif plane_res.failure_reason:
            st.warning(f"Plano não estimado: {plane_res.failure_reason}")

        st.markdown("#### Pontos Removidos por Etapa de Filtragem")
        rows_html = []
        for step in recon_res.filter_result.steps:
            status_lbl = "Ativa" if step.enabled else "Inativa"
            rows_html.append(
                f"<tr>"
                f"<td style='font-weight:600;'>{html.escape(step.step_name)}</td>"
                f"<td>{status_lbl}</td>"
                f"<td>{step.input_count}</td>"
                f"<td>{step.output_count}</td>"
                f"<td style='font-weight:600;'>{step.removed_count} ({format_ptbr_num(step.removed_pct, 1)}%)</td>"
                f"<td style='color:#94A3B8; font-size:0.8rem;'>{html.escape(step.details)}</td>"
                f"</tr>"
            )
        render_html(
            "<div style='overflow-x:auto;'><table class='pm-table'>"
            "<thead><tr><th>Etapa</th><th>Estado</th><th>Entrada</th><th>Saída</th><th>Removidos</th><th>Detalhes</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div>"
        )

        for warn in qual.warnings:
            st.warning(warn)

        render_html(f"""
        <div class="pm-card-subtle" style="margin-top:0.5rem; border-left: 3px solid #38BDF8;">
            <div style="font-size:0.8rem; color:#E2E8F0;">
                <strong>Aviso de validação:</strong> {html.escape(qual.validation_disclaimer)}
            </div>
        </div>
        """)


def _render_issue5_obb_tab(
    recon_res: ReconstructionResult,
    meas_res: Optional[MeasurementResult],
    proj_res: Optional[BoundingBoxProjectionResult],
) -> None:
    """Renderiza a aba técnica da Bounding Box 3D e dimensões (Issue #5)."""
    st.markdown("#### Bounding Box 3D e Referencial do Plano (Issue #5)")

    if meas_res is None or not meas_res.success or meas_res.bounding_box is None:
        st.info(
            "Bounding Box 3D não calculada para esta captura "
            "(medição bloqueada pela elegibilidade ou geometria degenerada)."
        )
        if meas_res is not None and meas_res.blocking_reasons:
            for r in meas_res.blocking_reasons:
                st.warning(r)
        return

    obb = meas_res.bounding_box
    qual = meas_res.quality
    frame = obb.plane_frame
    ortho = frame.verify_orthonormality()

    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    with c_m1:
        render_html(
            render_metric_card(
                "Orientação na mesa",
                f"{format_ptbr_num(obb.orientation_deg, 1)}°",
                f"mod 90°: {format_ptbr_num(obb.orientation_deg_mod90, 1)}°"
                + (" | base ~quadrada" if obb.is_nearly_square else ""),
            )
        )
    with c_m2:
        dens_str = (
            f"{format_ptbr_num(qual.point_density_per_cm2, 1)} pts/cm²"
            if qual.point_density_per_cm2 is not None
            else "—"
        )
        render_html(
            render_metric_card(
                "Pontos na OBB",
                str(qual.points_used),
                f"densidade base: {dens_str}",
            )
        )
    with c_m3:
        render_html(
            render_metric_card(
                "Ocupação espacial",
                f"{qual.occupied_octants_count}/8 octantes",
                f"lacuna base: {format_ptbr_num((qual.base_gap_m or 0.0) * 1000.0, 1)} mm",
            )
        )
    with c_m4:
        coh_ok = bool(obb.coherence_checks.get("is_coherent", False))
        render_html(
            render_metric_card(
                "Coerência numérica",
                "Aprovada" if coh_ok else "Falhou",
                f"det(R)={ortho['determinant']:.3f} | orto={ortho['max_ortho_error']:.1e}",
            )
        )

    st.markdown("##### Projeção 2D sobre o Plano de Apoio (Fecho Convexo e Retângulo Mínimo)")
    if not recon_res.object_cloud_filtered.is_empty:
        fig_2d = create_plane_projection_plotly_figure(
            cloud=recon_res.object_cloud_filtered,
            obb=obb,
        )
        st.plotly_chart(fig_2d, width="stretch", key="exp_plane_proj_2d")

    col_ref, col_axes = st.columns(2)
    with col_ref:
        st.markdown("##### Referencial Local Alinhado ao Plano `(O; u, v, n)`")
        st.code(
            f"O (no plano, m): ({frame.origin[0]:+.4f}, {frame.origin[1]:+.4f}, {frame.origin[2]:+.4f})\n"
            f"u (tangente):    ({frame.u_axis[0]:+.4f}, {frame.u_axis[1]:+.4f}, {frame.u_axis[2]:+.4f})\n"
            f"v (tangente):    ({frame.v_axis[0]:+.4f}, {frame.v_axis[1]:+.4f}, {frame.v_axis[2]:+.4f})\n"
            f"n (normal obj.): ({frame.n_axis[0]:+.4f}, {frame.n_axis[1]:+.4f}, {frame.n_axis[2]:+.4f})\n"
            f"d (m): {frame.plane_d:+.4f} | |n·O+d| = {ortho['origin_plane_residual_m']:.2e} m",
            language="text",
        )
    with col_axes:
        st.markdown("##### Eixos Ortonormais da Bounding Box 3D")
        st.code(
            f"axis_L (Comprimento): ({obb.axis_length[0]:+.4f}, {obb.axis_length[1]:+.4f}, {obb.axis_length[2]:+.4f})\n"
            f"axis_W (Largura):     ({obb.axis_width[0]:+.4f}, {obb.axis_width[1]:+.4f}, {obb.axis_width[2]:+.4f})\n"
            f"axis_H (Altura):      ({obb.axis_height[0]:+.4f}, {obb.axis_height[1]:+.4f}, {obb.axis_height[2]:+.4f})\n"
            f"Centro 3D (m):        ({obb.center_3d_m[0]:+.4f}, {obb.center_3d_m[1]:+.4f}, {obb.center_3d_m[2]:+.4f})\n"
            f"Base 3D (m):          ({obb.base_center_3d_m[0]:+.4f}, {obb.base_center_3d_m[1]:+.4f}, {obb.base_center_3d_m[2]:+.4f})",
            language="text",
        )

    st.markdown("##### Vértices 3D (m) e Projeção 2D")
    v_rows = []
    for i in range(8):
        vx, vy, vz = obb.vertices_3d_m[i]
        face_lbl = "Base (h=0)" if i < 4 else "Topo (h=H)"
        if proj_res is not None and proj_res.vertices_valid[i]:
            uv_txt = f"({proj_res.vertices_2d[i, 0]:.1f}, {proj_res.vertices_2d[i, 1]:.1f}) px"
            in_txt = "Sim" if proj_res.vertices_in_frame[i] else "Fora do quadro"
        else:
            uv_txt = "Inválido"
            in_txt = "Não"
        v_rows.append(
            f"<tr><td>V{i}</td><td>{face_lbl}</td>"
            f"<td>{vx:+.4f}</td><td>{vy:+.4f}</td><td>{vz:+.4f}</td>"
            f"<td>{uv_txt}</td><td>{in_txt}</td></tr>"
        )
    render_html(
        "<div style='overflow-x:auto;'><table class='pm-table'>"
        "<thead><tr><th>Vértice</th><th>Plano</th><th>X (m)</th><th>Y (m)</th><th>Z (m)</th><th>Projeção 2D</th><th>No quadro</th></tr></thead>"
        f"<tbody>{''.join(v_rows)}</tbody></table></div>"
    )
    if proj_res is not None:
        proj_kind = (
            f"polilinhas ({proj_res.edge_samples} amostras/aresta)"
            if proj_res.uses_curved_polylines
            else "segmentos retos (P1)"
        )
        st.caption(
            f"Projeção ({proj_res.target_space}, {proj_kind}): {proj_res.valid_vertex_count}/8 vértices válidos | "
            f"{proj_res.in_frame_vertex_count}/8 no quadro | {proj_res.drawn_edge_count}/12 arestas desenhadas "
            f"({proj_res.clipped_edge_count} recortadas, {proj_res.invalid_edge_count} inválidas)."
        )

    st.markdown("##### Indicadores de Qualidade Dimensional e Prontidão para Recomendação")
    readiness = meas_res.recommendation_readiness
    if readiness is not None:
        st.caption(
            f"Status estruturado: `{readiness.status.value}` | "
            f"Recomendação automática permitida: `{'Sim' if readiness.automatic_recommendation_allowed else 'Não'}` | "
            f"Ação sugerida (Issue #7): `{readiness.suggested_operator_action}`"
        )
        if readiness.review_reasons:
            st.warning("Indícios para revisão: " + " ; ".join(readiness.review_reasons))
        st.caption(readiness.limitations_note)

    iq1, iq2, iq3 = st.columns(3)
    with iq1:
        st.caption(
            f"Altura assinada min/máx: {_fmt_pt_opt((qual.min_observed_height_m or 0.0) * 1000.0, 1, ' mm')} / "
            f"{_fmt_pt_opt((qual.max_observed_height_m or 0.0) * 1000.0, 1, ' mm')}"
        )
    with iq2:
        st.caption(
            f"Pontos abaixo do plano: {qual.below_plane_count} ({format_ptbr_num(qual.below_plane_pct, 1)}%)"
        )
    with iq3:
        trunc = qual.boundary_truncation or {}
        trunc_txt = (
            ", ".join(trunc.get("edges_touched", []))
            if (trunc.get("touches_image_border") or trunc.get("touches_roi_border"))
            else "sem contato com borda/ROI"
        )
        st.caption(
            f"Cobertura Z: {_fmt_pt_opt(qual.object_depth_coverage_pct, 1, '%')} | Borda/ROI: {trunc_txt}"
        )

    if qual.near_extremity_ratios:
        ext_txt = " | ".join(f"{k}: {v * 100.0:.1f}%" for k, v in qual.near_extremity_ratios.items())
        st.caption(f"Fração de pontos próxima às extremidades da OBB: {ext_txt}")

    if qual.robust_comparison is not None:
        rc = qual.robust_comparison
        st.markdown(
            f"##### Comparação Diagnóstica: Extensão Observada vs Percentis (P{rc.lower_percentile:.0f}–P{rc.upper_percentile:.0f})"
        )
        names = ("Comprimento", "Largura", "Altura")
        r_rows = []
        for idx, ax_name in enumerate(names):
            r_rows.append(
                f"<tr><td style='font-weight:600;'>{ax_name}</td>"
                f"<td>{format_ptbr_num(rc.observed_dimensions_cm[idx], 2)} cm</td>"
                f"<td>{format_ptbr_num(rc.robust_dimensions_cm[idx], 2)} cm</td>"
                f"<td>{format_ptbr_num(rc.abs_diff_mm[idx], 2)} mm</td>"
                f"<td>{format_ptbr_num(rc.rel_diff_pct[idx], 1)}%</td></tr>"
            )
        render_html(
            "<div style='overflow-x:auto;'><table class='pm-table'>"
            "<thead><tr><th>Eixo</th><th>Observado (oficial)</th><th>Robusto (diagnóstico)</th><th>Δ (mm)</th><th>Δ (%)</th></tr></thead>"
            f"<tbody>{''.join(r_rows)}</tbody></table></div>"
        )
        st.caption(rc.note)

    for warn in meas_res.warnings:
        st.warning(warn)

    st.caption(qual.note_unobserved_faces)


# ============================================================================
# Expansor Técnico de Visão Computacional (Issues #3, #4 e #5)
# ============================================================================


def _render_cv_pipeline_expander(captured_pair: Optional[StereoPair], pair_label: str) -> Dict[str, Any]:
    """Renderiza o expansor técnico e retorna os resultados consolidados para os painéis superiores."""
    out: Dict[str, Any] = {
        "rect_res": None,
        "recon_res": None,
        "meas_res": None,
        "proj_res": None,
        "left_annotated_bgr": None,
        "right_display_bgr": None,
        "display_space_label": "Retificada",
        "error_msg": None,
        "max_display_pts": 15000,
    }
    with st.expander("Processamento de visão computacional", expanded=captured_pair is not None):
        render_html("""
        <div style="font-size:0.82rem; color:#94A3B8; margin-bottom:0.85rem;">
            Pipeline estéreo clássico (Issues #3, #4 e #5): Retificação epipolar → StereoSGBM → Profundidade métrica (Z) →
            Segmentação 2D → Plano de apoio → Nuvem 3D filtrada → Bounding Box 3D alinhada ao plano → Recomendação de embalagens.
        </div>
        """)

        if captured_pair is None:
            col_t1, col_t2, col_t3 = st.columns(3)
            with col_t1:
                render_html(render_camera_viewport_placeholder("Imagens Retificadas", "Carregue um par local ou capture", kind="rectified"))
            with col_t2:
                render_html(render_camera_viewport_placeholder("Mapa de Disparidade", "Aguardando par estéreo", kind="disparity"))
            with col_t3:
                render_html(render_camera_viewport_placeholder("Mapa de Profundidade (Z)", "Aguardando triangulação Q", kind="pointcloud"))
            return out

        render_html("""
        <div class="pm-card-subtle" style="margin-bottom: 0.75rem; border-left: 3px solid #F59E0B;">
            <div style="font-size: 0.8rem; color: #E2E8F0; line-height: 1.4;">
                <strong>Aviso de compatibilidade geométrica:</strong> Os mapas de retificação, disparidade e profundidade
                dependem da compatibilidade entre a montagem física das câmeras no momento da captura e a calibração selecionada.
                Caso as câmeras tenham sido movidas entre sessões, haverá desalinhamento epipolar vertical e perda de correspondência.
            </div>
        </div>
        """)

        calib_files = _list_available_calibration_files()
        if not calib_files:
            msg = "Nenhum arquivo de calibração (.npz) encontrado em data/calibration/."
            st.warning(msg)
            out["error_msg"] = msg
            return out

        col_cal, col_alpha, col_zd = st.columns([2.2, 1.3, 1.3])
        with col_cal:
            calib_options = [p.name for p in calib_files]
            selected_calib_name = st.selectbox(
                "Calibração estéreo (.npz):",
                options=calib_options,
                index=0,
                key="cv_calib_file",
            )
            selected_calib_path = CALIBRATION_DIR / selected_calib_name

        with col_alpha:
            alpha_mode = st.selectbox(
                "Parâmetro alpha (retificação):",
                options=["1.0 (preserva campo útil)", "0.5 (intermediário)", "0.0 (recorte válido)", "-1.0 (automático OpenCV)"],
                index=0,
                key="cv_rect_alpha_mode",
            )
            alpha_val = float(alpha_mode.split(" ")[0])

        with col_zd:
            zero_disp = st.checkbox(
                "CALIB_ZERO_DISPARITY",
                value=True,
                help="Iguala os centros principais horizontais (cx1 = cx2), tornando válida Z = fB/d.",
                key="cv_rect_zero_disp",
            )

        with st.expander("Configurações avançadas (Retificação, SGBM e Profundidade)", expanded=False):
            c_adv1, c_adv2, c_adv3, c_adv4 = st.columns(4)
            with c_adv1:
                line_step = st.slider("Espaço linhas epipolares (px):", 20, 100, 40, 10, key="cv_line_step")
                min_depth_m = st.number_input("Profundidade mín. Z (m):", 0.05, 1.50, 0.15, 0.05, key="cv_min_z")
                max_depth_m = st.number_input("Profundidade máx. Z (m):", 0.30, 5.00, 2.00, 0.10, key="cv_max_z")
                use_auto_disp = st.checkbox(
                    "Faixa SGBM pela geometria",
                    value=True,
                    help="Calcula minDisparity e numDisparities a partir de f_rect, baseline e limites de profundidade.",
                    key="cv_auto_disp",
                )

            with c_adv2:
                range_min_z = st.number_input("Z mín. busca SGBM (m):", 0.10, 1.50, 0.25, 0.05, disabled=not use_auto_disp, key="cv_rng_min_z")
                range_max_z = st.number_input("Z máx. busca SGBM (m):", 0.30, 5.00, 1.50, 0.10, disabled=not use_auto_disp, key="cv_rng_max_z")
                manual_min_disp = st.number_input("minDisparity manual:", -640, 640, 80, 16, disabled=use_auto_disp, key="cv_min_disp")
                manual_num_disp = st.number_input("numDisparities manual:", 16, 640, 448, 16, disabled=use_auto_disp, key="cv_num_disp")

            with c_adv3:
                block_size = st.select_slider("blockSize (ímpar):", options=[3, 5, 7, 9, 11, 13, 15], value=7, key="cv_bs")
                sgbm_mode = st.selectbox("Modo SGBM:", options=list(SGBM_MODES.keys()), index=list(SGBM_MODES.keys()).index("SGBM_3WAY"), key="cv_mode")
                uniqueness_ratio = st.slider("uniquenessRatio:", 0, 30, 10, 1, key="cv_uniq")
                disp12_max_diff = st.number_input("disp12MaxDiff:", -1, 50, 2, 1, key="cv_d12")

            with c_adv4:
                speckle_window = st.number_input("speckleWindowSize:", 0, 500, 100, 10, key="cv_spk_win")
                speckle_range = st.number_input("speckleRange:", 0, 32, 2, 1, key="cv_spk_rng")
                pre_filter_cap = st.slider("preFilterCap:", 1, 63, 31, 1, key="cv_prefilt")
                use_gray = st.checkbox("Entrada em escala de cinza", value=False, key="cv_gray")
                use_conservative_masks = st.checkbox(
                    "Máscaras conservadoras (borda SGBM)",
                    value=True,
                    help="Erode as regiões válidas por (blockSize // 2) + 1 px para evitar contaminação na borda da retificação.",
                    key="cv_cons_masks",
                )
                compute_lrc = st.checkbox("Avaliar LRC (flip L↔R)", value=True, key="cv_lrc_chk")
                apply_lrc_filter = st.checkbox("Filtrar pixels reprovados no LRC", value=False, disabled=not compute_lrc, key="cv_lrc_flt")
                lrc_thresh = st.number_input("Limiar LRC (px):", 0.5, 5.0, 1.5, 0.25, disabled=not compute_lrc, key="cv_lrc_thr")

            auto_penalties = st.checkbox("Usar penalidades P1/P2 padrão (8·C·bs² / 32·C·bs²)", value=True, key="cv_auto_p")
            p1_manual: Optional[int] = None
            p2_manual: Optional[int] = None
            if not auto_penalties:
                cp1, cp2 = st.columns(2)
                with cp1:
                    p1_manual = int(st.number_input("P1:", min_value=0, max_value=50000, value=1176, step=50, key="cv_p1"))
                with cp2:
                    p2_manual = int(st.number_input("P2 (> P1):", min_value=1, max_value=200000, value=4704, step=100, key="cv_p2"))

        # Validação explícita dos limites de profundidade (sem correção silenciosa)
        if not (np.isfinite(min_depth_m) and np.isfinite(max_depth_m)) or float(min_depth_m) <= 0.0 or float(min_depth_m) >= float(max_depth_m):
            msg = (
                f"Limites físicos de profundidade Z inconsistentes: "
                f"mínimo ({min_depth_m:.2f} m) deve ser > 0 e estritamente menor que o máximo ({max_depth_m:.2f} m)."
            )
            st.error(msg)
            out["error_msg"] = msg
            return out

        if use_auto_disp and (
            not (np.isfinite(range_min_z) and np.isfinite(range_max_z))
            or float(range_min_z) <= 0.0
            or float(range_min_z) >= float(range_max_z)
        ):
            msg = (
                f"Limites de profundidade para busca SGBM inconsistentes: "
                f"Z mín. ({range_min_z:.2f} m) deve ser > 0 e estritamente menor que Z máx. ({range_max_z:.2f} m)."
            )
            st.error(msg)
            out["error_msg"] = msg
            return out

        # Controles da Issue #4 (Sessão, Segmentação, Plano de Apoio e Filtragem 3D)
        img_h, img_w = captured_pair.left.shape[:2]
        (
            recon_cfg,
            bg_pair,
            bg_setup_id,
            bg_calib_fp,
            chessboard_pair,
            save_plane_clicked,
            active_setup_id,
            max_display_pts,
        ) = _render_issue4_controls(
            img_width=img_w,
            img_height=img_h,
        )
        out["max_display_pts"] = max_display_pts

        # Controles da Issue #5 (Projeção da OBB e comparação robusta)
        st.markdown("#### Bounding Box 3D e Projeção (Issue #5)")
        c_o5_1, c_o5_2, c_o5_3, c_o5_4 = st.columns([2.0, 1.2, 1.0, 1.0])
        with c_o5_1:
            proj_space_label = st.selectbox(
                "Projeção da Bounding Box 3D:",
                options=["Imagem esquerda retificada (P1)", "Imagem esquerda original (R1ᵀ + K, D)"],
                index=0,
                key="meas_proj_space",
            )
            use_original_proj = proj_space_label.startswith("Imagem esquerda original")
            orig_edge_samples = st.slider(
                "Amostras/aresta (polilinha original):",
                min_value=16,
                max_value=32,
                value=24,
                step=4,
                disabled=not use_original_proj,
                key="meas_orig_edge_samples",
            )
        out["display_space_label"] = "Original" if use_original_proj else "Retificada"
        with c_o5_2:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            show_obb_labels = st.checkbox("Exibir rótulos C/L/A", value=True, key="meas_show_labels")
        with c_o5_3:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            compute_robust = st.checkbox("Comparar percentis", value=True, key="meas_compute_robust")
        with c_o5_4:
            p_low = st.number_input("P inf. (%):", 0.0, 20.0, 2.0, 0.5, disabled=not compute_robust, key="meas_p_low")
            p_high = st.number_input("P sup. (%):", 80.0, 100.0, 98.0, 0.5, disabled=not compute_robust, key="meas_p_high")

        # Execução do pipeline com cache de mapas em session_state
        if "stereo_rectifier" not in st.session_state or st.session_state["stereo_rectifier"] is None:
            st.session_state["stereo_rectifier"] = StereoRectifier()
        rectifier: StereoRectifier = st.session_state["stereo_rectifier"]

        try:
            calib = StereoCalibrationResult.load(selected_calib_path)
            rect_cfg = RectificationConfig(alpha=alpha_val, zero_disparity=zero_disp)
            rect_res: RectificationResult = rectifier.rectify_stereo_pair(captured_pair, calib, config=rect_cfg)
            maps = rect_res.maps
            out["rect_res"] = rect_res
            out["right_display_bgr"] = (
                captured_pair.right if use_original_proj else rect_res.right_rectified
            )

            if use_auto_disp:
                range_est = estimate_disparity_range(
                    maps,
                    min_depth_m=float(range_min_z),
                    max_depth_m=float(range_max_z),
                    max_num_disparities=512,
                )
                eff_min_disp = range_est.min_disparity
                eff_num_disp = range_est.num_disparities
            else:
                range_est = None
                eff_min_disp = int(manual_min_disp)
                eff_num_disp = int(manual_num_disp)

            sgbm_cfg = SGBMConfig(
                min_disparity=eff_min_disp,
                num_disparities=eff_num_disp,
                block_size=int(block_size),
                p1=p1_manual,
                p2=p2_manual,
                disp12_max_diff=int(disp12_max_diff),
                uniqueness_ratio=int(uniqueness_ratio),
                speckle_window_size=int(speckle_window),
                speckle_range=int(speckle_range),
                pre_filter_cap=int(pre_filter_cap),
                mode=sgbm_mode,
                use_grayscale=bool(use_gray),
                use_conservative_masks=bool(use_conservative_masks),
                compute_lrc=bool(compute_lrc),
                apply_lrc_filter=bool(apply_lrc_filter and compute_lrc),
                lrc_max_diff_px=float(lrc_thresh),
            )
            disp_res: DisparityResult = compute_disparity(
                rect_res.left_rectified,
                rect_res.right_rectified,
                config=sgbm_cfg,
                valid_mask_left=rect_res.valid_mask_left,
                valid_mask_right=rect_res.valid_mask_right,
            )

            depth_cfg = DepthConfig(
                min_depth_m=float(min_depth_m),
                max_depth_m=float(max_depth_m),
            )
            depth_res: DepthResult = estimate_depth(disp_res, maps, config=depth_cfg)

            board_align = evaluate_pair_chessboard_alignment(
                captured_pair.left,
                captured_pair.right,
                calib,
                maps,
                pair_id=pair_label,
            )
        except Exception as exc:
            msg = f"Falha no processamento estéreo: {exc}"
            st.error(msg)
            out["error_msg"] = msg
            return out

        # Execução do pipeline da Issue #4 + Issue #5
        recon_res: Optional[ReconstructionResult] = None
        meas_res: Optional[MeasurementResult] = None
        proj_res: Optional[BoundingBoxProjectionResult] = None
        recon_error_msg: Optional[str] = None
        try:
            recon_cfg.bounds = PointCloudBounds(
                z_min_m=float(min_depth_m),
                z_max_m=float(max_depth_m),
            )
            bg_rect_res: Optional[RectificationResult] = None
            bg_depth_res: Optional[DepthResult] = None
            if bg_pair is not None:
                bg_rect_res = rectifier.rectify_stereo_pair(bg_pair, calib, config=rect_cfg)
                if recon_cfg.plane_method == "ransac":
                    bg_disp_res = compute_disparity(
                        bg_rect_res.left_rectified,
                        bg_rect_res.right_rectified,
                        config=sgbm_cfg,
                        valid_mask_left=bg_rect_res.valid_mask_left,
                        valid_mask_right=bg_rect_res.valid_mask_right,
                    )
                    bg_depth_res = estimate_depth(bg_disp_res, bg_rect_res.maps, config=depth_cfg)

            known_incompat: List[str] = []
            if board_align is not None and board_align.median_abs_dy_px > 3.0:
                known_incompat.append(
                    f"Desalinhamento epipolar elevado no par atual (mediana |yL-yR|={board_align.median_abs_dy_px:.2f} px > 3,0 px)."
                )

            recon_res = run_reconstruction_pipeline(
                rect_result=rect_res,
                depth_result=depth_res,
                config=recon_cfg,
                calibration=calib,
                background_rect_result=bg_rect_res,
                background_depth_result=bg_depth_res,
                chessboard_pair=chessboard_pair,
                saved_plane_path=PLANE_REFERENCE_DEFAULT_PATH,
                expected_setup_id=active_setup_id or None,
                current_setup_id=active_setup_id or None,
                background_setup_id=bg_setup_id,
                background_calibration_fingerprint=bg_calib_fp,
                known_incompatibilities=known_incompat,
                require_physical_table_reference=True,
            )

            if save_plane_clicked:
                if recon_res.plane_result.success and recon_res.plane_result.method == "chessboard":
                    if not recon_cfg.chessboard_plane.confirmed_resting_on_table:
                        st.error("Confirme explicitamente que o tabuleiro estava apoiado sobre a mesa antes de salvar.")
                    elif not active_setup_id:
                        st.error("Informe o identificador de sessão (setup_id) antes de salvar a referência.")
                    else:
                        ref = create_plane_reference(
                            recon_res.plane_result,
                            calibration=calib,
                            maps=maps,
                            setup_id=active_setup_id,
                            source_pair_id=str(st.session_state.get("rec_cb_pair_id", "chessboard")),
                            confirmed_resting_on_table=True,
                            reference_usage=PLANE_REFERENCE_USAGE_PHYSICAL,
                        )
                        saved_path = save_plane_reference(ref, PLANE_REFERENCE_DEFAULT_PATH)
                        st.success(f"Referência física do plano salva em `{saved_path}` (sessão `{active_setup_id}`).")
                else:
                    st.error(
                        recon_res.plane_result.failure_reason
                        or "Não foi possível salvar: estimação do plano pelo tabuleiro falhou."
                    )

            meas_cfg = MeasurementConfig(
                compute_robust_comparison=bool(compute_robust),
                robust_lower_percentile=float(p_low),
                robust_upper_percentile=float(p_high),
            )
            pkg_params = PackagingParams(
                margin_per_face_cm=float(st.session_state.get("margin_per_face", DEFAULT_MARGIN_PER_FACE)),
                wall_thickness_cm=float(st.session_state.get("wall_thickness", DEFAULT_WALL_THICKNESS)),
                min_occupancy_threshold_pct=float(
                    st.session_state.get("min_occupancy_threshold", DEFAULT_MIN_OCCUPANCY_THRESHOLD)
                ),
            )
            meas_res = measure_object_from_reconstruction(
                reconstruction=recon_res,
                measurement_config=meas_cfg,
                packaging_params=pkg_params,
                run_recommendation=True,
                is_synthetic=False,
                is_offline_diagnostic=True,
            )

            if meas_res.success and meas_res.bounding_box is not None:
                if use_original_proj:
                    proj_res = project_bounding_box_to_original_left(
                        obb=meas_res.bounding_box,
                        R1=maps.R1,
                        K_left=calib.left_camera.camera_matrix,
                        D_left=calib.left_camera.dist_coeffs,
                        image_size=maps.image_size,
                        edge_samples=int(orig_edge_samples),
                    )
                    base_left = captured_pair.left
                else:
                    proj_res = project_bounding_box_to_rectified_left(
                        obb=meas_res.bounding_box,
                        P1=maps.P1,
                        image_size=maps.image_size,
                    )
                    base_left = rect_res.left_rectified

                out["left_annotated_bgr"] = render_bounding_box_projection(
                    image_bgr=base_left,
                    obb=meas_res.bounding_box,
                    projection=proj_res,
                    show_labels=bool(show_obb_labels),
                    tag_text="OBB 3D (Nao validado fisicamente)",
                )

            out["recon_res"] = recon_res
            out["meas_res"] = meas_res
            out["proj_res"] = proj_res
        except Exception as exc:
            recon_error_msg = f"Falha na reconstrução/medição 3D: {exc}"
            out["error_msg"] = recon_error_msg

        if range_est is not None and range_est.clipped_to_max_range and range_est.clipping_warning:
            st.warning(range_est.clipping_warning)

        if board_align is not None and board_align.median_abs_dy_px > 3.0:
            st.warning(
                f"Desalinhamento epipolar elevado detectado no tabuleiro deste par "
                f"(mediana |y_left - y_right| = {format_ptbr_num(board_align.median_abs_dy_px, 2)} px). "
                "Isso indica provável movimentação física das câmeras entre a sessão desta captura e a calibração carregada."
            )

        sub_orig, sub_epi, sub_disp, sub_depth, sub_seg, sub_cloud, sub_obb, sub_qual, sub_diag = st.tabs([
            "Originais e Retificadas",
            "Alinhamento Epipolar",
            "Mapa de Disparidade",
            "Mapa de Profundidade (Z)",
            "Segmentação do Objeto",
            "Nuvem 3D e Plano",
            "Bounding Box 3D (Issue #5)",
            "Qualidade da Reconstrução",
            "Métricas de Diagnóstico",
        ])

        with sub_orig:
            st.caption(f"Par ativo: {pair_label} | Mapas em cache: {'Sim (reutilizados)' if rect_res.was_cached else 'Não (recalculados)'}")
            c_o1, c_o2 = st.columns(2)
            with c_o1:
                st.image(cv2.cvtColor(captured_pair.left, cv2.COLOR_BGR2RGB), caption="Original — Esquerda", width="stretch")
                st.image(cv2.cvtColor(rect_res.left_rectified, cv2.COLOR_BGR2RGB), caption=f"Retificada — Esquerda (área válida: {format_ptbr_num(maps.valid_area_left_pct, 1)}%)", width="stretch")
            with c_o2:
                st.image(cv2.cvtColor(captured_pair.right, cv2.COLOR_BGR2RGB), caption="Original — Direita", width="stretch")
                st.image(cv2.cvtColor(rect_res.right_rectified, cv2.COLOR_BGR2RGB), caption=f"Retificada — Direita (área válida: {format_ptbr_num(maps.valid_area_right_pct, 1)}%)", width="stretch")

        with sub_epi:
            epi_vis = create_epipolar_comparison_image(
                rect_res.left_rectified,
                rect_res.right_rectified,
                line_step_px=int(line_step),
                draw_roi=True,
                roi_left=maps.roi_left,
                roi_right=maps.roi_right,
            )
            st.image(cv2.cvtColor(epi_vis, cv2.COLOR_BGR2RGB), caption="Comparação lado a lado com linhas horizontais epipolares e ROIs válidas", width="stretch")
            if board_align is not None:
                ea1, ea2, ea3, ea4 = st.columns(4)
                with ea1:
                    render_html(render_metric_card("Média |yL - yR|", f"{format_ptbr_num(board_align.mean_abs_dy_px, 3)} px", "cantos do tabuleiro"))
                with ea2:
                    render_html(render_metric_card("Mediana |yL - yR|", f"{format_ptbr_num(board_align.median_abs_dy_px, 3)} px", f"{board_align.corners_in_frame_both}/{board_align.total_corners} no quadro"))
                with ea3:
                    render_html(render_metric_card("P95 |yL - yR|", f"{format_ptbr_num(board_align.p95_abs_dy_px, 3)} px", "95º percentil"))
                with ea4:
                    render_html(render_metric_card("Máximo |yL - yR|", f"{format_ptbr_num(board_align.max_abs_dy_px, 3)} px", "pior canto"))
            else:
                st.info("Tabuleiro 9×6 não detectado neste par; inspeção visual disponível pelas linhas horizontais acima.")

        with sub_disp:
            disp_vis = render_disparity_visualization(disp_res.disparity_px, disp_res.valid_mask)
            st.image(cv2.cvtColor(disp_vis, cv2.COLOR_BGR2RGB), caption="Mapa de disparidade StereoSGBM (escala em pixels; cinza escuro = sem correspondência)", width="stretch")
            ds = disp_res.stats_full
            ds_search = disp_res.stats_searchable
            disp_sub = (
                f"{format_ptbr_num(ds_search.valid_pct_reference, 1)}% da região pesquisável"
                if ds_search is not None
                else f"{format_ptbr_num(ds.valid_pct_reference, 1)}% da área retificada"
            )
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                render_html(render_metric_card("Disparidades válidas", f"{format_ptbr_num(ds.valid_pct_total, 1)}%", disp_sub))
            with d2:
                render_html(render_metric_card("Mediana (d)", _fmt_pt_opt(ds.median_px, 1, " px"), f"média: {_fmt_pt_opt(ds.mean_px, 1, ' px')}"))
            with d3:
                render_html(render_metric_card("Faixa P05–P95", f"{_fmt_pt_opt(ds.p05_px, 1)} – {_fmt_pt_opt(ds.p95_px, 1)} px", f"busca: [{sgbm_cfg.min_disparity}, {sgbm_cfg.min_disparity + sgbm_cfg.num_disparities})"))
            with d4:
                if disp_res.lrc_result is not None:
                    lrc = disp_res.lrc_result
                    render_html(render_metric_card("Consistência LRC", f"{format_ptbr_num(lrc.consistent_ratio_pct, 1)}%", f"med |Δd|: {_fmt_pt_opt(lrc.median_abs_diff_px, 2, ' px')}"))
                else:
                    render_html(render_metric_card("Consistência LRC", "Desativada", "habilite nas opções avançadas"))

        with sub_depth:
            depth_vis = render_depth_visualization(
                depth_res.depth_z_m,
                depth_res.valid_mask,
                min_depth_m=depth_cfg.min_depth_m,
                max_depth_m=depth_cfg.max_depth_m,
            )
            st.image(cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB), caption="Mapa de profundidade métrica Z via matriz Q (unidades em metros; cinza escuro = inválido/NaN)", width="stretch")
            zs = depth_res.stats_full
            zs_search = depth_res.stats_searchable
            z_sub = (
                f"{format_ptbr_num(zs_search.valid_pct_reference, 1)}% da região pesquisável"
                if zs_search is not None
                else f"{format_ptbr_num(zs.valid_pct_reference, 1)}% da área retificada"
            )
            z1, z2, z3, z4 = st.columns(4)
            with z1:
                render_html(render_metric_card("Profundidade válida", f"{format_ptbr_num(zs.valid_pct_total, 1)}%", z_sub))
            with z2:
                render_html(render_metric_card("Mediana Z", _fmt_pt_opt(zs.median_m, 3, " m"), f"dist. euclidiana med: {_fmt_pt_opt(zs.euclidean_median_m, 3, ' m')}"))
            with z3:
                render_html(render_metric_card("Faixa P05–P95 (Z)", f"{_fmt_pt_opt(zs.p05_m, 3)} – {_fmt_pt_opt(zs.p95_m, 3)} m", f"limites: [{format_ptbr_num(depth_cfg.min_depth_m, 2)}; {format_ptbr_num(depth_cfg.max_depth_m, 2)}] m"))
            with z4:
                render_html(render_metric_card("Mín / Máx Z", f"{_fmt_pt_opt(zs.min_m, 3)} / {_fmt_pt_opt(zs.max_m, 3)} m", "referencial retificado esquerdo"))

            st.caption(
                f"Equação projetiva ativa: `{depth_res.formula_metadata.formula_description}`. "
                "Nota: Z é a coordenada ao longo do eixo óptico retificado, distinta da distância euclidiana radial r = √(X²+Y²+Z²)."
            )

        _render_issue4_tabs(
            sub_seg=sub_seg,
            sub_cloud=sub_cloud,
            sub_obb=sub_obb,
            sub_qual=sub_qual,
            rect_res=rect_res,
            recon_res=recon_res,
            meas_res=meas_res,
            proj_res=proj_res,
            recon_error_msg=recon_error_msg,
            max_display_points=max_display_pts,
        )

        with sub_diag:
            st.markdown("#### Parâmetros Geométricos e Desempenho")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_html(render_metric_card("Foco retificado", f"{format_ptbr_num(maps.focal_length_px, 1)} px", f"baseline: {format_ptbr_num(maps.baseline_rect_m * 100.0, 2)} cm"))
            with m2:
                render_html(
                    render_metric_card(
                        "Região pesquisável SGBM",
                        f"{_fmt_pt_opt(disp_res.searchable_area_pct, 1, '%')}",
                        f"margem borda: {disp_res.border_margin_px} px | Δcx: {format_ptbr_num(maps.principal_point_delta_x, 1)} px",
                    )
                )
            with m3:
                render_html(
                    render_metric_card(
                        "Sobrep. mesma coord. (d=0)",
                        f"{format_ptbr_num(maps.valid_overlap_mask_pct, 1)}%",
                        f"common ROI: {format_ptbr_num(maps.common_roi_area_pct, 1)}% | linhas: {format_ptbr_num(maps.epipolar_row_overlap_pct, 1)}%",
                    )
                )
            with m4:
                total_ms = rect_res.remap_time_ms + disp_res.compute_time_ms + disp_res.lrc_time_ms + depth_res.compute_time_ms
                render_html(render_metric_card("Tempo pipeline", f"{format_ptbr_num(total_ms, 1)} ms", f"SGBM: {format_ptbr_num(disp_res.compute_time_ms, 1)} ms"))

            st.markdown("#### Configuração Efetiva e Matriz Q")
            col_q, col_cfg = st.columns(2)
            with col_q:
                st.code(np.array2string(maps.Q, precision=4, suppress_small=True), language="text")
            with col_cfg:
                cfg_lines = [
                    f"Calibração: {selected_calib_name} (RMS estéreo={calib.stereo_rms:.3f} px, epi={calib.mean_epipolar_error:.3f} px)",
                    f"Retificação: alpha={maps.alpha:.2f}, CALIB_ZERO_DISPARITY={maps.zero_disparity}, cache={'sim' if rect_res.was_cached else 'não'}",
                    f"SGBM: mode={disp_res.resolved_mode_name}, minD={sgbm_cfg.min_disparity}, numD={sgbm_cfg.num_disparities}, bs={sgbm_cfg.block_size}",
                    f"Penalidades: P1={disp_res.resolved_p1}, P2={disp_res.resolved_p2}, uniq={sgbm_cfg.uniqueness_ratio}, disp12MaxDiff={sgbm_cfg.disp12_max_diff}",
                    f"Rejeições Z: não-finitos={depth_res.rejected_non_finite_count}, não-físicos={depth_res.rejected_non_physical_count}",
                ]
                if range_est is not None:
                    cfg_lines.append(
                        f"Estimativa faixa Z [{range_est.min_depth_m:.2f}; {range_est.max_depth_m:.2f}]m -> d=[{range_est.raw_d_min_px:.1f}; {range_est.raw_d_max_px:.1f}] px"
                    )
                st.code("\n".join(cfg_lines), language="text")

    return out


# ============================================================================
# Página Principal
# ============================================================================


def render_measure_page() -> None:
    """Renderiza a interface da página principal de medição."""
    inject_global_styles()
    render_sidebar_hardware_and_params(show_advanced=True)

    render_header(
        title="Medição tridimensional",
        subtitle="Aquisição de pares estéreo e recomendação dimensional de embalagens",
    )

    tab_cam, tab_demo = st.tabs([
        "Aquisição Estéreo",
        "Demonstração Manual",
    ])

    # ------------------------------------------------------------------------
    # ABA 1: Aquisição Estéreo
    # ------------------------------------------------------------------------
    with tab_cam:
        cam_active = (
            st.session_state.get("stereo_camera") is not None
            and st.session_state.get("camera_streaming", False)
        )
        captured_pair: Optional[StereoPair] = st.session_state.get("captured_pair")
        pair_label: str = st.session_state.get("captured_pair_label", "Par capturado")

        # Contêiner superior reservado aos painéis de imagem (preenchido após pipeline)
        top_viewports = st.container()

        # Espaçamento vertical entre os painéis de câmera e os botões
        render_html("<div style='margin-top: 16px;'></div>")

        # Barra de Ações Operacionais
        col_act1, col_act2, col_info = st.columns([1.3, 1.3, 3])
        with col_act1:
            capture_disabled = not cam_active or (captured_pair is not None)
            if st.button("Capturar par estéreo", width="stretch", type="primary", disabled=capture_disabled):
                cam = st.session_state.get("stereo_camera")
                if cam is not None and cam_active:
                    try:
                        pair = cam.read(flush_buffer=True)
                        cam.save_pair(pair=pair, directory="data/captures", prefix="meas")
                        st.session_state["captured_pair"] = pair
                        st.session_state["captured_pair_label"] = "Par capturado"
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Falha na captura: {exc}")

        with col_act2:
            new_meas_disabled = captured_pair is None
            if st.button("Nova captura", width="stretch", disabled=new_meas_disabled):
                st.session_state["captured_pair"] = None
                st.session_state["captured_pair_label"] = "Par capturado"
                st.rerun()

        with col_info:
            if captured_pair is not None:
                render_html(f"""
                <div style="font-size:0.85rem; color:#38BDF8; padding:8px 0;">
                    Par ativo (<code>{html.escape(pair_label)}</code>) processado automaticamente abaixo.
                </div>
                """)
            elif cam_active:
                render_html("""
                <div style="font-size:0.85rem; color:#10B981; padding:8px 0;">
                    Sensores operando em tempo real. Posicione o objeto no campo de visão comum.
                </div>
                """)
            else:
                render_html("""
                <div style="font-size:0.85rem; color:#94A3B8; padding:8px 0;">
                    Dispositivos desconectados. Conecte as câmeras na barra lateral ou carregue um par local abaixo.
                </div>
                """)

        # Seletor offline de pares locais existentes
        with st.container():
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
                if st.button("Carregar par local", width="stretch", disabled=not pair_ids):
                    paths = available_pairs[chosen_pid]
                    img_l = cv2.imread(str(paths["left_path"]))
                    img_r = cv2.imread(str(paths["right_path"]))
                    if img_l is None or img_r is None:
                        st.error(f"Falha ao carregar imagens do par {chosen_pid}.")
                    else:
                        st.session_state["captured_pair"] = StereoPair(left=img_l, right=img_r)
                        st.session_state["captured_pair_label"] = chosen_pid
                        st.rerun()

        # Contêiner superior de resultados (dimensões, recomendação e nuvem 3D)
        top_results = st.container()

        # Espaçamento vertical antes da seção técnica
        render_html("<div style='margin-top: 24px;'></div>")

        # Expansor técnico (executa pipeline completo Issues #3, #4 e #5)
        pipeline_out = _render_cv_pipeline_expander(captured_pair, pair_label)
        rect_res: Optional[RectificationResult] = pipeline_out["rect_res"]
        recon_res: Optional[ReconstructionResult] = pipeline_out["recon_res"]
        meas_res: Optional[MeasurementResult] = pipeline_out["meas_res"]
        left_annotated_bgr: Optional[np.ndarray] = pipeline_out["left_annotated_bgr"]
        right_display_bgr: Optional[np.ndarray] = pipeline_out["right_display_bgr"]
        disp_space: str = pipeline_out["display_space_label"]
        err_msg: Optional[str] = pipeline_out["error_msg"]
        max_disp_pts: int = pipeline_out["max_display_pts"]

        # Preenchimento dos painéis de câmera no topo
        with top_viewports:
            if captured_pair is None:
                render_live_camera_pair()
            else:
                col_l, col_r = st.columns(2)
                if meas_res is not None and meas_res.success and left_annotated_bgr is not None:
                    left_show_bgr = left_annotated_bgr
                    left_status_txt = f"OBB 3D ({disp_space})"
                    left_status_col = "#10B981"
                elif rect_res is not None and disp_space == "Retificada":
                    left_show_bgr = rect_res.left_rectified
                    left_status_txt = f"{pair_label} (Retificada — sem OBB)"
                    left_status_col = "#F59E0B"
                else:
                    left_show_bgr = captured_pair.left
                    left_status_txt = f"{pair_label} (Original — sem OBB)"
                    left_status_col = "#F59E0B"

                if right_display_bgr is not None:
                    right_show_bgr = right_display_bgr
                    right_space_txt = disp_space
                else:
                    right_show_bgr = captured_pair.right
                    right_space_txt = "Original"

                res_l = f"{left_show_bgr.shape[1]} × {left_show_bgr.shape[0]}"
                res_r = f"{right_show_bgr.shape[1]} × {right_show_bgr.shape[0]}"

                with col_l:
                    render_html(f"""
                    <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                        <span style="font-weight:600;">Câmera Esquerda (Referência)</span>
                        <span style="color:{left_status_col}; font-weight:600;">● {html.escape(left_status_txt)} ({res_l})</span>
                    </div>
                    """)
                    st.image(cv2.cvtColor(left_show_bgr, cv2.COLOR_BGR2RGB), width="stretch")

                with col_r:
                    render_html(f"""
                    <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                        <span style="font-weight:600;">Câmera Direita (Auxiliar)</span>
                        <span style="color:#38BDF8; font-weight:600;">● {html.escape(pair_label)} ({right_space_txt}, {res_r})</span>
                    </div>
                    """)
                    st.image(cv2.cvtColor(right_show_bgr, cv2.COLOR_BGR2RGB), width="stretch")

        # Preenchimento dos indicadores dimensionais, recomendação e nuvem 3D no topo
        with top_results:
            render_html("<div style='margin-top: 16px;'></div>")

            if captured_pair is None:
                st.markdown("### Indicadores Dimensionais")
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    render_html(render_metric_card("Comprimento", "—", "aguardando captura estéreo"))
                with c2:
                    render_html(render_metric_card("Largura", "—", "aguardando captura estéreo"))
                with c3:
                    render_html(render_metric_card("Altura", "—", "aguardando captura estéreo"))
                with c4:
                    render_html(render_metric_card("Volume Delimitador", "—", "caixa delimitadora 3D"))
            elif err_msg is not None:
                st.error(err_msg)
                st.markdown("### Indicadores Dimensionais")
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    render_html(render_metric_card("Comprimento", "—", "erro no processamento"))
                with c2:
                    render_html(render_metric_card("Largura", "—", "erro no processamento"))
                with c3:
                    render_html(render_metric_card("Altura", "—", "erro no processamento"))
                with c4:
                    render_html(render_metric_card("Volume Delimitador", "—", "erro no processamento"))
            elif meas_res is None or not meas_res.success or meas_res.bounding_box is None:
                reasons = meas_res.blocking_reasons if meas_res is not None else ["Resultado de medição indisponível."]
                reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
                render_html(f"""
                <div class="pm-card" style="border-left: 4px solid #EF4444; margin-bottom: 1rem;">
                    <div style="font-weight: 700; color: #F87171; font-size: 0.95rem;">
                        Medição automática e recomendação bloqueadas
                    </div>
                    <div style="color: #CBD5E1; font-size: 0.82rem; margin-top: 0.25rem;">
                        Dimensões e embalagens de capturas anteriores não são reutilizadas quando a reconstrução atual é inelegível ou degenerada.
                    </div>
                    <ul style="margin: 0.45rem 0 0 1.2rem; color: #FCA5A5; font-size: 0.82rem;">{reasons_li}</ul>
                </div>
                """)
                st.markdown("### Indicadores Dimensionais")
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    render_html(render_metric_card("Comprimento", "—", "medição bloqueada"))
                with c2:
                    render_html(render_metric_card("Largura", "—", "medição bloqueada"))
                with c3:
                    render_html(render_metric_card("Altura", "—", "medição bloqueada"))
                with c4:
                    render_html(render_metric_card("Volume Delimitador", "—", "medição bloqueada"))

                if recon_res is not None and not recon_res.object_cloud_filtered.is_empty:
                    st.markdown("### Nuvem de Pontos 3D (Diagnóstico)")
                    fig_diag, _ = create_point_cloud_plotly_figure(
                        primary_cloud=recon_res.object_cloud_filtered,
                        primary_name="Objeto filtrado (diagnóstico)",
                        plane=recon_res.plane_result.plane if recon_res.plane_result.success else None,
                        show_plane=recon_res.plane_result.success,
                        color_mode="height_above_plane" if recon_res.plane_result.success else "rgb",
                        max_display_points=max_disp_pts,
                        title="Nuvem 3D Diagnóstica (medição bloqueada)",
                    )
                    st.plotly_chart(fig_diag, width="stretch", key="top_cloud_3d_blocked")
            else:
                obb = meas_res.bounding_box
                readiness = meas_res.recommendation_readiness
                requires_review = (
                    meas_res.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW
                )
                if requires_review and readiness is not None:
                    rev_li = "".join(f"<li>{html.escape(r)}</li>" for r in readiness.review_reasons)
                    render_html(f"""
                    <div class="pm-card" style="border-left: 4px solid #F59E0B; margin-bottom: 1rem;">
                        <div style="font-weight: 700; color: #FBBF24; font-size: 0.95rem;">
                            Medição estimada — REQUER REVISÃO (recomendação automática suprimida)
                        </div>
                        <div style="color: #CBD5E1; font-size: 0.8rem; margin-top: 0.25rem; line-height: 1.4;">
                            As dimensões e visualizações diagnósticas permanecem disponíveis, mas a embalagem não é
                            exibida como recomendação automática confiável devido aos indícios abaixo.
                            O fluxo de nova captura ou confirmação explícita do operador será tratado na Issue #7.
                        </div>
                        <ul style="margin: 0.45rem 0 0 1.2rem; color: #FDE68A; font-size: 0.8rem;">{rev_li}</ul>
                        <div style="color: #94A3B8; font-size: 0.76rem; margin-top: 0.45rem;">
                            {html.escape(readiness.limitations_note)}
                        </div>
                    </div>
                    """)
                else:
                    render_html(f"""
                    <div class="pm-card-subtle" style="border-left: 4px solid #14B8A6; margin-bottom: 1rem;">
                        <div style="font-weight: 700; color: #F1F5F9; font-size: 0.9rem;">
                            Medição estimada sem alertas críticos — Diagnóstico offline / NÃO validada fisicamente (Issue #8)
                        </div>
                        <div style="color: #CBD5E1; font-size: 0.8rem; margin-top: 0.25rem; line-height: 1.4;">
                            {html.escape(meas_res.disclaimer)}
                            Compatibilidade física declarada: <code>{html.escape(meas_res.physical_compatibility_status)}</code>.
                        </div>
                    </div>
                    """)

                st.markdown("### Indicadores Dimensionais")
                sub_dim_suffix = " (requer revisão)" if requires_review else ""
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    render_html(render_metric_card("Comprimento", format_dim(obb.length_cm), f"maior dimensão na base{sub_dim_suffix}"))
                with c2:
                    render_html(render_metric_card("Largura", format_dim(obb.width_cm), f"menor dimensão na base{sub_dim_suffix}"))
                with c3:
                    render_html(render_metric_card("Altura", format_dim(obb.height_cm), f"perpendicular ao plano (h=0){sub_dim_suffix}"))
                with c4:
                    render_html(
                        render_metric_card(
                            "Volume Delimitador",
                            format_liters(obb.bounding_volume_liters),
                            f"{format_ptbr_num(obb.bounding_volume_cm3, 0)} cm³ (volume OBB)",
                        )
                    )

                for warn in meas_res.warnings:
                    st.warning(warn)

                if requires_review:
                    st.info(
                        "Recomendação de embalagem não exibida automaticamente porque a medição foi classificada como "
                        "`estimated_requires_review`. Realize uma nova captura ou inspeção na aba técnica."
                    )
                elif meas_res.recommendation is not None:
                    rec = meas_res.recommendation
                    render_html("<div style='margin-top: 16px;'></div>")
                    st.markdown("### Recomendação de Embalagem")
                    st.caption(
                        f"Contexto: `{meas_res.recommendation_context}` — recomendação de diagnóstico baseada na OBB "
                        "observada (não constitui medição física validada)."
                    )
                    render_recommended_card_refactored(rec.recommended, rec.has_compatible)
                    render_html("<div style='margin-top: 16px;'></div>")
                    st.markdown("### Comparação de Todas as Embalagens")
                    render_comparison_table_custom(rec.evaluations)
                    render_html(f"""
                    <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 0.6rem; line-height: 1.4;">
                        * <strong>Hipótese de projeto:</strong> Espaço interno útil estimado deduzindo {format_ptbr_num(rec.wall_thickness)} cm por parede.
                        Margem de segurança configurada: {format_ptbr_num(rec.margin_per_face)} cm por face (aplicada uma única vez).
                        Preços de referência avulsos oficiais não incluem tarifas de postagem.
                    </div>
                    """)

                if recon_res is not None and not recon_res.object_cloud_filtered.is_empty:
                    render_html("<div style='margin-top: 16px;'></div>")
                    st.markdown("### Nuvem de Pontos 3D, Bounding Box e Plano de Apoio")
                    fig_top, _ = create_point_cloud_plotly_figure(
                        primary_cloud=recon_res.object_cloud_filtered,
                        primary_name="Objeto filtrado",
                        plane=recon_res.plane_result.plane if recon_res.plane_result.success else None,
                        show_plane=recon_res.plane_result.success,
                        color_mode="height_above_plane" if recon_res.plane_result.success else "rgb",
                        max_display_points=max_disp_pts,
                        title="Nuvem 3D + Bounding Box 3D + Plano de Apoio (m)",
                        bounding_box=obb,
                        show_bounding_box=True,
                    )
                    st.plotly_chart(fig_top, width="stretch", key="top_cloud_3d_measured")

    # ------------------------------------------------------------------------
    # ABA 2: Demonstração Manual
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
                * <strong>Hipótese de projeto:</strong> Espaço interno útil estimado deduzindo {format_ptbr_num(res.wall_thickness)} cm por parede (chapa típica de papelão).
                Margem de segurança configurada: {format_ptbr_num(res.margin_per_face)} cm por face.
                Preços de referência avulsos oficiais não incluem tarifas de postagem.
            </div>
            """)

        except Exception as exc:
            st.error(f"Falha no processamento da recomendação: {exc}")


if __name__ == "__main__":
    render_measure_page()
