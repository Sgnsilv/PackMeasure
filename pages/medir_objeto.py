"""Página principal do PackMeasure — Medição tridimensional e recomendação de embalagens."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from src.packaging import (
    DEFAULT_MARGIN_PER_FACE,
    DEFAULT_MIN_OCCUPANCY_THRESHOLD,
    DEFAULT_WALL_THICKNESS,
    PackageRecommender,
    RecommendationResult,
)
from src.rectification import (
    RectificationConfig,
    RectificationResult,
    StereoRectifier,
    create_epipolar_comparison_image,
    evaluate_pair_chessboard_alignment,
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
# Expansor Técnico de Visão Computacional (Issue #3)
# ============================================================================


def _render_cv_pipeline_expander(captured_pair: Optional[StereoPair], pair_label: str) -> None:
    """Renderiza o expansor técnico de retificação, disparidade e profundidade."""
    with st.expander("Processamento de visão computacional", expanded=captured_pair is not None):
        render_html("""
        <div style="font-size:0.82rem; color:#94A3B8; margin-bottom:0.85rem;">
            Pipeline estéreo clássico (Issue #3): Retificação epipolar → StereoSGBM → Mapa de profundidade métrica (Z).
            A segmentação do objeto, plano da mesa e Bounding Box 3D serão tratados na Issue #4.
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
            return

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
            st.warning("Nenhum arquivo de calibração (.npz) encontrado em data/calibration/.")
            return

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
            st.error(
                f"Limites físicos de profundidade Z inconsistentes: "
                f"mínimo ({min_depth_m:.2f} m) deve ser > 0 e estritamente menor que o máximo ({max_depth_m:.2f} m)."
            )
            return

        if use_auto_disp and (
            not (np.isfinite(range_min_z) and np.isfinite(range_max_z))
            or float(range_min_z) <= 0.0
            or float(range_min_z) >= float(range_max_z)
        ):
            st.error(
                f"Limites de profundidade para busca SGBM inconsistentes: "
                f"Z mín. ({range_min_z:.2f} m) deve ser > 0 e estritamente menor que Z máx. ({range_max_z:.2f} m)."
            )
            return

        # Execução do pipeline com cache de mapas em session_state
        if "stereo_rectifier" not in st.session_state or st.session_state["stereo_rectifier"] is None:
            st.session_state["stereo_rectifier"] = StereoRectifier()
        rectifier: StereoRectifier = st.session_state["stereo_rectifier"]

        try:
            calib = StereoCalibrationResult.load(selected_calib_path)
            rect_cfg = RectificationConfig(alpha=alpha_val, zero_disparity=zero_disp)
            rect_res: RectificationResult = rectifier.rectify_stereo_pair(captured_pair, calib, config=rect_cfg)
            maps = rect_res.maps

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
            st.error(f"Falha no processamento estéreo: {exc}")
            return

        if range_est is not None and range_est.clipped_to_max_range and range_est.clipping_warning:
            st.warning(range_est.clipping_warning)

        if board_align is not None and board_align.median_abs_dy_px > 3.0:
            st.warning(
                f"Desalinhamento epipolar elevado detectado no tabuleiro deste par "
                f"(mediana |y_left - y_right| = {format_ptbr_num(board_align.median_abs_dy_px, 2)} px). "
                "Isso indica provável movimentação física das câmeras entre a sessão desta captura e a calibração carregada."
            )

        sub_orig, sub_epi, sub_disp, sub_depth, sub_diag = st.tabs([
            "Originais e Retificadas",
            "Alinhamento Epipolar",
            "Mapa de Disparidade",
            "Mapa de Profundidade (Z)",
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

        # Exibição dos painéis das câmeras
        if captured_pair is not None:
            col_l, col_r = st.columns(2)
            rgb_l = cv2.cvtColor(captured_pair.left, cv2.COLOR_BGR2RGB)
            rgb_r = cv2.cvtColor(captured_pair.right, cv2.COLOR_BGR2RGB)

            res_l = f"{captured_pair.left_resolution[0]} × {captured_pair.left_resolution[1]}"
            res_r = f"{captured_pair.right_resolution[0]} × {captured_pair.right_resolution[1]}"

            with col_l:
                render_html(f"""
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                    <span style="font-weight:600;">Câmera Esquerda (Referência)</span>
                    <span style="color:#38BDF8; font-weight:600;">● {pair_label} ({res_l})</span>
                </div>
                """)
                st.image(rgb_l, width="stretch")

            with col_r:
                render_html(f"""
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                    <span style="font-weight:600;">Câmera Direita (Auxiliar)</span>
                    <span style="color:#38BDF8; font-weight:600;">● {pair_label} ({res_r})</span>
                </div>
                """)
                st.image(rgb_r, width="stretch")
        else:
            render_live_camera_pair()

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
                    Par ativo (<code>{pair_label}</code>) disponível para inspeção no expansor técnico abaixo.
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

        if captured_pair is not None:
            render_html("""
            <div class="pm-card-subtle" style="margin-top: 12px; margin-bottom: 16px;">
                <div style="font-weight: 600; color: #F1F5F9; font-size: 0.85rem; margin-bottom: 2px;">
                    Medição dimensional automática ainda não implementada (Issue #4)
                </div>
                <div style="color: #94A3B8; font-size: 0.8rem; line-height: 1.4;">
                    A retificação, o mapa de disparidade e o mapa de profundidade métrica já estão disponíveis
                    no expansor <strong>Processamento de visão computacional</strong> abaixo.
                    A segmentação do objeto, detecção do plano da mesa e estimativa da Bounding Box 3D pertencem à Issue #4.
                    Para testar o recomendador de embalagens, utilize a aba <strong>Demonstração Manual</strong>.
                </div>
            </div>
            """)

        # Espaçamento vertical antes dos indicadores dimensionais
        render_html("<div style='margin-top: 20px;'></div>")
        st.markdown("### Indicadores Dimensionais")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_html(render_metric_card("Comprimento", "—", "aguardando segmentação 3D (Issue #4)"))
        with c2:
            render_html(render_metric_card("Largura", "—", "aguardando segmentação 3D (Issue #4)"))
        with c3:
            render_html(render_metric_card("Altura", "—", "aguardando segmentação 3D (Issue #4)"))
        with c4:
            render_html(render_metric_card("Volume Delimitador", "—", "caixa delimitadora 3D (Issue #4)"))

        # Espaçamento vertical antes da seção técnica
        render_html("<div style='margin-top: 24px;'></div>")

        # Expansor técnico com o pipeline da Issue #3
        _render_cv_pipeline_expander(captured_pair, pair_label)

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
