"""Painel de calibração geométrica estéreo do PackMeasure.

Fornece interface para:
    - Seleção da calibração ativa na sessão de medição e classificação explícita
      (Provisória vs Definitiva) sem modificar os arquivos ``.npz`` originais;
    - Configuração do padrão geométrico de calibração (cantos e dimensão real dos quadrados);
    - Aquisição interativa de pares estéreo validados e revisão/exclusão de pares
      de um subconjunto ativo sem apagar os arquivos originais;
    - Otimização intrínseca e extrínseca (método de Zhang + CALIB_FIX_INTRINSIC);
    - Avaliação técnica com métricas epipolares corrigidas (``undistorted_pinhole``)
      e invalidação automática de referências geométricas incompatíveis ao trocar a calibração.
"""

from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import streamlit as st

from pages.medir_objeto import render_live_camera_pair
from src.calibration import (
    ChessboardConfig,
    StereoCalibrationResult,
    StereoCornerResult,
    calibrate_stereo_system,
    delete_saved_calibration_pair,
    detect_stereo_corners,
    list_saved_calibration_pairs,
    save_calibration_pair_to_disk,
)
from src.capture import StereoCameraCapture
from src.plane import compute_calibration_fingerprint
from src.session import (
    CALIBRATION_DIR,
    CALIBRATION_STATUS_DEFINITIVE,
    CALIBRATION_STATUS_PROVISIONAL,
    CALIBRATION_STATUS_UNKNOWN,
    InvalidationScope,
    ensure_app_session_state,
    get_calibration_classification,
    get_calibration_classification_label,
    get_plane_reference_ui_state,
    list_calibration_files,
    set_calibration_classification,
)
from src.ui_components import (
    COLOR_BG_CARD,
    COLOR_TEXT_MUTED,
    format_ptbr_num,
    inject_global_styles,
    render_chessboard_html,
    render_header,
    render_html,
    render_metric_card,
    render_semantic_banner,
    render_sidebar_hardware_and_params,
    render_step_ribbon,
)

logger = logging.getLogger(__name__)

DEFAULT_CALIB_FILE = "data/calibration/stereo_calibration.npz"
PAIRS_DIR = "data/calibration/pairs"


def _format_matrix_html(matrix: np.ndarray, decimals: int = 4) -> str:
    """Formata matriz numpy em tabela HTML compacta para exibição técnica."""
    rows_html = []
    for row in matrix:
        cols_html = "".join(
            f"<td style='padding: 3px 8px; text-align: right; font-family: monospace; font-size: 0.76rem;'>{v:.{decimals}f}</td>"
            for v in row
        )
        rows_html.append(f"<tr>{cols_html}</tr>")
    return (
        f"<table style='border-collapse: collapse; margin-top: 4px; background: #0F172A; "
        f"border-radius: 4px; border: 1px solid #334155;'>{''.join(rows_html)}</table>"
    )


def _format_vector_html(vector: np.ndarray, decimals: int = 4) -> str:
    """Formata vetor numpy em linha HTML para exibição."""
    flat = vector.ravel()
    vals = ", ".join(f"{v:.{decimals}f}" for v in flat)
    return f"<code style='background: #0F172A; padding: 2px 6px; border-radius: 4px; font-size: 0.78rem;'>[{vals}]</code>"


def evaluate_calibration_quality_ui(
    calib_res: Optional[StereoCalibrationResult],
    requires_recalibration: bool = False,
    res_match: bool = True,
) -> Dict[str, str]:
    """Avalia o estado visual (cor e tom) da calibração para ribbon e banner."""
    if calib_res is None:
        return {
            "tone": "pending",
            "color": "#64748B",
            "level": "Pendente",
            "ribbon_subtitle": "Pendente",
        }
    if requires_recalibration:
        return {
            "tone": "blocked",
            "color": "#EF4444",
            "level": "Recalibração necessária",
            "ribbon_subtitle": "Recalibrar",
        }
    if not res_match:
        return {
            "tone": "blocked",
            "color": "#EF4444",
            "level": "Resolução incompatível",
            "ribbon_subtitle": "Resolução diverge",
        }
    rms = float(calib_res.stereo_rms)
    rms_txt = format_ptbr_num(rms, 3)
    if rms < 0.6:
        return {
            "tone": "done",
            "color": "#10B981",
            "level": "Alta congruência",
            "ribbon_subtitle": f"RMS {rms_txt} px",
        }
    if rms < 1.0:
        return {
            "tone": "warning",
            "color": "#F59E0B",
            "level": "Aceitável",
            "ribbon_subtitle": f"RMS {rms_txt} px",
        }
    return {
        "tone": "warning",
        "color": "#F59E0B",
        "level": "Requer atenção",
        "ribbon_subtitle": f"RMS {rms_txt} px (atenção)",
    }


def restore_active_calibration_pair_selection(
    calib_pair_ids: List[str],
    available_pair_ids: List[str],
) -> Tuple[List[str], List[str]]:
    """Restaura seleção com os pares da calibração ativa presentes em disco, sem excluir arquivos."""
    calib_set = set(calib_pair_ids or [])
    avail_set = set(available_pair_ids or [])
    restorable = [pid for pid in (available_pair_ids or []) if pid in calib_set]
    missing = [pid for pid in (calib_pair_ids or []) if pid not in avail_set]
    return restorable, missing


def _sync_pair_selection_state(new_selection: List[str], all_pair_ids: List[str]) -> None:
    """Atualiza seleção ativa e sincroniza checkboxes da galeria antes de rerun."""
    sel_set = set(new_selection)
    st.session_state["selected_calib_pairs"] = [pid for pid in all_pair_ids if pid in sel_set]
    for pid in all_pair_ids:
        st.session_state[f"chk_{pid}"] = pid in sel_set


def render_calibration_page() -> None:
    """Renderiza a página completa de calibração geométrica estéreo."""
    inject_global_styles()
    session = ensure_app_session_state()
    render_sidebar_hardware_and_params(show_advanced=False)

    render_header(
        title="Calibração estéreo",
        subtitle="Instrumentação geométrica, gerenciamento da calibração ativa e métricas epipolares",
    )

    if st.session_state.get("calib_page_notice"):
        st.info(st.session_state.pop("calib_page_notice"))

    Path(PAIRS_DIR).mkdir(parents=True, exist_ok=True)

    # Lista pares salvos em disco
    saved_pairs = list_saved_calibration_pairs(PAIRS_DIR)
    num_saved_pairs = len(saved_pairs)
    all_pair_ids = [p["pair_id"] for p in saved_pairs]

    if "selected_calib_pairs" not in st.session_state:
        st.session_state["selected_calib_pairs"] = all_pair_ids.copy()
        st.session_state["known_calib_pairs"] = all_pair_ids.copy()
    else:
        all_set = set(all_pair_ids)
        known_set = set(st.session_state.get("known_calib_pairs", []))
        st.session_state["selected_calib_pairs"] = [
            pid for pid in st.session_state["selected_calib_pairs"] if pid in all_set
        ]
        for pid in all_pair_ids:
            if pid not in known_set and pid not in st.session_state["selected_calib_pairs"]:
                st.session_state["selected_calib_pairs"].append(pid)
        st.session_state["known_calib_pairs"] = all_pair_ids.copy()

    selected_pairs_set: Set[str] = set(st.session_state["selected_calib_pairs"])
    num_selected_pairs = len(selected_pairs_set)

    calib_res: Optional[StereoCalibrationResult] = st.session_state.get("calibration_result")
    if calib_res is not None and session.plane_reference is not None and session.plane_compatibility is None:
        session.refresh_plane_compatibility(calib_res)

    res_match = (
        session.calibration_image_size is None
        or session.calibration_image_size == session.resolution
    )
    qual_ui = evaluate_calibration_quality_ui(
        calib_res,
        requires_recalibration=session.requires_recalibration,
        res_match=res_match,
    )
    active_calib_pair_ids: List[str] = list(calib_res.pair_ids) if (calib_res is not None and calib_res.pair_ids) else []
    active_calib_pairs_set: Set[str] = set(active_calib_pair_ids)

    # ------------------------------------------------------------------------
    # 1. Ribbon de Etapas da Calibração
    # ------------------------------------------------------------------------
    step2_tone = "done" if num_selected_pairs >= 10 else ("warning" if num_selected_pairs > 0 else "pending")
    step3_tone = "done" if calib_res is not None else "pending"
    render_html(
        render_step_ribbon(
            [
                {
                    "step": "Etapa 1",
                    "title": "Padrão",
                    "subtitle": "Tabuleiro configurado",
                    "tone": "done",
                },
                {
                    "step": "Etapa 2",
                    "title": "Captura e Seleção",
                    "subtitle": f"{num_selected_pairs} selec. · {num_saved_pairs} disp.",
                    "tone": step2_tone,
                },
                {
                    "step": "Etapa 3",
                    "title": "Otimização",
                    "subtitle": f"{calib_res.num_pairs} pares usados" if calib_res is not None else "Pendente",
                    "tone": step3_tone,
                },
                {
                    "step": "Etapa 4",
                    "title": "Validação",
                    "subtitle": qual_ui["ribbon_subtitle"],
                    "tone": qual_ui["tone"],
                },
            ]
        )
    )

    # ------------------------------------------------------------------------
    # 2. Integração com Sessão de Medição: Calibração Ativa e Classificação
    # ------------------------------------------------------------------------
    st.markdown("### Calibração Ativa na Sessão de Medição")
    calib_files = list_calibration_files(CALIBRATION_DIR)
    active_name = session.calibration_name or (Path(DEFAULT_CALIB_FILE).name if Path(DEFAULT_CALIB_FILE).exists() else "Nenhuma")
    active_cls_lbl = get_calibration_classification_label(session.calibration_status)
    fp_short = session.calibration_fingerprint[:12] if session.calibration_fingerprint else "—"
    res_calib_txt = (
        f"{session.calibration_image_size[0]} × {session.calibration_image_size[1]}"
        if session.calibration_image_size
        else "—"
    )
    plane_ui = get_plane_reference_ui_state(session)

    with st.container(border=True):
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
        with s_col1:
            render_html(
                render_metric_card(
                    "Calibração Ativa",
                    active_name,
                    f"sessão: {session.setup_id[:20]}",
                    min_height="112px",
                    compact_value=True,
                    mono_value=True,
                    value_title=active_name,
                )
            )
        with s_col2:
            cls_color = (
                "#10B981"
                if session.calibration_status == CALIBRATION_STATUS_DEFINITIVE
                else ("#F59E0B" if session.calibration_status == CALIBRATION_STATUS_PROVISIONAL else None)
            )
            render_html(
                render_metric_card(
                    "Classificação",
                    active_cls_lbl,
                    f"fingerprint: {fp_short}",
                    accent_color=cls_color,
                    value_color=cls_color,
                    min_height="112px",
                )
            )
        with s_col3:
            res_color = "#10B981" if res_match else "#EF4444"
            render_html(
                render_metric_card(
                    "Resolução Calibrada",
                    res_calib_txt,
                    "compatível com câmeras" if res_match else f"diverge de {session.resolution[0]}×{session.resolution[1]}",
                    accent_color=res_color,
                    min_height="112px",
                )
            )
        with s_col4:
            render_html(
                render_metric_card(
                    "Referência do Plano",
                    plane_ui["label"],
                    plane_ui["subtext"],
                    accent_color=plane_ui["color"],
                    value_color=plane_ui["color"],
                    min_height="112px",
                )
            )

        if session.calibration_status == CALIBRATION_STATUS_PROVISIONAL:
            render_html(
                render_semantic_banner(
                    title="Calibração classificada como PROVISÓRIA",
                    body=(
                        "A calibração provisória ativa não deve ser tratada como calibração definitiva da bancada. "
                        "A recalibração definitiva e a validação física dependem de validação experimental."
                    ),
                    level="warning",
                )
            )
        elif session.calibration_status == CALIBRATION_STATUS_DEFINITIVE:
            render_html(
                render_semantic_banner(
                    title="Calibração classificada como DEFINITIVA",
                    body=(
                        "Classificação registrada localmente para esta montagem. Alterar a posição relativa das câmeras "
                        "exige nova calibração e atualização desta classificação."
                    ),
                    level="success",
                )
            )

        if calib_files:
            names = [p.name for p in calib_files]
            default_idx = names.index(active_name) if active_name in names else 0
            c_sel1, c_sel2, c_sel3 = st.columns([1.8, 1.5, 1.5])
            with c_sel1:
                chosen_calib_name = st.selectbox(
                    "Selecionar arquivo de calibração (.npz):",
                    options=names,
                    index=default_idx,
                    key="cal_page_select_file",
                )
                chosen_calib_path = CALIBRATION_DIR / chosen_calib_name
            with c_sel2:
                current_file_cls = get_calibration_classification(chosen_calib_path)
                cls_options = [
                    CALIBRATION_STATUS_PROVISIONAL,
                    CALIBRATION_STATUS_DEFINITIVE,
                    CALIBRATION_STATUS_UNKNOWN,
                ]
                chosen_cls = st.selectbox(
                    "Classificação do arquivo:",
                    options=cls_options,
                    index=cls_options.index(current_file_cls) if current_file_cls in cls_options else 0,
                    format_func=get_calibration_classification_label,
                    key="cal_page_select_cls",
                )
            with c_sel3:
                st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
                if st.button("Ativar calibração na sessão", type="primary", width="stretch", key="cal_activate_btn"):
                    try:
                        set_calibration_classification(chosen_calib_name, chosen_cls)
                        loaded = StereoCalibrationResult.load(chosen_calib_path)
                        actions = session.apply_calibration(loaded, chosen_calib_path)
                        st.session_state["calibration_result"] = loaded
                        st.session_state["active_calibration_path"] = str(chosen_calib_path)
                        st.session_state["active_pipeline_run"] = None
                        msg = (
                            f"Calibração '{chosen_calib_name}' ({get_calibration_classification_label(chosen_cls)}) "
                            "ativada na sessão."
                        )
                        if actions:
                            msg += " " + " ".join(actions)
                        st.session_state["calib_page_notice"] = msg
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Erro ao ativar calibração '{chosen_calib_name}': {exc}")

            if chosen_cls != current_file_cls:
                if st.button(
                    f"Salvar apenas classificação ({get_calibration_classification_label(chosen_cls)})",
                    key="cal_save_cls_only",
                ):
                    set_calibration_classification(chosen_calib_name, chosen_cls)
                    if session.calibration_name == chosen_calib_name:
                        session.calibration_status = chosen_cls
                    st.session_state["calib_page_notice"] = (
                        f"Classificação de '{chosen_calib_name}' atualizada para "
                        f"{get_calibration_classification_label(chosen_cls)}."
                    )
                    st.rerun()

    # ------------------------------------------------------------------------
    # 3. Configuração do Tabuleiro de Xadrez
    # ------------------------------------------------------------------------
    col_cfg, col_svg = st.columns([2.5, 1.2])

    with col_cfg:
        st.markdown("### Padrão Geométrico de Calibração")
        render_html("""
        <div style="font-size:0.8rem; color:#94A3B8; margin-bottom:0.75rem;">
            O algoritmo utiliza os cantos internos de um padrão planar rígido de xadrez para estimar
            as distorções ópticas individuais e a geometria epipolar relativa entre as câmeras.
        </div>
        """)

        c_p1, c_p2, c_p3 = st.columns(3)
        with c_p1:
            cols_corners = st.number_input(
                "Cantos horizontais:",
                min_value=3,
                max_value=20,
                value=9,
                step=1,
                help="Número de interseções internas de cantos ao longo da largura (X).",
                key="calib_cols",
            )
        with c_p2:
            rows_corners = st.number_input(
                "Cantos verticais:",
                min_value=3,
                max_value=20,
                value=6,
                step=1,
                help="Número de interseções internas de cantos ao longo da altura (Y).",
                key="calib_rows",
            )
        with c_p3:
            sq_size_default = st.number_input(
                "Tamanho do quadrado (mm):",
                min_value=1.0,
                max_value=100.0,
                value=24.0,
                step=0.5,
                help="Dimensão física real medida no tabuleiro impresso (24 mm nominal).",
                key="calib_sq_size",
            )

        custom_spacing = st.checkbox(
            "Configurar espaçamentos independentes nos eixos X e Y (correção de escala de impressão)",
            value=False,
            help="Ative caso a impressão apresente escala distinta nos eixos horizontal e vertical.",
            key="calib_custom_spacing",
        )

        if custom_spacing:
            c_spx, c_spy = st.columns(2)
            with c_spx:
                sq_x_val = st.number_input(
                    "Espaçamento no eixo X (mm):",
                    min_value=1.0,
                    max_value=100.0,
                    value=float(sq_size_default),
                    step=0.1,
                    key="calib_sq_x",
                )
            with c_spy:
                sq_y_val = st.number_input(
                    "Espaçamento no eixo Y (mm):",
                    min_value=1.0,
                    max_value=100.0,
                    value=float(sq_size_default),
                    step=0.1,
                    key="calib_sq_y",
                )
        else:
            sq_x_val = sq_size_default
            sq_y_val = sq_size_default

        chessboard_config = ChessboardConfig(
            columns=int(cols_corners),
            rows=int(rows_corners),
            square_size_x=float(sq_x_val) / 1000.0,
            square_size_y=float(sq_y_val) / 1000.0,
        )

    with col_svg:
        render_html(f"""
        <div style="text-align: center; padding: 0.35rem 0;">
            {render_chessboard_html(cols_corners=int(cols_corners), rows_corners=int(rows_corners), width=180, height=126)}
            <div style="font-size: 0.72rem; color: #94A3B8; margin-top: 6px;">
                Padrão {int(cols_corners) + 1} × {int(rows_corners) + 1} quadrados ({int(cols_corners)} × {int(rows_corners)} cantos internos)
            </div>
            <div style="font-size: 0.68rem; color: #64748B; margin-top: 2px;">
                Espaçamento: {format_ptbr_num(sq_x_val, 1)} × {format_ptbr_num(sq_y_val, 1)} mm
            </div>
        </div>
        """)

    # ------------------------------------------------------------------------
    # 4. Painel de Câmeras e Ações de Coleta
    # ------------------------------------------------------------------------
    st.markdown("### Visualização das Câmeras e Coleta")
    render_live_camera_pair()

    with st.container(border=True):
        st.markdown(
            '<div style="font-weight: 600; font-size: 0.88rem; color: #F1F5F9; margin-bottom: 6px;">'
            "Amostragem e Seleção de Pares Estéreo"
            "</div>",
            unsafe_allow_html=True,
        )

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            render_html(
                render_metric_card(
                    "Pares Disponíveis",
                    str(num_saved_pairs),
                    "salvos em disco",
                    min_height="96px",
                )
            )
        with col_m2:
            render_html(
                render_metric_card(
                    "Selecionados p/ Próxima",
                    str(num_selected_pairs),
                    "para nova calibração",
                    min_height="96px",
                )
            )
        with col_m3:
            used_count_str = str(calib_res.num_pairs) if calib_res is not None else "—"
            used_sub = (
                "registrados no arquivo ativo"
                if (calib_res is not None and active_calib_pair_ids)
                else "sem calibração ativa"
            )
            render_html(
                render_metric_card(
                    "Usados na Calibração Ativa",
                    used_count_str,
                    used_sub,
                    min_height="96px",
                )
            )

        col_prog, col_rest = st.columns([2.2, 1.1])
        with col_prog:
            target_pairs = st.slider("Meta de amostragem:", min_value=10, max_value=60, value=30, step=5)
            prog_percent = min(1.0, num_selected_pairs / target_pairs)
            st.progress(
                prog_percent,
                text=f"Progresso: {num_selected_pairs} de {target_pairs} pares selecionados ({format_ptbr_num(prog_percent * 100, 0)}%)",
            )
        with col_rest:
            st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
            can_restore = bool(active_calib_pair_ids)
            if st.button(
                "Restaurar seleção da calibração ativa",
                width="stretch",
                disabled=not can_restore,
                help="Marca exatamente os pares utilizados na calibração ativa sem excluir arquivos do disco.",
                key="cal_restore_active_pairs_btn",
            ):
                restored, missing = restore_active_calibration_pair_selection(active_calib_pair_ids, all_pair_ids)
                _sync_pair_selection_state(restored, all_pair_ids)
                notice = f"Seleção restaurada para {len(restored)} pares utilizados na calibração ativa (arquivos preservados em disco)."
                if missing:
                    notice += f" ({len(missing)} pares ausentes em disco.)"
                st.session_state["calib_page_notice"] = notice
                st.rerun()

        render_html("""
        <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 4px; line-height: 1.4;">
            <strong>Orientação de amostragem:</strong> Mantenha o tabuleiro estático a cada captura.
            Varie a inclinação (±15° a ±30°), a distância (20 cm a 45 cm) e cubra o centro e os quatro quadrantes do campo de visão.
        </div>
        """)

    cam_active = (
        st.session_state.get("stereo_camera") is not None
        and st.session_state.get("camera_streaming", False)
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        btn_capture = st.button(
            "Capturar e validar par",
            width="stretch",
            type="primary",
            disabled=not cam_active,
            help="Captura o par atual, detecta os cantos em ambas as imagens e salva em disco se válido.",
        )
    with b2:
        btn_test_detect = st.button(
            "Testar detecção (sem salvar)",
            width="stretch",
            disabled=not cam_active,
            help="Executa detecção rápida de cantos no frame atual sem gravar em disco.",
        )
    with b3:
        btn_calibrate = st.button(
            "Calibrar com pares selecionados",
            width="stretch",
            disabled=(num_selected_pairs < 3),
            help="Executa otimização estéreo sobre os pares marcados na seleção para a próxima calibração.",
        )

    if btn_capture or btn_test_detect:
        cam: Optional[StereoCameraCapture] = st.session_state.get("stereo_camera")
        if cam is not None and cam.is_opened:
            try:
                pair = cam.read(flush_buffer=True)
                res = detect_stereo_corners(
                    pair.left,
                    pair.right,
                    config=chessboard_config,
                    prefer_sb=True,
                    annotate=True,
                )
                st.session_state["last_detection_result"] = res
                st.session_state["last_captured_pair"] = pair

                if res.is_valid:
                    if btn_capture:
                        _, _, pid = save_calibration_pair_to_disk(pair, directory=PAIRS_DIR)
                        if pid not in st.session_state["selected_calib_pairs"]:
                            st.session_state["selected_calib_pairs"].append(pid)
                        st.toast("Par de calibração capturado e validado com sucesso.")
                        st.rerun()
                    else:
                        st.toast("Detecção válida em ambas as câmeras.")
                else:
                    st.error(f"Padrão não validado: {res.rejection_reason}")
            except Exception as exc:
                st.error(f"Erro na aquisição estéreo: {exc}")
                logger.error("Falha ao capturar par de calibração: %s", exc)

    last_res: Optional[StereoCornerResult] = st.session_state.get("last_detection_result")
    if last_res is not None:
        with st.expander("Inspeção visual da última detecção", expanded=True):
            col_vl, col_vr = st.columns(2)
            with col_vl:
                status_l = "Padrão detectado" if last_res.left.found else "Não detectado"
                method_l = f"({last_res.left.method_used})" if last_res.left.found else ""
                st.markdown(f"**Câmera Esquerda:** {status_l} {method_l}")
                if last_res.left.annotated_image is not None:
                    rgb_annot_l = cv2.cvtColor(last_res.left.annotated_image, cv2.COLOR_BGR2RGB)
                    st.image(rgb_annot_l, width="stretch")

            with col_vr:
                status_r = "Padrão detectado" if last_res.right.found else "Não detectado"
                method_r = f"({last_res.right.method_used})" if last_res.right.found else ""
                st.markdown(f"**Câmera Direita:** {status_r} {method_r}")
                if last_res.right.annotated_image is not None:
                    rgb_annot_r = cv2.cvtColor(last_res.right.annotated_image, cv2.COLOR_BGR2RGB)
                    st.image(rgb_annot_r, width="stretch")

    # Execução da calibração com pares ativos
    if btn_calibrate:
        if num_selected_pairs < 3:
            st.warning("São necessários no mínimo 3 pares selecionados para estimar a pose estéreo.")
        else:
            with st.spinner("Executando calibração estéreo com os pares selecionados..."):
                try:
                    objp = chessboard_config.generate_object_points()
                    objpoints_list = []
                    imgpoints_left = []
                    imgpoints_right = []
                    valid_ids = []
                    img_size: Optional[tuple[int, int]] = None

                    pairs_to_calibrate = [p for p in saved_pairs if p["pair_id"] in selected_pairs_set]

                    for item in pairs_to_calibrate:
                        l_img = cv2.imread(str(item["left_path"]))
                        r_img = cv2.imread(str(item["right_path"]))
                        if l_img is None or r_img is None:
                            continue

                        if img_size is None:
                            img_size = (l_img.shape[1], l_img.shape[0])

                        s_res = detect_stereo_corners(
                            l_img,
                            r_img,
                            config=chessboard_config,
                            pair_id=item["pair_id"],
                            prefer_sb=True,
                            annotate=False,
                        )

                        if s_res.is_valid and s_res.left.corners is not None and s_res.right.corners is not None:
                            objpoints_list.append(objp.copy())
                            imgpoints_left.append(s_res.left.corners)
                            imgpoints_right.append(s_res.right.corners)
                            valid_ids.append(item["pair_id"])

                    if len(objpoints_list) < 3 or img_size is None:
                        st.error(
                            f"Apenas {len(objpoints_list)} pares apresentaram detecção válida. "
                            "Necessário pelo menos 3 pares válidos."
                        )
                    else:
                        new_calib = calibrate_stereo_system(
                            object_points=objpoints_list,
                            image_points_left=imgpoints_left,
                            image_points_right=imgpoints_right,
                            image_size=img_size,
                            chessboard_config=chessboard_config,
                            pair_ids=valid_ids,
                            fix_intrinsic=True,
                        )
                        saved_path = new_calib.save(DEFAULT_CALIB_FILE)
                        st.session_state["calibration_result"] = new_calib
                        st.session_state["active_calibration_path"] = str(saved_path)
                        actions = session.apply_calibration(new_calib, saved_path)
                        if actions:
                            session.invalidate(
                                InvalidationScope.CALIBRATION_CHANGED,
                                "Nova calibração estéreo gerada e ativada.",
                            )
                        st.session_state["active_pipeline_run"] = None
                        st.session_state["calib_page_notice"] = (
                            f"Calibração salva em '{saved_path.name}' e ativada na sessão."
                        )
                        st.rerun()

                except Exception as exc:
                    st.error(f"Falha durante o cálculo da calibração: {exc}")
                    logger.error("Erro na calibração estéreo: %s", exc)

    # ------------------------------------------------------------------------
    # 5. Galeria de Pares e Seleção de Subconjuntos (sem apagar arquivos originais)
    # ------------------------------------------------------------------------
    with st.expander(
        f"Galeria de Pares e Seleção para Calibração ({num_selected_pairs} selecionados · {num_saved_pairs} disponíveis)",
        expanded=False,
    ):
        if not saved_pairs:
            st.caption("Nenhum par salvo em data/calibration/pairs/ ainda.")
        else:
            col_sel_all, col_desel_all, col_rest_act, col_sel_info = st.columns([0.95, 1.0, 1.35, 1.8])
            with col_sel_all:
                if st.button("Selecionar todos", width="stretch"):
                    _sync_pair_selection_state(all_pair_ids, all_pair_ids)
                    st.rerun()
            with col_desel_all:
                if st.button("Desmarcar todos", width="stretch"):
                    _sync_pair_selection_state([], all_pair_ids)
                    st.rerun()
            with col_rest_act:
                if st.button(
                    "Restaurar da calibração ativa",
                    width="stretch",
                    disabled=not bool(active_calib_pair_ids),
                    key="cal_gallery_restore_active_btn",
                ):
                    restored, missing = restore_active_calibration_pair_selection(active_calib_pair_ids, all_pair_ids)
                    _sync_pair_selection_state(restored, all_pair_ids)
                    notice = f"Seleção restaurada para {len(restored)} pares utilizados na calibração ativa (arquivos preservados em disco)."
                    if missing:
                        notice += f" ({len(missing)} pares ausentes em disco.)"
                    st.session_state["calib_page_notice"] = notice
                    st.rerun()
            with col_sel_info:
                st.caption(
                    "Desmarcar um par exclui apenas da próxima calibração, preservando o arquivo original em disco."
                )

            st.markdown("<hr style='margin: 8px 0; border-color: #334155;'/>", unsafe_allow_html=True)

            for item in saved_pairs:
                pid = item["pair_id"]
                is_active = pid in selected_pairs_set
                used_in_calib = pid in active_calib_pairs_set
                col_g0, col_g1, col_g2, col_g3, col_g4 = st.columns([0.6, 1.6, 2.35, 2.35, 1.1])

                with col_g0:
                    chk_key = f"chk_{pid}"
                    if chk_key not in st.session_state:
                        st.session_state[chk_key] = is_active
                    chk = st.checkbox("Usar", key=chk_key, label_visibility="collapsed")
                    if chk != is_active:
                        if chk:
                            if pid not in st.session_state["selected_calib_pairs"]:
                                st.session_state["selected_calib_pairs"].append(pid)
                        else:
                            if pid in st.session_state["selected_calib_pairs"]:
                                st.session_state["selected_calib_pairs"].remove(pid)
                        st.rerun()

                with col_g1:
                    status_badge = (
                        "<span style='color: #10B981; font-weight: 600;'>Selecionado p/ próxima</span>"
                        if is_active
                        else "<span style='color: #64748B;'>Fora da seleção</span>"
                    )
                    calib_badge = (
                        "<br/><span style='color: #38BDF8; font-size: 0.74rem;'>Na calibração ativa</span>"
                        if used_in_calib
                        else ("<br/><span style='color: #94A3B8; font-size: 0.74rem;'>Extra em disco</span>" if calib_res is not None else "")
                    )
                    st.markdown(f"**{html.escape(pid)}**<br/>{status_badge}{calib_badge}", unsafe_allow_html=True)

                with col_g2:
                    st.image(str(item["left_path"]), caption="Esq.", width="stretch")

                with col_g3:
                    st.image(str(item["right_path"]), caption="Dir.", width="stretch")

                with col_g4:
                    if st.button("Apagar arquivo", key=f"del_{pid}", width="stretch"):
                        delete_saved_calibration_pair(pid, PAIRS_DIR)
                        if pid in st.session_state["selected_calib_pairs"]:
                            st.session_state["selected_calib_pairs"].remove(pid)
                        st.toast(f"Arquivo do par {pid} removido do disco.")
                        st.rerun()

    # ------------------------------------------------------------------------
    # 6. Métricas e Parâmetros da Calibração
    # ------------------------------------------------------------------------
    st.markdown("### Métricas de Precisão Geométrica")

    if calib_res is not None:
        rms_l_str = f"{format_ptbr_num(calib_res.left_camera.rms, 3)} px"
        rms_r_str = f"{format_ptbr_num(calib_res.right_camera.rms, 3)} px"
        rms_s_str = f"{format_ptbr_num(calib_res.stereo_rms, 3)} px"
        base_str = f"{format_ptbr_num(calib_res.baseline_cm, 2)} cm"

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_html(render_metric_card("RMS Câmera Esq.", rms_l_str, "erro residual Zhang", min_height="104px"))
        with m2:
            render_html(render_metric_card("RMS Câmera Dir.", rms_r_str, "erro residual Zhang", min_height="104px"))
        with m3:
            render_html(
                render_metric_card(
                    "RMS Estéreo Total",
                    rms_s_str,
                    "reprojeção combinada",
                    accent_color=qual_ui["color"],
                    min_height="104px",
                )
            )
        with m4:
            render_html(
                render_metric_card(
                    "Baseline Estéreo",
                    base_str,
                    f"||T|| = {format_ptbr_num(calib_res.baseline_meters, 4)} m",
                    min_height="104px",
                )
            )

        quality_level = qual_ui["level"]
        quality_color = qual_ui["color"]
        method_label = (
            "Corrigido (desdistorção P=K)"
            if calib_res.epipolar_method == "undistorted_pinhole"
            else "LEGADO (distorcido)"
        )
        fp_hex = compute_calibration_fingerprint(calib_res)[:16]

        render_html(f"""
        <div style="background:{COLOR_BG_CARD}; border-left: 4px solid {quality_color}; border-radius: 4px; padding: 10px 14px; margin-top: 0.6rem; margin-bottom: 0.75rem; font-size: 0.82rem;">
            <div style="font-weight: 600; color: {quality_color}; margin-bottom: 2px;">
                Avaliação Heurística de Qualidade Geométrica: {html.escape(quality_level)} ({html.escape(active_cls_lbl)})
            </div>
            <div style="color: #94A3B8; line-height: 1.5;">
                <strong>Métricas Epipolares ({html.escape(method_label)}):</strong> Média = <b>{format_ptbr_num(calib_res.mean_epipolar_error, 3)} px</b> |
                Mediana = <b>{format_ptbr_num(calib_res.median_epipolar_error, 3)} px</b> |
                P95 = <b>{format_ptbr_num(calib_res.p95_epipolar_error, 3)} px</b> |
                Máx = <b>{format_ptbr_num(calib_res.max_epipolar_error, 3)} px</b>.<br/>
                <strong>Baseline físico estimado:</strong> {format_ptbr_num(calib_res.baseline_cm, 2)} cm (||T||).
                Gerada com <b>{calib_res.num_pairs} pares</b> | Fingerprint: <code>{fp_hex}</code>.<br/>
                <em>Nota Metodológica:</em> Valores residuais de RMS e erro epipolar são indicadores matemáticos relativos.
                A precisão dimensional física depende de validação experimental.
            </div>
        </div>
        """)

        with st.expander("Inspeção de Resíduos por Captura e Potenciais Outliers", expanded=False):
            st.markdown(
                f"<div style='font-size:0.8rem; color:{COLOR_TEXT_MUTED}; margin-bottom:8px;'>"
                "Identifique capturas com resíduos elevados para excluir da seleção ativa sem apagar os arquivos originais."
                "</div>",
                unsafe_allow_html=True,
            )

            epi_mean = calib_res.mean_epipolar_error
            epi_std = float(np.std(calib_res.per_view_epipolar_errors)) if calib_res.per_view_epipolar_errors else 0.0
            threshold_outlier = epi_mean + 1.5 * epi_std if epi_std > 0 else 1.2

            rows_data = []
            for idx, pid in enumerate(calib_res.pair_ids):
                err_l = calib_res.left_camera.per_view_reprojection_errors[idx] if idx < len(calib_res.left_camera.per_view_reprojection_errors) else 0.0
                err_r = calib_res.right_camera.per_view_reprojection_errors[idx] if idx < len(calib_res.right_camera.per_view_reprojection_errors) else 0.0
                err_epi = calib_res.per_view_epipolar_errors[idx] if idx < len(calib_res.per_view_epipolar_errors) else 0.0

                is_outlier = (err_epi > threshold_outlier or err_l > 1.4 or err_r > 1.4)
                tag_outlier = "Outlier Potencial" if is_outlier else "Normal"

                rows_data.append({
                    "Par": pid,
                    "RMS Esq. (px)": format_ptbr_num(err_l, 3),
                    "RMS Dir. (px)": format_ptbr_num(err_r, 3),
                    "Erro Epipolar (px)": format_ptbr_num(err_epi, 3),
                    "Diagnóstico": tag_outlier,
                })

            st.dataframe(rows_data, width="stretch")

        with st.expander("Matrizes intrínsecas, coeficientes de distorção e pose relativa", expanded=False):
            col_mat1, col_mat2 = st.columns(2)
            with col_mat1:
                st.markdown("**Câmera Esquerda (K1, D1):**")
                render_html(f"""
                <div style="font-size: 0.78rem; color: #CBD5E1; margin-bottom: 4px;">Matriz Intrínseca (K1):</div>
                {_format_matrix_html(calib_res.left_camera.camera_matrix)}
                <div style="font-size: 0.78rem; color: #CBD5E1; margin-top: 8px; margin-bottom: 4px;">Coeficientes de Distorção (D1):</div>
                {_format_vector_html(calib_res.left_camera.dist_coeffs)}
                """)

            with col_mat2:
                st.markdown("**Câmera Direita (K2, D2) e Relação Estéreo:**")
                render_html(f"""
                <div style="font-size: 0.78rem; color: #CBD5E1; margin-bottom: 4px;">Matriz Intrínseca (K2):</div>
                {_format_matrix_html(calib_res.right_camera.camera_matrix)}
                <div style="font-size: 0.78rem; color: #CBD5E1; margin-top: 8px; margin-bottom: 4px;">Coeficientes de Distorção (D2):</div>
                {_format_vector_html(calib_res.right_camera.dist_coeffs)}
                <div style="font-size: 0.78rem; color: #CBD5E1; margin-top: 8px; margin-bottom: 4px;">Matriz de Rotação (R):</div>
                {_format_matrix_html(calib_res.R)}
                <div style="font-size: 0.78rem; color: #CBD5E1; margin-top: 8px; margin-bottom: 4px;">Vetor de Translação T (metros):</div>
                {_format_vector_html(calib_res.T)}
                """)

            st.markdown("---")
            st.markdown(
                "**Convenção de Coordenadas:** $P_{\\text{dir}} = R \\cdot P_{\\text{esq}} + T$, "
                f"onde $\\|T\\| = {format_ptbr_num(calib_res.baseline_meters, 4)}\\text{{ m}}$ ({format_ptbr_num(calib_res.baseline_cm, 2)} cm). "
                "$T$ representa a posição da origem da câmera esquerda expressa no referencial da câmera direita."
            )

        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            if st.button("Salvar cópia ativa em data/calibration/stereo_calibration.npz", width="stretch"):
                saved_path = calib_res.save(DEFAULT_CALIB_FILE)
                actions = session.apply_calibration(calib_res, saved_path)
                st.session_state["active_calibration_path"] = str(saved_path)
                st.toast(f"Calibração salva em {saved_path.name}.")
                if actions:
                    st.info(" ".join(actions))
        with c_exp2:
            if st.button("Recarregar calibração ativa do disco", width="stretch"):
                try:
                    target = Path(st.session_state.get("active_calibration_path") or DEFAULT_CALIB_FILE)
                    loaded = StereoCalibrationResult.load(target)
                    st.session_state["calibration_result"] = loaded
                    actions = session.apply_calibration(loaded, target)
                    st.session_state["active_pipeline_run"] = None
                    st.session_state["calib_page_notice"] = "Parâmetros recarregados com sucesso." + (
                        " " + " ".join(actions) if actions else ""
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Erro ao carregar calibração: {exc}")

    else:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_html(render_metric_card("RMS Câmera Esq.", "—", "erro residual em pixels", min_height="104px"))
        with m2:
            render_html(render_metric_card("RMS Câmera Dir.", "—", "erro residual em pixels", min_height="104px"))
        with m3:
            render_html(render_metric_card("RMS Estéreo Total", "—", "reprojeção combinada", min_height="104px"))
        with m4:
            render_html(render_metric_card("Distância entre Câmeras", "—", "baseline estéreo (T)", min_height="104px"))

        with st.expander("Matrizes intrínsecas, coeficientes de distorção e pose relativa", expanded=False):
            render_html("""
            <div style="font-size:0.8rem; color:#94A3B8; margin-bottom:0.75rem;">
                Os parâmetros calculados estarão disponíveis para inspeção técnica após carregar ou calcular uma calibração.
            </div>
            """)


if __name__ == "__main__":
    render_calibration_page()
