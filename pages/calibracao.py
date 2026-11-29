"""Painel de calibração geométrica estéreo do PackMeasure.

Fornece interface para configuração do tabuleiro de calibração, aquisição
interativa de pares estéreo validados, galeria de inspeção com seleção ativa de pares,
otimização dos parâmetros intrínsecos e extrínsecos (método de Zhang e CALIB_FIX_INTRINSIC),
avaliação técnica de métricas de qualidade (RMS, baseline, erros epipolares corrigidos, outliers)
e persistência em disco.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Set

import cv2
import numpy as np
import streamlit as st

from pages.medir_objeto import render_live_camera_pair
from src.calibration import (
    CALIBRATION_STORAGE_VERSION,
    CalibrationError,
    CameraCalibrationResult,
    ChessboardConfig,
    CornerDetectionResult,
    StereoCalibrationResult,
    StereoCornerResult,
    calibrate_stereo_system,
    check_pose_similarity,
    delete_saved_calibration_pair,
    detect_stereo_corners,
    list_saved_calibration_pairs,
    save_calibration_pair_to_disk,
)
from src.capture import StereoCameraCapture, StereoPair
from src.ui_components import (
    COLOR_BG_CARD,
    COLOR_BORDER,
    COLOR_PRIMARY,
    COLOR_TEXT_MAIN,
    COLOR_TEXT_MUTED,
    format_ptbr_num,
    get_chessboard_svg,
    inject_global_styles,
    render_header,
    render_html,
    render_metric_card,
    render_sidebar_hardware_and_params,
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


def render_calibration_page() -> None:
    """Renderiza a página completa de calibração geométrica estéreo."""
    inject_global_styles()
    render_sidebar_hardware_and_params(show_advanced=False)

    render_header(
        title="Calibração estéreo",
        subtitle="Painel de instrumentação geométrica e calibração intrínseca e extrínseca",
    )

    # Garante que o diretório de pares existe
    Path(PAIRS_DIR).mkdir(parents=True, exist_ok=True)

    # Carrega lista atual de pares salvos
    saved_pairs = list_saved_calibration_pairs(PAIRS_DIR)
    num_saved_pairs = len(saved_pairs)
    all_pair_ids = [p["pair_id"] for p in saved_pairs]

    # Estado de seleção de pares para calibração (permite excluir pares do treino sem apagá-los)
    if "selected_calib_pairs" not in st.session_state:
        st.session_state["selected_calib_pairs"] = all_pair_ids.copy()
    else:
        # Mantém apenas IDs que realmente existem no disco
        st.session_state["selected_calib_pairs"] = [
            pid for pid in st.session_state["selected_calib_pairs"] if pid in all_pair_ids
        ]
        # Se novos pares forem adicionados, inclui-os por padrão
        for pid in all_pair_ids:
            if pid not in st.session_state["selected_calib_pairs"]:
                st.session_state["selected_calib_pairs"].append(pid)

    selected_pairs_set: Set[str] = set(st.session_state["selected_calib_pairs"])
    num_selected_pairs = len(selected_pairs_set)

    # Estado de calibração ativa
    calib_res: Optional[StereoCalibrationResult] = st.session_state.get("calibration_result")
    if calib_res is None and Path(DEFAULT_CALIB_FILE).exists():
        try:
            calib_res = StereoCalibrationResult.load(DEFAULT_CALIB_FILE)
            st.session_state["calibration_result"] = calib_res
        except Exception as exc:
            logger.debug("Não foi possível pré-carregar calibração: %s", exc)

    # ------------------------------------------------------------------------
    # 1. Indicador de Etapas do Pipeline (Dinâmico)
    # ------------------------------------------------------------------------
    step2_color = "#14B8A6" if num_saved_pairs >= 10 else ("#F59E0B" if num_saved_pairs > 0 else "#64748B")
    step2_sub = f"{num_selected_pairs} ativos ({num_saved_pairs} salvos)"

    step3_color = "#14B8A6" if calib_res is not None else "#64748B"
    step3_sub = "Concluída" if calib_res is not None else "Pendente"

    step4_color = "#14B8A6" if calib_res is not None else "#64748B"
    step4_sub = f"RMS {calib_res.stereo_rms:.3f} px" if calib_res is not None else "Pendente"

    render_html(f"""
    <div style="display: flex; gap: 8px; margin-bottom: 1.25rem; overflow-x: auto;">
        <div style="flex: 1; min-width: 130px; background: #1E293B; border-top: 3px solid #14B8A6; padding: 8px 12px; border-radius: 4px;">
            <div style="font-size: 0.7rem; color: #14B8A6; font-weight: 700; text-transform: uppercase;">Etapa 1</div>
            <div style="font-size: 0.82rem; font-weight: 600; color: #F1F5F9;">Configuração</div>
            <div style="font-size: 0.7rem; color: #94A3B8;">Padrão definido</div>
        </div>
        <div style="flex: 1; min-width: 130px; background: #1E293B; border-top: 3px solid {step2_color}; padding: 8px 12px; border-radius: 4px;">
            <div style="font-size: 0.7rem; color: {step2_color}; font-weight: 700; text-transform: uppercase;">Etapa 2</div>
            <div style="font-size: 0.82rem; font-weight: 600; color: #CBD5E1;">Captura & Seleção</div>
            <div style="font-size: 0.7rem; color: #94A3B8;">{step2_sub}</div>
        </div>
        <div style="flex: 1; min-width: 130px; background: #1E293B; border-top: 3px solid {step3_color}; padding: 8px 12px; border-radius: 4px;">
            <div style="font-size: 0.7rem; color: {step3_color}; font-weight: 700; text-transform: uppercase;">Etapa 3</div>
            <div style="font-size: 0.82rem; font-weight: 600; color: #F1F5F9 if calib_res else #64748B;">Otimização</div>
            <div style="font-size: 0.7rem; color: #94A3B8;">{step3_sub}</div>
        </div>
        <div style="flex: 1; min-width: 130px; background: #1E293B; border-top: 3px solid {step4_color}; padding: 8px 12px; border-radius: 4px;">
            <div style="font-size: 0.7rem; color: {step4_color}; font-weight: 700; text-transform: uppercase;">Etapa 4</div>
            <div style="font-size: 0.82rem; font-weight: 600; color: #F1F5F9 if calib_res else #64748B;">Validação</div>
            <div style="font-size: 0.7rem; color: #94A3B8;">{step4_sub}</div>
        </div>
    </div>
    """)

    # ------------------------------------------------------------------------
    # 2. Configuração do Tabuleiro de Xadrez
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
                help="Dimensão física nominal do lado de cada quadrado do tabuleiro impresso (24 mm padrão).",
                key="calib_sq_size",
            )

        custom_spacing = st.checkbox(
            "Configurar espaçamentos independentes nos eixos X e Y (correção de distorção de impressão)",
            value=False,
            help="Ative se houver discrepância geométrica nas proporções da impressão do padrão físico.",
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
        <div style="text-align: center; padding: 0.5rem 0;">
            {get_chessboard_svg(width=160, height=112)}
            <div style="font-size: 0.72rem; color: #94A3B8; margin-top: 4px;">
                Padrão {cols_corners + 1} × {rows_corners + 1} quadrados ({cols_corners} × {rows_corners} cantos internos)
            </div>
            <div style="font-size: 0.68rem; color: #64748B; margin-top: 2px;">
                Espaçamento: {sq_x_val:.1f} × {sq_y_val:.1f} mm
            </div>
        </div>
        """)

    render_html("<div style='margin-top: 14px;'></div>")

    # ------------------------------------------------------------------------
    # 3. Painel de Câmeras e Ações de Coleta
    # ------------------------------------------------------------------------
    st.markdown("### Visualização das Câmeras e Coleta")
    render_live_camera_pair()

    render_html("<div style='margin-top: 16px;'></div>")

    # Painel de meta e amostragem
    with st.container(border=True):
        st.markdown(
            '<div style="font-weight: 600; font-size: 0.88rem; color: #F1F5F9; margin-bottom: 6px;">'
            'Amostragem de Pares Estéreo'
            '</div>',
            unsafe_allow_html=True,
        )

        col_prog1, col_prog2 = st.columns([1, 2])
        with col_prog1:
            render_html(
                render_metric_card(
                    "Pares Ativos",
                    f"{num_selected_pairs} / {num_saved_pairs}",
                    "selecionados para calibração",
                )
            )

        with col_prog2:
            target_pairs = st.slider("Meta de amostragem:", min_value=10, max_value=60, value=30, step=5)
            prog_percent = min(1.0, num_selected_pairs / target_pairs)
            st.progress(
                prog_percent,
                text=f"Progresso: {num_selected_pairs} de {target_pairs} pares ativos ({format_ptbr_num(prog_percent * 100, 0)}%)",
            )

        render_html("""
        <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 6px; line-height: 1.4;">
            💡 <b>Dicas de amostragem:</b> Mantenha o tabuleiro estático a cada captura. Varie a inclinação (±15° a ±30°),
            a distância (20 cm a 45 cm) e cubra o centro e os quatro quadrantes do campo de visão. Evite reflexos intensos.
        </div>
        """)

    render_html("<div style='margin-top: 14px;'></div>")

    # Botões de Ação de Captura e Calibração
    cam_active = (
        st.session_state.get("stereo_camera") is not None
        and st.session_state.get("camera_streaming", False)
    )

    b1, b2, b3 = st.columns(3)

    with b1:
        btn_capture = st.button(
            "📸 Capturar e validar par",
            width="stretch",
            type="primary",
            disabled=not cam_active,
            help="Captura o par atual da câmera, detecta os 54 cantos em ambas as imagens e salva se for válido.",
        )

    with b2:
        btn_test_detect = st.button(
            "🔍 Testar detecção (sem salvar)",
            width="stretch",
            disabled=not cam_active,
            help="Executa detecção rápida de cantos no frame atual para avaliar o enquadramento sem armazenar.",
        )

    with b3:
        btn_calibrate = st.button(
            "⚙️ Calibrar com pares ativos",
            width="stretch",
            disabled=(num_selected_pairs < 3),
            help="Executa a calibração com os pares selecionados, funcionando offline mesmo com câmeras desconectadas.",
        )

    # ------------------------------------------------------------------------
    # Processamento de Captura / Teste de Detecção (Online)
    # ------------------------------------------------------------------------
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
                        st.toast("Par de calibração capturado e validado com sucesso!", icon="✅")
                        st.rerun()
                    else:
                        st.toast("Detecção válida em ambas as câmeras!", icon="🎯")
                else:
                    st.error(f"Padrão não validado: {res.rejection_reason}")
            except Exception as exc:
                st.error(f"Erro na aquisição estéreo: {exc}")
                logger.error("Falha ao capturar par de calibração: %s", exc)

    # Exibição do feedback visual da última detecção
    last_res: Optional[StereoCornerResult] = st.session_state.get("last_detection_result")
    if last_res is not None:
        with st.expander("Inspeção visual da última detecção", expanded=True):
            col_vl, col_vr = st.columns(2)
            with col_vl:
                status_l = "✅ Padrão detectado" if last_res.left.found else "❌ Não detectado"
                method_l = f"({last_res.left.method_used})" if last_res.left.found else ""
                st.markdown(f"**Câmera Esquerda:** {status_l} {method_l}")
                if last_res.left.annotated_image is not None:
                    rgb_annot_l = cv2.cvtColor(last_res.left.annotated_image, cv2.COLOR_BGR2RGB)
                    st.image(rgb_annot_l, width="stretch")

            with col_vr:
                status_r = "✅ Padrão detectado" if last_res.right.found else "❌ Não detectado"
                method_r = f"({last_res.right.method_used})" if last_res.right.found else ""
                st.markdown(f"**Câmera Direita:** {status_r} {method_r}")
                if last_res.right.annotated_image is not None:
                    rgb_annot_r = cv2.cvtColor(last_res.right.annotated_image, cv2.COLOR_BGR2RGB)
                    st.image(rgb_annot_r, width="stretch")

    # ------------------------------------------------------------------------
    # Execução da Otimização de Calibração (100% Offline e compatível com subconjuntos)
    # ------------------------------------------------------------------------
    if btn_calibrate:
        if num_selected_pairs < 3:
            st.warning("São necessários no mínimo 3 pares selecionados para estimar a pose estéreo.")
        else:
            with st.spinner("Executando calibração estéreo offline com os pares selecionados..."):
                try:
                    objp = chessboard_config.generate_object_points()
                    objpoints_list = []
                    imgpoints_left = []
                    imgpoints_right = []
                    valid_ids = []
                    img_size: Optional[tuple[int, int]] = None

                    # Filtra apenas pares selecionados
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
                        calib_res = calibrate_stereo_system(
                            object_points=objpoints_list,
                            image_points_left=imgpoints_left,
                            image_points_right=imgpoints_right,
                            image_size=img_size,
                            chessboard_config=chessboard_config,
                            pair_ids=valid_ids,
                            fix_intrinsic=True,
                        )
                        # Salva automaticamente em data/calibration/stereo_calibration.npz
                        calib_res.save(DEFAULT_CALIB_FILE)
                        st.session_state["calibration_result"] = calib_res
                        st.toast("Calibração estéreo calculada e salva com sucesso!", icon="🎉")
                        st.rerun()

                except Exception as exc:
                    st.error(f"Falha durante o cálculo da calibração: {exc}")
                    logger.error("Erro na calibração estéreo: %s", exc)

    # ------------------------------------------------------------------------
    # Galeria dos Pares Coletados e Seleção de Subconjuntos
    # ------------------------------------------------------------------------
    with st.expander(
        f"Galeria de Pares e Seleção para Calibração ({num_selected_pairs} ativos de {num_saved_pairs} salvos)",
        expanded=False,
    ):
        if not saved_pairs:
            st.caption("Nenhum par salvo em data/calibration/pairs/ ainda.")
        else:
            col_sel_all, col_desel_all, col_sel_info = st.columns([1, 1, 2])
            with col_sel_all:
                if st.button("Selecionar todos", width="stretch"):
                    st.session_state["selected_calib_pairs"] = all_pair_ids.copy()
                    st.rerun()
            with col_desel_all:
                if st.button("Desmarcar todos", width="stretch"):
                    st.session_state["selected_calib_pairs"] = []
                    st.rerun()
            with col_sel_info:
                st.caption(
                    "Desmarque pares específicos para testar calibrações independentes sem apagar os arquivos."
                )

            st.markdown("<hr style='margin: 8px 0; border-color: #334155;'/>", unsafe_allow_html=True)

            for item in saved_pairs:
                pid = item["pair_id"]
                is_active = pid in selected_pairs_set
                col_g0, col_g1, col_g2, col_g3, col_g4 = st.columns([0.5, 1.5, 2.5, 2.5, 1])

                with col_g0:
                    chk = st.checkbox("", value=is_active, key=f"chk_{pid}")
                    if chk != is_active:
                        if chk:
                            if pid not in st.session_state["selected_calib_pairs"]:
                                st.session_state["selected_calib_pairs"].append(pid)
                        else:
                            if pid in st.session_state["selected_calib_pairs"]:
                                st.session_state["selected_calib_pairs"].remove(pid)
                        st.rerun()

                with col_g1:
                    status_badge = "<span style='color: #10B981; font-weight: 600;'>Ativo</span>" if is_active else "<span style='color: #64748B;'>Inativo</span>"
                    st.markdown(f"**{pid}**<br/>{status_badge}", unsafe_allow_html=True)

                with col_g2:
                    st.image(str(item["left_path"]), caption="Esq.", width="stretch")

                with col_g3:
                    st.image(str(item["right_path"]), caption="Dir.", width="stretch")

                with col_g4:
                    if st.button("🗑️ Excluir", key=f"del_{pid}", width="stretch"):
                        delete_saved_calibration_pair(pid, PAIRS_DIR)
                        if pid in st.session_state["selected_calib_pairs"]:
                            st.session_state["selected_calib_pairs"].remove(pid)
                        st.toast(f"Par {pid} excluído.", icon="🗑️")
                        st.rerun()

    render_html("<div style='margin-top: 24px;'></div>")

    # ------------------------------------------------------------------------
    # 4. Métricas e Parâmetros da Calibração
    # ------------------------------------------------------------------------
    st.markdown("### Métricas de Precisão Geométrica")

    if calib_res is not None:
        rms_l_str = f"{calib_res.left_camera.rms:.3f} px"
        rms_r_str = f"{calib_res.right_camera.rms:.3f} px"
        rms_s_str = f"{calib_res.stereo_rms:.3f} px"
        base_str = f"{calib_res.baseline_cm:.2f} cm"

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_html(render_metric_card("RMS Câmera Esq.", rms_l_str, "erro residual Zhang"))
        with m2:
            render_html(render_metric_card("RMS Câmera Dir.", rms_r_str, "erro residual Zhang"))
        with m3:
            render_html(render_metric_card("RMS Estéreo Total", rms_s_str, "reprojeção combinada"))
        with m4:
            render_html(render_metric_card("Baseline Estéreo", base_str, f"||T|| = {calib_res.baseline_meters:.4f} m"))

        render_html("<div style='margin-top: 14px;'></div>")

        # Avaliação de qualidade geométrica e orientações com referências heurísticas
        quality_level = "Alta Congruência" if calib_res.stereo_rms < 0.6 else ("Aceitável" if calib_res.stereo_rms < 1.0 else "Requer Atenção")
        quality_color = "#10B981" if calib_res.stereo_rms < 0.6 else ("#F59E0B" if calib_res.stereo_rms < 1.0 else "#EF4444")
        method_label = "Corrigido (desdistorção P=K)" if calib_res.epipolar_method == "undistorted_pinhole" else "LEGADO (distorcido)"

        render_html(f"""
        <div style="background:{COLOR_BG_CARD}; border-left: 4px solid {quality_color}; border-radius: 4px; padding: 10px 14px; margin-bottom: 1rem; font-size: 0.82rem;">
            <div style="font-weight: 600; color: {quality_color}; margin-bottom: 2px;">
                Avaliação Heurística de Qualidade Geométrica: {quality_level}
            </div>
            <div style="color: #94A3B8; line-height: 1.45;">
                • <b>Métricas Epipolares ({method_label}):</b> Média = <b>{calib_res.mean_epipolar_error:.3f} px</b> |
                  Mediana = <b>{calib_res.median_epipolar_error:.3f} px</b> |
                  P95 = <b>{calib_res.p95_epipolar_error:.3f} px</b> |
                  Máx = <b>{calib_res.max_epipolar_error:.3f} px</b>.<br/>
                • <b>Baseline físico estimado:</b> {calib_res.baseline_cm:.2f} cm (||T||). Calibração gerada com <b>{calib_res.num_pairs} pares</b>.<br/>
                • <i>Nota Metodológica:</i> Valores residuais de RMS e erro epipolar são referências heurísticas relativas de congruência matemática do modelo.
                  A <b>precisão dimensional real</b> de medição depende estritamente de validação experimental direta nas etapas de triangulação e reconstrução 3D.
            </div>
        </div>
        """)

        # Tabela de Resíduos por Captura e Identificação de Outliers
        with st.expander("Inspeção de Resíduos por Captura e Potenciais Outliers", expanded=False):
            st.markdown(
                "<div style='font-size:0.8rem; color:#94A3B8; margin-bottom:8px;'>"
                "Identifique capturas com resíduos elevados para refinamento do subconjunto ativo de calibração."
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
                tag_outlier = "⚠️ Outlier Potencial" if is_outlier else "✅ Normal"

                rows_data.append({
                    "Par": pid,
                    "RMS Esq. (px)": f"{err_l:.3f}",
                    "RMS Dir. (px)": f"{err_r:.3f}",
                    "Erro Epipolar (px)": f"{err_epi:.3f}",
                    "Diagnóstico": tag_outlier,
                })

            st.dataframe(rows_data, width="stretch")

        # Matrizes e Parâmetros Numéricos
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
                st.markdown("**Câmera Direita (K2, D2) & Relação Estéreo:**")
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
                f"onde $\\|T\\| = {calib_res.baseline_meters:.4f}\\text{{ m}}$ ({calib_res.baseline_cm:.2f} cm). "
                "$T$ representa a posição da origem da câmera esquerda expressa no referencial da câmera direita."
            )

        # Botão de exportação / recarregamento
        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            if st.button("💾 Salvar calibração em data/calibration/", width="stretch"):
                saved_path = calib_res.save(DEFAULT_CALIB_FILE)
                st.toast(f"Calibração salva em {saved_path.name}", icon="💾")
        with c_exp2:
            if st.button("🔄 Recarregar parâmetros do disco", width="stretch"):
                try:
                    loaded = StereoCalibrationResult.load(DEFAULT_CALIB_FILE)
                    st.session_state["calibration_result"] = loaded
                    st.toast("Parâmetros recarregados com sucesso!", icon="🔄")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Erro ao carregar calibração: {exc}")

    else:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_html(render_metric_card("RMS Câmera Esq.", "—", "erro residual em pixels"))
        with m2:
            render_html(render_metric_card("RMS Câmera Dir.", "—", "erro residual em pixels"))
        with m3:
            render_html(render_metric_card("RMS Estéreo Total", "—", "reprojeção combinada"))
        with m4:
            render_html(render_metric_card("Distância entre Câmeras", "—", "baseline estéreo (T)"))

        render_html("<div style='margin-top: 20px;'></div>")

        with st.expander("Matrizes intrínsecas, coeficientes de distorção e pose relativa", expanded=False):
            render_html("""
            <div style="font-size:0.8rem; color:#94A3B8; margin-bottom:0.75rem;">
                Os parâmetros calculados estarão disponíveis para inspeção técnica após a calibração com o padrão físico.
            </div>
            """)


if __name__ == "__main__":
    render_calibration_page()
