"""Aplicação principal do PackMeasure — Sistema de medição 3D e recomendação de embalagens."""

from __future__ import annotations

import streamlit as st

from src.session import ensure_app_session_state
from src.ui_components import inject_global_styles

# Configuração global de página
st.set_page_config(
    page_title="PackMeasure",
    page_icon=":material/deployed_code:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Injeção dos estilos CSS padronizados do tema
inject_global_styles()

# Inicialização idempotente do estado compartilhado e sessão física
ensure_app_session_state()

# Configuração de navegação multipage com ícones minimalistas Material Symbols
pages = [
    st.Page(
        "pages/medir_objeto.py",
        title="Medir objeto",
        icon=":material/view_in_ar:",
        default=True,
    ),
    st.Page(
        "pages/calibracao.py",
        title="Calibração",
        icon=":material/tune:",
    ),
    st.Page(
        "pages/catalogo.py",
        title="Catálogo de embalagens",
        icon=":material/inventory_2:",
    ),
]

nav = st.navigation(pages)
nav.run()
