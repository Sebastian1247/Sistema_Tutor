"""Punto de entrada de la aplicación Streamlit.

Uso:
    streamlit run app.py

Sólo acomoda las regiones de la página. La lógica está en el paquete ``tutor``
y el estado, las acciones y las vistas en ``tutor.ui``.
"""

import matplotlib

matplotlib.use("Agg")  # gráficas sin ventanas: Streamlit las dibuja

import streamlit as st  # noqa: E402

# set_page_config debe ser la primera llamada de Streamlit, antes de importar las vistas.
st.set_page_config(page_title="Tutor de Python", page_icon=":snake:", layout="wide")

from tutor.ui import controlador, vistas  # noqa: E402

controlador.iniciar_estado()
# Menos margen arriba (el de Streamlit es muy grande): así el editor, los botones
# y la consola caben en una pantalla de escritorio sin desplazarse.
st.html("<style>[data-testid='stMainBlockContainer'] {padding-top: 2.5rem;}</style>")
vistas.barra_lateral()

st.header(":snake: Tutor de programación en Python")
vistas.generacion()  # avance o error al generar un problema
vistas.resultado()  # decisión del sistema difuso al terminar

p = st.session_state.problema
bloqueado = p is None or st.session_state.terminado

col_problema, col_codigo = st.columns([2, 3], gap="medium")
with col_problema:
    vistas.problema_y_tutor(p, bloqueado)
with col_codigo:
    vistas.editor_y_consola(p, bloqueado)

vistas.historial()
