"""Vistas de la interfaz: una función por región de la pantalla.

Las vistas sólo dibujan. Las acciones de los botones están en
``tutor.ui.controlador`` y las reglas del tutor en ``tutor.sesion``.
"""

import matplotlib.pyplot as plt
import streamlit as st
from streamlit_ace import st_ace

from tutor import config, difuso, sesion
from tutor.ui import controlador

COLORES_NIVEL = {"novato": "green", "intermedio": "orange", "avanzado": "violet"}

# Título de la consola según (etapa, ok) de la última Retroalimentacion.
TITULOS_CONSOLA = {
    ("compilacion", True): "Compilar: no hay errores de sintaxis.",
    ("compilacion", False): "Error de sintaxis: el código no se ejecutó.",
    ("ejecucion", True): "Ejecutar: el programa terminó sin errores.",
    ("ejecucion", False): "Ejecutar: el programa terminó con un error.",
    ("entrega", True): "Entregar: pasaste todos los casos de prueba.",
    ("entrega", False): "Entregar: no pasaste todos los casos de prueba.",
}

COMO_FUNCIONA = f"""
1. Lee el problema y escribe tu solución en el editor.
2. **Compilar** revisa la sintaxis, **Ejecutar** corre tu programa con la entrada que
   escribas y **Entregar** lo prueba con los casos de prueba.
3. Se miden tu **tiempo**, tus **errores** (cada compilación o ejecución con error y cada
   entrega incorrecta) y tus **ayudas** (cada pregunta que el tutor responde).
4. Al terminar, el tutor combina esas tres medidas y decide tu siguiente nivel. Sube o
   baja como máximo un nivel por problema.
5. **Me rindo** termina el problema y se evalúa con el peor caso
   ({config.TIEMPO_MAXIMO:.0f} min y {config.ERRORES_MAXIMOS} errores).
6. Si activas la **cámara**, el tutor también estima tu **frustración**. Nunca sube tu
   nivel: si te ve muy frustrado, frena la subida o baja un nivel para que recuperes
   la confianza.

Las pistas que aparecen bajo un error de Python no cuentan como ayuda.
"""

AVISO_CAMARA = ("Toma una foto cada 5 s mientras resuelves un problema y estima qué tan "
                "frustrado te ves. Las fotos se analizan en tu computadora y se descartan al "
                "instante: no se guardan ni se envían a ningún lado. Sólo se guarda un número "
                "por foto, y la cámara se apaga al terminar cada problema.")

AVISO_VIDEO = ("Muestra lo que ve la cámara con el rostro detectado, la emoción y el % de "
               "emoción negativa. Es sólo para que veas cómo funciona: la frustración se "
               "sigue calculando con una foto cada 5 s y el video no se guarda.")

# Texto que se muestra según MonitorEmociones.estado.
ESTADOS_CAMARA = {
    "iniciando": ":hourglass_flowing_sand: Encendiendo la cámara...",
    "sin_camara": ":warning: No se pudo abrir la cámara (¿la está usando otra aplicación?). "
                  "El tutor sigue funcionando sin medir la frustración.",
    "sin_pesos": ":warning: No se pudo cargar el reconocedor de emociones (faltan los pesos "
                 "y no hay internet para descargarlos). El tutor sigue funcionando sin él.",
    "apagado": ":no_entry_sign: Apagada: se enciende cuando empieza un problema.",
}


def _badge_nivel(nivel):
    """Dibuja el nivel como una insignia de color."""
    st.badge(nivel.capitalize(), color=COLORES_NIVEL[nivel])


# --- Barra lateral y encabezado ---

def barra_lateral():
    """Dibuja la barra lateral: nivel, métricas, ayuda, historial resumido y créditos.

    Las métricas van aquí y no arriba del problema porque la barra lateral siempre
    está a la vista y así el área principal cabe en la pantalla sin desplazarse.
    """
    with st.sidebar:
        st.subheader("Tu nivel")
        _badge_nivel(st.session_state.nivel)
        st.caption("Nivel de tu siguiente problema. Se ajusta según tu desempeño cada vez "
                   "que terminas uno.")
        sugerido = st.session_state.nivel_sugerido
        if sugerido and sugerido != st.session_state.nivel:
            st.caption(f":warning: Lo elegiste manualmente; el sistema sugería **{sugerido}**.")
        with st.expander("Cambiar nivel manualmente"):
            st.selectbox("Nivel del siguiente problema", config.NIVELES, key="nivel")

        st.subheader("Este problema")
        metricas()
        st.toggle(":camera: Usar cámara", key="usar_camara",
                  on_change=controlador.actualizar_camara, help=AVISO_CAMARA)
        if st.session_state.usar_camara:
            estado_camara()
            st.toggle(":eye: Ver la cámara", key="ver_camara",
                      on_change=controlador.actualizar_camara, help=AVISO_VIDEO)
            if st.session_state.ver_camara:
                # El navegador recibe el video directo del servidor MJPEG y lo
                # redibuja solo: Streamlit sólo pone la etiqueta una vez.
                st.html(f'<img src="{controlador.url_video()}" alt="Video de la cámara" '
                        'style="width: 100%; border-radius: 0.5rem;">')

        with st.expander(":question: ¿Cómo funciona?"):
            st.markdown(COMO_FUNCIONA)

        if st.session_state.historial:
            st.subheader("Historial")
            st.dataframe([{"#": i, "nivel": f["nivel"], "resuelto": f["resuelto"],
                           "siguiente": f["siguiente"]}
                          for i, f in enumerate(st.session_state.historial, start=1)],
                         hide_index=True)

        with st.expander(":information_source: Acerca de"):
            st.caption(f"Problemas generados con {config.MODELO_PROBLEMAS} y tutor con "
                       f"{config.MODELO_CHAT} (Groq).")


@st.fragment(run_every=1)
def metricas():
    """Dibuja tiempo, errores y ayudas en la barra lateral; se redibuja sola cada segundo."""
    st.metric(":hourglass_flowing_sand: Tiempo", f"{controlador.minutos_transcurridos():.1f} min",
              border=True, help="Corre desde que aparece el problema hasta que lo entregas "
                                "correctamente o te rindes.")
    m_errores, m_ayudas = st.columns(2)  # la barra es angosta: dos por fila
    m_errores.metric(":x: Errores", st.session_state.errores, border=True,
                     help="Suma 1 cada compilación o ejecución con error y cada entrega "
                          "incorrecta.")
    m_ayudas.metric(":bulb: Ayudas", st.session_state.ayudas, border=True,
                    help="Suma 1 cada pregunta que el tutor responde.")


@st.fragment(run_every=2)
def estado_camara():
    """Dibuja el estado de la cámara; se redibuja solo para ver cuando termina de encender.

    No muestra el valor de la frustración mientras se resuelve: verlo subir
    podría distraer o estresar más al estudiante. Se muestra en el resultado.
    """
    monitor = controlador.monitor_emociones()
    if monitor.estado == "activo":
        n = monitor.num_muestras
        st.caption(f":red_circle: Cámara activa · {n} {'foto' if n == 1 else 'fotos'} "
                   "con tu rostro en este problema")
    else:
        st.caption(ESTADOS_CAMARA[monitor.estado])


# --- Generación del problema y resultado (arriba, donde mira el estudiante) ---

def generacion():
    """Genera el problema pendiente mostrando el avance, y muestra avisos o errores."""
    if st.session_state.generando:
        with st.status("Preparando tu problema...", expanded=False) as avance:
            listo = controlador.generar_pendiente(avance)
            avance.update(label="Problema listo" if listo else "No se pudo generar el problema",
                          state="complete" if listo else "error")
        if listo:
            st.rerun()  # redibuja la página completa con el problema nuevo

    if st.session_state.aviso_generacion and not st.session_state.terminado:
        st.info(f":package: {st.session_state.aviso_generacion}")

    error = st.session_state.error_llm
    if error:
        with st.container(border=True):
            st.error(error["mensaje"])
            st.button(":arrows_counterclockwise: Reintentar",
                      on_click=controlador.al_pedir_problema)
            with st.expander("Detalle técnico"):
                st.code(error["detalle"], language="text")


def resultado():
    """Dibuja la decisión del sistema difuso cuando el problema terminó."""
    r = st.session_state.resultado
    if not (st.session_state.terminado and r):
        return

    with st.container(border=True):
        if r.resuelto:
            st.success(f":tada: ¡Problema resuelto en {r.tiempo:.1f} min!")
        else:
            st.warning(":white_flag: Te rendiste. Se evaluó con el peor caso.")

        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        with c1:
            st.markdown(sesion.explicar_resultado(r, st.session_state.nivel_problema))
            animo = sesion.mensaje_animo(r)
            if animo:
                st.info(f":seedling: {animo}")
            st.progress(r.puntaje / 10, text=f"Tu puntaje: {r.puntaje:.1f} de 10")
            st.caption(" · ".join(f"{nombre} de {a:.0f} a {b:.0f}"
                                  for nombre, (a, b) in difuso.zonas_puntaje().items())
                       + " (las zonas se traslapan)")
        with c2:
            st.button(":arrow_right: Siguiente problema", type="primary", width="stretch",
                      on_click=controlador.al_pedir_problema,
                      disabled=st.session_state.generando)

        with st.expander(":brain: Ver cómo se calculó tu nivel"):
            d1, d2 = st.columns([2, 3])
            with d1:
                frustracion = ("no medida" if r.frustracion is None
                               else f"{r.frustracion:.2f}")
                st.markdown(f"**Entradas:** tiempo = {r.tiempo:.1f} min · "
                            f"errores = {r.errores} · ayudas = {r.ayudas} · "
                            f"frustración = {frustracion}")
                st.markdown("**1. Fuzzificación** (grado de pertenencia de cada entrada)")
                st.dataframe(difuso.tabla_fuzzificacion(r.tiempo, r.errores, r.ayudas,
                                                        r.frustracion),
                             hide_index=True)
            with d2:
                figura = difuso.figura_salida(r.tiempo, r.errores, r.ayudas, r.frustracion)
                st.pyplot(figura)
                plt.close(figura)
            st.markdown("**2. Reglas activadas** (fuerza = mínimo de los antecedentes; "
                        "\"no\" = 1 − grado)")
            st.dataframe(difuso.reglas_activadas(r.tiempo, r.errores, r.ayudas, r.frustracion),
                         hide_index=True)
            st.markdown("**3 y 4. Agregación** (máximo de los conjuntos recortados) y "
                        f"**defuzzificación** por centroide = {r.valor:.2f}: ver la gráfica.")
            st.caption(f"El centroide sólo puede ir de {difuso.CENTROIDE_MINIMO:.2f} a "
                       f"{difuso.CENTROIDE_MAXIMO:.2f}; tu puntaje de arriba es ese mismo valor "
                       f"en una escala de 0 a 10 ({r.puntaje:.1f}). El nivel se decide con el "
                       "centroide.")


# --- Columna izquierda: problema y tutor ---

def problema_y_tutor(p, bloqueado):
    """Dibuja la bienvenida, o el problema y el chat en pestañas.

    Args:
        p: ``Problema`` actual, o None si todavía no hay.
        bloqueado: True si no se puede interactuar (sin problema o ya terminado).
    """
    if p is None:
        with st.container(border=True):
            st.subheader(":wave: Bienvenido")
            st.markdown("Empiezas en nivel **novato**; puedes cambiarlo en la barra lateral. "
                        "Abre **¿Cómo funciona?** para ver cómo se mide tu avance.")
            st.button(":game_die: Generar mi primer problema", type="primary",
                      on_click=controlador.al_pedir_problema,
                      disabled=st.session_state.generando)
        return

    pestana_problema, pestana_tutor = st.tabs([":notebook_with_decorative_cover: Problema",
                                               ":robot: Tutor"])
    with pestana_problema:
        _problema(p)
    with pestana_tutor:
        # Lo esencial del enunciado también aquí, para no cambiar de pestaña al leer una pista.
        st.caption(f"**{p.titulo}** · Entrada: {p.formato_entrada} · Salida: {p.formato_salida}")
        _chat(bloqueado)


def _problema(p):
    """Dibuja el enunciado y los ejemplos.

    Las correcciones del validador no se muestran: los casos ya llegan corregidos y
    avisarlo sólo le restaría confianza al estudiante.
    """
    st.subheader(p.titulo)
    _badge_nivel(st.session_state.nivel_problema)
    st.markdown(p.descripcion)
    st.markdown(f"**Entrada:** {p.formato_entrada}")
    st.markdown(f"**Salida:** {p.formato_salida}")
    e1, e2 = st.columns(2)
    e1.markdown("**Ejemplo de entrada**")
    e1.code(p.ejemplo_entrada or "(ninguna)", language="text")
    e2.markdown("**Ejemplo de salida**")
    e2.code(p.ejemplo_salida, language="text")


def _chat(bloqueado):
    """Dibuja la conversación con el tutor y procesa la pregunta nueva."""
    mensajes = st.container(height=380, autoscroll=True)
    with mensajes:
        if not st.session_state.chat:
            st.caption("Pregunta lo que necesites: el tutor da pistas, no la solución. "
                       "Cada pregunta respondida cuenta como una ayuda.")
        for mensaje in st.session_state.chat:
            with st.chat_message(mensaje["role"]):
                st.markdown(mensaje["content"])

    pregunta = st.chat_input("¿Por qué me sale TypeError?", disabled=bloqueado)
    if pregunta:
        with mensajes:
            with st.chat_message("user"):
                st.markdown(pregunta)
            with st.chat_message("assistant"):
                with st.spinner("El tutor está pensando..."):
                    respuesta, aviso = controlador.preguntar(pregunta)
                if aviso:
                    st.warning(aviso)
                else:
                    st.markdown(respuesta)


# --- Columna derecha: editor y consola ---

def editor_y_consola(p, bloqueado):
    """Dibuja el editor, los botones de acción y la consola.

    Args:
        p: ``Problema`` actual, o None si todavía no hay.
        bloqueado: True si los botones deben estar deshabilitados.
    """
    codigo = st_ace(
        value=p.codigo_inicial if p else "# Escribe tu solución aquí\n",
        language="python",
        theme="monokai",
        height=250,
        tab_size=4,
        auto_update=True,
        readonly=st.session_state.terminado,  # no se edita un problema terminado
        key=f"editor_{st.session_state.id_problema}",  # editor nuevo por problema
    )
    if codigo is not None:
        st.session_state.codigo = codigo

    with st.container(horizontal=True, wrap=True):
        st.button(":mag: Compilar", on_click=controlador.al_compilar, disabled=bloqueado,
                  help="Revisa la sintaxis sin ejecutar.")
        st.button(":arrow_forward: Ejecutar", on_click=controlador.al_ejecutar,
                  disabled=bloqueado, help="Corre tu programa con la entrada de la consola.")
        st.button(":white_check_mark: Entregar", on_click=controlador.al_entregar,
                  disabled=bloqueado, type="primary",
                  help="Corre los casos de prueba. Si pasas todos, el problema se da por resuelto.")
        with st.popover(":white_flag: Me rindo", disabled=bloqueado):
            st.markdown(f"¿Seguro? El problema termina y se evalúa con el **peor caso**: "
                        f"{config.TIEMPO_MAXIMO:.0f} min y al menos "
                        f"{config.ERRORES_MAXIMOS} errores.")
            st.button("Sí, me rindo", on_click=controlador.al_rendirse, type="primary",
                      disabled=bloqueado)

    _consola()


def _consola():
    """Dibuja la consola: entrada, salida, pista de error y resultado de cada caso."""
    resultados = st.session_state.resultados_pruebas
    titulo_casos = ":test_tube: Casos de prueba"
    if resultados:
        titulo_casos += f" ({sum(r['paso'] for r in resultados)}/{len(resultados)})"
    pestana_salida, pestana_casos = st.tabs([":computer: Salida", titulo_casos])

    with pestana_salida:
        ok = st.session_state.consola_ok
        if ok is not None:
            titulo = TITULOS_CONSOLA[(st.session_state.consola_etapa, ok)]
            if ok:
                st.success(titulo)
            else:
                st.error(titulo)
        # Entrada y salida lado a lado: los botones quedan pegados al editor y el
        # resultado de cada acción se ve sin desplazarse.
        c_entrada, c_salida = st.columns([2, 3])
        p = st.session_state.problema
        c_entrada.text_area("Entrada para Ejecutar (lo que leerá input(), un dato por línea)",
                            value=p.ejemplo_entrada if p else "", height=120,
                            key=controlador.clave_entrada())
        with c_salida:
            st.caption("Salida")
            st.code(st.session_state.consola, language="text")
        if ok is False:
            pista = sesion.pista_error(st.session_state.consola)
            if pista:
                st.info(f":bulb: **Pista:** {pista}")

    with pestana_casos:
        if not resultados:
            st.caption("Aquí verás el resultado de cada caso cuando presiones Entregar.")
        for i, r in enumerate(resultados or [], start=1):
            with st.expander(f"{':white_check_mark:' if r['paso'] else ':x:'} Caso {i}",
                             expanded=not r["paso"]):
                st.caption("Entrada")
                st.code(r["entrada"] or "(vacía)", language="text")
                st.caption("Salida esperada")
                st.code(r["esperada"], language="text")
                st.caption("Tu salida")
                st.code(r["obtenida"], language="text")


def historial():
    """Dibuja la tabla completa del historial de la sesión, si hay problemas terminados."""
    if st.session_state.historial:
        with st.expander("Historial completo de la sesión"):
            st.dataframe(st.session_state.historial, hide_index=True)
