"""Pruebas del reconocimiento de emociones, sin cámara ni TensorFlow.

La cámara y la red se reemplazan por versiones falsas: así las pruebas corren
en cualquier computadora y en milisegundos.
"""

import time

import numpy as np
import pytest

from tutor import emociones


def una_emocion(clase):
    """Probabilidades con 100 % en una sola emoción."""
    probabilidades = np.zeros(len(emociones.CLASES))
    probabilidades[emociones.CLASES.index(clase)] = 1.0
    return probabilidades


class CamaraFalsa:
    """Imita a ``cv2.VideoCapture``: entrega cuadros negros o falla al leer."""

    def __init__(self, abierta=True, lecturas_ok=True):
        self.abierta = abierta
        self.lecturas_ok = lecturas_ok
        self.liberada = False

    def isOpened(self):  # noqa: N802 (mismo nombre que en OpenCV)
        return self.abierta

    def read(self):
        return self.lecturas_ok, np.zeros((120, 160, 3), dtype=np.uint8)

    def release(self):
        self.liberada = True


def crear_monitor(resultados, camara=None, intervalo=60):
    """Monitor cuyo analizador entrega ``resultados`` en orden (``None`` = sin rostro)."""
    pendientes = iter(resultados)
    camara = camara or CamaraFalsa()
    return emociones.MonitorEmociones(
        abrir_camara=lambda: camara,
        crear_analizador=lambda: lambda cuadro: next(pendientes),
        intervalo=intervalo,
    )


# --- Funciones de análisis ---

@pytest.mark.parametrize("clase", ["angry", "disgust", "fear", "sad"])
def test_emociones_negativas_cuentan_completas(clase):
    assert emociones.probabilidad_negativa(una_emocion(clase)) == pytest.approx(1.0)


@pytest.mark.parametrize("clase", ["happy", "neutral", "surprise"])
def test_emociones_no_negativas_no_cuentan(clase):
    assert emociones.probabilidad_negativa(una_emocion(clase)) == pytest.approx(0.0)


def test_probabilidad_negativa_suma_las_cuatro_negativas():
    probabilidades = [0.1, 0.05, 0.1, 0.2, 0.3, 0.15, 0.1]  # orden de CLASES
    assert emociones.probabilidad_negativa(probabilidades) == pytest.approx(0.4)


def test_preparar_rostro_tiene_la_forma_y_escala_de_la_red():
    gris = np.full((200, 300), 255, dtype=np.uint8)
    rostro = emociones.preparar_rostro(gris, (50, 20, 100, 120))
    assert rostro.shape == (1, emociones.TAMANO, emociones.TAMANO, 1)
    assert rostro.dtype == np.float32
    assert rostro.max() == pytest.approx(1.0)


class DetectorFalso:
    """Imita a ``cv2.CascadeClassifier`` con cajas fijas."""

    def __init__(self, cajas):
        self.cajas = cajas

    def detectMultiScale(self, gris, **opciones):  # noqa: N802 (nombre de OpenCV)
        return self.cajas


def test_analizar_cuadro_sin_rostro_regresa_none():
    cuadro = np.zeros((120, 160, 3), dtype=np.uint8)
    assert emociones.analizar_cuadro(cuadro, modelo=None, detector=DetectorFalso([])) is None


def test_analizar_cuadro_usa_el_rostro_mas_grande():
    # Mitad izquierda negra (cara chica), mitad derecha blanca (cara grande).
    cuadro = np.zeros((100, 200, 3), dtype=np.uint8)
    cuadro[:, 100:] = 255
    recibidos = []

    def modelo(rostro, training):
        recibidos.append(rostro)
        return una_emocion("happy")[np.newaxis, :]

    detector = DetectorFalso([(10, 10, 20, 20), (110, 10, 80, 80)])
    probabilidades = emociones.analizar_cuadro(cuadro, modelo, detector)
    assert probabilidades.argmax() == emociones.CLASES.index("happy")
    assert recibidos[0].mean() == pytest.approx(1.0)  # analizó la cara blanca (grande)


# --- MonitorEmociones ---

def test_sin_muestras_la_frustracion_es_none():
    assert crear_monitor([]).frustracion() is None


def test_frustracion_es_el_promedio_de_las_muestras():
    monitor = crear_monitor([una_emocion("angry"), una_emocion("neutral"),
                             una_emocion("sad"), una_emocion("happy")])
    assert monitor.preparar()
    for _ in range(4):
        monitor.muestrear()
    assert monitor.num_muestras == 4
    assert monitor.frustracion() == pytest.approx(0.5)


def test_fotos_sin_rostro_no_cuentan():
    monitor = crear_monitor([None, una_emocion("fear"), None])
    monitor.preparar()
    for _ in range(3):
        monitor.muestrear()
    assert monitor.num_muestras == 1
    assert monitor.frustracion() == pytest.approx(1.0)


def test_lectura_fallida_de_la_camara_no_cuenta():
    monitor = crear_monitor([una_emocion("angry")], camara=CamaraFalsa(lecturas_ok=False))
    monitor.preparar()
    assert monitor.muestrear() is None
    assert monitor.frustracion() is None


def test_reiniciar_borra_las_muestras_del_problema_anterior():
    monitor = crear_monitor([una_emocion("angry")])
    monitor.preparar()
    monitor.muestrear()
    monitor.reiniciar()
    assert monitor.num_muestras == 0
    assert monitor.frustracion() is None


def test_sin_camara_queda_en_estado_sin_camara():
    camara = CamaraFalsa(abierta=False)
    monitor = crear_monitor([], camara=camara)
    assert not monitor.preparar()
    assert monitor.estado == "sin_camara"
    assert camara.liberada


def test_sin_pesos_queda_en_estado_sin_pesos():
    def sin_pesos():
        raise FileNotFoundError("no hay pesos")

    monitor = emociones.MonitorEmociones(abrir_camara=CamaraFalsa, crear_analizador=sin_pesos)
    assert not monitor.preparar()
    assert monitor.estado == "sin_pesos"


def test_el_hilo_toma_fotos_y_libera_la_camara_al_detenerse():
    camara = CamaraFalsa()
    monitor = crear_monitor([una_emocion("sad")] * 1000, camara=camara, intervalo=0.01)
    monitor.iniciar()
    limite = time.monotonic() + 5
    while monitor.num_muestras < 3 and time.monotonic() < limite:
        time.sleep(0.01)
    monitor.detener()

    assert monitor.num_muestras >= 3
    assert monitor.frustracion() == pytest.approx(1.0)
    assert monitor.estado == "apagado"
    assert camara.liberada


def test_una_foto_con_error_no_detiene_el_hilo():
    resultados = iter([RuntimeError("foto dañada")] + [una_emocion("happy")] * 1000)

    def analizador(cuadro):
        resultado = next(resultados)
        if isinstance(resultado, Exception):
            raise resultado
        return resultado

    monitor = emociones.MonitorEmociones(abrir_camara=CamaraFalsa,
                                         crear_analizador=lambda: analizador, intervalo=0.01)
    monitor.iniciar()
    limite = time.monotonic() + 5
    while monitor.num_muestras < 2 and time.monotonic() < limite:
        time.sleep(0.01)
    monitor.detener()
    assert monitor.num_muestras >= 2
