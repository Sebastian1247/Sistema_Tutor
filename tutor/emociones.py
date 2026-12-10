"""Reconocimiento de emociones en el rostro con una CNN entrenada en FER2013.

La red se define aquí una sola vez para que el script de entrenamiento y el
tutor usen exactamente la misma: si cada uno la escribiera por su cuenta, un
cambio en uno haría que los pesos ya no cargaran en el otro.

Los pesos (31 MB) no están en git: git guarda una copia completa de cada
versión de un binario, y cada reentrenamiento haría crecer el repositorio. Se
publican en GitHub Releases y se descargan la primera vez que se necesitan.

Para el tutor, ``MonitorEmociones`` toma una foto cada pocos segundos mientras
el estudiante resuelve un problema y calcula su frustración: el promedio de la
probabilidad de emociones negativas. Se promedian muchas fotos porque la red
confunde una cara neutral con una negativa en cerca del 23 % de los casos.
"""

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RUTA_PESOS = RAIZ / "modelos" / "emociones.weights.h5"
URL_PESOS = ("https://github.com/Sebastian1247/Sistema_Tutor/releases/download/"
             "emociones-v1/emociones.weights.h5")
# Huella SHA-256 del archivo publicado: si la descarga llega dañada o alterada,
# Keras la rechaza en lugar de cargar pesos incorrectos.
SHA256_PESOS = "51841c3314aa3d194dcdc2dd923b81ae5459c2fc9ac1bd011176b0dd2d55d909"
TAMANO = 48  # FER2013 usa rostros de 48x48 píxeles en escala de grises

# Orden de las salidas de la red. Keras numera las clases según el orden
# alfabético de las carpetas del dataset, así que esta lista DEBE seguir ese
# orden: con otro orden, la salida "neutral" se leería, por ejemplo, como "sad".
CLASES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NOMBRES = {
    "angry": "Enojo",
    "disgust": "Disgusto",
    "fear": "Miedo",
    "happy": "Felicidad",
    "neutral": "Neutro",
    "sad": "Tristeza",
    "surprise": "Sorpresa",
}

# Emociones que cuentan como frustración. La sorpresa no cuenta: es ambigua.
NEGATIVAS = ["angry", "disgust", "fear", "sad"]
INDICES_NEGATIVAS = [CLASES.index(clase) for clase in NEGATIVAS]

INTERVALO_CAPTURA = 5.0  # segundos entre fotos


def crear_modelo():
    """Construye la CNN, compilada y sin pesos entrenados.

    TensorFlow se importa aquí y no al inicio del módulo porque tarda varios
    segundos en cargar; así sólo se paga ese costo cuando de verdad se usa la red.

    Returns:
        Modelo de Keras que recibe lotes de forma ``(n, 48, 48, 1)`` con valores
        entre 0 y 1 y devuelve la probabilidad de cada una de las 7 clases.
    """
    import tensorflow as tf
    from keras import layers, models

    modelo = models.Sequential([
        layers.Input(shape=(TAMANO, TAMANO, 1)),

        # Bloque convolucional 1
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # Bloque convolucional 2
        layers.Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # Clasificador denso
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(len(CLASES), activation="softmax"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def descargar_pesos():
    """Descarga los pesos publicados en GitHub Releases a ``modelos/``.

    Returns:
        Ruta del archivo descargado.

    Raises:
        Exception: Si no hay conexión o la huella SHA-256 no coincide.
    """
    from tensorflow.keras.utils import get_file

    return Path(get_file(RUTA_PESOS.name, URL_PESOS, file_hash=SHA256_PESOS,
                         cache_dir=RAIZ, cache_subdir=RUTA_PESOS.parent.name))


def cargar_modelo(ruta=RUTA_PESOS):
    """Crea la red y le carga los pesos entrenados.

    Si los pesos no existen y ``ruta`` es la de por defecto, los descarga. Un
    archivo que ya existe no se vuelve a descargar ni a comprobar, para no
    reemplazar los pesos de un reentrenamiento local.

    Args:
        ruta: Archivo ``.weights.h5`` generado por ``scripts/entrenar_emociones.py``.

    Returns:
        Modelo de Keras listo para predecir.

    Raises:
        FileNotFoundError: Si ``ruta`` no es la de por defecto y no existe.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        if ruta != RUTA_PESOS:
            raise FileNotFoundError(f"No existe {ruta}.")
        ruta = descargar_pesos()
    modelo = crear_modelo()
    modelo.load_weights(ruta)
    return modelo


def crear_detector():
    """Crea el detector de rostros Haar que trae OpenCV 4."""
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detectar_rostros(gris, detector):
    """Regresa las cajas ``(x, y, ancho, alto)`` de los rostros en una imagen gris."""
    return detector.detectMultiScale(gris, scaleFactor=1.3, minNeighbors=5)


def preparar_rostro(gris, caja):
    """Recorta un rostro y lo deja como lo espera la red.

    Args:
        gris: Imagen completa en escala de grises.
        caja: ``(x, y, ancho, alto)`` del rostro.

    Returns:
        Arreglo de forma ``(1, 48, 48, 1)`` con valores entre 0 y 1, igual que
        las imágenes con las que se entrenó la red.
    """
    x, y, ancho, alto = caja
    rostro = cv2.resize(gris[y:y + alto, x:x + ancho], (TAMANO, TAMANO))
    return rostro.astype("float32")[np.newaxis, :, :, np.newaxis] / 255.0


def predecir(modelo, rostro):
    """Regresa la probabilidad de cada emoción, en el orden de ``CLASES``.

    Llama al modelo directamente en lugar de usar ``modelo.predict``, que está
    pensado para lotes grandes y tarda más con una sola imagen.
    """
    return np.asarray(modelo(rostro, training=False))[0]


def probabilidad_negativa(probabilidades):
    """Suma la probabilidad de las emociones de ``NEGATIVAS`` (un valor de 0 a 1)."""
    return float(np.sum(np.asarray(probabilidades)[INDICES_NEGATIVAS]))


def analizar_cuadro(cuadro, modelo, detector):
    """Clasifica la emoción del rostro más grande de una foto de la cámara.

    Se usa el rostro más grande porque normalmente es el del estudiante, el más
    cercano a la cámara; las caras al fondo no deben contar.

    Args:
        cuadro: Foto en color (BGR, como la entrega OpenCV).
        modelo: Red de ``cargar_modelo``.
        detector: Detector de ``crear_detector``.

    Returns:
        Probabilidades de las 7 emociones, o ``None`` si no hay ningún rostro.
    """
    gris = cv2.cvtColor(cuadro, cv2.COLOR_BGR2GRAY)
    rostros = detectar_rostros(gris, detector)
    if len(rostros) == 0:
        return None
    caja = max(rostros, key=lambda r: r[2] * r[3])
    return predecir(modelo, preparar_rostro(gris, caja))


def _abrir_camara_web():
    """Abre la cámara principal. En Windows, DirectShow la abre más rápido."""
    if sys.platform == "win32":
        return cv2.VideoCapture(0, cv2.CAP_DSHOW)
    return cv2.VideoCapture(0)


def _crear_analizador_red():
    """Carga la red y el detector y regresa una función ``cuadro -> probabilidades``."""
    modelo, detector = cargar_modelo(), crear_detector()
    return lambda cuadro: analizar_cuadro(cuadro, modelo, detector)


class MonitorEmociones:
    """Toma fotos en segundo plano y calcula la frustración del estudiante.

    Es una clase porque guarda estado que dura toda la sesión: la cámara, el
    hilo que toma las fotos y las muestras del problema actual. Las fotos se
    analizan y se descartan en el momento: sólo se guarda un número por foto.

    Uso:
        monitor = MonitorEmociones()
        monitor.iniciar()            # al mostrar un problema
        ...
        monitor.frustracion()        # al terminarlo: promedio de 0 a 1, o None
        monitor.reiniciar()          # antes del siguiente problema

    Atributos:
        estado: ``"apagado"``, ``"iniciando"`` (cargando la red y la cámara),
            ``"activo"``, ``"sin_pesos"`` o ``"sin_camara"``. En los dos últimos
            el tutor sigue funcionando, sólo que sin frustración.
    """

    def __init__(self, abrir_camara=_abrir_camara_web, crear_analizador=_crear_analizador_red,
                 intervalo=INTERVALO_CAPTURA):
        """Prepara el monitor sin abrir la cámara ni cargar la red todavía.

        Args:
            abrir_camara: Función que regresa un objeto con ``isOpened``, ``read``
                y ``release``, como ``cv2.VideoCapture``. Las pruebas pasan una falsa.
            crear_analizador: Función que regresa otra función ``cuadro ->
                probabilidades o None``. Las pruebas pasan una sin TensorFlow.
            intervalo: Segundos entre fotos.
        """
        self.estado = "apagado"
        self._abrir_camara = abrir_camara
        self._crear_analizador = crear_analizador
        self._intervalo = intervalo
        self._analizador = None
        self._camara = None
        self._muestras = []
        self._candado = threading.Lock()  # el hilo agrega muestras mientras la UI las lee
        self._detener = threading.Event()
        self._hilo = None

    def iniciar(self):
        """Empieza a tomar fotos en un hilo aparte. No hace nada si ya está activo.

        La red y la cámara se cargan dentro del hilo: TensorFlow tarda varios
        segundos en arrancar y la interfaz no debe congelarse mientras tanto.
        """
        if self._hilo is not None and self._hilo.is_alive():
            return
        self.estado = "iniciando"
        self._detener.clear()
        self._hilo = threading.Thread(target=self._ciclo, name="monitor-emociones", daemon=True)
        self._hilo.start()

    def detener(self):
        """Deja de tomar fotos y libera la cámara (se apaga su luz)."""
        self._detener.set()
        if self._hilo is not None:
            self._hilo.join(timeout=self._intervalo + 2)

    def reiniciar(self):
        """Borra las muestras para empezar a medir un problema nuevo."""
        with self._candado:
            self._muestras.clear()

    def frustracion(self):
        """Promedio de la probabilidad negativa del problema, de 0 a 1.

        Returns:
            El promedio, o ``None`` si no hay ninguna muestra (sin cámara, sin
            pesos o sin un rostro visible).
        """
        with self._candado:
            if not self._muestras:
                return None
            return float(np.mean(self._muestras))

    @property
    def num_muestras(self):
        """Cuántas fotos con rostro se han tomado en el problema actual."""
        with self._candado:
            return len(self._muestras)

    def preparar(self):
        """Carga la red (sólo la primera vez) y abre la cámara.

        Returns:
            ``True`` si quedó listo para tomar fotos; si no, ``estado`` dice por qué.
        """
        if self._analizador is None:
            try:
                self._analizador = self._crear_analizador()
            except Exception:  # sin pesos ni conexión para descargarlos
                self.estado = "sin_pesos"
                return False
        self._camara = self._abrir_camara()
        if not self._camara.isOpened():
            self._camara.release()
            self._camara = None
            self.estado = "sin_camara"
            return False
        self.estado = "activo"
        return True

    def muestrear(self):
        """Toma una foto, la analiza y guarda su probabilidad negativa.

        Returns:
            La probabilidad negativa de la foto, o ``None`` si no se pudo leer la
            cámara o no había un rostro (en ese caso no se guarda nada).
        """
        leido, cuadro = self._camara.read()
        if not leido:
            return None
        probabilidades = self._analizador(cuadro)
        if probabilidades is None:
            return None
        valor = probabilidad_negativa(probabilidades)
        with self._candado:
            self._muestras.append(valor)
        return valor

    def _ciclo(self):
        """Cuerpo del hilo: prepara y toma una foto cada ``intervalo`` segundos.

        Espera antes de la primera foto porque muchas cámaras entregan cuadros
        oscuros justo al encender.
        """
        if not self.preparar():
            return
        try:
            while not self._detener.wait(self._intervalo):
                try:
                    self.muestrear()
                except Exception:  # una foto fallida no debe tumbar el hilo
                    continue
        finally:
            self._camara.release()
            self._camara = None
            self.estado = "apagado"
