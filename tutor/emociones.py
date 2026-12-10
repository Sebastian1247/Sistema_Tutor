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

``servir_video`` transmite el video del monitor al navegador como MJPEG: así
se ve fluido, cosa que Streamlit no logra redibujando una imagen tras otra.
"""

import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

INTERVALO_CAPTURA = 5.0  # segundos entre fotos que cuentan para la frustración
# Sin video, el hilo revisa cada medio segundo si lo activaron, para no
# esperar hasta la siguiente foto en mostrarlo.
ESPERA_MAXIMA = 0.5
# Ancho máximo del video que se manda al navegador. 640 es lo que entrega la
# cámara por defecto, así que normalmente no se reduce: con el escalado de
# Windows (125-150 %) la barra lateral ocupa más píxeles reales de lo que
# parece, y un cuadro más chico se veía borroso al estirarse.
ANCHO_VIDEO = 640
CALIDAD_JPEG = 90

VERDE = (0, 255, 0)  # colores en BGR, el orden de OpenCV
ROJO = (0, 0, 255)


def crear_modelo():
    """Construye la CNN, compilada y sin pesos entrenados.

    TensorFlow se importa aquí y no al inicio del módulo porque tarda varios
    segundos en cargar; así sólo se paga ese costo cuando de verdad se usa la red.

    Antes de importarlo se desactiva oneDNN: medido en un i7-14700HX, con oneDNN
    analizar un rostro tarda ~180 ms y sin él ~8.5 ms. oneDNN está pensado para
    lotes grandes; el tutor analiza una sola imagen a la vez. La variable sólo
    tiene efecto si TensorFlow todavía no se ha importado, y ``setdefault``
    respeta el valor si alguien ya la definió.

    Returns:
        Modelo de Keras que recibe lotes de forma ``(n, 48, 48, 1)`` con valores
        entre 0 y 1 y devuelve la probabilidad de cada una de las 7 clases.
    """
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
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
        Tupla ``(probabilidades, caja)`` con las probabilidades de las 7
        emociones y la caja ``(x, y, ancho, alto)`` del rostro, o ``None`` si no
        hay ningún rostro.
    """
    gris = cv2.cvtColor(cuadro, cv2.COLOR_BGR2GRAY)
    rostros = detectar_rostros(gris, detector)
    if len(rostros) == 0:
        return None
    caja = tuple(int(v) for v in max(rostros, key=lambda r: r[2] * r[3]))
    return predecir(modelo, preparar_rostro(gris, caja)), caja


def dibujar_analisis(cuadro, analisis):
    """Dibuja sobre una copia de la foto la caja del rostro, su emoción y el % negativo.

    Args:
        cuadro: Foto en color (BGR).
        analisis: Resultado de ``analizar_cuadro`` (``None`` si no hubo rostro).

    Returns:
        Copia de la foto con las anotaciones; la original no se modifica.
    """
    cuadro = cuadro.copy()
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    if analisis is None:
        cv2.putText(cuadro, "Sin rostro", (10, 30), fuente, 0.8, ROJO, 2)
        return cuadro
    probabilidades, (x, y, ancho, alto) = analisis
    indice = int(np.argmax(probabilidades))
    texto = (f"{NOMBRES[CLASES[indice]]} ({probabilidades[indice]:.0%}) | "
             f"negativa {probabilidad_negativa(probabilidades):.0%}")
    cv2.rectangle(cuadro, (x, y), (x + ancho, y + alto), VERDE, 2)
    cv2.putText(cuadro, texto, (x, max(y - 10, 20)), fuente, 0.7, VERDE, 2)
    return cuadro


def codificar_video(cuadro):
    """Reduce un cuadro a ``ANCHO_VIDEO`` y lo comprime en JPEG para la interfaz.

    Se hace en el hilo del monitor y no en Streamlit, que convertiría cada
    cuadro a PNG en el hilo de la página.

    Returns:
        Los bytes del JPEG.
    """
    alto, ancho = cuadro.shape[:2]
    if ancho > ANCHO_VIDEO:
        cuadro = cv2.resize(cuadro, (ANCHO_VIDEO, round(alto * ANCHO_VIDEO / ancho)))
    _, jpeg = cv2.imencode(".jpg", cuadro, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG])
    return jpeg.tobytes()


def _abrir_camara_web():
    """Abre la cámara principal. En Windows, DirectShow la abre más rápido.

    Se pide un búfer de un solo cuadro: OpenCV guarda los cuadros que no se han
    leído, y como el monitor lee menos seguido de lo que la cámara los produce,
    sin esto entregaría fotos viejas.
    """
    if sys.platform == "win32":
        camara = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        camara = cv2.VideoCapture(0)
    camara.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # algunos controladores lo ignoran
    return camara


def _crear_analizador_red():
    """Carga la red y el detector y regresa la función ``cuadro -> analizar_cuadro(...)``."""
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

    Opcionalmente muestra el video: con ``mostrar_video = True`` analiza cada
    cuadro que entrega la cámara y guarda el último, dibujado, para que la
    interfaz lo enseñe. Esos cuadros no cuentan para la frustración (seguiría contando una
    foto cada ``intervalo``) y sólo se guarda el último, en memoria.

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
        self._mostrar_video = False
        self._cuadro = None  # último cuadro dibujado; sólo existe mientras se muestra
        self._candado = threading.Lock()  # el hilo agrega muestras mientras la UI las lee
        self._detener = threading.Event()
        self._hilo = None

    @property
    def mostrar_video(self):
        """True si se está guardando el último cuadro para mostrarlo."""
        return self._mostrar_video

    @mostrar_video.setter
    def mostrar_video(self, valor):
        with self._candado:
            self._mostrar_video = bool(valor)
            if not valor:
                self._cuadro = None  # al ocultar el video no queda ninguna imagen

    def ultimo_cuadro(self):
        """Último cuadro con el rostro dibujado (JPEG), o None si no se muestra el video."""
        with self._candado:
            return self._cuadro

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

    def muestrear(self, guardar=True):
        """Toma una foto, la analiza y guarda su probabilidad negativa.

        Si se muestra el video, también guarda la foto dibujada como último cuadro.

        Args:
            guardar: False para un cuadro que sólo es para el video: se analiza
                y se dibuja, pero no cuenta para la frustración.

        Returns:
            La probabilidad negativa de la foto, o ``None`` si no se pudo leer la
            cámara o no había un rostro (en ese caso no se guarda nada).
        """
        leido, cuadro = self._camara.read()
        if not leido:
            return None
        analisis = self._analizador(cuadro)
        if self._mostrar_video:
            dibujado = codificar_video(dibujar_analisis(cuadro, analisis))
            with self._candado:
                if self._mostrar_video:  # pudieron ocultarlo mientras se dibujaba
                    self._cuadro = dibujado
        if analisis is None:
            return None
        valor = probabilidad_negativa(analisis[0])
        if guardar:
            with self._candado:
                self._muestras.append(valor)
        return valor

    def _ciclo(self):
        """Cuerpo del hilo: prepara y toma una foto cada ``intervalo`` segundos.

        Con el video visible no espera entre cuadros: ``read`` ya espera al
        siguiente cuadro de la cámara, así que el video va a la velocidad que
        ella da. Esos cuadros no cuentan para la frustración. Espera antes de la
        primera foto porque muchas cámaras entregan cuadros oscuros al encender.
        """
        if not self.preparar():
            return
        try:
            proxima = time.monotonic() + self._intervalo
            while True:
                restante = proxima - time.monotonic()
                # Con video, una pausa mínima por si read falla al instante
                # (cámara desconectada): sin ella el ciclo ocuparía un núcleo.
                espera = 0.01 if self._mostrar_video else min(ESPERA_MAXIMA, restante)
                if self._detener.wait(max(espera, 0)):
                    break
                toca_muestra = time.monotonic() >= proxima
                if toca_muestra:
                    proxima = time.monotonic() + self._intervalo
                elif not self._mostrar_video:
                    continue  # sólo revisó si activaron el video
                try:
                    self.muestrear(guardar=toca_muestra)
                except Exception:  # una foto fallida no debe tumbar el hilo
                    continue
        finally:
            self._camara.release()
            self._camara = None
            with self._candado:
                self._cuadro = None
            self.estado = "apagado"


# --- Video MJPEG para el navegador ---
#
# MJPEG es una respuesta HTTP que nunca termina: una imagen JPEG tras otra,
# separadas por una frontera. Una etiqueta <img> que apunta a ella la muestra
# como video, y el navegador la redibuja solo, sin recargar la página.

FRONTERA = b"cuadro"
PAUSA_VIDEO = 0.02  # cada cuánto revisa el servidor si hay un cuadro nuevo


def _cuadro_en_espera():
    """JPEG que se muestra mientras la cámara está apagada o encendiendo."""
    imagen = np.zeros((300, ANCHO_VIDEO, 3), dtype=np.uint8)
    # OpenCV no dibuja acentos, por eso "camara".
    cv2.putText(imagen, "Esperando la camara...", (60, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    return codificar_video(imagen)


class _ManejadorVideo(BaseHTTPRequestHandler):
    """Atiende ``GET /video``: manda los cuadros del monitor conforme aparecen."""

    def do_GET(self):  # noqa: N802 (nombre que exige http.server)
        """Transmite el video hasta que el navegador cierra la conexión."""
        if self.path != "/video":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type",
                         f"multipart/x-mixed-replace; boundary={FRONTERA.decode()}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(b"--" + FRONTERA + b"\r\n")
            anterior = object()  # distinto de cualquier cuadro: manda el primero
            while True:
                cuadro = self.server.monitor.ultimo_cuadro()
                if cuadro is not anterior:  # cada cuadro nuevo es otro objeto
                    self._enviar(cuadro if cuadro is not None else self.server.en_espera)
                    anterior = cuadro
                time.sleep(PAUSA_VIDEO)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # el navegador cerró la página o recargó la imagen

    def _enviar(self, jpeg):
        """Manda un cuadro seguido de la frontera.

        La frontera va justo después del cuadro y no antes del siguiente:
        algunos navegadores sólo dibujan un cuadro cuando reciben la frontera
        que lo cierra.
        """
        self.wfile.write(b"Content-Type: image/jpeg\r\n"
                         + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                         + jpeg + b"\r\n--" + FRONTERA + b"\r\n")
        self.wfile.flush()

    def log_message(self, formato, *args):
        """No escribe cada petición en la consola de Streamlit."""


def servir_video(monitor, puerto=0):
    """Inicia en un hilo un servidor HTTP local que transmite el video del monitor.

    Escucha sólo en ``127.0.0.1``: el video no es accesible desde otra
    computadora. Con ``puerto=0`` el sistema elige uno libre, así nunca choca
    con otro programa.

    Args:
        monitor: Objeto con ``ultimo_cuadro()`` que regresa bytes JPEG o None.
        puerto: Puerto donde escuchar; 0 = uno libre.

    Returns:
        El ``ThreadingHTTPServer`` ya funcionando. La dirección del video es
        ``f"http://127.0.0.1:{servidor.server_port}/video"``; para detenerlo,
        ``servidor.shutdown()``.
    """
    servidor = ThreadingHTTPServer(("127.0.0.1", puerto), _ManejadorVideo)
    servidor.daemon_threads = True  # una conexión abierta no impide cerrar la app
    servidor.monitor = monitor
    servidor.en_espera = _cuadro_en_espera()
    threading.Thread(target=servidor.serve_forever, name="video-mjpeg", daemon=True).start()
    return servidor
