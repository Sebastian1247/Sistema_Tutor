"""Reconocimiento de emociones en el rostro con una CNN entrenada en FER2013.

La red se define aquí una sola vez para que el script de entrenamiento y el
tutor usen exactamente la misma: si cada uno la escribiera por su cuenta, un
cambio en uno haría que los pesos ya no cargaran en el otro.

Los pesos (31 MB) no están en git: git guarda una copia completa de cada
versión de un binario, y cada reentrenamiento haría crecer el repositorio. Se
publican en GitHub Releases y se descargan la primera vez que se necesitan.
"""

from pathlib import Path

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


def crear_modelo():
    """Construye la CNN, compilada y sin pesos entrenados.

    TensorFlow se importa aquí y no al inicio del módulo porque tarda varios
    segundos en cargar; así sólo se paga ese costo cuando de verdad se usa la red.

    Returns:
        Modelo de Keras que recibe lotes de forma ``(n, 48, 48, 1)`` con valores
        entre 0 y 1 y devuelve la probabilidad de cada una de las 7 clases.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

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
