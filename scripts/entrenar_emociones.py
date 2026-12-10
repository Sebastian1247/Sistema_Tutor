"""Entrena la CNN de emociones con FER2013 y mide su precisión.

Uso:
    python -m scripts.entrenar_emociones
    python -m scripts.entrenar_emociones --epocas 1     # prueba rápida
    python -m scripts.entrenar_emociones --dataset "ruta/al/dataset"

El dataset debe tener las carpetas ``train/`` y ``test/``, cada una con una
subcarpeta por emoción. Por defecto se busca en ``datos/fer2013`` (no
se sube a git). Los pesos se guardan en ``modelos/``.

Decisiones del entrenamiento:

- Hasta 40 épocas con *early stopping*: se detiene sola cuando la validación
  deja de mejorar.
- Validación separada: si ``test/`` decidiera cuándo parar, la precisión final
  saldría optimista. Por eso se aparta el 10 % de ``train/`` para validar y
  ``test/`` sólo se usa al final para medir.
- Aumento de datos (volteo, giro y zoom leves) en el entrenamiento, para que la
  red no memorice las fotos y reconozca rostros de una cámara real.
- Se guarda el mejor modelo en cada época, así que interrumpir con Ctrl+C no
  pierde lo avanzado.

Al terminar escribe la curva de entrenamiento y la matriz de confusión en
``docs/img/``.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from tutor import emociones

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "datos" / "fer2013"
IMAGENES = RAIZ / "docs" / "img"
LOTE = 64
SEMILLA = 42


def cargar(carpeta, **opciones):
    """Lee las imágenes de una carpeta con una subcarpeta por emoción."""
    return tf.keras.utils.image_dataset_from_directory(
        carpeta,
        image_size=(emociones.TAMANO, emociones.TAMANO),
        batch_size=LOTE,
        color_mode="grayscale",
        label_mode="categorical",
        **opciones,
    )


def preparar_datos(dataset):
    """Arma los conjuntos de entrenamiento, validación y prueba.

    Returns:
        Tupla ``(entrenamiento, validacion, prueba)`` normalizados entre 0 y 1.

    Raises:
        ValueError: Si las carpetas no coinciden con ``emociones.CLASES``.
    """
    entrenamiento = cargar(dataset / "train", validation_split=0.1, subset="training",
                           seed=SEMILLA, shuffle=True)
    validacion = cargar(dataset / "train", validation_split=0.1, subset="validation",
                        seed=SEMILLA, shuffle=True)
    prueba = cargar(dataset / "test", shuffle=False)

    # Si el orden de las carpetas no es el de CLASES, el tutor leería mal lo que
    # dice la red.
    if entrenamiento.class_names != emociones.CLASES:
        raise ValueError(f"Las carpetas {entrenamiento.class_names} no coinciden con "
                         f"emociones.CLASES {emociones.CLASES}")

    aumento = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ])
    normalizar = layers.Rescaling(1.0 / 255)
    autotune = tf.data.AUTOTUNE

    entrenamiento = (entrenamiento
                     .map(lambda x, y: (aumento(normalizar(x), training=True), y),
                          num_parallel_calls=autotune)
                     .prefetch(autotune))
    validacion = validacion.map(lambda x, y: (normalizar(x), y)).cache().prefetch(autotune)
    prueba = prueba.map(lambda x, y: (normalizar(x), y)).cache().prefetch(autotune)
    return entrenamiento, validacion, prueba


def matriz_confusion(modelo, prueba):
    """Cuenta, para cada emoción real, qué predijo la red.

    Returns:
        Matriz de 7x7: fila = emoción real, columna = emoción predicha.
    """
    reales, predichas = [], []
    for imagenes, etiquetas in prueba:
        reales.append(np.argmax(etiquetas, axis=1))
        predichas.append(np.argmax(modelo.predict(imagenes, verbose=0), axis=1))
    reales, predichas = np.concatenate(reales), np.concatenate(predichas)

    matriz = np.zeros((len(emociones.CLASES),) * 2, dtype=int)
    np.add.at(matriz, (reales, predichas), 1)
    return matriz


def graficar_entrenamiento(historial, ruta):
    """Guarda la precisión por época de entrenamiento y validación."""
    figura, eje = plt.subplots(figsize=(7, 4))
    eje.plot(historial["accuracy"], label="entrenamiento")
    eje.plot(historial["val_accuracy"], label="validación")
    eje.set_xlabel("época")
    eje.set_ylabel("precisión")
    eje.set_title("Entrenamiento de la red de emociones")
    eje.grid(alpha=0.3)
    eje.legend()
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


def graficar_matriz(matriz, ruta):
    """Guarda la matriz de confusión normalizada por fila (recall de cada emoción)."""
    porcentajes = matriz / matriz.sum(axis=1, keepdims=True)
    nombres = [emociones.NOMBRES[c] for c in emociones.CLASES]

    figura, eje = plt.subplots(figsize=(7, 6))
    eje.imshow(porcentajes, cmap="Blues", vmin=0, vmax=1)
    eje.set_xticks(range(len(nombres)), nombres, rotation=45, ha="right")
    eje.set_yticks(range(len(nombres)), nombres)
    eje.set_xlabel("emoción predicha")
    eje.set_ylabel("emoción real")
    eje.set_title("Matriz de confusión (conjunto de prueba)")
    for fila in range(len(nombres)):
        for columna in range(len(nombres)):
            valor = porcentajes[fila, columna]
            eje.text(columna, fila, f"{valor:.0%}", ha="center", va="center",
                     color="white" if valor > 0.5 else "black", fontsize=9)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


def main():
    """Entrena, guarda los pesos y reporta la precisión en el conjunto de prueba."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--epocas", type=int, default=40)
    parser.add_argument("--salida", type=Path, default=emociones.RUTA_PESOS)
    args = parser.parse_args()

    print("--- 1. Cargando el dataset ---")
    entrenamiento, validacion, prueba = preparar_datos(args.dataset)

    print("\n--- 2. Entrenando ---")
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    modelo = emociones.crear_modelo()
    historial = modelo.fit(
        entrenamiento,
        validation_data=validacion,
        epochs=args.epocas,
        callbacks=[
            # Guarda los pesos cada vez que mejora la validación.
            tf.keras.callbacks.ModelCheckpoint(args.salida, monitor="val_accuracy",
                                               save_best_only=True, save_weights_only=True),
            # Si en 3 épocas no mejora, reduce el paso de aprendizaje a la mitad.
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
            # Si en 8 épocas no mejora, se detiene y regresa a los mejores pesos.
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                             restore_best_weights=True),
        ],
    ).history
    # Mide con los mejores pesos (los del checkpoint), no con los de la última época.
    modelo.load_weights(args.salida)
    print(f"\nMejores pesos guardados en {args.salida}")

    print("\n--- 3. Midiendo con el conjunto de prueba ---")
    _, precision = modelo.evaluate(prueba, verbose=0)
    matriz = matriz_confusion(modelo, prueba)
    print(f"Precisión global: {precision:.1%}\n")
    print(f"{'emoción':<10} {'imágenes':>8} {'acierto':>8}")
    for i, clase in enumerate(emociones.CLASES):
        print(f"{emociones.NOMBRES[clase]:<10} {matriz[i].sum():>8} "
              f"{matriz[i, i] / matriz[i].sum():>8.1%}")

    IMAGENES.mkdir(parents=True, exist_ok=True)
    graficar_entrenamiento(historial, IMAGENES / "emociones_entrenamiento.png")
    graficar_matriz(matriz, IMAGENES / "emociones_matriz_confusion.png")
    print(f"\nGráficas guardadas en {IMAGENES}")


if __name__ == "__main__":
    main()
