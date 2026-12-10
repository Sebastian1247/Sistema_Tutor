"""Prueba manual de la red de emociones con la cámara web.

Uso:
    python -m scripts.probar_camara

Detecta los rostros con el clasificador Haar de OpenCV y clasifica su emoción
con la red y los pesos de ``tutor/emociones.py``. Presiona ``q`` en la ventana
de la cámara para salir.
"""

import cv2
import numpy as np

from tutor import emociones

VERDE = (0, 255, 0)


def main():
    """Detecta rostros en la cámara y muestra la emoción de cada uno."""
    modelo = emociones.cargar_modelo()
    # OpenCV ya trae el detector de rostros; no hace falta copiar el .xml.
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        raise SystemExit("No se pudo abrir la cámara.")

    print("Cámara iniciada. Presiona 'q' en la ventana para salir.")
    while True:
        leido, cuadro = camara.read()
        if not leido:
            break

        gris = cv2.cvtColor(cuadro, cv2.COLOR_BGR2GRAY)
        for x, y, ancho, alto in detector.detectMultiScale(gris, scaleFactor=1.3,
                                                          minNeighbors=5):
            cv2.rectangle(cuadro, (x, y), (x + ancho, y + alto), VERDE, 2)

            # Igual que en el entrenamiento: 48x48, escala de grises, valores de 0 a 1.
            rostro = cv2.resize(gris[y:y + alto, x:x + ancho],
                                (emociones.TAMANO, emociones.TAMANO))
            rostro = rostro.astype("float32")[np.newaxis, :, :, np.newaxis] / 255.0

            probabilidades = modelo.predict(rostro, verbose=0)[0]
            indice = int(np.argmax(probabilidades))
            texto = (f"{emociones.NOMBRES[emociones.CLASES[indice]]} "
                     f"({probabilidades[indice]:.0%})")
            cv2.putText(cuadro, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, VERDE, 2)

        cv2.imshow("Emociones - presiona q para salir", cuadro)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
