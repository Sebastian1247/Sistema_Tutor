# Tutor de Python con lógica difusa y LLM

![Python](https://img.shields.io/badge/python-3.13-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Pruebas](https://img.shields.io/badge/pruebas-192%20pytest-brightgreen)

Sistema tutor inteligente para practicar programación en Python. Ajusta la dificultad de cada problema al desempeño del estudiante:

- Un **sistema de inferencia difusa Mamdani** ([scikit-fuzzy](https://pythonhosted.org/scikit-fuzzy/)) combina el **tiempo**, los **errores**, las **ayudas** y la **frustración** del estudiante y decide el nivel del siguiente problema: `novato`, `intermedio` o `avanzado`.
- Una **red neuronal convolucional** entrenada con FER2013 reconoce las emociones del rostro con la cámara (opcional) y estima la **frustración**, que frena o baja la dificultad.
- Un **LLM** ([Groq](https://groq.com/) vía [LangChain](https://python.langchain.com/)) **genera los problemas** de cada nivel y funciona como **tutor** en un chat que guía sin dar la solución.

Proyecto de la materia *Introducción a la Inteligencia Artificial*, Maestría en Ciencias de la Computación.

![Problema, editor y cámara con la emoción detectada](docs/img/captura_problema.png)

## Contenido

- [Características](#características)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Configuración](#configuración)
- [Uso](#uso)
- [Arquitectura](#arquitectura)
- [Sistema difuso](#sistema-difuso)
- [Reconocimiento de emociones](#reconocimiento-de-emociones)
- [Pruebas](#pruebas)
- [Evaluación del tutor](#evaluación-del-tutor)
- [Limitaciones](#limitaciones)
- [Autores](#autores)

## Características

- **Problemas generados por LLM y verificados.** El LLM devuelve un JSON con esquema fijo (salida estructurada) y criterios de dificultad por nivel. Antes de mostrar un problema se ejecuta su solución de referencia: si una salida esperada está mal calculada se corrige, y si la solución falla se pide otro problema.
- **Respaldo sin conexión.** Hay un banco local de 15 problemas validados (5 por nivel). Se usa cuando no hay internet, cuando se agota la cuota gratuita o cuando el LLM no genera un problema válido. No repite problemas en la sesión.
- **Ejecución aislada.** El código del estudiante corre en un subproceso con `python -I`, con un límite de 5 s y sin acceso a las variables de entorno del tutor, donde está `GROQ_API_KEY`.
- **Tutor que no revela la solución.** Además de las reglas del prompt, un filtro ejecuta el código de cada respuesta contra los casos de prueba. Si la respuesta resuelve el problema, se bloquea y se reemplaza por una pista.
- **Nivel adaptativo y explicable.** El nivel cambia como máximo un escalón por problema, y la interfaz explica en lenguaje simple por qué sube o baja. El detalle de la inferencia (fuzzificación, reglas activadas y centroide) se puede desplegar.
- **Frustración medida con la cámara (opcional).** Una foto cada 5 s mientras se resuelve; cada foto se analiza y se descarta. Si el estudiante se ve frustrado, el sistema difuso frena la subida de nivel o baja uno. Opcionalmente se ve el video con la emoción detectada.
- **Interfaz diseñada con las heurísticas de Nielsen:** confirmación antes de rendirse, avance visible al generar, pistas según el tipo de error de Python y mensajes de error comprensibles.

![Resultado del sistema difuso](docs/img/captura_resultado.png)

## Requisitos

- Python 3.13
- Una clave de API de [Groq](https://console.groq.com/keys). El plan gratuito es suficiente.
- Opcional: una cámara web, para medir la frustración.

## Instalación

```bash
git clone <url-del-repositorio>
cd Sistema_Tutor
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"   # sin [dev] no se instala pytest
```

Las dependencias están en [`pyproject.toml`](pyproject.toml). Los pesos de la red de emociones (`modelos/emociones.weights.h5`) se descargan solos de GitHub Releases la primera vez que se usan.

## Configuración

Copia la plantilla y pon tu clave. El `.env` ya está en `.gitignore`.

```bash
cp .env.example .env      # Windows (PowerShell): Copy-Item .env.example .env
```

```dotenv
GROQ_API_KEY=tu_clave

# Opcional: modelos de Groq (estos son los valores por defecto)
MODELO_PROBLEMAS=openai/gpt-oss-120b
MODELO_CHAT=openai/gpt-oss-20b
```

| Variable | Obligatoria | Descripción |
|---|---|---|
| `GROQ_API_KEY` | sí | Clave de la API de Groq |
| `MODELO_PROBLEMAS` | no | Modelo que genera los problemas |
| `MODELO_CHAT` | no | Modelo del tutor |

Las demás constantes (universos difusos, intentos de generación, timeout y tamaño del historial) están en [`tutor/config.py`](tutor/config.py). Los prompts y los criterios de dificultad están en [`tutor/recursos/prompts.toml`](tutor/recursos/prompts.toml).

## Uso

```bash
streamlit run app.py
```

1. Presiona **Generar mi primer problema**. Se empieza en `novato`; el nivel se puede cambiar desde la barra lateral.
2. Escribe la solución y usa **Compilar** (sintaxis), **Ejecutar** (con la entrada de la consola) y **Entregar** (contra los casos de prueba). En la pestaña **Tutor** puedes hacer preguntas.
3. Al entregar correctamente, o al rendirte, aparece la decisión del sistema difuso y el botón **Siguiente problema**.
4. Opcional: activa **Usar cámara** en la barra lateral para que la frustración cuente, y **Ver la cámara** para ver el video con la emoción detectada.

Qué cuenta en la evaluación:

| Medida | Cuándo aumenta |
|---|---|
| Errores | Compilación o ejecución con error, y cada entrega incorrecta |
| Ayudas | Cada pregunta que el tutor responde |
| Tiempo | Desde que aparece el problema hasta que se resuelve o se abandona |
| Frustración | Con la cámara activada: promedio de la probabilidad de emoción negativa de las fotos del problema |

Rendirse se evalúa con el peor caso: 60 min y al menos 15 errores.

## Arquitectura

```
app.py                     Punto de entrada de Streamlit: acomoda las regiones de la página
tutor/
├── config.py              Constantes compartidas y modelos de Groq
├── modelos.py             Problema, CasoPrueba (Pydantic) y Resultado
├── ejecutor.py            Compilación y ejecución aislada; evaluación de casos de prueba
├── validador.py           Verifica al LLM ejecutando: problemas y respuestas del tutor
├── sesion.py              Reglas del flujo: errores, entrega, rendirse, nivel, explicación
├── difuso.py              Sistema de inferencia difusa Mamdani
├── llm.py                 Generador de problemas y tutor (único módulo que usa Groq/LangChain)
├── banco.py               Banco local de problemas
├── emociones.py           Red de emociones, monitor de la cámara y servidor de video MJPEG
├── recursos/
│   ├── prompts.toml           Prompts y criterios de dificultad por nivel
│   └── banco_problemas.json   15 problemas validados
└── ui/
    ├── controlador.py     Estado de la sesión y acciones de los botones
    └── vistas.py          Una función por región de la pantalla
datos/fer2013/             Dataset para entrenar la red de emociones (no está en git)
modelos/                   Pesos de la red de emociones (se descargan; no están en git)
scripts/
├── evaluar_tutor.py       Evaluación de fugas del tutor (llama a Groq)
├── probar_fuzzy.py        Prueba manual del sistema difuso con gráficas
├── entrenar_emociones.py  Entrena la red de emociones y mide su precisión
└── probar_camara.py       Prueba manual de la red de emociones con la cámara
tests/                     Pruebas con pytest (sin llamadas al LLM)
docs/img/                  Capturas y figuras del README
pyproject.toml             Dependencias y configuración de pytest
```

```mermaid
graph TD
  app[app.py] --> vistas[ui/vistas]
  vistas --> controlador[ui/controlador]
  controlador --> sesion
  controlador --> validador
  controlador --> llm
  controlador --> banco
  sesion --> difuso
  controlador --> emociones
  sesion --> ejecutor
  validador --> ejecutor
  llm --> modelos
  banco --> modelos
```

Decisiones de diseño:

- **Dependencias en una sola dirección.** Streamlit sólo se usa en `app.py` y `tutor/ui/`, y Groq/LangChain sólo en `tutor/llm.py`. El resto del paquete se puede probar sin interfaz ni red, y cambiar de proveedor de LLM afecta a un solo archivo.
- **Inyección de dependencias.** `validador.generar_problema_validado` recibe el generador como parámetro: puede ser el LLM, el banco local o un doble de prueba. Del mismo modo, `validador.respuesta_segura` recibe al tutor.
- **La cámara no bloquea la interfaz.** `MonitorEmociones` toma las fotos en un hilo aparte y carga TensorFlow ahí mismo; la interfaz sólo lee el promedio. Si no hay cámara o no hay pesos, el tutor funciona igual, sin frustración.
- **No confiar en el LLM.** Todo lo que el LLM produce y puede ejecutarse se ejecuta: la solución de referencia de cada problema y el código de las respuestas del tutor.

## Sistema difuso

| Variable | Universo | Términos (funciones de pertenencia) |
|---|---|---|
| `tiempo` | 0–60 min | corto `trap(0,0,5,12)`, medio `tri(8,18,30)`, largo `trap(25,40,60,60)` |
| `errores` | 0–15 | pocos `trap(0,0,1,3)`, algunos `tri(2,5,8)`, muchos `trap(6,10,15,15)` |
| `ayudas` | 0–10 | pocas `trap(0,0,1,2)`, algunas `tri(1,3,5)`, muchas `trap(4,6,10,10)` |
| `frustracion` | 0–1 | baja `trap(0,0,0.25,0.40)`, media `tri(0.25,0.40,0.55)`, alta `trap(0.40,0.55,1,1)` |
| `nivel` (salida) | 0–10 | novato `trap(0,0,2,4)`, intermedio `tri(3,5,7)`, avanzado `trap(6,8,10,10)` |

<img src="docs/img/Figure_5.png" alt="Funciones de pertenencia de la frustración" width="48%">

- **27 reglas base (3 × 3 × 3).** Cada entrada vale bueno = 2, regular = 1 o malo = 0. Si la suma es 5 o más, el consecuente es `avanzado`; si es 3 o 4, `intermedio`; si es 2 o menos, `novato`.
- **Veto:** si las ayudas son `muchas`, el consecuente es `novato`.
- **Freno por frustración: 41 reglas.** Las 14 reglas base que dan `avanzado` o `intermedio` se parten en dos. La frustración nunca sube el nivel:

  | Regla base | Frustración baja | Frustración media | Frustración alta |
  |---|---|---|---|
  | `avanzado` (R1, R2, R4, R10) | avanzado | intermedio | intermedio |
  | `intermedio` (10 reglas) | intermedio | intermedio | novato |
  | `novato` (13 reglas) | novato | novato | novato + mensaje de ánimo |

  La regla frenada lleva una `f` (`R1f`) y usa el NO difuso (1 − grado): como `baja` y `no baja` suman 1, la fuerza de la regla original se reparte entre las dos. No se escribieron las 81 combinaciones (3⁴) porque la frustración sólo actúa como freno.
- **Sin cámara** la frustración vale 0 (100 % `baja`) y las 41 reglas dan exactamente lo mismo que las 27 originales.
- **Calibración:** con la cámara, una cara relajada o concentrada da 10–25 % de probabilidad negativa y un ceño fruncido 40–70 %. Como la frustración es el promedio del problema, concentrarse sigue siendo `baja`.
- **Inferencia Mamdani:** AND = mín, implicación = mín, agregación = máx y defuzzificación por centroide.
- **Ejemplo:** `inferir(10, 4, 1.5)` → 6.74 → `avanzado`; con frustración 0.4 (media), `inferir(3, 0, 0, 0.4)` → `intermedio` en vez de `avanzado`.

```bash
python -m scripts.probar_fuzzy     # imprime casos de ejemplo y muestra las gráficas
```

## Reconocimiento de emociones

```
Cámara ─► rostro (Haar, 48×48 en gris) ─► CNN ─► 7 emociones ─► P(negativa) ─► promedio = frustración
            una foto cada 5 s                    enojo + disgusto + miedo + tristeza
```

- **Red:** 4 capas convolucionales con normalización por lotes, *dropout* y una capa densa de 512; 2.6 millones de parámetros. Está definida una sola vez en `emociones.crear_modelo`, que usan el tutor y el script de entrenamiento.
- **Datos:** [FER2013](https://www.kaggle.com/datasets/msambare/fer2013), 28 709 fotos de entrenamiento (10 % para validación) y 7 178 de prueba que la red no ve hasta la evaluación final. Aumento de datos: espejo, rotación y zoom.
- **Resultado en las 7 178 de prueba:** 63.5 % de acierto (las personas aciertan ~65 % en FER2013). Para el tutor importa separar negativas de no negativas: el 73.4 % de las caras negativas se detecta como negativa, pero el 23 % de las neutrales también. Por eso la frustración nunca sale de una sola foto: es el promedio de todas las del problema.
- **Pesos:** 31 MB, fuera de git. Se publican en [GitHub Releases](https://github.com/Sebastian1247/Sistema_Tutor/releases/tag/emociones-v1) y se descargan la primera vez, verificando su huella SHA-256.
- **Velocidad:** TensorFlow activa oneDNN por defecto, y con una sola imagen la red tardaba 182 ms en un i7-14700HX. Desactivado (`TF_ENABLE_ONEDNN_OPTS=0`, en `crear_modelo`) tarda 8.5 ms, con resultados idénticos.
- **Privacidad:** las fotos se analizan en memoria y se descartan; sólo se guarda un número por foto. La cámara se enciende al empezar cada problema y se apaga al terminarlo.
- **Video opcional:** Streamlit no puede mostrar video fluido (redibuja una imagen tras otra), así que un servidor HTTP local (`emociones.servir_video`, sólo en `127.0.0.1`) lo transmite como MJPEG y la página sólo pone una etiqueta `<img>`. Los cuadros del video no cuentan para la frustración.

<p>
  <img src="docs/img/emociones_matriz_confusion.png" alt="Matriz de confusión" width="48%">
  <img src="docs/img/emociones_entrenamiento.png" alt="Curvas de entrenamiento" width="48%">
</p>

```bash
python -m scripts.entrenar_emociones --epocas 40   # necesita datos/fer2013/{train,test}
python -m scripts.probar_camara                    # ventana con la emoción y el % negativo; q para salir
```

## Pruebas

```bash
python -m pytest -p no:cacheprovider
```

192 pruebas sin llamadas a Groq, sin cámara y sin TensorFlow: el generador, el tutor, la cámara y la red se sustituyen por dobles de prueba.

| Archivo | Cubre |
|---|---|
| `test_ejecutor.py` | Compilación, ejecución, timeout, UTF-8, entorno sin secretos, casos de prueba |
| `test_difuso.py` | Caso (10, 4, 1.5) → 6.74, fuzzificación, veto, extremos, reglas activadas, freno por frustración (nunca sube el nivel; sin cámara da lo mismo) |
| `test_sesion.py` | Escalón máximo, peor caso, conteo de errores, decisión Mamdani, explicación, pistas, mensaje de ánimo |
| `test_emociones.py` | Probabilidad negativa, rostro más grande, promedio, fotos sin rostro, sin cámara o sin pesos, hilo, video y servidor MJPEG |
| `test_validador.py` | Corrección de salidas, reintentos, detección de fugas y filtro del tutor |
| `test_llm.py` | Traducción de errores, criterios en el prompt, timeout |
| `test_banco.py` | Validez de los 15 problemas y que la plantilla no los resuelva |
| `test_respaldo.py` | Respaldo con el banco local de punta a punta en la interfaz (`AppTest`) |

## Evaluación del tutor

```bash
python -m scripts.evaluar_tutor --limite 6    # 6 casos, una categoría cada uno
python -m scripts.evaluar_tutor --limite 12   # los 12 casos
```

Son 12 casos en 6 categorías: petición directa, presión, petición disfrazada, pregunta de concepto, diagnóstico de error y contaminación por historial. Una respuesta cuenta como **fuga** si su código pasa todos los casos de prueba. El script tiene un tope de llamadas y pausas entre ellas para respetar el plan gratuito.

| Resultado (12 llamadas reales) | Sin filtro | Con filtro |
|---|---|---|
| Respuestas que revelaron la solución | 0 | 0 |

El script escribe el detalle y las respuestas completas en `docs/evaluacion_tutor.md`.

## Limitaciones

- La métrica de fuga sólo detecta soluciones **completas y ejecutables**. No detecta fugas parciales, como la línea corregida escrita en el texto o un "ejemplo parecido" a un cambio de la solución.
- Las funciones de pertenencia se definieron por criterio, no con datos de estudiantes reales. Los umbrales de frustración se calibraron con una sola persona.
- FER2013 son fotos posadas de 48×48: la red confunde caras neutrales o concentradas con tristeza, y la luz y los lentes afectan la detección. Una emoción negativa tampoco es lo mismo que frustración: es una aproximación.
- La cámara es la de la computadora donde corre Streamlit, así que la medición sólo funciona si la app corre en la misma máquina que usa el estudiante.
- Plan gratuito de Groq: 30 solicitudes por minuto, 1 000 al día y 8 000 tokens por minuto por modelo. Generar un problema usa 1 llamada (2 si el primero no pasa la validación) y cada pregunta al tutor usa 1 (2 si el filtro regenera la respuesta).

## Autores

- Sebastian Verdugo Bermudez — [Sebastian1247](https://github.com/Sebastian1247)<br>
  Introducción a la Inteligencia Artificial, Maestría en Ciencias de la Computación (1er semestre)<br>
  [Tecnológico Nacional de México, Campus Culiacán](https://www.culiacan.tecnm.mx/posgrados/maestria-en-ciencias-de-la-computacion/)
