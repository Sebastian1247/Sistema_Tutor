"""Sistema de inferencia difusa Mamdani que asigna el nivel del estudiante.

Entradas: tiempo (minutos), errores, ayudas y frustración (0 a 1, medida con
la cámara en ``tutor.emociones``). Salida: nivel recomendado para el siguiente
problema (novato, intermedio o avanzado).

Operadores Mamdani: AND = mínimo, implicación = mínimo, agregación = máximo y
defuzzificación por centroide.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from tutor import config

# --- Universos y funciones de pertenencia ---

tiempo = ctrl.Antecedent(np.linspace(0, config.TIEMPO_MAXIMO, 601), "tiempo")
errores = ctrl.Antecedent(np.linspace(0, config.ERRORES_MAXIMOS, 151), "errores")
ayudas = ctrl.Antecedent(np.linspace(0, config.AYUDAS_MAXIMAS, 101), "ayudas")
frustracion = ctrl.Antecedent(np.linspace(0, 1, 101), "frustracion")
nivel = ctrl.Consequent(np.linspace(0, 10, 1001), "nivel", defuzzify_method="centroid")

tiempo["corto"] = fuzz.trapmf(tiempo.universe, [0, 0, 5, 12])
tiempo["medio"] = fuzz.trimf(tiempo.universe, [8, 18, 30])
tiempo["largo"] = fuzz.trapmf(tiempo.universe, [25, 40, 60, 60])

errores["pocos"] = fuzz.trapmf(errores.universe, [0, 0, 1, 3])
errores["algunos"] = fuzz.trimf(errores.universe, [2, 5, 8])
errores["muchos"] = fuzz.trapmf(errores.universe, [6, 10, 15, 15])

ayudas["pocas"] = fuzz.trapmf(ayudas.universe, [0, 0, 1, 2])
ayudas["algunas"] = fuzz.trimf(ayudas.universe, [1, 3, 5])
ayudas["muchas"] = fuzz.trapmf(ayudas.universe, [4, 6, 10, 10])

# Calibrados con la cámara: cara relajada o concentrada 10-25 % negativa,
# ceño fruncido o enojo 40-70 %. La frustración es el promedio del problema,
# así que concentrarse sigue siendo "baja" y fruncir el ceño un buen rato
# llega a "media" o "alta". Los tres conjuntos suman 1 en todo el universo.
frustracion["baja"] = fuzz.trapmf(frustracion.universe, [0, 0, 0.25, 0.40])
frustracion["media"] = fuzz.trimf(frustracion.universe, [0.25, 0.40, 0.55])
frustracion["alta"] = fuzz.trapmf(frustracion.universe, [0.40, 0.55, 1, 1])

nivel["novato"] = fuzz.trapmf(nivel.universe, [0, 0, 2, 4])
nivel["intermedio"] = fuzz.trimf(nivel.universe, [3, 5, 7])
nivel["avanzado"] = fuzz.trapmf(nivel.universe, [6, 8, 10, 10])

# --- Reglas base: 27 = 3 x 3 x 3 (tiempo, errores y ayudas) ---
#
# Cada entrada vale bueno = 2, regular = 1 o malo = 0, y el consecuente sale
# de la suma: >= 5 avanzado, 3-4 intermedio, <= 2 novato.
# Veto: si las ayudas son "muchas" el consecuente es novato, porque muchas
# ayudas indican que el estudiante dependió del tutor (en las pruebas del
# chatbot, con unas 7 preguntas llegaba a revelar la solución).

#         tiempo    errores    ayudas      ->  nivel          puntos
REGLAS = [
    ("corto", "pocos",   "pocas",   "avanzado"),     # R1   6
    ("corto", "pocos",   "algunas", "avanzado"),     # R2   5
    ("corto", "pocos",   "muchas",  "novato"),       # R3   4 -> veto
    ("corto", "algunos", "pocas",   "avanzado"),     # R4   5
    ("corto", "algunos", "algunas", "intermedio"),   # R5   4
    ("corto", "algunos", "muchas",  "novato"),       # R6   3 -> veto
    ("corto", "muchos",  "pocas",   "intermedio"),   # R7   4
    ("corto", "muchos",  "algunas", "intermedio"),   # R8   3
    ("corto", "muchos",  "muchas",  "novato"),       # R9   2
    ("medio", "pocos",   "pocas",   "avanzado"),     # R10  5
    ("medio", "pocos",   "algunas", "intermedio"),   # R11  4
    ("medio", "pocos",   "muchas",  "novato"),       # R12  3 -> veto
    ("medio", "algunos", "pocas",   "intermedio"),   # R13  4
    ("medio", "algunos", "algunas", "intermedio"),   # R14  3
    ("medio", "algunos", "muchas",  "novato"),       # R15  2
    ("medio", "muchos",  "pocas",   "intermedio"),   # R16  3
    ("medio", "muchos",  "algunas", "novato"),       # R17  2
    ("medio", "muchos",  "muchas",  "novato"),       # R18  1
    ("largo", "pocos",   "pocas",   "intermedio"),   # R19  4
    ("largo", "pocos",   "algunas", "intermedio"),   # R20  3
    ("largo", "pocos",   "muchas",  "novato"),       # R21  2
    ("largo", "algunos", "pocas",   "intermedio"),   # R22  3
    ("largo", "algunos", "algunas", "novato"),       # R23  2
    ("largo", "algunos", "muchas",  "novato"),       # R24  1
    ("largo", "muchos",  "pocas",   "novato"),       # R25  2
    ("largo", "muchos",  "algunas", "novato"),       # R26  1
    ("largo", "muchos",  "muchas",  "novato"),       # R27  0
]

# --- Freno por frustración: 27 + 14 = 41 reglas ---
#
# Un poco de frustración es parte de aprender, pero mucha bloquea al estudiante.
# Por eso cada regla que da avanzado o intermedio se parte en dos:
#   - frustración media: freno, avanzado pasa a intermedio (no se sube la presión);
#   - frustración alta: además intermedio pasa a novato (recuperar la confianza).
# La regla original conserva su nombre (R1) y la frenada lleva una "f" (R1f).
# Se usa el NO difuso (1 - grado): como "baja" y "no baja" suman 1, la fuerza
# de la regla original se reparte entre las dos sin perderse. La frustración
# nunca sube el nivel; con frustración 0 el sistema da lo mismo que las 27
# reglas solas (por ejemplo, cuando no hay cámara).

#  consecuente      ->  (frustración, nivel), (frustración, nivel frenado)
FRENO = {
    "avanzado": (("baja", "avanzado"), ("no baja", "intermedio")),
    "intermedio": (("no alta", "intermedio"), ("alta", "novato")),
}


def _con_freno(reglas_base):
    """Parte en dos cada regla con consecuente avanzado o intermedio (ver ``FRENO``).

    Args:
        reglas_base: Tabla de reglas ``(tiempo, errores, ayudas, nivel)``.

    Returns:
        Lista de tuplas ``(etiqueta, tiempo, errores, ayudas, frustración, nivel)``;
        ``frustración`` es None en las reglas que no dependen de ella.
    """
    completas = []
    for i, (t, e, a, c) in enumerate(reglas_base, start=1):
        if c in FRENO:
            (f1, c1), (f2, c2) = FRENO[c]
            completas += [(f"R{i}", t, e, a, f1, c1), (f"R{i}f", t, e, a, f2, c2)]
        else:
            completas.append((f"R{i}", t, e, a, None, c))
    return completas


REGLAS_COMPLETAS = _con_freno(REGLAS)


def _antecedente(t, e, a, f):
    """Construye el antecedente (AND) de una regla; ``"no X"`` es el NO difuso de X."""
    antecedente = tiempo[t] & errores[e] & ayudas[a]
    if f is None:
        return antecedente
    termino = ~frustracion[f[3:]] if f.startswith("no ") else frustracion[f]
    return antecedente & termino


reglas = [ctrl.Rule(_antecedente(t, e, a, f), nivel[c], label=etiqueta)
          for etiqueta, t, e, a, f, c in REGLAS_COMPLETAS]

# scikit-fuzzy usa por defecto los operadores Mamdani (mín, mín, máx; NO = 1 - grado).
sistema = ctrl.ControlSystem(reglas)


# --- Funciones de uso ---

def recortar(t, e, a, f=None):
    """Recorta las entradas a su universo (por ejemplo, 80 min se evalúa como 60).

    Args:
        t: Tiempo en minutos.
        e: Errores.
        a: Ayudas.
        f: Frustración de 0 a 1, o None si no hubo cámara (se evalúa como 0,
            que no frena nada).

    Returns:
        Tupla ``(tiempo, errores, ayudas, frustración)`` como ``float``.
    """
    return (float(np.clip(t, 0, config.TIEMPO_MAXIMO)),
            float(np.clip(e, 0, config.ERRORES_MAXIMOS)),
            float(np.clip(a, 0, config.AYUDAS_MAXIMAS)),
            0.0 if f is None else float(np.clip(f, 0, 1)))


def fuzzificar(variable, valor):
    """Calcula el grado de pertenencia de un valor a cada término de una variable.

    Args:
        variable: ``Antecedent`` o ``Consequent`` de scikit-fuzzy.
        valor: Valor nítido dentro del universo de la variable.

    Returns:
        Diccionario ``{término: grado}`` con grados entre 0 y 1.
    """
    return {nombre: float(fuzz.interp_membership(variable.universe, termino.mf, valor))
            for nombre, termino in variable.terms.items()}


def inferir(t, e, a, f=None):
    """Ejecuta la inferencia Mamdani completa.

    Args:
        t: Tiempo en minutos.
        e: Errores.
        a: Ayudas.
        f: Frustración de 0 a 1, o None si no hubo cámara.

    Returns:
        Tupla ``(valor, etiqueta, simulacion)``: ``valor`` es la salida nítida
        (centroide), ``etiqueta`` el término de salida con mayor pertenencia en
        ese valor y ``simulacion`` la ``ControlSystemSimulation`` usada.
    """
    t, e, a, f = recortar(t, e, a, f)
    simulacion = ctrl.ControlSystemSimulation(sistema)
    simulacion.input["tiempo"] = t
    simulacion.input["errores"] = e
    simulacion.input["ayudas"] = a
    simulacion.input["frustracion"] = f
    simulacion.compute()  # fuzzificación, reglas, implicación, agregación y centroide

    valor = simulacion.output["nivel"]
    grados = fuzzificar(nivel, valor)
    etiqueta = max(grados, key=grados.get)
    return valor, etiqueta, simulacion


def tabla_fuzzificacion(t, e, a, f=None):
    """Regresa la fuzzificación de las entradas como filas de una tabla.

    La frustración sólo aparece si se midió (``f`` no es None).

    Returns:
        Lista con una fila por término: ``variable``, ``valor``, ``término`` y ``grado``.
    """
    medida = f is not None
    t, e, a, f = recortar(t, e, a, f)
    entradas = [(tiempo, t), (errores, e), (ayudas, a)] + ([(frustracion, f)] if medida else [])
    filas = []
    for variable, valor in entradas:
        for termino, grado in fuzzificar(variable, valor).items():
            filas.append({"variable": variable.label, "valor": round(valor, 2),
                          "término": termino, "grado": round(grado, 3)})
    return filas


def grado_frustracion(condicion, grados):
    """Grado de una condición de frustración: un término o su NO (``"no baja"``).

    Args:
        condicion: ``"baja"``, ``"alta"``, ``"no baja"``, etc.
        grados: Resultado de ``fuzzificar(frustracion, valor)``.

    Returns:
        Grado entre 0 y 1; el NO difuso es ``1 - grado``.
    """
    if condicion.startswith("no "):
        return 1 - grados[condicion[3:]]
    return grados[condicion]


def reglas_activadas(t, e, a, f=None):
    """Regresa las reglas con fuerza mayor que cero, de la más fuerte a la más débil.

    La fuerza de una regla es el mínimo de los grados de sus antecedentes (AND).

    Returns:
        Lista de diccionarios con la regla, sus antecedentes, su consecuente y su
        fuerza. En las reglas que no dependen de la frustración, esa columna es "—".
    """
    t, e, a, f = recortar(t, e, a, f)
    gt, ge, ga = fuzzificar(tiempo, t), fuzzificar(errores, e), fuzzificar(ayudas, a)
    gf = fuzzificar(frustracion, f)
    activas = []
    for etiqueta, rt, re, ra, rf, consecuente in REGLAS_COMPLETAS:
        grados = [gt[rt], ge[re], ga[ra]]
        if rf is not None:
            grados.append(grado_frustracion(rf, gf))
        fuerza = min(grados)
        if fuerza > 0:
            activas.append({
                "regla": etiqueta,
                "SI tiempo es": rt,
                "Y errores son": re,
                "Y ayudas son": ra,
                "Y frustración es": rf or "—",
                "ENTONCES nivel es": consecuente,
                "fuerza": round(fuerza, 3),
            })
    return sorted(activas, key=lambda r: r["fuerza"], reverse=True)


def zonas_nivel():
    """Regresa el intervalo de la salida donde cada nivel tiene pertenencia mayor que cero.

    Returns:
        Diccionario ``{nivel: (inicio, fin)}``.
    """
    u = nivel.universe
    return {nombre: (float(u[termino.mf > 0].min()), float(u[termino.mf > 0].max()))
            for nombre, termino in nivel.terms.items()}


# --- Puntaje que ve el estudiante ---
#
# Con defuzzificación por centroide la salida nunca llega a los extremos del
# universo (compresión del centroide): el máximo posible es el centroide del
# término "avanzado" completo (8.44) y el mínimo el de "novato" (1.56). Para que
# un desempeño perfecto se vea como 10, el puntaje reescala ese rango a 0-10.
# Sólo cambia lo que se muestra: el nivel sigue saliendo del centroide original.

CENTROIDE_MINIMO = float(fuzz.defuzz(nivel.universe, nivel["novato"].mf, "centroid"))
CENTROIDE_MAXIMO = float(fuzz.defuzz(nivel.universe, nivel["avanzado"].mf, "centroid"))


def puntaje(valor):
    """Convierte el centroide (entre 1.56 y 8.44) en un puntaje de 0 a 10.

    Args:
        valor: Salida nítida de ``inferir``.

    Returns:
        Puntaje entre 0 y 10, sólo para mostrarlo al estudiante.
    """
    escalado = (valor - CENTROIDE_MINIMO) / (CENTROIDE_MAXIMO - CENTROIDE_MINIMO) * 10
    return float(np.clip(escalado, 0, 10))


def zonas_puntaje():
    """Regresa las zonas de cada nivel en la escala del puntaje (0 a 10).

    Returns:
        Diccionario ``{nivel: (inicio, fin)}``.
    """
    return {nombre: (puntaje(a), puntaje(b)) for nombre, (a, b) in zonas_nivel().items()}


def figura_salida(t, e, a, f=None):
    """Dibuja el conjunto agregado de la salida y el centroide.

    La interfaz recibe una figura de matplotlib y no necesita conocer scikit-fuzzy.

    Returns:
        ``matplotlib.figure.Figure``; quien la reciba debe cerrarla con ``plt.close``.
    """
    _, _, simulacion = inferir(t, e, a, f)
    with warnings.catch_warnings():
        # scikit-fuzzy llama a fig.show(), que avisa cuando el backend no tiene ventanas.
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
        nivel.view(sim=simulacion)
    figura = plt.gcf()
    eje = figura.axes[0]  # scikit-fuzzy rotula los ejes en inglés
    eje.set_ylabel("Grado de pertenencia")
    eje.set_xlabel("Nivel")
    return figura
