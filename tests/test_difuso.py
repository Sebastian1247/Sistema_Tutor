"""Pruebas del sistema de inferencia difusa Mamdani."""

import pytest

from tutor import difuso


def test_ejemplo_resuelto_a_mano():
    """(tiempo=10, errores=4, ayudas=1.5) -> 6.74, avanzado."""
    valor, etiqueta, _ = difuso.inferir(10, 4, 1.5)
    assert valor == pytest.approx(6.74, abs=0.01)
    assert etiqueta == "avanzado"


def test_fuzzificacion_del_ejemplo_a_mano():
    assert difuso.fuzzificar(difuso.tiempo, 10) == pytest.approx(
        {"corto": 2 / 7, "medio": 0.2, "largo": 0.0})
    assert difuso.fuzzificar(difuso.errores, 4) == pytest.approx(
        {"pocos": 0.0, "algunos": 2 / 3, "muchos": 0.0})
    assert difuso.fuzzificar(difuso.ayudas, 1.5) == pytest.approx(
        {"pocas": 0.5, "algunas": 0.25, "muchas": 0.0})


def test_veto_por_muchas_ayudas():
    valor, etiqueta, _ = difuso.inferir(2, 0, 8)
    assert etiqueta == "novato"
    assert valor < 3


def test_todo_regular_da_intermedio():
    valor, etiqueta, _ = difuso.inferir(18, 5, 3)
    assert valor == pytest.approx(5.0, abs=0.01)
    assert etiqueta == "intermedio"


@pytest.mark.parametrize("entradas, esperado", [
    ((0, 0, 0), "avanzado"),          # el mejor caso
    ((60, 15, 10), "novato"),         # el peor caso
    ((60, 15, 0), "novato"),          # "me rindo" sin ayudas
])
def test_extremos(entradas, esperado):
    _, etiqueta, _ = difuso.inferir(*entradas)
    assert etiqueta == esperado


def test_recortar_lleva_las_entradas_a_su_universo():
    assert difuso.recortar(80, -1, 12, 1.5) == (60.0, 0.0, 10.0, 1.0)
    assert difuso.recortar(10, 4, 1) == (10.0, 4.0, 1.0, 0.0)   # sin cámara = frustración 0
    assert difuso.inferir(80, 20, 15)[0] == pytest.approx(difuso.inferir(60, 15, 10)[0])


def test_reglas_activadas_del_ejemplo_a_mano():
    activas = difuso.reglas_activadas(10, 4, 1.5)
    fuerzas = {r["regla"]: r["fuerza"] for r in activas}
    # R4: corto ∧ algunos ∧ pocas = min(0.286, 0.667, 0.5)
    assert fuerzas == pytest.approx({"R4": 0.286, "R5": 0.25, "R13": 0.2, "R14": 0.2})
    assert [r["fuerza"] for r in activas] == sorted(fuerzas.values(), reverse=True)


def test_puntaje_reescala_el_centroide_de_0_a_10():
    # Compresión del centroide: la salida sólo va de 1.56 a 8.44
    assert difuso.CENTROIDE_MINIMO == pytest.approx(1.56, abs=0.01)
    assert difuso.CENTROIDE_MAXIMO == pytest.approx(8.44, abs=0.01)
    assert difuso.puntaje(difuso.inferir(0, 0, 0)[0]) == pytest.approx(10, abs=0.01)
    assert difuso.puntaje(difuso.inferir(60, 15, 10)[0]) == pytest.approx(0, abs=0.01)
    assert difuso.puntaje(6.74) == pytest.approx(7.53, abs=0.01)


def test_tabla_fuzzificacion_tiene_una_fila_por_termino():
    filas = difuso.tabla_fuzzificacion(10, 4, 1.5)
    assert len(filas) == 9
    assert {f["variable"] for f in filas} == {"tiempo", "errores", "ayudas"}


def test_tabla_fuzzificacion_incluye_la_frustracion_si_se_midio():
    filas = difuso.tabla_fuzzificacion(10, 4, 1.5, 0.3)
    assert len(filas) == 12
    assert {f["término"]: f["grado"] for f in filas if f["variable"] == "frustracion"} == (
        pytest.approx({"baja": 0.667, "media": 0.333, "alta": 0.0}, abs=0.001))


# --- frustración ---

def test_son_41_reglas():
    # 27 base + 4 de avanzado y 10 de intermedio partidas por el freno
    assert len(difuso.REGLAS) == 27
    assert len(difuso.reglas) == len(difuso.REGLAS_COMPLETAS) == 41
    frenadas = [r for r in difuso.REGLAS_COMPLETAS if r[0].endswith("f")]
    assert len(frenadas) == 14


@pytest.mark.parametrize("valor", [0.0, 0.2, 0.33, 0.4, 0.47, 0.55, 0.9])
def test_los_conjuntos_de_frustracion_suman_uno(valor):
    assert sum(difuso.fuzzificar(difuso.frustracion, valor).values()) == pytest.approx(1)


@pytest.mark.parametrize("entradas", [(3, 0, 0), (10, 4, 1.5), (18, 5, 3), (2, 0, 8)])
def test_frustracion_baja_da_lo_mismo_que_sin_camara(entradas):
    # Cara relajada o concentrada (10-25 %) no cambia nada
    sin_camara = difuso.inferir(*entradas)[0]
    assert difuso.inferir(*entradas, 0.0)[0] == pytest.approx(sin_camara)
    assert difuso.inferir(*entradas, 0.2)[0] == pytest.approx(sin_camara)


def test_frustracion_media_frena_avanzado():
    # Rápido, sin errores ni ayudas: sólo activa R1, que daría avanzado
    assert difuso.inferir(3, 0, 0, 0.4)[1] == "intermedio"
    activas = difuso.reglas_activadas(3, 0, 0, 0.4)
    assert [r["regla"] for r in activas] == ["R1f"]
    assert activas[0]["Y frustración es"] == "no baja"


def test_frustracion_media_no_baja_intermedio():
    assert difuso.inferir(18, 5, 3, 0.4)[0] == pytest.approx(5.0, abs=0.01)


def test_frustracion_alta_baja_un_nivel():
    assert difuso.inferir(3, 0, 0, 0.8)[1] == "intermedio"    # avanzado -> intermedio
    assert difuso.inferir(18, 5, 3, 0.8)[1] == "novato"       # intermedio -> novato


def test_frustracion_no_cambia_novato():
    assert difuso.inferir(2, 0, 8, 0.9)[0] == pytest.approx(difuso.inferir(2, 0, 8)[0])


@pytest.mark.parametrize("entradas", [
    (3, 0, 0), (10, 4, 1.5), (18, 5, 3), (25, 7, 3), (40, 2, 0), (8, 9, 2), (30, 12, 5),
])
def test_la_frustracion_nunca_sube_el_nivel(entradas):
    valores = [difuso.inferir(*entradas, f)[0] for f in (0, 0.25, 0.35, 0.45, 0.55, 0.8, 1)]
    assert all(b <= a + 1e-6 for a, b in zip(valores, valores[1:]))


def test_reglas_sin_frustracion_muestran_guion():
    activas = difuso.reglas_activadas(2, 0, 8, 0.9)   # veto: R3 no depende de la frustración
    assert all(r["Y frustración es"] == "—" for r in activas)
