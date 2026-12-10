"""Tests sin red ni IA de medidas.py.

uv run pytest data/scripts
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import medidas as md  # noqa: E402

COLUMNAS_FASE1 = [
    "id", "sku", "nombre", "categoria", "largo_cm", "alto_cm", "ancho_cm",
    "plazas", "forma_sofa", "es_conjunto", "num_piezas", "piezas",
    "materiales", "colores", "peso_kg", "montaje", "fuente",
]  # fmt: skip


def producto(nombre, sku="FUR-NEW-001", **campos):
    fila = {c: "" for c in COLUMNAS_FASE1}
    fila.update(id=sku, sku=sku, nombre=nombre, es_conjunto="no")
    fila.update(campos)
    return fila


class IAFalsa:
    """Elige `respuesta` si está entre los candidatos y anota las llamadas."""

    def __init__(self, respuesta=None, probabilidad=0.9):
        self.respuesta, self.probabilidad, self.llamadas = respuesta, probabilidad, []

    def __call__(self, url, candidatos):
        self.llamadas.append(sorted(candidatos.values()))
        objeto = self.respuesta if self.respuesta in candidatos.values() else None
        return objeto or next(iter(candidatos.values())), "", self.probabilidad


def correr(filas, descripciones=None, ia=None):
    fase1 = pd.DataFrame(filas, columns=COLUMNAS_FASE1)
    fotos = {f["id"]: "http://foto" for f in filas}
    return md.procesar(
        fase1,
        descripciones or {},
        fotos,
        md.leer_subtipos(),
        md.leer_descripciones_ia(),
        ia,
    )


def test_fase1_decide_sin_ia():
    df, _ = correr(
        [producto("Sofá Niebla", plazas="3", forma_sofa="lineal")], ia=IAFalsa()
    )
    assert df.loc[0, "objeto"] == "sofa_3_plazas"
    assert "objeto:fase1" in df.loc[0, "fuente"]


def test_medidas_salen_de_referencias_subtipo():
    df, _ = correr([producto("Sofá Niebla", plazas="3", forma_sofa="lineal")])
    ref = md.leer_subtipos()["sofa_3_plazas"]
    assert [df.loc[0, k] for k in md.MEDIDAS] == [ref[k] for k in md.MEDIDAS]
    assert "largo_cm:referencia_contrastada" in df.loc[0, "fuente"]


def test_la_ia_solo_elige_entre_los_candidatos():
    ia = IAFalsa("sofa_rinconera_5")
    df, _ = correr([producto("Sofá Tortuga", forma_sofa="rinconera")], ia=ia)
    assert ia.llamadas == [["sofa_rinconera", "sofa_rinconera_5"]]
    assert df.loc[0, "objeto"] == "sofa_rinconera_5"
    assert "objeto:estimado_clip" in df.loc[0, "fuente"]


def test_ia_con_poca_confianza_se_marca():
    df, _ = correr([producto("Sofá Arena")], ia=IAFalsa("sofa_2_plazas", 0.3))
    assert "la IA duda" in df.loc[0, "revisar"]


def test_sin_ia_usa_el_primero_y_lo_marca():
    df, _ = correr([producto("Sofá Arena")])
    assert df.loc[0, "objeto"] == "sofa_3_plazas"
    assert "objeto:por_defecto" in df.loc[0, "fuente"] and df.loc[0, "revisar"]


def test_si_la_ia_falla_sigue_por_defecto():
    def rota(url, candidatos):
        raise RuntimeError("sin torch")

    df, avisos = correr([producto("Sofá Arena")], ia=rota)
    assert df.loc[0, "objeto"] == "sofa_3_plazas" and avisos


def test_pista_de_la_descripcion():
    df, _ = correr(
        [producto("Lámpara Tierra")],
        descripciones={"FUR-NEW-001": "Lámpara de mesa con pie de cerámica blanca."},
        ia=IAFalsa(),
    )
    assert df.loc[0, "objeto"] == "lampara_mesa"


def test_medidas_de_la_fase1_no_se_tocan():
    df, _ = correr([producto("Cojín Coral", largo_cm="45", alto_cm="45")])
    fila = df.loc[0]
    assert (fila["largo_cm"], fila["alto_cm"], fila["ancho_cm"]) == ("45", "45", "15")
    assert "ancho_cm:referencia_generica" in fila["fuente"]
    assert "largo_cm:referencia" not in fila["fuente"]


def test_fase1_no_se_modifica():
    fase1 = pd.DataFrame([producto("Cojín Coral")], columns=COLUMNAS_FASE1)
    copia = fase1.copy()
    md.procesar(fase1, {}, {}, md.leer_subtipos(), {}, None)
    pd.testing.assert_frame_equal(fase1, copia)


def test_conjunto_se_desglosa_por_piezas():
    fila = producto(
        "Conjunto Bali",
        es_conjunto="si",
        num_piezas="4",
        piezas="sofá; sillón x2; mesa",
    )
    df, _ = correr([fila])
    piezas = json.loads(df.loc[0, "componentes"])
    assert piezas["sillón"]["unidades"] == 2
    assert piezas["sofá 2 plazas"]["largo_cm"] == 150
    assert df.loc[0, "largo_cm"] == "" and not df.loc[0, "revisar"]


def test_conjunto_con_otro_numero_de_piezas_se_marca():
    df, _ = correr([producto("Sillones Cuerda", es_conjunto="si", num_piezas="3")])
    assert "piezas" in df.loc[0, "revisar"]


def test_producto_nuevo_de_tipo_desconocido():
    ia = IAFalsa("espejo_rectangular")
    df, _ = correr([producto("Biombo Kioto")], ia=ia)
    assert df.loc[0, "objeto"] == "espejo_rectangular"
    assert "no está en REGLAS" in df.loc[0, "revisar"]


def test_reglas_y_referencias_coherentes():
    subtipos = md.leer_subtipos()
    sin_conjuntos = set(md.REGLAS) - set(md.CONJUNTOS)
    assert sin_conjuntos <= set(subtipos)  # todos los subtipos tienen medidas
    assert set(md.CONJUNTOS) <= set(md.REGLAS)
    assert all(float(r["largo_cm"]) >= float(r["ancho_cm"]) for r in subtipos.values())


@pytest.mark.skipif(not md.FASE1_PATH.exists(), reason="falta data/procesado/fase1.csv")
def test_catalogo_actual_sin_ia():
    productos = md.leer(md.PRODUCTOS_PATH)
    df, avisos = md.procesar(
        md.leer(md.FASE1_PATH),
        dict(zip(productos["id"], productos["description"])),
        {},
        md.leer_subtipos(),
        md.leer_descripciones_ia(),
        None,
    )
    assert len(df) == 80 and not avisos
    assert all(linea.startswith("OK") for linea in md.comprobaciones(df))
