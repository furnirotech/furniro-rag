"""Tests sin red de medidas.py.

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


def correr(filas, descripciones=None):
    fase1 = pd.DataFrame(filas, columns=COLUMNAS_FASE1)
    return md.procesar(fase1, descripciones or {}, md.leer_subtipos())


def test_fase1_decide_el_subtipo():
    df = correr([producto("Sofá Niebla", plazas="3", forma_sofa="lineal")])
    assert df.loc[0, "subtipo"] == "sofa_3_plazas"
    assert "subtipo:fase1" in df.loc[0, "fuente"] and not df.loc[0, "revisar"]


def test_medidas_salen_de_referencias_subtipo():
    df = correr([producto("Sofá Niebla", plazas="3", forma_sofa="lineal")])
    ref = md.leer_subtipos()["sofa_3_plazas"]
    assert [df.loc[0, k] for k in md.MEDIDAS] == [ref[k] for k in md.MEDIDAS]
    assert "largo_cm:referencia_contrastada" in df.loc[0, "fuente"]


def test_plazas_sin_subtipo_exacto_usa_el_mas_cercano():
    df = correr([producto("Sofá Gigante", plazas="7", forma_sofa="lineal")])
    assert df.loc[0, "subtipo"] == "sofa_4_plazas"
    assert "más cercano" in df.loc[0, "revisar"]


def test_varias_opciones_usa_la_primera_y_lo_marca():
    df = correr([producto("Sofá Arena")])
    assert df.loc[0, "subtipo"] == "sofa_3_plazas"
    assert "subtipo:por_defecto" in df.loc[0, "fuente"]
    assert "varias opciones" in df.loc[0, "revisar"]


def test_pista_de_la_descripcion():
    df = correr(
        [producto("Lámpara Tierra")],
        descripciones={"FUR-NEW-001": "Lámpara de mesa con pie de cerámica blanca."},
    )
    assert df.loc[0, "subtipo"] == "lampara_mesa"


def test_medidas_de_la_fase1_no_se_tocan():
    df = correr([producto("Cojín Coral", largo_cm="45", alto_cm="45")])
    fila = df.loc[0]
    assert (fila["largo_cm"], fila["alto_cm"], fila["ancho_cm"]) == ("45", "45", "15")
    assert "ancho_cm:referencia_generica" in fila["fuente"]
    assert "largo_cm:referencia" not in fila["fuente"]


def test_fase1_no_se_modifica():
    fase1 = pd.DataFrame([producto("Cojín Coral")], columns=COLUMNAS_FASE1)
    copia = fase1.copy()
    md.procesar(fase1, {}, md.leer_subtipos())
    pd.testing.assert_frame_equal(fase1, copia)


def test_conjunto_se_desglosa_por_piezas():
    fila = producto(
        "Conjunto Bali",
        es_conjunto="si",
        num_piezas="4",
        piezas="sofá; sillón x2; mesa",
    )
    df = correr([fila])
    piezas = json.loads(df.loc[0, "componentes"])
    assert piezas["sillón"]["unidades"] == 2
    assert piezas["sofá 2 plazas"]["largo_cm"] == 150
    assert df.loc[0, "largo_cm"] == "" and not df.loc[0, "revisar"]


def test_conjunto_con_otro_numero_de_piezas_se_marca():
    df = correr([producto("Sillones Cuerda", es_conjunto="si", num_piezas="3")])
    assert "piezas" in df.loc[0, "revisar"]


def test_producto_de_tipo_desconocido_se_marca():
    df = correr([producto("Biombo Kioto")])
    assert df.loc[0, "subtipo"] == "" and df.loc[0, "largo_cm"] == ""
    assert "no está en REGLAS" in df.loc[0, "revisar"]


def test_reglas_y_referencias_coherentes():
    subtipos = md.leer_subtipos()
    assert set(md.REGLAS) - set(md.CONJUNTOS) <= set(subtipos)
    assert set(md.CONJUNTOS) <= set(md.REGLAS)
    assert all(float(r["largo_cm"]) >= float(r["ancho_cm"]) for r in subtipos.values())


@pytest.mark.skipif(not md.FASE1_PATH.exists(), reason="falta data/procesado/fase1.csv")
def test_catalogo_actual():
    productos = md.leer(md.PRODUCTOS_PATH)
    df = md.procesar(
        md.leer(md.FASE1_PATH),
        dict(zip(productos["id"], productos["description"])),
        md.leer_subtipos(),
    )
    assert len(df) == 80 and (df["subtipo"] != "").all()
    assert all(linea.startswith("OK") for linea in md.comprobaciones(df))
