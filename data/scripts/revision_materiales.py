"""Revisión a mano de los materiales dudosos de material_clip_probe.py.

Paso 1 (preparar):
  uv run python scripts/revision_materiales.py
  -> procesado/revision_materiales.csv   (los huecos dudosos, con la columna "valor" vacía)
  -> procesado/revision_materiales.html  (miniaturas para mirarlas rápido en el navegador)

Paso 2: abre el CSV (Excel o VS Code) y rellena "valor" en cada fila:
     1 u ok  -> me quedo con material_pred
     2       -> me quedo con material_pred_2
     un material de la lista (p. ej. Madera) -> ese
     vacío o ? -> no lo sé, se queda sin material

Paso 3 (aplicar):
  uv run python scripts/revision_materiales.py --aplicar
  -> procesado/correcciones_manuales.csv  (sku, variable, valor)
     Incluye los huecos seguros (prob_sin_reglas >= umbral) y los que has revisado.
     Si el fichero ya existe, se conservan sus otras filas.

Opciones: --umbral 0.5 (por defecto)
"""

import argparse
import html
import os
import unicodedata
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
PROCESADO = DATA_DIR / "procesado"
IMAGENES = DATA_DIR / "imagenes"

PROBE = PROCESADO / "materiales_probe.csv"
RECORTES = PROCESADO / "recortes.csv"
REVISION = PROCESADO / "revision_materiales.csv"
HTML = PROCESADO / "revision_materiales.html"
CORRECCIONES = PROCESADO / "correcciones_manuales.csv"
VARIABLE = "materiales.cuerpo"  # nombre de la variable en correcciones_manuales.csv

MATERIALES = [
    "Madera", "Tela / Lino", "Terciopelo / Borreguito", "Piel / Polipiel", "Metal",
    "Mimbre / Ratán / Yute", "Cuerda trenzada", "Mármol", "Cerámica", "Cristal / Espejo",
    "Lana", "Papel / Lienzo", "Cera", "Plástico",
]


def normal(t: str) -> str:
    t = unicodedata.normalize("NFD", str(t).strip().lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").replace(" ", "")


def resolver_ruta(ruta: str) -> Path | None:
    if not isinstance(ruta, str) or not ruta:
        return None
    p = Path(ruta)
    for c in (p, DATA_DIR / p, IMAGENES / "recortes" / Path(ruta.replace("\\", "/")).name):
        if c.exists():
            return c
    return None


def buscar_original(recorte: Path | None) -> Path | None:
    if recorte is None:
        return None
    return next((IMAGENES / "originales").glob(f"{recorte.stem}.*"), None)


def preparar(umbral: float):
    df = pd.read_csv(PROBE)
    rec = pd.read_csv(RECORTES).drop_duplicates("sku")[["sku", "ruta_recorte"]]
    dud = df[(df["tipo"] == "hueco") & (df["prob_sin_reglas"] < umbral)].merge(rec, on="sku", how="left")
    dud["recorte"] = dud["ruta_recorte"].map(resolver_ruta)
    dud["original"] = dud["recorte"].map(buscar_original)
    out = dud[["sku", "nombre", "material_pred", "material_pred_2", "prob_sin_reglas"]].copy()
    out["ruta_recorte"] = dud["recorte"].map(lambda p: str(p) if p else "")
    out["ruta_original"] = dud["original"].map(lambda p: str(p) if p else "")
    out["valor"] = ""
    out = out.sort_values("prob_sin_reglas")
    if REVISION.exists():
        print(f"AVISO: {REVISION.name} ya existía; lo copio a {REVISION.stem}_antes.csv")
        REVISION.replace(REVISION.with_name(f"{REVISION.stem}_antes.csv"))
    # ";" y utf-8-sig: así el Excel en español lo abre en columnas y con tildes
    out.to_csv(REVISION, index=False, sep=";", encoding="utf-8-sig")

    def img(p):
        if not p:
            return "<div class='no'>sin imagen</div>"
        rel = Path(os.path.relpath(p, HTML.parent)).as_posix()
        return f"<a href='{html.escape(rel)}' target='_blank'><img src='{html.escape(rel)}'></a>"

    tarjetas = "".join(
        f"<div class='t'>{img(r.ruta_recorte)}{img(r.ruta_original)}"
        f"<b>{html.escape(r.sku)}</b> {html.escape(r.nombre)}<br>"
        f"1: {html.escape(r.material_pred)} &nbsp; 2: {html.escape(r.material_pred_2)}"
        f"<br><small>prob CLIP {r.prob_sin_reglas:.2f}</small></div>"
        for r in out.itertuples()
    )
    HTML.write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Revisión de materiales</title><style>"
        "body{font-family:sans-serif;margin:20px}.t{display:inline-block;width:330px;margin:8px;"
        "padding:8px;border:1px solid #ccc;border-radius:8px;vertical-align:top}"
        "img{width:160px;height:160px;object-fit:contain;background:#eee;margin-right:4px}"
        ".no{display:inline-block;width:160px;height:160px;background:#eee;color:#888}</style>"
        f"<h2>Materiales dudosos ({len(out)}): recorte | foto original</h2>"
        f"<p>Materiales válidos: {html.escape(' · '.join(MATERIALES))}</p>{tarjetas}",
        encoding="utf-8",
    )
    print(f"{len(out)} productos para revisar (prob_sin_reglas < {umbral}).")
    print(f"  CSV:  {REVISION}\n  HTML: {HTML}")


def interpretar(valor, fila) -> str | None:
    v = "" if pd.isna(valor) else str(valor).strip()
    if v in ("", "?", "-"):
        return None
    if v.lower() in ("1", "ok"):
        return fila["material_pred"]
    if v == "2":
        return fila["material_pred_2"]
    por_nombre = {normal(m): m for m in MATERIALES}
    if normal(v) in por_nombre:
        return por_nombre[normal(v)]
    raise ValueError(f"{fila['sku']}: no entiendo el valor {v!r}. Usa 1, 2 o uno de: {', '.join(MATERIALES)}")


def aplicar(umbral: float):
    df = pd.read_csv(PROBE)
    seguros = df[(df["tipo"] == "hueco") & (df["prob_sin_reglas"] >= umbral)]
    filas = [{"sku": r.sku, "variable": VARIABLE, "valor": r.material_pred} for r in seguros.itertuples()]

    rev = pd.read_csv(REVISION, sep=None, engine="python", encoding="utf-8-sig", dtype={"valor": str})  # "," o ";"
    errores, sin_valor = [], []
    for _, f in rev.iterrows():
        try:
            m = interpretar(f["valor"], f)
        except ValueError as e:
            errores.append(str(e))
            continue
        if m:
            filas.append({"sku": f["sku"], "variable": VARIABLE, "valor": m})
        else:
            sin_valor.append(f["sku"])
    if errores:
        print("Corrige estas filas del CSV y vuelve a ejecutar (no he guardado nada):")
        print("\n".join("  " + e for e in errores))
        return

    nuevas = pd.DataFrame(filas, columns=["sku", "variable", "valor"])
    if CORRECCIONES.exists():
        viejas = pd.read_csv(CORRECCIONES, encoding="utf-8-sig")
        clave = set(zip(nuevas.sku, nuevas.variable))
        viejas = viejas[[(s, v) not in clave for s, v in zip(viejas.sku, viejas.variable)]]
        nuevas = pd.concat([viejas, nuevas], ignore_index=True)
    nuevas.to_csv(CORRECCIONES, index=False, encoding="utf-8")
    print(f"Guardado {CORRECCIONES}: {len(seguros)} automáticos + {len(rev) - len(sin_valor)} revisados.")
    if sin_valor:
        print(f"Sin material (los dejaste vacíos): {', '.join(sin_valor)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aplicar", action="store_true", help="pasa la revisión a correcciones_manuales.csv")
    p.add_argument("--umbral", type=float, default=0.5)
    a = p.parse_args()
    aplicar(a.umbral) if a.aplicar else preparar(a.umbral)


if __name__ == "__main__":
    main()
