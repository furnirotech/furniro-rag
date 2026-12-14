"""Junta todo en un único CSV: fase1 + CLIP (color y material) + revisión manual.

Para cada producto y cada variable (colores.cuerpo, materiales.cuerpo):
  1. correcciones_manuales.csv  -> gana siempre (es lo que has revisado tú).
  2. fase1.csv                  -> si fase1 ya lo sabe (sacado de la descripción), se queda.
  3. CLIP (colores_probe.csv / materiales_probe.csv) -> solo para los huecos que
     siguen vacíos y si prob_sin_reglas >= --umbral (0.5 por defecto).
     Lo que dejaste como "no sé" en la revisión NO se rellena con CLIP.
En la columna `fuente` se añade de dónde sale cada valor nuevo:
  colores:revision_manual   lo cambiaste a mano (distinto de lo que decía CLIP)
  colores:clip_revisado     lo decía CLIP y está en tus correcciones (lo confirmaste,
                            o en materiales era de los "seguros" que pasaron solos)
  colores:clip              CLIP, sin pasar por la revisión
(igual con materiales:...)

Lee (de data/procesado/):
  fase1.csv, colores_probe.csv, materiales_probe.csv, correcciones_manuales.csv
Escribe:
  data/procesado/fase1_fase2_enriquecida.csv   (mismas columnas que fase1.csv)

Uso (desde la carpeta data/):
  uv run python scripts/juntar_enriquecido.py

Para fijar un valor a mano sin abrir ningún CSV (se guarda en correcciones_manuales.csv
y luego se junta todo):
  uv run python scripts/juntar_enriquecido.py --poner FUR-SIL-001 materiales.cuerpo "Plástico"
  (--poner se puede repetir; para borrar una corrección: --poner SKU variable "")
"""

import argparse
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
PROCESADO = DATA_DIR / "procesado"

# variable -> (columna de fase1, pieza, CSV de CLIP, columna con la predicción de CLIP)
VARIABLES = {
    "colores.cuerpo": ("colores", "cuerpo", PROCESADO / "colores_probe.csv", "color_pred"),
    "materiales.cuerpo": ("materiales", "cuerpo", PROCESADO / "materiales_probe.csv", "material_pred"),
}


def leer_json(texto) -> dict:
    if not isinstance(texto, str) or not texto.strip():
        return {}
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        return {}


def anotar_fuente(fuente, columna: str, origen: str) -> str:
    partes = [p.strip() for p in str(fuente if isinstance(fuente, str) else "").split(";") if p.strip()]
    nueva = f"{columna}:{origen}"
    if nueva not in partes:
        partes.append(nueva)
    return "; ".join(partes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fase1", type=Path, default=PROCESADO / "fase1.csv")
    p.add_argument("--correcciones", type=Path, default=PROCESADO / "correcciones_manuales.csv")
    p.add_argument("--salida", type=Path, default=PROCESADO / "fase1_fase2_enriquecida.csv")
    p.add_argument("--umbral", type=float, default=0.5, help="prob. mínima de CLIP para rellenar sin revisión")
    p.add_argument("--poner", nargs=3, action="append", metavar=("SKU", "VARIABLE", "VALOR"),
                   help="guarda una corrección manual antes de juntar (se puede repetir)")
    args = p.parse_args()
    if args.poner:
        poner(args.correcciones, args.poner)

    df = pd.read_csv(args.fase1, encoding="utf-8-sig", dtype=str).fillna("")
    corr = pd.DataFrame(columns=["sku", "variable", "valor"])
    if args.correcciones.exists():
        corr = pd.read_csv(args.correcciones, encoding="utf-8-sig", dtype=str).fillna("")
    else:
        print(f"(No encuentro {args.correcciones.name}: solo uso fase1 y CLIP)")
    otras = sorted(set(corr["variable"]) - set(VARIABLES))
    if otras:
        print(f"AVISO: variables de correcciones_manuales.csv que no sé aplicar (las salto): {', '.join(otras)}")

    for variable, (col, pieza, clip_csv, clip_col) in VARIABLES.items():
        sel = corr[corr["variable"] == variable]
        manual = dict(zip(sel["sku"], sel["valor"]))
        clip, prob = {}, {}
        if clip_csv.exists():
            c = pd.read_csv(clip_csv)
            clip = dict(zip(c["sku"], c[clip_col]))
            prob = dict(zip(c["sku"], c["prob_sin_reglas"]))
        else:
            print(f"(No encuentro {clip_csv.name}: no relleno {variable} con CLIP)")

        cuenta = {"fase1": 0, "revision_manual": 0, "clip_revisado": 0, "clip": 0, "vacío": 0}
        pisados = []
        for i, fila in df.iterrows():
            d = leer_json(fila[col])
            antes = d.get(pieza, "")
            sku = fila["sku"]
            if sku in manual and manual[sku]:
                valor = manual[sku]
                origen = "clip_revisado" if valor == clip.get(sku) else "revision_manual"
                if antes and antes != valor:
                    pisados.append(f"{sku}: {antes} -> {valor}")
                elif antes == valor:
                    cuenta["fase1"] += 1
                    continue
            elif antes:
                cuenta["fase1"] += 1
                continue
            elif sku in clip and pd.notna(clip[sku]) and prob.get(sku, 0) >= args.umbral \
                    and sku not in revisados_sin_valor(variable):
                valor, origen = clip[sku], "clip"
            else:
                cuenta["vacío"] += 1
                continue
            d[pieza] = valor
            df.at[i, col] = json.dumps(d, ensure_ascii=False)
            df.at[i, "fuente"] = anotar_fuente(fila["fuente"], col, origen)
            cuenta[origen] += 1

        print(f"\n{variable} ({len(df)} productos):")
        for k, v in cuenta.items():
            print(f"  {k:16s} {v}")
        if pisados:
            print("  OJO, la corrección manual cambia lo que decía fase1:")
            print("\n".join("    " + x for x in pisados))

    df.to_csv(args.salida, index=False, encoding="utf-8-sig")
    print(f"\nGuardado: {args.salida}")


def poner(ruta: Path, cambios: list):
    """Añade o cambia filas de correcciones_manuales.csv (valor vacío = borrar)."""
    corr = pd.read_csv(ruta, encoding="utf-8-sig", dtype=str).fillna("") if ruta.exists() \
        else pd.DataFrame(columns=["sku", "variable", "valor"])
    for sku, variable, valor in cambios:
        if variable not in VARIABLES:
            raise SystemExit(f"Variable {variable!r} desconocida. Usa: {', '.join(VARIABLES)}")
        corr = corr[~((corr["sku"] == sku) & (corr["variable"] == variable))]
        if valor.strip():
            corr = pd.concat([corr, pd.DataFrame([{"sku": sku, "variable": variable, "valor": valor.strip()}])],
                             ignore_index=True)
        print(f"Corrección: {sku} {variable} = {valor.strip() or '(borrada)'}")
    corr.to_csv(ruta, index=False, encoding="utf-8")


_cache_revisados = {}


def revisados_sin_valor(variable: str) -> set:
    """SKU que pasaron por la revisión y dejaste sin valor ("no sé"): no se rellenan con CLIP."""
    if variable not in _cache_revisados:
        nombre = "revision_colores.csv" if variable.startswith("colores") else "revision_materiales.csv"
        ruta = PROCESADO / nombre
        s = set()
        if ruta.exists():
            r = pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig", dtype=str).fillna("")
            col = "color" if "color" in r.columns else "valor"
            s = set(r.loc[r[col].isin(["", "?", "-", "(no sé / sin color)"]), "sku"])
        _cache_revisados[variable] = s
    return _cache_revisados[variable]


if __name__ == "__main__":
    main()
