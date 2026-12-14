"""Pipeline completo de enriquecimiento del catálogo (equipo de Datos).

Lanza, en orden, todos los scripts de data/scripts/ y deja la tabla final en
data/procesado/data_final.csv. Se puede relanzar las veces que haga falta:
  - los pasos pesados (descargas, recortes, CLIP) se SALTAN si su salida ya existe;
  - los pasos baratos (reglas, juntar, medidas) se rehacen siempre;
  - en las dos revisiones a mano el pipeline se PARA, te dice qué hacer y,
    cuando vuelves a lanzarlo, sigue desde ahí.

Uso (desde la carpeta data/):
  uv run python scripts/pipeline.py                 # todo lo que falte
  uv run python scripts/pipeline.py --listar        # ver los pasos y su estado
  uv run python scripts/pipeline.py --forzar materiales,colores   # rehacer esos pasos
  uv run python scripts/pipeline.py --desde juntar  # solo desde ese paso
  uv run python scripts/pipeline.py --revisado materiales         # aplica la revisión aunque no detecte cambios

Pasos:
   1 tablas           get_tables.py           -> datos_csv/*.csv
   2 fase1            fase1_descripcion.py    -> procesado/fase1.csv
                      + correcciones_fase1.csv (arreglos a mano que el script no pisa)
   3 subtipos         medidas.py sobre fase1.csv  -> procesado/subtipos.csv
   4 recortes         aislar_objeto.py        -> procesado/recortes.csv + imagenes/
   5 materiales       material_clip_probe.py  -> procesado/materiales_probe.csv
   6 rev_materiales   revision_materiales.py  -> correcciones_manuales.csv   (A MANO)
   7 colores          color_clip_probe.py     -> procesado/colores_probe.csv
   8 rev_colores      revision_colores.py     -> correcciones_manuales.csv   (A MANO)
   9 juntar           juntar_enriquecido.py   -> procesado/fase1_fase2_enriquecida.csv
  10 medidas          medidas.py              -> procesado/data_final.csv    (TABLA FINAL)
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent  # .../data/scripts
DATA_DIR = SCRIPTS.parent  # .../data
DATOS_CSV = DATA_DIR / "datos_csv"
PROCESADO = DATA_DIR / "procesado"

MODELO_CLIP = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"

FASE1 = PROCESADO / "fase1.csv"
ENRIQUECIDA = PROCESADO / "fase1_fase2_enriquecida.csv"
DATA_FINAL = PROCESADO / "data_final.csv"
SUBTIPOS = PROCESADO / "subtipos.csv"  # medidas.py sobre fase1.csv: solo para el subtipo
RECORTES = PROCESADO / "recortes.csv"
MAT_PROBE = PROCESADO / "materiales_probe.csv"
COL_PROBE = PROCESADO / "colores_probe.csv"
CORRECCIONES = PROCESADO / "correcciones_manuales.csv"
CORRECCIONES_FASE1 = PROCESADO / "correcciones_fase1.csv"  # arreglos a mano de fase1.csv (plazas, forma...)
REV_MAT_CSV = PROCESADO / "revision_materiales.csv"
REV_MAT_HTML = PROCESADO / "revision_materiales.html"
REV_COL_CSV = PROCESADO / "revision_colores.csv"
REV_COL_HTML = PROCESADO / "revision_colores.html"

PASOS = ["tablas", "fase1", "subtipos", "recortes", "materiales", "rev_materiales",
         "colores", "rev_colores", "juntar", "medidas"]


class Parada(Exception):
    """El pipeline se para a propósito (revisión a mano pendiente)."""


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def titulo(n: int, nombre: str, texto: str):
    print(f"\n{'=' * 70}\n[{n}/{len(PASOS)}] {nombre}: {texto}\n{'=' * 70}", flush=True)


def lanzar(script: str, *args: str):
    """Ejecuta data/scripts/<script> con el mismo Python (el del entorno de uv)."""
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print("$ python scripts/" + " ".join([script, *args]), flush=True)
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # tildes en Windows
    inicio = time.time()
    r = subprocess.run(cmd, cwd=DATA_DIR, env=entorno)
    if r.returncode != 0:
        raise SystemExit(f"\nERROR: {script} ha fallado (código {r.returncode}). "
                         f"Corrige el problema y vuelve a lanzar el pipeline: seguirá desde aquí.")
    print(f"  ok ({time.time() - inicio:.0f} s)")


def existen(*rutas: Path) -> bool:
    return all(p.exists() for p in rutas)


def al_dia(salida: Path, *entradas: Path) -> bool:
    """True si la salida existe y es más nueva que todas sus entradas (como make)."""
    if not salida.exists():
        return False
    t = salida.stat().st_mtime
    return all(not e.exists() or e.stat().st_mtime <= t for e in entradas)


def saltar(motivo: str):
    print(f"  SALTO: {motivo}")


def variables_corregidas() -> set:
    """Variables que ya están en correcciones_manuales.csv (p. ej. materiales.cuerpo)."""
    if not CORRECCIONES.exists():
        return set()
    df = pd.read_csv(CORRECCIONES, encoding="utf-8-sig", dtype=str)
    return set(df["variable"].dropna()) if "variable" in df else set()


def revision_materiales_rellena() -> bool:
    if not REV_MAT_CSV.exists():
        return False
    df = pd.read_csv(REV_MAT_CSV, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    return "valor" in df and df["valor"].fillna("").str.strip().ne("").any()


def csv_colores_descargado() -> Path | None:
    """revision_colores.csv en procesado/ o, si no, el de Descargas más nuevo que el HTML."""
    if REV_COL_CSV.exists():
        return REV_COL_CSV
    if not REV_COL_HTML.exists():
        return None
    desde = REV_COL_HTML.stat().st_mtime
    candidatos = sorted((Path.home() / "Downloads").glob("revision_colores*.csv"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    return next((p for p in candidatos if p.stat().st_mtime > desde), None)


# ---------------------------------------------------------------------------
# Pasos
# ---------------------------------------------------------------------------
def paso_tablas(a):
    salidas = [DATOS_CSV / f for f in ("products.csv", "categories.csv", "product_images.csv")]
    if existen(*salidas) and "tablas" not in a.forzar:
        return saltar("ya existen los CSV de datos_csv/ (usa --forzar tablas para volver a bajarlos)")
    lanzar("get_tables.py")


def paso_fase1(a):
    # Solo se rehace si cambió el script o products.csv: así no se pisa un fase1.csv
    # que hayas revisado o editado a mano.
    entradas = (SCRIPTS / "fase1_descripcion.py", DATOS_CSV / "products.csv", DATOS_CSV / "categories.csv")
    if al_dia(FASE1, *entradas) and "fase1" not in a.forzar:
        saltar("fase1.csv está al día con su script y products.csv (--forzar fase1 para rehacerlo)")
        return aplicar_correcciones_fase1()
    if FASE1.exists():
        copia = FASE1.with_name("fase1_antes.csv")
        shutil.copyfile(FASE1, copia)
        print(f"  Copia del fase1.csv anterior en {copia.name} (para comparar si algo cambia)")
    lanzar("fase1_descripcion.py")
    aplicar_correcciones_fase1()


def aplicar_correcciones_fase1():
    """Copia en fase1.csv los arreglos a mano de correcciones_fase1.csv.

    fase1_descripcion.py regenera fase1.csv desde cero, así que lo que se edita a mano
    en fase1.csv se pierde. Por eso esos arreglos viven en correcciones_fase1.csv
    (sku, variable, valor, origen, motivo) y se vuelven a poner aquí cada vez.
    En `fuente` se añade "variable:origen" (p. ej. plazas:revisado_foto).
    """
    if not CORRECCIONES_FASE1.exists():
        return
    corr = pd.read_csv(CORRECCIONES_FASE1, dtype=str, encoding="utf-8-sig").fillna("")
    df = pd.read_csv(FASE1, dtype=str, encoding="utf-8-sig").fillna("")
    malas = sorted(set(corr["variable"]) - set(df.columns))
    if malas:
        raise SystemExit(f"ERROR en {CORRECCIONES_FASE1.name}: columnas que no existen en fase1.csv: {', '.join(malas)}")
    cambios, sin_sku = 0, []
    for c in corr.itertuples():
        filas = df.index[df["sku"] == c.sku]
        if filas.empty:
            sin_sku.append(c.sku)
            continue
        i = filas[0]
        origen = c.origen or "revision_manual"
        fuentes = [f.strip() for f in df.at[i, "fuente"].split(";") if f.strip()]
        fuentes = [f for f in fuentes if not f.startswith(f"{c.variable}:")]  # la de la descripción ya no vale
        nueva = f"{c.variable}:{origen}"
        if df.at[i, c.variable] == c.valor and nueva in df.at[i, "fuente"]:
            continue  # ya estaba puesta
        df.at[i, c.variable] = c.valor
        df.at[i, "fuente"] = "; ".join(fuentes + [nueva])
        cambios += 1
    if cambios:
        df.to_csv(FASE1, index=False, encoding="utf-8-sig")
    print(f"  {CORRECCIONES_FASE1.name}: {cambios} correcciones puestas en fase1.csv "
          f"({len(corr) - cambios - len(sin_sku)} ya estaban)")
    if sin_sku:
        print(f"  AVISO: SKU que no están en fase1.csv: {', '.join(sorted(set(sin_sku)))}")


def paso_subtipos(a):
    # aislar_objeto.py necesita la columna subtipo, que calcula medidas.py.
    # El subtipo solo depende del nombre, la descripción y la fase 1, así que se
    # saca ya de fase1.csv (segundos) a un CSV aparte; la tabla final sale en el paso 10.
    entradas = (FASE1, SCRIPTS / "medidas.py", DATA_DIR / "referencias" / "referencias_subtipo.csv")
    if al_dia(SUBTIPOS, *entradas) and "subtipos" not in a.forzar:
        return saltar("subtipos.csv está al día con fase1.csv y medidas.py")
    lanzar("medidas.py", "--entrada", str(FASE1), "--salida", str(SUBTIPOS))


def paso_recortes(a):
    if RECORTES.exists() and "recortes" not in a.forzar:
        return saltar("ya existe recortes.csv (protege tus arreglos a mano: --caja, --foto-entera...). "
                      "Para rehacerlo todo: --forzar recortes")
    if RECORTES.exists():
        copia = RECORTES.with_name("recortes_antes.csv")
        shutil.copyfile(RECORTES, copia)
        print(f"  AVISO: rehago todos los recortes. Copia del anterior en {copia.name}; "
              f"tus arreglos a mano por SKU se pierden y hay que repetirlos.")
    lanzar("aislar_objeto.py", "--medidas", str(SUBTIPOS))


def paso_materiales(a):
    if MAT_PROBE.exists() and "materiales" not in a.forzar:
        return saltar("ya existe materiales_probe.csv (--forzar materiales para rehacerlo)")
    lanzar("material_clip_probe.py", "--modelo", a.modelo)


def paso_rev_materiales(a):
    if "materiales.cuerpo" in variables_corregidas() and "rev_materiales" not in a.forzar:
        return saltar("la revisión de materiales ya está en correcciones_manuales.csv")
    if REV_MAT_CSV.exists() and (revision_materiales_rellena() or "materiales" in a.revisado):
        lanzar("revision_materiales.py", "--aplicar")
        if "materiales.cuerpo" not in variables_corregidas():
            raise SystemExit("ERROR: revision_materiales.py no ha guardado nada. "
                             "Mira los mensajes de arriba, corrige el CSV y relanza.")
        return
    if not REV_MAT_CSV.exists():
        lanzar("revision_materiales.py")
    raise Parada(f"""REVISIÓN A MANO: MATERIALES
  1. Abre en el navegador las fotos:  {REV_MAT_HTML}
  2. Abre con Excel o VS Code:        {REV_MAT_CSV}
     y rellena la columna "valor" de cada fila:
       1 u ok -> material_pred   |   2 -> material_pred_2
       un material de la lista (p. ej. Madera)   |   vacío o ? -> no lo sé
  3. Guarda el CSV (mismo nombre y sitio) y vuelve a lanzar:
       uv run python scripts/pipeline.py
     Si lo has dejado todo vacío a propósito:
       uv run python scripts/pipeline.py --revisado materiales""")


def paso_colores(a):
    if COL_PROBE.exists() and "colores" not in a.forzar:
        return saltar("ya existe colores_probe.csv (--forzar colores para rehacerlo)")
    lanzar("color_clip_probe.py", "--modelo", a.modelo)


def paso_rev_colores(a):
    if "colores.cuerpo" in variables_corregidas() and "rev_colores" not in a.forzar:
        return saltar("la revisión de colores ya está en correcciones_manuales.csv")
    csv = csv_colores_descargado()
    if csv or "colores" in a.revisado:
        lanzar("revision_colores.py", "--aplicar", *(["--csv", str(csv)] if csv else []))
        return
    if not REV_COL_HTML.exists():
        lanzar("revision_colores.py")
    raise Parada(f"""REVISIÓN A MANO: COLORES
  1. Abre en el navegador:  {REV_COL_HTML}
  2. Cambia SOLO los desplegables que estén mal (los dudosos salen primero, en naranja).
  3. Pulsa "Descargar CSV" (se guarda en Descargas como revision_colores.csv).
  4. Vuelve a lanzar:
       uv run python scripts/pipeline.py
     (encuentra solo el CSV en Descargas; si lo moviste, cópialo a procesado/)""")


def paso_juntar(a):
    lanzar("juntar_enriquecido.py")


def paso_medidas(a):
    lanzar("medidas.py")  # escribe data_final.csv e imprime las comprobaciones


FUNCIONES = {
    "tablas": (paso_tablas, "descargar las tablas de FullStack"),
    "fase1": (paso_fase1, "variables sacadas de la descripción"),
    "subtipos": (paso_subtipos, "subtipo de cada producto (lo necesita el recorte)"),
    "recortes": (paso_recortes, "aislar el producto en cada foto (Grounding DINO + SAM)"),
    "materiales": (paso_materiales, "material con CLIP + linear probe"),
    "rev_materiales": (paso_rev_materiales, "revisión a mano de materiales dudosos"),
    "colores": (paso_colores, "color con CLIP + linear probe"),
    "rev_colores": (paso_rev_colores, "revisión a mano de colores"),
    "juntar": (paso_juntar, "juntar fase1 + CLIP + correcciones"),
    "medidas": (paso_medidas, "medidas y tabla final data_final.csv"),
}


def listar():
    estado = {
        "tablas": existen(DATOS_CSV / "products.csv"),
        "fase1": FASE1.exists(),
        "subtipos": SUBTIPOS.exists(),
        "recortes": RECORTES.exists(),
        "materiales": MAT_PROBE.exists(),
        "rev_materiales": "materiales.cuerpo" in variables_corregidas(),
        "colores": COL_PROBE.exists(),
        "rev_colores": "colores.cuerpo" in variables_corregidas(),
        "juntar": ENRIQUECIDA.exists(),
        "medidas": DATA_FINAL.exists(),
    }
    for n, nombre in enumerate(PASOS, start=1):
        marca = "hecho " if estado[nombre] else "falta "
        print(f"  {n:>2} {marca} {nombre:<15} {FUNCIONES[nombre][1]}")


def lista(texto: str) -> set:
    valores = {x.strip() for x in texto.split(",") if x.strip()}
    malos = valores - set(PASOS) - {"materiales", "colores"}
    if malos:
        raise SystemExit(f"Pasos desconocidos: {', '.join(sorted(malos))}. Válidos: {', '.join(PASOS)}")
    return valores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--listar", action="store_true", help="muestra los pasos y si ya están hechos")
    p.add_argument("--desde", choices=PASOS, default=PASOS[0], help="empieza en este paso")
    p.add_argument("--hasta", choices=PASOS, default=PASOS[-1], help="termina en este paso")
    p.add_argument("--forzar", type=lista, default=set(),
                   help="pasos a rehacer aunque su salida exista, separados por comas")
    p.add_argument("--revisado", type=lista, default=set(),
                   help="materiales y/o colores: aplica la revisión a mano sin comprobar si la has tocado")
    p.add_argument("--modelo", default=MODELO_CLIP, help="modelo de CLIP para material y color")
    a = p.parse_args()

    if a.listar:
        return listar()

    PROCESADO.mkdir(parents=True, exist_ok=True)
    inicio, fin = PASOS.index(a.desde), PASOS.index(a.hasta)
    try:
        for n, nombre in enumerate(PASOS, start=1):
            if not inicio <= n - 1 <= fin:
                continue
            funcion, texto = FUNCIONES[nombre]
            titulo(n, nombre, texto)
            funcion(a)
    except Parada as parada:
        print(f"\n{'#' * 70}\nPIPELINE EN PAUSA\n\n{parada}\n{'#' * 70}")
        return
    print(f"\nPIPELINE TERMINADO. Tabla final: {DATA_FINAL}")


if __name__ == "__main__":
    main()
