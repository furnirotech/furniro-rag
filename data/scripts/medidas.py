"""Fase 2 (medidas): qué objeto es cada producto y cuánto mide.

    uv run python data/scripts/medidas.py             # usa la IA cuando hace falta
    uv run python data/scripts/medidas.py --sin-ia    # sin IA: elige por defecto

Lee     data/procesado/fase1.csv          (fase1_descripcion.py)
        data/datos_csv/products.csv        (descripción, para las pistas)
        data/datos_csv/product_images.csv  (foto principal, para la IA)
        data/referencias/objeto.csv        (objetos: descripción, medidas...)
        data/referencias/correcciones_objeto.csv  (opcional: decisiones a mano)
Escribe data/procesado/medidas.csv: fase1.csv + el objeto y las medidas.

Cómo se decide el objeto de cada producto (de más a menos fiable):
1. Corrección a mano, si la hay.
2. Fase 1 + objeto.csv: se parte de los objetos del mismo `tipo` (primera
   palabra del nombre: "Sofá Niebla" -> sofa) y se filtra con lo que sabe la
   fase 1: es_conjunto, `pista` (palabras del nombre/descripción, p. ej.
   "de pie" o "extensible"), plazas y forma_sofa. Si queda uno, ese es.
3. Si quedan varios, la IA (enriquecimiento.py) mira la foto y elige entre
   ESOS candidatos. Sin IA (--sin-ia o si falla), se elige el primero de
   objeto.csv y se marca para revisar.
4. Si el tipo no está en objeto.csv (producto nuevo), la IA elige entre todos.

Medidas: solo se rellenan las celdas vacías (las de la fase 1 mandan) con las
de objeto.csv. Los conjuntos no tienen una medida: en `componentes` va un
diccionario (JSON) con cada pieza, sus unidades y sus medidas.

Columna `fuente`: se AÑADEN entradas (objeto, medidas, componentes) a las de la
fase 1, sin borrar nada, como pide fase1_descripcion.py.

Para un tipo de producto nuevo basta con añadir filas a objeto.csv.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase1_descripcion import (  # noqa: E402
    anotar_fuente,
    quitar_tildes,
    tiene_valor,
    tipo_de_producto,
)

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
FASE1_PATH = DATA_DIR / "procesado" / "fase1.csv"
SALIDA_PATH = DATA_DIR / "procesado" / "medidas.csv"
PRODUCTOS_PATH = DATA_DIR / "datos_csv" / "products.csv"
IMAGENES_PATH = DATA_DIR / "datos_csv" / "product_images.csv"
OBJETOS_PATH = DATA_DIR / "referencias" / "objeto.csv"
CORRECCIONES_PATH = DATA_DIR / "referencias" / "correcciones_objeto.csv"

MEDIDAS = ["largo_cm", "ancho_cm", "alto_cm"]
NUEVAS = ["objeto", "descripcion_objeto", "probabilidad_objeto", "componentes"]
UMBRAL_CONFIANZA = 0.5  # por debajo, la elección de la IA se marca para revisar

# (objeto, descripción elegida, probabilidad) a partir de la URL y los candidatos
Elector = Callable[[str, Dict[str, str]], Tuple[str, str, float]]


# --------------------------------------------------------------- objetos ---


def leer(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype=str, encoding="utf-8-sig").fillna("")


def cumple_pista(pista: str, texto: str) -> bool:
    """'de pie' / 'jardin|exterior' (o) / 'redonda+personas' (y)."""
    return any(
        all(parte.strip() in texto for parte in alternativa.split("+"))
        for alternativa in pista.split("|")
    )


def candidatos(fila: dict, texto: str, objetos: pd.DataFrame) -> Tuple[list, str]:
    """Objetos posibles para el producto y un aviso (o "")."""
    tipo = tipo_de_producto(fila["nombre"])
    c = objetos[objetos["tipo"].map(lambda t: tipo in t.split(";"))]
    if c.empty:
        return (
            list(objetos[objetos["tipo"] != ""]["objeto"]),
            f"tipo '{tipo}' no está en objeto.csv",
        )

    conjunto = fila.get("es_conjunto") == "si"
    c = c[(c["componentes"] != "") == conjunto]

    con_pista = c[c["pista"].map(lambda p: bool(p) and cumple_pista(p, texto))]
    c = con_pista if not con_pista.empty else c[c["pista"] == ""]

    aviso = ""
    if tiene_valor(fila.get("plazas")) and not c.empty:
        n = int(float(fila["plazas"]))
        con_plazas = c[c["plazas"] != ""]
        exactos = con_plazas[con_plazas["plazas"].astype(int) == n]
        if not exactos.empty:
            c = exactos
        elif not con_plazas.empty:
            distancia = (con_plazas["plazas"].astype(int) - n).abs()
            c = con_plazas[distancia == distancia.min()]
            aviso = f"no hay objeto para {n} plazas: se usa el más cercano"

    if tiene_valor(fila.get("forma_sofa")) and not c.empty:
        misma_forma = c[c["forma_sofa"] == fila["forma_sofa"]]
        if not misma_forma.empty:
            c = misma_forma
    return list(c["objeto"]), aviso


def numero(texto: str):
    """'150' -> 150, '1.5' -> 1.5."""
    valor = float(texto)
    return int(valor) if valor.is_integer() else valor


def desglosar(componentes: str, objetos: Dict[str, dict]) -> Tuple[dict, int]:
    """'sillon_exterior x2; mesa' -> ({pieza: {unidades, medidas}}, nº de piezas)."""
    piezas, total = {}, 0
    for trozo in [t.strip() for t in componentes.split(";") if t.strip()]:
        m = re.fullmatch(r"(\S+)(?:\s+x(\d+))?", trozo)
        if m is None:
            raise ValueError(f"pieza mal escrita en objeto.csv: '{trozo}'")
        nombre, unidades = m.group(1), int(m.group(2) or 1)
        ref = objetos[nombre]
        piezas[nombre] = {"unidades": unidades, **{k: numero(ref[k]) for k in MEDIDAS}}
        total += unidades
    return piezas, total


# -------------------------------------------------------------- pipeline ---


def procesar(
    fase1: pd.DataFrame,
    descripciones: Dict[str, str],
    fotos: Dict[str, str],
    objetos: pd.DataFrame,
    correcciones: Dict[str, dict],
    elegir: Optional[Elector] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    por_nombre = {o["objeto"]: o for o in objetos.to_dict("records")}
    descripcion_de = {o: r["description"] for o, r in por_nombre.items()}
    filas, avisos = [], []

    for fila in fase1.to_dict("records"):
        revisar: List[str] = []
        texto = quitar_tildes(
            f"{fila['nombre']} {descripciones.get(fila['id'], '')} {fila.get('piezas', '')}"
        )
        probabilidad: object = ""

        # 1-4. Objeto
        if fila["sku"] in correcciones:
            objeto, origen = correcciones[fila["sku"]]["objeto"], "manual"
        else:
            opciones, aviso = candidatos(fila, texto, objetos)
            if aviso:
                revisar.append(aviso)
            if len(opciones) == 1:
                objeto, origen = opciones[0], "fase1"
            else:
                objeto, origen = opciones[0], "por_defecto"
                if elegir is not None and fila["id"] in fotos:
                    try:
                        cands = {descripcion_de[o]: o for o in opciones}
                        objeto, _, p = elegir(fotos[fila["id"]], cands)
                        origen, probabilidad = "estimado_clip", round(p, 3)
                        if p < UMBRAL_CONFIANZA:
                            revisar.append(f"la IA duda ({p:.0%})")
                    except Exception as e:  # sin torch, sin red, foto rota...
                        avisos.append(f"{fila['sku']}: la IA falló ({e})")
                if origen == "por_defecto":
                    revisar.append(
                        f"varias opciones ({', '.join(opciones)}): sin IA se usa {objeto}"
                    )

        ref = por_nombre.get(objeto)
        if ref is None:
            avisos.append(f"{fila['sku']}: el objeto '{objeto}' no está en objeto.csv")
            ref = {"description": "", "componentes": "", "estado": ""}
        fila.update(objeto=objeto, descripcion_objeto=ref["description"])
        fila["probabilidad_objeto"] = probabilidad
        origenes = {"objeto": origen}

        # 5. Medidas: solo las celdas vacías; los conjuntos, por piezas
        fila["componentes"] = ""
        if ref["componentes"]:
            piezas, total = desglosar(ref["componentes"], por_nombre)
            fila["componentes"] = json.dumps(piezas, ensure_ascii=False)
            origenes["componentes"] = "referencia_objeto"
            if (
                tiene_valor(fila.get("num_piezas"))
                and int(float(fila["num_piezas"])) != total
            ):
                revisar.append(
                    f"la fase 1 cuenta {fila['num_piezas']} piezas y objeto.csv {total}"
                )
        elif ref.get("largo_cm"):
            origen_medida = (
                "referencia_contrastada"
                if ref["estado"] == "contrastado"
                else "referencia_generica"
            )
            for k in MEDIDAS:
                if not tiene_valor(fila.get(k)):
                    fila[k] = ref[k]
                    origenes[k] = origen_medida

        fila["revisar"] = "; ".join(revisar)
        fila["fuente"] = anotar_fuente(fila.get("fuente", ""), fila, origenes)
        filas.append(fila)

    columnas = (
        [c for c in fase1.columns if c != "fuente"] + NUEVAS + ["revisar", "fuente"]
    )
    return pd.DataFrame(filas)[columnas], avisos


def comprobaciones(df: pd.DataFrame) -> List[str]:
    """Reglas generales: valen para cualquier catálogo, no solo para el de hoy."""
    out = []

    def check(nombre: str, malos: list):
        out.append(
            ("OK    " if not malos else "FALLA ")
            + nombre
            + (f": {malos}" if malos else "")
        )

    num = df[MEDIDAS].apply(pd.to_numeric, errors="coerce")
    sin = df[num.isna().any(axis=1) & (df["componentes"] == "")]
    check("todos tienen medidas (o piezas)", list(sin["sku"]))
    check("largo >= ancho", list(df[num["largo_cm"] < num["ancho_cm"]]["sku"]))
    sofas = df[df["objeto"].str.fullmatch(r"sofa_\d+_plazas")].copy()
    sofas["n"] = sofas["objeto"].str.extract(r"(\d+)").astype(int)[0]
    sofas["largo"] = pd.to_numeric(sofas["largo_cm"])
    orden = sofas.groupby("n")["largo"].max().sort_index()
    check(
        "más plazas = sofá más largo",
        [] if orden.is_monotonic_increasing else list(orden.index),
    )
    mesas = df[df["objeto"].str.startswith(("mesa_comedor", "escritorio"))]
    alto = pd.to_numeric(mesas["alto_cm"])
    check(
        "mesas de comedor y escritorios de 65 a 80 cm de alto",
        list(mesas[(alto < 65) | (alto > 80)]["sku"]),
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase 2: objeto y medidas")
    parser.add_argument("--entrada", type=Path, default=FASE1_PATH)
    parser.add_argument("--salida", type=Path, default=SALIDA_PATH)
    parser.add_argument("--sin-ia", action="store_true", help="no usar la IA (CLIP)")
    args = parser.parse_args()

    if not args.entrada.exists():
        print(
            f"No encuentro {args.entrada}. Ejecuta antes data/scripts/fase1_descripcion.py"
        )
        return 1
    fase1 = leer(args.entrada)
    productos = leer(PRODUCTOS_PATH)
    descripciones = dict(zip(productos["id"], productos["description"]))
    imagenes = leer(IMAGENES_PATH)
    principal = imagenes[imagenes["sort_order"] == "0"]  # is_primary llega vacío
    fotos = dict(zip(principal["product_id"], principal["url"]))
    objetos = leer(OBJETOS_PATH)
    correcciones = (
        {r["sku"]: r for r in leer(CORRECCIONES_PATH).to_dict("records")}
        if CORRECCIONES_PATH.exists()
        else {}
    )

    elegir = None
    if not args.sin_ia:
        from enriquecimiento import elegir_objeto

        elegir = elegir_objeto

    df, avisos = procesar(fase1, descripciones, fotos, objetos, correcciones, elegir)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False, encoding="utf-8-sig")

    for a in avisos:
        print("AVISO", a)
    print(f"\n{len(df)} productos -> {args.salida}")
    origen = df["fuente"].str.extract(r"objeto:(\w+)")[0].value_counts()
    for k, v in origen.items():
        print(f"  objeto {k}: {v}")
    a_revisar = df[df["revisar"] != ""]
    print(f"  a revisar: {len(a_revisar)}")
    for _, f in a_revisar.iterrows():
        print(f"    {f['sku']} {f['nombre']}: {f['revisar']}")
    print()
    for linea in comprobaciones(df):
        print(linea)
    return 0


if __name__ == "__main__":
    sys.exit(main())
