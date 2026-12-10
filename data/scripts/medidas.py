"""Fase 2 (medidas): qué objeto es cada producto y cuánto mide.

    uv run python data/scripts/medidas.py             # usa la IA cuando hace falta
    uv run python data/scripts/medidas.py --sin-ia    # sin IA: elige por defecto

Lee     data/procesado/fase1.csv                  (fase1_descripcion.py; no se modifica)
        data/datos_csv/products.csv                (descripción, para las pistas)
        data/datos_csv/product_images.csv          (foto principal, para la IA)
        data/referencias/referencias_subtipo.csv   (MEDIDAS de cada subtipo)
        data/referencias/referencias_objeto.csv    (solo las descripciones para la IA)
Escribe data/procesado/medidas.csv: un archivo NUEVO con las columnas de fase1.csv
        más el objeto (subtipo) y las medidas que faltaban.

Cómo se decide el subtipo de cada producto:
1. Fase 1 + REGLAS (abajo): se parte de los subtipos del mismo tipo (primera
   palabra del nombre: "Sofá Niebla" -> sofa) y se filtra con lo que sabe la
   fase 1: es_conjunto, pista (palabras del nombre o la descripción, p. ej.
   "de pie" o "extensible"), plazas y forma_sofa. Si queda uno, ese es.
2. Si quedan varios, la IA (enriquecimiento.py) mira la foto y elige entre
   ESOS candidatos, con sus descripciones de referencias_objeto.csv.
   Sin IA (--sin-ia o si falla), se elige el primero en el orden de REGLAS y
   se marca para revisar.
3. Si el tipo no está en REGLAS (producto nuevo), la IA elige entre todos.
El nombre del objeto en referencias_objeto.csv debe ser el mismo que el del
subtipo en referencias_subtipo.csv: así se relacionan.

Medidas: solo se rellenan las celdas vacías (las de la fase 1 mandan) con las
de referencias_subtipo.csv (largo = lado horizontal mayor, ancho = el otro,
alto = altura, como en la fase 1). Los conjuntos se desglosan (CONJUNTOS): en
`componentes` va un diccionario (JSON) con cada pieza, sus unidades y medidas.

Columna `fuente`: se AÑADEN entradas (objeto, medidas, componentes) a las de la
fase 1, sin borrar nada, como pide fase1_descripcion.py.
"""

import argparse
import json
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
SUBTIPOS_PATH = DATA_DIR / "referencias" / "referencias_subtipo.csv"
OBJETOS_PATH = DATA_DIR / "referencias" / "referencias_objeto.csv"

MEDIDAS = ["largo_cm", "ancho_cm", "alto_cm"]
NUEVAS = ["objeto", "descripcion_objeto", "probabilidad_objeto", "componentes"]
UMBRAL_CONFIANZA = 0.5  # por debajo, la elección de la IA se marca para revisar

# (objeto, descripción elegida, probabilidad) a partir de la URL y los candidatos
Elector = Callable[[str, Dict[str, str]], Tuple[str, str, float]]

# subtipo -> (tipo(s) separados por ";", pista, plazas, forma_sofa).
# pista: palabras que deben aparecer en el nombre/descripción; "|" = o, "+" = y.
# El orden importa: sin IA, entre varias opciones se elige la primera.
REGLAS = {
    "silla_comedor": ("silla", "", "", ""),
    "silla_plegable": ("silla", "plegable", "", ""),
    "taburete_alto": ("taburete", "alto|barra", "", ""),
    "taburete_bajo": ("taburete", "", "", ""),
    "sillon_orejero": ("sillon", "orejero", "", ""),
    "butaca": ("butaca;sillon", "", "", ""),
    "mecedora": ("mecedora", "", "", ""),
    "puf": ("puf", "", "", ""),
    "sofa_3_plazas": ("sofa", "", "3", "lineal"),
    "sofa_2_plazas": ("sofa", "", "2", "lineal"),
    "sofa_4_plazas": ("sofa", "", "4", "lineal"),
    "sofa_chaise_longue": ("sofa", "", "", "chaise_longue"),
    "sofa_rinconera": ("sofa", "", "", "rinconera"),
    "sofa_rinconera_5": ("sofa", "", "5", "rinconera"),
    "sofa_cama": ("sofa", "sofa cama", "", ""),
    "conjunto_exterior": ("conjunto", "", "", ""),
    "pareja_sillones_exterior": ("sillones", "", "", ""),
    "mesa_comedor_4": ("mesa", "", "4", ""),
    "mesa_comedor_6": ("mesa", "", "6", ""),
    "mesa_comedor_8": ("mesa", "", "8", ""),
    "mesa_comedor_extensible": ("mesa", "extensible", "6", ""),
    "mesa_comedor_redonda_4": ("mesa", "redonda+personas", "4", ""),
    "mesa_centro_redonda": ("mesa", "de centro", "", ""),
    "mesa_auxiliar_redonda": ("mesa", "auxiliar", "", ""),
    "mesa_jardin_plegable": ("mesa", "jardin|exterior", "", ""),
    "set_mesas_centro": ("mesa;mesas", "de centro", "", ""),
    "set_mesas_nido": ("mesa;mesas", "auxiliar", "", ""),
    "escritorio": ("escritorio", "", "", ""),
    "escritorio_doble": ("escritorio", "", "2", ""),
    "escritorio_elevable": ("escritorio", "elevable", "", ""),
    "consola": ("consola", "", "", ""),
    "cama_matrimonio": ("cama", "", "", ""),
    "cama_individual": ("cama", "individual", "", ""),
    "cabecero": ("cabecero", "", "", ""),
    "cuna": ("cuna", "", "", ""),
    "banco_dormitorio": ("banco", "", "", ""),
    "mesita_noche": ("mesita", "", "", ""),
    "comoda": ("comoda", "", "", ""),
    "armario_2_puertas": ("armario", "", "", ""),
    "estanteria": ("estanteria", "", "", ""),
    "perchero_pared": ("perchero", "", "", ""),
    "lampara_techo": ("lampara", "techo|colgante", "", ""),
    "lampara_pie": ("lampara", "de pie", "", ""),
    "lampara_mesa": ("lampara", "de mesa", "", ""),
    "flexo": ("flexo", "", "", ""),
    "aplique_pared": ("aplique", "", "", ""),
    "guirnalda_luces": ("guirnalda", "", "", ""),
    "alfombra": ("alfombra", "", "", ""),
    "cojin": ("cojin", "", "", ""),
    "manta": ("manta", "", "", ""),
    "funda_nordica": ("funda", "", "", ""),
    "juego_sabanas": ("sabanas", "", "", ""),
    "espejo_rectangular": ("espejo", "", "", ""),
    "espejo_redondo": ("espejo", "redondo", "", ""),
    "lamina": ("lamina", "", "", ""),
    "reloj_pared": ("reloj", "", "", ""),
    "jarron": ("jarron", "", "", ""),
    "maceta": ("maceta", "", "", ""),
    "cesta": ("cesta", "", "", ""),
    "taza": ("taza", "", "", ""),
    "vela": ("vela", "", "", ""),
}  # fmt: skip


def _pieza(unidades: int, largo: float, ancho: float, alto: float) -> dict:
    return {"unidades": unidades, "largo_cm": largo, "ancho_cm": ancho, "alto_cm": alto}


# Conjuntos: piezas que los forman, con sus unidades y medidas (cm).
# Origen: sofá de exterior contrastado con IKEA SEGERÖN (152x76x76); el resto,
# medidas genéricas de cada tipo de pieza.
CONJUNTOS = {
    "conjunto_exterior": {
        "sofá 2 plazas": _pieza(1, 150, 75, 75),
        "sillón": _pieza(2, 80, 75, 80),
        "mesa de centro": _pieza(1, 95, 55, 40),
    },
    "pareja_sillones_exterior": {"sillón": _pieza(2, 80, 75, 80)},
    "set_mesas_centro": {
        "mesa de centro grande": _pieza(1, 80, 80, 45),
        "mesa de centro pequeña": _pieza(1, 60, 60, 38),
    },
    "set_mesas_nido": {
        "mesa auxiliar grande": _pieza(1, 50, 50, 55),
        "mesa auxiliar pequeña": _pieza(1, 40, 40, 48),
    },
}


# ------------------------------------------------------------ referencias ---


def leer(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype=str, encoding="utf-8-sig").fillna("")


def numero(valor: float):
    """150.0 -> 150, 1.5 -> 1.5."""
    return int(valor) if float(valor).is_integer() else valor


def leer_subtipos(ruta: Path = SUBTIPOS_PATH) -> Dict[str, dict]:
    """subtipo -> {largo_cm, ancho_cm, alto_cm, estado} desde referencias_subtipo.csv.

    En ese archivo las medidas son ancho (frontal), fondo y alto; aquí se pasan
    al criterio de la fase 1: largo = lado horizontal mayor, ancho = el otro.
    """
    subtipos = {}
    for r in leer(ruta).to_dict("records"):
        frente, fondo = float(r["width_cm"]), float(r["depth_cm"])
        subtipos[r["subtipo"]] = {
            "largo_cm": f"{numero(max(frente, fondo))}",
            "ancho_cm": f"{numero(min(frente, fondo))}",
            "alto_cm": f"{numero(float(r['height_cm']))}",
            "estado": r.get("estado", ""),
        }
    return subtipos


def leer_descripciones_ia(ruta: Path = OBJETOS_PATH) -> Dict[str, str]:
    """objeto -> descripción para la IA, desde referencias_objeto.csv."""
    if not ruta.exists():
        return {}
    return {r["objeto"]: r["description"] for r in leer(ruta).to_dict("records")}


def tabla_reglas() -> pd.DataFrame:
    filas = [
        {"objeto": o, "tipo": t, "pista": p, "plazas": n, "forma_sofa": f}
        for o, (t, p, n, f) in REGLAS.items()
    ]
    tabla = pd.DataFrame(filas)
    tabla["conjunto"] = tabla["objeto"].isin(CONJUNTOS)
    return tabla


# -------------------------------------------------------------- subtipo ---


def cumple_pista(pista: str, texto: str) -> bool:
    """'de pie' / 'jardin|exterior' (o) / 'redonda+personas' (y)."""
    return any(
        all(parte.strip() in texto for parte in alternativa.split("+"))
        for alternativa in pista.split("|")
    )


def candidatos(fila: dict, texto: str, reglas: pd.DataFrame) -> Tuple[list, str]:
    """Subtipos posibles para el producto y un aviso (o "")."""
    tipo = tipo_de_producto(fila["nombre"])
    c = reglas[reglas["tipo"].map(lambda t: tipo in t.split(";"))]
    if c.empty:
        return list(reglas["objeto"]), f"tipo '{tipo}' no está en REGLAS"

    c = c[c["conjunto"] == (fila.get("es_conjunto") == "si")]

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
            aviso = f"no hay subtipo para {n} plazas: se usa el más cercano"

    if tiene_valor(fila.get("forma_sofa")) and not c.empty:
        misma_forma = c[c["forma_sofa"] == fila["forma_sofa"]]
        if not misma_forma.empty:
            c = misma_forma
    return list(c["objeto"]), aviso


# -------------------------------------------------------------- pipeline ---


def procesar(
    fase1: pd.DataFrame,
    descripciones: Dict[str, str],
    fotos: Dict[str, str],
    subtipos: Dict[str, dict],
    descripciones_ia: Dict[str, str],
    elegir: Optional[Elector] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Devuelve una tabla NUEVA (fase1 no se modifica) y los avisos."""
    reglas = tabla_reglas()
    filas, avisos = [], []

    for original in fase1.to_dict("records"):
        fila = dict(original)
        revisar: List[str] = []
        texto = quitar_tildes(
            f"{fila['nombre']} {descripciones.get(fila['id'], '')} "
            f"{fila.get('piezas', '')}"
        )
        probabilidad: object = ""

        # Subtipo
        opciones, aviso = candidatos(fila, texto, reglas)
        if aviso:
            revisar.append(aviso)
        if len(opciones) == 1:
            objeto, origen = opciones[0], "fase1"
        else:
            objeto, origen = opciones[0], "por_defecto"
            cands = {descripciones_ia[o]: o for o in opciones if o in descripciones_ia}
            if elegir is not None and fila["id"] in fotos and len(cands) > 1:
                try:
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

        fila["objeto"] = objeto
        fila["descripcion_objeto"] = descripciones_ia.get(objeto, "")
        fila["probabilidad_objeto"] = probabilidad
        fila["componentes"] = ""
        origenes = {"objeto": origen}

        # Medidas: solo las celdas vacías; los conjuntos, por piezas
        if objeto in CONJUNTOS:
            piezas = CONJUNTOS[objeto]
            fila["componentes"] = json.dumps(piezas, ensure_ascii=False)
            origenes["componentes"] = "conjunto_medidas_py"
            total = sum(p["unidades"] for p in piezas.values())
            if (
                tiene_valor(fila.get("num_piezas"))
                and int(float(fila["num_piezas"])) != total
            ):
                revisar.append(
                    f"la fase 1 cuenta {fila['num_piezas']} piezas y CONJUNTOS {total}"
                )
        elif objeto in subtipos:
            ref = subtipos[objeto]
            de_donde = (
                "referencia_contrastada"
                if ref["estado"] == "contrastado"
                else "referencia_generica"
            )
            for k in MEDIDAS:
                if not tiene_valor(fila.get(k)):
                    fila[k] = ref[k]
                    origenes[k] = de_donde
        else:
            revisar.append(f"'{objeto}' no está en referencias_subtipo.csv")

        fila["revisar"] = "; ".join(revisar)
        fila["fuente"] = anotar_fuente(fila.get("fuente", ""), fila, origenes)
        filas.append(fila)

    columnas = [c for c in fase1.columns if c != "fuente"]
    columnas += NUEVAS + ["revisar", "fuente"]
    return pd.DataFrame(filas)[columnas], avisos


def comprobaciones(df: pd.DataFrame) -> List[str]:
    """Reglas generales: valen para cualquier catálogo, no solo para el de hoy."""
    out = []

    def check(nombre: str, malos: list):
        estado = "OK    " if not malos else "FALLA "
        out.append(estado + nombre + (f": {malos}" if malos else ""))

    num = df[MEDIDAS].apply(pd.to_numeric, errors="coerce")
    sin = df[num.isna().any(axis=1) & (df["componentes"] == "")]
    check("todos tienen medidas (o piezas)", list(sin["sku"]))
    check("largo >= ancho", list(df[num["largo_cm"] < num["ancho_cm"]]["sku"]))
    sofas = df[df["objeto"].str.fullmatch(r"sofa_\d+_plazas")].copy()
    sofas["n"] = sofas["objeto"].str.extract(r"(\d+)")[0].astype(int)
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
    parser = argparse.ArgumentParser(description="Fase 2: subtipo y medidas")
    parser.add_argument("--entrada", type=Path, default=FASE1_PATH)
    parser.add_argument("--salida", type=Path, default=SALIDA_PATH)
    parser.add_argument("--sin-ia", action="store_true", help="no usar la IA (CLIP)")
    args = parser.parse_args()

    if not args.entrada.exists():
        print(f"No encuentro {args.entrada}. Ejecuta antes fase1_descripcion.py")
        return 1
    if args.salida.resolve() == args.entrada.resolve():
        print("La salida no puede ser el mismo archivo que la entrada (fase1.csv).")
        return 1
    fase1 = leer(args.entrada)
    productos = leer(PRODUCTOS_PATH)
    descripciones = dict(zip(productos["id"], productos["description"]))
    imagenes = leer(IMAGENES_PATH)
    principal = imagenes[imagenes["sort_order"] == "0"]  # is_primary llega vacío
    fotos = dict(zip(principal["product_id"], principal["url"]))
    subtipos = leer_subtipos()
    descripciones_ia = leer_descripciones_ia()

    elegir = None
    if not args.sin_ia:
        from enriquecimiento import elegir_objeto

        elegir = elegir_objeto

    df, avisos = procesar(
        fase1, descripciones, fotos, subtipos, descripciones_ia, elegir
    )
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False, encoding="utf-8-sig")

    for a in avisos:
        print("AVISO", a)
    print(f"\n{len(df)} productos -> {args.salida}  ({args.entrada.name} no se toca)")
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
