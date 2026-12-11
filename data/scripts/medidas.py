"""Fase 2 (medidas y peso): qué subtipo es cada producto, cuánto mide y cuánto pesa.

    uv run python data/scripts/medidas.py

Lee     data/procesado/fase1_fase2_enriquecida.csv          (fase1_descripcion.py; no se modifica)
        data/datos_csv/products.csv                (descripción, para las pistas)
        data/referencias/referencias_subtipo.csv   (medidas y peso de cada subtipo)
Escribe data/procesado/data_final.csv: un archivo NUEVO con las columnas de fase1_fase2_enriquecida.csv
        más el subtipo, las medidas y el peso que faltaban.

Cómo se decide el subtipo de cada producto:
1. Se parte de los subtipos del mismo tipo en REGLAS (primera palabra del
   nombre: "Sofá Niebla" -> sofa) y se filtra con lo que sabe la fase 1:
   es_conjunto, pista (palabras del nombre o la descripción, p. ej. "de pie"
   o "extensible"), forma_sofa y plazas. Si queda uno, ese es.
2. Si quedan varios, se elige el primero en el orden de REGLAS y se marca en
   la columna `revisar`.
3. Si el tipo no está en REGLAS (producto nuevo), no hay subtipo ni medidas
   y se marca en `revisar`: hay que añadir su regla y su fila de referencia.

Medidas: solo se rellenan las celdas vacías (las de la fase 1 mandan) con las
de referencias_subtipo.csv (largo = lado horizontal mayor, ancho = el otro,
alto = altura, como en la fase 1). Los conjuntos se desglosan (CONJUNTOS): en
`componentes` va un diccionario (JSON) con cada pieza, sus unidades y medidas.

Peso (solo si la fase 1 lo deja vacío): peso de referencia del subtipo
(referencias_subtipo.csv, columna peso_kg), con dos ajustes:
- Tamaño: si la fase 1 trae medidas propias (p. ej. una alfombra de 160x230),
  el peso se escala con esas medidas frente a las de referencia.
- Material del cuerpo (columna materiales de la fase 1): FACTOR_MATERIAL.
Los conjuntos pesan la suma de sus piezas (CONJUNTOS) por sus unidades.
Es un peso APROXIMADO: el bot debe decirlo así ("unos 45 kg").

Columna `fuente`: se AÑADEN entradas (subtipo, medidas, componentes, peso) a
las de la fase 1, sin borrar nada, como pide fase1_descripcion.py.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fase1_descripcion import (  # noqa: E402
    anotar_fuente,
    quitar_tildes,
    tiene_valor,
    tipo_de_producto,
)

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
FASE1_PATH = DATA_DIR / "procesado" / "fase1_fase2_enriquecida.csv"
SALIDA_PATH = DATA_DIR / "procesado" / "data_final.csv"
PRODUCTOS_PATH = DATA_DIR / "datos_csv" / "products.csv"
SUBTIPOS_PATH = DATA_DIR / "referencias" / "referencias_subtipo.csv"

MEDIDAS = ["largo_cm", "ancho_cm", "alto_cm"]
NUEVAS = ["subtipo", "componentes"]

# subtipo -> (tipo(s) separados por ";", pista, plazas, forma_sofa).
# pista: palabras que deben aparecer en el nombre/descripción; "|" = o, "+" = y.
# El orden importa: entre varias opciones se elige la primera.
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

# Subtipos confirmados a mano (mirando la foto): mandan sobre REGLAS.
SUBTIPO_MANUAL = {
    "FUR-ESC-044": "escritorio",  # Escritorio Fiord: un solo puesto, no doble
}


def _pieza(unidades: int, largo: float, ancho: float, alto: float, peso: float) -> dict:
    return {
        "unidades": unidades,
        "largo_cm": largo,
        "ancho_cm": ancho,
        "alto_cm": alto,
        "peso_kg": peso,
    }


# Conjuntos: piezas que los forman, con sus unidades, medidas (cm) y peso (kg).
# Origen: medidas del sofá de exterior contrastadas con IKEA SEGERÖN (152x76x76);
# el resto de medidas y todos los pesos, genéricos de cada tipo de pieza.
CONJUNTOS = {
    "conjunto_exterior": {
        "sofá 2 plazas": _pieza(1, 150, 75, 75, 25),
        "sillón": _pieza(2, 80, 75, 80, 12),
        "mesa de centro": _pieza(1, 95, 55, 40, 10),
    },
    "pareja_sillones_exterior": {"sillón": _pieza(2, 80, 75, 80, 12)},
    "set_mesas_centro": {
        "mesa de centro grande": _pieza(1, 80, 80, 45, 15),
        "mesa de centro pequeña": _pieza(1, 60, 60, 38, 9),
    },
    "set_mesas_nido": {
        "mesa auxiliar grande": _pieza(1, 50, 50, 55, 6),
        "mesa auxiliar pequeña": _pieza(1, 40, 40, 48, 4),
    },
}


# Material del cuerpo -> factor sobre el peso de referencia. El peso de
# referencia ya es el del material habitual de cada subtipo: solo se ajusta
# cuando el material se sale claramente de lo normal.
FACTOR_MATERIAL = {"Mármol": 1.3, "Mimbre / Ratán / Yute": 0.7}
# Subtipos cuyo peso de referencia ya es el de esos materiales
SIN_AJUSTE_MATERIAL = {"cesta", "alfombra"}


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
            "peso_kg": r.get("peso_kg", ""),
            "estado_peso": r.get("estado_peso", ""),
        }
    return subtipos


def tabla_reglas() -> pd.DataFrame:
    filas = [
        {"subtipo": o, "tipo": t, "pista": p, "plazas": n, "forma_sofa": f}
        for o, (t, p, n, f) in REGLAS.items()
    ]
    tabla = pd.DataFrame(filas)
    tabla["conjunto"] = tabla["subtipo"].isin(CONJUNTOS)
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
        return [], f"tipo '{tipo}' no está en REGLAS: falta su regla y su referencia"

    c = c[c["conjunto"] == (fila.get("es_conjunto") == "si")]

    con_pista = c[c["pista"].map(lambda p: bool(p) and cumple_pista(p, texto))]
    c = con_pista if not con_pista.empty else c[c["pista"] == ""]

    if tiene_valor(fila.get("forma_sofa")) and not c.empty:
        misma_forma = c[c["forma_sofa"] == fila["forma_sofa"]]
        if not misma_forma.empty:
            c = misma_forma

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

    return list(c["subtipo"]), aviso


# ------------------------------------------------------------------ peso ---


def redondear_peso(kg: float) -> str:
    """Menos de 10 kg con un decimal; el resto, en kilos enteros."""
    return f"{round(kg, 1):g}" if kg < 10 else f"{round(kg):g}"


def factor_material(subtipo: str, materiales: str) -> float:
    """Factor por el material del cuerpo ("materiales" de la fase 1, en JSON)."""
    if subtipo in SIN_AJUSTE_MATERIAL or not materiales:
        return 1.0
    cuerpo = json.loads(materiales).get("cuerpo", "")
    principal = cuerpo.split("; ")[0]
    return FACTOR_MATERIAL.get(principal, 1.0)


def factor_tamano(original: dict, ref: dict) -> float:
    """Medidas propias de la fase 1 frente a las de referencia (1 si no hay)."""
    factor = 1.0
    for k in MEDIDAS:
        if tiene_valor(original.get(k)) and float(ref[k]) > 0:
            factor *= float(original[k]) / float(ref[k])
    return factor


def estimar_peso(
    original: dict, subtipo: str, subtipos: Dict[str, dict]
) -> Tuple[str, str]:
    """(peso en kg, origen) o ("", "") si no hay referencia."""
    material = factor_material(subtipo, original.get("materiales", ""))
    if subtipo in CONJUNTOS:
        piezas = CONJUNTOS[subtipo].values()
        base = sum(p["peso_kg"] * p["unidades"] for p in piezas)
        origen, ajuste = "suma_de_piezas", material
    else:
        ref = subtipos.get(subtipo, {})
        if not tiene_valor(ref.get("peso_kg")):
            return "", ""
        base = float(ref["peso_kg"])
        origen = (
            "referencia_contrastada"
            if ref["estado_peso"] == "contrastado"
            else "referencia_generica"
        )
        ajuste = material * factor_tamano(original, ref)
    if abs(ajuste - 1) > 0.01:
        origen += "_ajustada"
    return redondear_peso(base * ajuste), origen


# -------------------------------------------------------------- pipeline ---


def procesar(
    fase1: pd.DataFrame,
    descripciones: Dict[str, str],
    subtipos: Dict[str, dict],
) -> pd.DataFrame:
    """Devuelve una tabla NUEVA: fase1 no se modifica."""
    reglas = tabla_reglas()
    filas = []

    for original in fase1.to_dict("records"):
        fila = dict(original)
        revisar: List[str] = []
        texto = quitar_tildes(
            f"{fila['nombre']} {descripciones.get(fila['id'], '')} "
            f"{fila.get('piezas', '')}"
        )

        # Subtipo
        manual = SUBTIPO_MANUAL.get(fila["sku"], "")
        if manual:
            opciones, aviso = [manual], ""
        else:
            opciones, aviso = candidatos(fila, texto, reglas)
        if aviso:
            revisar.append(aviso)
        subtipo, origenes = "", {}
        if manual:
            subtipo, origenes["subtipo"] = manual, "revision_manual"
        elif len(opciones) == 1:
            subtipo, origenes["subtipo"] = opciones[0], "fase1"
        elif opciones:
            subtipo, origenes["subtipo"] = opciones[0], "por_defecto"
            revisar.append(f"varias opciones ({', '.join(opciones)}): se usa {subtipo}")
        fila["subtipo"] = subtipo
        fila["componentes"] = ""

        # Medidas: solo las celdas vacías; los conjuntos, por piezas
        if subtipo in CONJUNTOS:
            piezas = CONJUNTOS[subtipo]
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
        elif subtipo in subtipos:
            ref = subtipos[subtipo]
            de_donde = (
                "referencia_contrastada"
                if ref["estado"] == "contrastado"
                else "referencia_generica"
            )
            for k in MEDIDAS:
                if not tiene_valor(fila.get(k)):
                    fila[k] = ref[k]
                    origenes[k] = de_donde
        elif subtipo:
            revisar.append(f"'{subtipo}' no está en referencias_subtipo.csv")

        # Peso: solo si la fase 1 no lo trae
        if subtipo and not tiene_valor(fila.get("peso_kg")):
            peso, de_donde_peso = estimar_peso(original, subtipo, subtipos)
            if peso:
                fila["peso_kg"], origenes["peso_kg"] = peso, de_donde_peso
            else:
                revisar.append(f"'{subtipo}' sin peso de referencia")

        fila["revisar"] = "; ".join(revisar)
        fila["fuente"] = anotar_fuente(fila.get("fuente", ""), fila, origenes)
        filas.append(fila)

    columnas = [c for c in fase1.columns if c != "fuente"]
    columnas += NUEVAS + ["revisar", "fuente"]
    return pd.DataFrame(filas)[columnas]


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
    sofas = df[df["subtipo"].str.fullmatch(r"sofa_\d+_plazas")].copy()
    sofas["n"] = sofas["subtipo"].str.extract(r"(\d+)")[0].astype(int)
    sofas["largo"] = pd.to_numeric(sofas["largo_cm"])
    orden = sofas.groupby("n")["largo"].max().sort_index()
    check(
        "más plazas = sofá más largo",
        [] if orden.is_monotonic_increasing else list(orden.index),
    )
    peso = pd.to_numeric(df["peso_kg"], errors="coerce")
    check("todos tienen peso", list(df[peso.isna() | (peso <= 0)]["sku"]))
    sofas["peso"] = pd.to_numeric(sofas["peso_kg"])
    orden_peso = sofas.groupby("n")["peso"].max().sort_index()
    check(
        "más plazas = sofá más pesado",
        [] if orden_peso.is_monotonic_increasing else list(orden_peso.index),
    )
    mesas = df[df["subtipo"].str.startswith(("mesa_comedor", "escritorio"))]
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
    args = parser.parse_args()

    if not args.entrada.exists():
        print(f"No encuentro {args.entrada}. Ejecuta antes fase1_descripcion.py")
        return 1
    if args.salida.resolve() == args.entrada.resolve():
        print("La salida no puede ser el mismo archivo que la entrada (fase1.csv).")
        return 1
    productos = leer(PRODUCTOS_PATH)
    descripciones = dict(zip(productos["id"], productos["description"]))
    df = procesar(leer(args.entrada), descripciones, leer_subtipos())
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False, encoding="utf-8-sig")

    print(f"{len(df)} productos -> {args.salida}  ({args.entrada.name} no se toca)")
    origen = df["fuente"].str.extract(r"subtipo:(\w+)")[0].value_counts()
    for k, v in origen.items():
        print(f"  subtipo {k}: {v}")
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
