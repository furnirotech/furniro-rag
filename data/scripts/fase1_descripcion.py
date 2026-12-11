"""Fase 1 del pipeline de enriquecimiento: sacar variables de la descripción.

    uv run python data/scripts/fase1_descripcion.py

Lee  data/datos_csv/products.csv y data/datos_csv/categories.csv
Escribe data/procesado/fase1.csv

Cadena de montaje:
    Fase 1 (este script): lee el nombre y la descripción de cada producto y
        saca, con reglas y expresiones regulares, todo lo que el texto dice.
    Fase 2 (OpenCLIP sobre la foto): rellena SOLO las celdas que la fase 1
        ha dejado vacías.

Regla de oro: aquí no se inventa nada. Si el texto no lo dice, la celda se
queda vacía.

Columna `fuente`: dice de dónde sale cada variable que tiene valor, como una
lista "variable:origen" separada por "; ". Por ejemplo:
    "largo_cm:descripcion; colores:descripcion; montaje:regla_tipo"
La fase 2 NO la sobrescribe: le AÑADE sus entradas al final (ver anotar_fuente),
    "...; montaje:regla_tipo; peso_kg:estimado_clip"

Variables de salida:
    largo_cm, alto_cm, ancho_cm   medidas en cm
        largo = lado horizontal más largo (el "ancho" de un sofá o una mesa)
        alto  = altura
        ancho = el otro lado horizontal (el fondo)
    plazas                           personas que caben: sofás ("tres plazas"),
                                     mesas y escritorios ("para 6 personas")
    forma_sofa                       lineal | chaise_longue | rinconera
        (con plazas y forma, la fase 2 elige la medida correcta del CATALOGO)
    es_conjunto, num_piezas, piezas  si/no, nº total de piezas y cuáles
                                     ("sofá; sillón x2; mesa"): la fase 2
                                     desglosa sus medidas (DESGLOSE_CONJUNTOS)
    materiales                       diccionario pieza -> material (JSON).
                                     "Silla tapizada en gris con patas de madera"
                                     -> {"cuerpo": "Tela / Lino", "pata": "Madera"}
    colores                          diccionario pieza -> color (JSON).
                                     "Butaca de terciopelo rojo con patas negras"
                                     -> {"cuerpo": "Rojo", "pata": "Negro"}
        "cuerpo" = el producto en sí (o su material principal). Las claves son
        las mismas en las dos columnas, para poder cruzarlas: el color de la
        "pata" es el de la pieza cuyo material está en materiales["pata"].
        Mismas etiquetas que la fase 2. Para leerlas: json.loads(celda) si no
        está vacía. La fase 2 añade piezas con fusionar_piezas().
    peso_kg
    montaje                          si | no  (¿hay que montarlo?)
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# Rutas relativas a este fichero (data/scripts/fase1_descripcion.py), así
# funciona se ejecute desde donde se ejecute.
DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
DATOS_CSV = DATA_DIR / "datos_csv"  # entrada: CSV de FullStack (get_tables.py)
PROCESADO = DATA_DIR / "procesado"  # salida

# --------------------------------------------------------------------------
# Diccionarios: palabra que buscamos en el texto -> etiqueta final.
# Las etiquetas son las MISMAS que usa la fase 2 (COLORES y MATERIALES de
# enriquecimiento.py), para que las dos fases hablen el mismo idioma.
# Las palabras se escriben sin tildes y en minúsculas (ver quitar_tildes).
# Son expresiones regulares: "blanc[oa]s?" encuentra blanco, blanca, blancos...
# --------------------------------------------------------------------------

COLORES = {
    # "blanco roto" es un blanco sucio, casi crudo. Si dos patrones encuentran
    # el mismo trozo de texto, gana el más largo ("blanco roto" y no "blanco").
    r"blanc[oa]s? rot[oa]s?|marfil|hueso": "Beige / Crudo",
    r"blanc[oa]s?": "Blanco",
    r"beige|crema|crudo|arena|camel": "Beige / Crudo",
    r"gris(es)?|platead[oa]s?|antracita|grafito|plata|cromad[oa]s?": "Gris",
    r"negr[oa]s?": "Negro",
    r"madera clara|natural|roble|pino|abedul|haya|fresno": "Madera natural",
    r"nogal|marron(es)?|chocolate|wengue|tabaco": "Marrón",
    r"azul(es)?|turquesa|celeste|marino|indigo": "Azul",
    r"verdes?|oliva|esmeralda|salvia|menta|caqui|kaki": "Verde",
    r"terracota|mostaza|naranjas?|amarill[oa]s?|ocre|ambar|teja": "Terracota / Mostaza",
    r"rosas?|fucsia|malva|empolvad[oa]": "Rosa",
    r"dorad[oa]s?|laton|oro": "Dorado",
    r"transparente": "Transparente",
    r"estampad[oa]|flores|multicolor|rayas|cuadros": "Multicolor",
    # No están en la fase 2: proponed añadirlos a su lista de COLORES
    r"roj[oa]s?|granate|burdeos": "Rojo",
    r"cobre|cobriz[oa]s?": "Cobre",
}

# Ojo: aquí cada patrón se compara con UNA palabra suelta (no valen "a b").
MATERIALES = {
    r"madera|maderas|roble|nogal|pino|abedul|haya|fresno|teca|acacia|mango"
    r"|mdf|contrachapado|aglomerado|chapa": "Madera",
    r"lino|algodon|tela|tejido|tapizad[oa]s?|tapizado|tapiceria|lona|chenilla"
    r"|pana|poliester|loneta": "Tela / Lino",
    r"terciopelo|borreguito|boucle": "Terciopelo / Borreguito",
    r"piel|cuero|polipiel|ecopiel|antelina": "Piel / Polipiel",
    # "cobre" NO está aquí a propósito: en "de color cobre" es un color, y
    # "Flexo Cobre" pasaría a ser de metal sin que el texto lo diga.
    r"metal|metalic[oa]s?|hierro|acero|aluminio|forja|laton": "Metal",
    r"mimbre|ratan|bambu|yute|sisal|enea|seagrass": "Mimbre / Ratán / Yute",
    r"cuerda|cuerdas|macrame": "Cuerda trenzada",
    r"marmol|travertino": "Mármol",
    r"ceramica|barro|gres|porcelana|loza|terracota": "Cerámica",
    r"cristal|vidrio|espejo": "Cristal / Espejo",
    r"lana|punto|ganchillo": "Lana",
    r"papel|lienzo|lamina|carton": "Papel / Lienzo",
    r"cera|vela": "Cera",
    # Añadido en grupo. Ojo: añadid "Plástico" también a MATERIALES de la fase 2.
    # (Ahora mismo ninguna descripción dice plástico: Silla Nora y Lámpara Seta
    # van por la revisión manual.)
    r"plastico|polipropileno|resina|acrilico|metacrilato|pvc": "Plástico",
}

# Palabras que convierten un material en un color: "de color cobre",
# "en tonos terracota", "acabado madera". Ahí no hay material, solo color.
ANTES_DE_COLOR = {"color", "tono", "tonos", "acabado", "efecto", "imitacion"}

# Color que se deduce del material cuando el texto no da ninguno: las fibras
# naturales (ratán, mimbre, yute) tienen su color natural. En `fuente` queda
# como "colores:regla_material" para que se vea que es una deducción.
COLOR_POR_MATERIAL = {"Mimbre / Ratán / Yute": "Madera natural"}

# Montaje según el tipo de producto (primera palabra del nombre): "si" o "no".
# Sigue la política de la tienda: casi todo llega desmontado (también sofás,
# sillones y lámparas, aunque sea solo poner las patas o la pantalla);
# la decoración y los textiles no se montan.
MONTAJE_POR_TIPO = {
    "no": [
        "alfombra",
        "cesta",
        "cojin",
        "funda",
        "guirnalda",
        "jarron",
        "lamina",
        "maceta",
        "manta",
        "reloj",
        "sabanas",
        "taza",
        "vela",
        "espejo",
        "puf",
    ],
    "si": [
        "sofa",
        "sillon",
        "sillones",
        "butaca",
        "mecedora",
        "lampara",
        "flexo",
        "aplique",
        "silla",
        "taburete",
        "mesa",
        "mesas",
        "mesita",
        "escritorio",
        "consola",
        "banco",
        "cama",
        "cabecero",
        "cuna",
        "comoda",
        "armario",
        "estanteria",
        "perchero",
        "conjunto",
    ],
}

# Productos que se apoyan en el suelo: en "160x230 cm" los dos números son
# horizontales (largo y ancho). El resto cuelga o está de pie: ancho x alto.
EN_EL_SUELO = {"alfombra", "manta", "sabanas", "funda", "cesta"}

NUM = r"(\d+(?:[.,]\d+)?)"  # un número: 45, 45.5 o 45,5
POR = r"\s*[x×]\s*"  # el signo "por": x o ×


# ------------------------------------------------------------- utilidades ---


def quitar_tildes(texto: str) -> str:
    """'Jarrón Blanco' -> 'jarron blanco'. Así las reglas no dependen de tildes."""
    texto = unicodedata.normalize("NFD", str(texto).lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def a_numero(texto: str) -> float:
    return float(texto.replace(",", "."))


def tipo_de_producto(nombre: str) -> str:
    """Primera palabra del nombre: 'Sofá Asgaard' -> 'sofa'."""
    palabras = quitar_tildes(nombre).split()
    return palabras[0] if palabras else ""


# ------------------------------------------------------- extractores ---


def extraer_medidas(texto: str, tipo: str) -> dict:
    """Medidas escritas en el texto: '200x300 cm', '45x45 cm', 'redondo de 60 cm'."""
    # 3 números: largo x ancho x alto (orden habitual en tiendas de muebles)
    m = re.search(NUM + POR + NUM + POR + NUM + r"\s*cm", texto)
    if m:
        a, b, c = (a_numero(x) for x in m.groups())
        return {"largo_cm": a, "ancho_cm": b, "alto_cm": c}

    # 2 números
    m = re.search(NUM + POR + NUM + r"\s*cm", texto)
    if m:
        a, b = (a_numero(x) for x in m.groups())
        if tipo in EN_EL_SUELO:  # alfombra 160x230: el largo es el mayor
            return {"largo_cm": max(a, b), "ancho_cm": min(a, b)}
        return {"largo_cm": a, "alto_cm": b}  # lámina 50x70: 50 de lado, 70 de alto

    medidas = {}
    m = re.search(NUM + r"\s*cm\s+de\s+(alto|altura)", texto)
    if m:
        medidas["alto_cm"] = a_numero(m.group(1))

    # Un solo número en algo redondo es el diámetro
    m = re.search(NUM + r"\s*cm\s+de\s+diametro|diametro\s+(?:de\s+)?" + NUM, texto)
    if not m and "redond" in texto:
        m = re.search(r"\bde\s+" + NUM + r"\s*cm", texto)
    if m:
        diametro = a_numero(next(x for x in m.groups() if x))
        medidas["largo_cm"] = diametro
        if tipo in EN_EL_SUELO or tipo.startswith("mes"):  # mesa redonda: ancho = largo
            medidas["ancho_cm"] = diametro
        else:  # espejo, reloj: cuelgan, así que alto = largo
            medidas["alto_cm"] = diametro
    return medidas


# Piezas a las que puede ir un color ("con patas negras", "con pantalla blanca")
PIEZAS = {
    "pata", "patas", "asiento", "cojin", "marco", "brazo", "pantalla", "pie",
    "base", "interior", "cabecero", "estructura", "respaldo", "tapa", "cajon",
    "cajones", "puerta", "puertas", "asa", "asas", "estampado", "estampada", "vaso",
}  # fmt: skip
# Palabras que cortan la frase: el color de "...con patas negras" no puede ser
# de algo que está antes del "con"
CORTES = {"con", "y", ",", ".", ":", ";"}
TODOS_LOS_TIPOS = {t for tipos in MONTAJE_POR_TIPO.values() for t in tipos}


def material_de_palabra(palabra: str) -> str:
    """'marmol' -> 'Mármol';  'silla' -> ''."""
    for patron, etiqueta in MATERIALES.items():
        if re.fullmatch(patron, palabra):
            return etiqueta
    return ""


def clave_de_pieza(palabra: str) -> str:
    """Clave en singular: 'patas' -> 'pata', 'estampada' -> 'estampado'."""
    if palabra.startswith("estampad"):
        return "estampado"
    return singular(palabra) if palabra.endswith("s") else palabra


def es_pieza(tokens: list, k: int) -> bool:
    """¿tokens[k] es una pieza? "pie" en "lámpara de pie" no lo es: es el tipo."""
    if k < 0 or tokens[k] not in PIEZAS:
        return False
    return not (tokens[k] == "pie" and tokens[max(0, k - 2) : k] == ["lampara", "de"])


def a_quien_pertenece(tokens: list, i: int, principal: str, tipo: str) -> str:
    """Pieza a la que va el color que está en tokens[i].

    Mira hacia atrás, palabra a palabra, hasta un corte ("con", "y", coma...):
    - el propio producto ("silla" en una silla)  -> "cuerpo"
    - una pieza ("patas", "pantalla", "cojín")   -> esa pieza
    - un material: si va tras "pie de", "marco de"... -> esa pieza;
      si es el material principal               -> "cuerpo"; si no, ese material
    - otro tipo de producto ("mesa" en "lámpara de mesa") -> "cuerpo"
    Si no encuentra nada, el color es del producto: "cuerpo".
    """
    if es_pieza(tokens, i):  # "con estampado infantil": el color ES la pieza
        return clave_de_pieza(tokens[i])
    for j in range(i - 1, -1, -1):
        palabra = tokens[j]
        if palabra in CORTES or palabra == tipo:
            return "cuerpo"
        if es_pieza(tokens, j):
            return clave_de_pieza(palabra)
        if palabra in TODOS_LOS_TIPOS:
            return "cuerpo"
        material = material_de_palabra(palabra)
        if material:
            if es_pieza(tokens, j - 2) and tokens[j - 1] in ("de", "en"):
                return clave_de_pieza(tokens[j - 2])  # "pie de ceramica blanca"
            return "cuerpo" if material in principal.split("; ") else palabra
    return "cuerpo"


def extraer_colores(descripcion: str, principal: str, tipo: str) -> dict:
    """{pieza: color} de la descripción (ya sin tildes y en minúsculas)."""
    trozos = list(re.finditer(r"\w+|[,.:;]", descripcion))
    tokens = [t.group(0) for t in trozos]
    colores: dict = {}
    encontrados = []  # (posición, etiqueta)
    for patron, etiqueta in COLORES.items():
        for m in re.finditer(rf"\b({patron})\b", descripcion):
            encontrados.append((m.start(), m.end(), etiqueta))
    # Si dos patrones encuentran el mismo trozo ("blanco roto" y "blanco"),
    # nos quedamos con el más largo
    ocupado = -1
    for posicion, fin, etiqueta in sorted(encontrados, key=lambda e: (e[0], -e[1])):
        if posicion < ocupado:
            continue
        ocupado = fin
        i = next(k for k, t in enumerate(trozos) if t.start() >= posicion)
        pieza = a_quien_pertenece(tokens, i, principal, tipo)
        if pieza not in colores:
            colores[pieza] = etiqueta
        elif etiqueta not in colores[pieza]:  # dos colores para la misma pieza
            colores[pieza] += "; " + etiqueta
    return colores


def extraer_materiales(texto: str, tipo: str) -> dict:
    """{pieza: material} del nombre + descripción (sin tildes, en minúsculas).

    - "patas de madera", "marco de madera", "pie de ceramica" -> esa pieza
    - "con cabecero tapizado"                                 -> "cabecero"
    - si no va con ninguna pieza: el primero es el "cuerpo" y los siguientes
      van con su propio nombre ("marmol blanco y metal dorado"
      -> {"cuerpo": "Mármol", "metal": "Metal"}), igual que en los colores.
    "Cojín de algodón" no es una pieza: el cojín es el propio producto.
    """
    tokens = re.findall(r"\w+|[,.:;]", texto)
    materiales: dict = {}
    for k, palabra in enumerate(tokens):
        material = material_de_palabra(palabra)
        anterior = tokens[k - 1] if k >= 1 else ""
        if not material or anterior in ANTES_DE_COLOR:  # "de color cobre"
            continue
        if (
            es_pieza(tokens, k - 2)
            and anterior in ("de", "en")
            and (tokens[k - 2] != tipo)
        ):
            pieza = clave_de_pieza(tokens[k - 2])
        elif es_pieza(tokens, k - 1) and k >= 2 and tokens[k - 2] == "con":
            pieza = clave_de_pieza(anterior)
        elif "cuerpo" not in materiales or material in materiales["cuerpo"]:
            pieza = "cuerpo"
        else:
            pieza = clave_de_pieza(palabra)
        # mismo material ya anotado (p. ej. "Mesa Roble" y "de roble"): no repetir
        if any(material in v.split("; ") for v in materiales.values()):
            continue
        if pieza not in materiales:
            materiales[pieza] = material
        else:
            materiales[pieza] += "; " + material
    return materiales


def fusionar_piezas(celda_json: str, nuevos: dict) -> str:
    """Añade piezas nuevas a un JSON pieza -> valor SIN cambiar las que ya hay.

    Sirve para `colores` y `materiales`. En la fase 2:
        fusionar_piezas('{"pata": "Negro"}', {"cuerpo": "Gris", "pata": "Blanco"})
        -> '{"pata": "Negro", "cuerpo": "Gris"}'   (la pata ya tenía color)
    """
    piezas = json.loads(celda_json) if celda_json else {}
    for pieza, valor in nuevos.items():
        piezas.setdefault(pieza, valor)
    return json.dumps(piezas, ensure_ascii=False) if piezas else ""


fusionar_colores = fusionar_piezas  # nombres antiguos/alternativos
fusionar_materiales = fusionar_piezas


# Números escritos en letra (también aceptamos cifras: "para 6 personas")
NUMEROS_EN_LETRA = {
    "un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "doce": 12,
}  # fmt: skip
NUM_O_LETRA = r"(\d+|" + "|".join(NUMEROS_EN_LETRA) + r")"


def a_entero(palabra: str) -> int:
    return int(palabra) if palabra.isdigit() else NUMEROS_EN_LETRA[palabra]


def extraer_plazas(texto: str):
    """Cuántas personas caben: "tres plazas", "para 6 personas", "para dos"."""
    m = re.search(rf"\b{NUM_O_LETRA}\s+plazas\b", texto)
    if not m:
        m = re.search(rf"\bpara\s+{NUM_O_LETRA}\b(\s+personas)?", texto)
    return a_entero(m.group(1)) if m else None


def extraer_forma_sofa(tipo: str, texto: str, plazas) -> tuple:
    """(forma, origen) de un sofá: rinconera, chaise_longue o lineal.

    Rinconera y chaise longue tienen que estar escritas. "Lineal" se deduce:
    un sofá de N plazas sin rinconera ni chaise longue es un sofá normal.
    """
    if tipo != "sofa":
        return "", ""
    if "rinconera" in texto:
        return "rinconera", "descripcion"
    if "chaise longue" in texto:
        return "chaise_longue", "descripcion"
    if plazas:
        return "lineal", "regla_tipo"
    return "", ""


# Productos que son "juegos" pero no conjuntos de muebles (no hay que desglosar)
TEXTILES = {"sabanas", "funda", "manta", "cojin"}
INICIO_CONJUNTO = r"^(conjunto|juego|set|pareja)\b"


def singular(palabra: str) -> str:
    """sillones -> sillón, auxiliares -> auxiliar, mesas -> mesa."""
    if palabra.endswith("ones"):
        return palabra[:-4] + "ón"
    if re.search(r"[lrn]es$", palabra):
        return palabra[:-2]
    return palabra.removesuffix("s")


def describir_pieza(trozo: str) -> tuple:
    """'dos sillones' -> ('sillón x2', 2);  'mesa' -> ('mesa', 1)."""
    m = re.match(rf"{NUM_O_LETRA}\s+(.+)", trozo)
    if not m:
        return trozo, 1
    cantidad = a_entero(quitar_tildes(m.group(1)))
    palabras = m.group(2).split()
    nombre = singular(palabras[0])
    resto = " ".join(palabras[1:3])
    if re.match(r"(auxiliares|de centro|de noche|de comedor)\b", resto):
        complemento = resto.split()[0] if resto.startswith("aux") else resto
        nombre += " " + (singular(complemento) if resto.startswith("aux") else resto)
    return f"{nombre} x{cantidad}", cantidad


def extraer_conjunto(tipo: str, descripcion: str) -> tuple:
    """(es_conjunto, num_piezas, piezas) de un conjunto de muebles.

    "Conjunto de exterior: sofá, dos sillones y mesa."
        -> ("si", 4, "sofá; sillón x2; mesa")
    "Pareja de sillones de exterior" -> ("si", 2, "sillón x2")
    "Dos mesas auxiliares de madera..." -> ("si", 2, "mesa auxiliar x2")
    Solo cuenta al PRINCIPIO de la descripción: "cómoda con dos cajones" no es
    un conjunto. La fase 2 usa `piezas` para desglosar las medidas.
    """
    texto = descripcion.lower().strip()  # con tildes, para escribir bien las piezas
    plano = quitar_tildes(texto)
    if tipo in TEXTILES:
        return "no", None, ""
    if re.match(INICIO_CONJUNTO + r".*:", plano):  # "Conjunto ...: a, b y c"
        lista = texto.split(":", 1)[1].strip(" .")
        trozos = [t.strip() for t in re.split(r",\s*|\s+y\s+", lista) if t.strip()]
    elif m := re.match(r"^pareja\s+de\s+(.+)", texto):
        trozos = ["dos " + m.group(1)]
    elif m := re.match(r"^(?:juego|set)\s+de\s+(.+)", texto):
        trozos = [m.group(1)]
    elif re.match(rf"^{NUM_O_LETRA}\s+\w+s\b", plano):  # "Dos mesas auxiliares"
        trozos = [texto]
    else:
        return "no", None, ""
    piezas = [describir_pieza(t) for t in trozos]
    return "si", sum(n for _, n in piezas), "; ".join(p for p, _ in piezas)


def extraer_peso(texto: str):
    m = re.search(NUM + r"\s*(kg|kilos?)\b", texto)
    return a_numero(m.group(1)) if m else None


def extraer_montaje(tipo: str, texto: str) -> str:
    if re.search(r"\b(ya montad[oa]|sin montaje|no necesita montaje)\b", texto):
        return "no"
    for montaje, tipos in MONTAJE_POR_TIPO.items():
        if tipo in tipos:
            return montaje
    return ""


# ----------------------------------------------------------- fase 1 ---


# Variables que se rellenan en el pipeline (en este orden aparecen en `fuente`)
VARIABLES = [
    "largo_cm",
    "alto_cm",
    "ancho_cm",
    "plazas",
    "forma_sofa",
    "es_conjunto",
    "num_piezas",
    "piezas",
    "materiales",
    "colores",
    "peso_kg",
    "montaje",
]


def tiene_valor(valor) -> bool:
    """None, NaN y "" cuentan como vacío."""
    return valor is not None and not pd.isna(valor) and str(valor).strip() != ""


def anotar_fuente(fuente_actual: str, fila: dict, origen: dict) -> str:
    """Añade "variable:origen" a la columna fuente, sin borrar lo que ya hay.

    anotar_fuente("", {"colores": "Azul", "peso_kg": None}, {"colores": "descripcion"})
        -> "colores:descripcion"            (peso_kg no tiene valor: no se anota)
    La fase 2 hace lo mismo con sus variables y su origen, por ejemplo
        "colores:descripcion" -> "colores:descripcion; peso_kg:estimado_clip"
    Una variable que ya aparece en la fuente no se vuelve a anotar.
    """
    entradas = [e for e in str(fuente_actual or "").split("; ") if e]
    ya_anotadas = {e.split(":")[0] for e in entradas}
    for variable, de_donde in origen.items():
        if variable not in ya_anotadas and tiene_valor(fila.get(variable)):
            entradas.append(f"{variable}:{de_donde}")
    return "; ".join(entradas)


def procesar_producto(fila: pd.Series) -> dict:
    """Una fila de products.csv -> una fila de fase1.csv."""
    tipo = tipo_de_producto(fila["name"])
    texto = quitar_tildes(f"{fila['name']}. {fila['description']}")
    descripcion = quitar_tildes(fila["description"])

    medidas = extraer_medidas(descripcion, tipo)
    # Primero la descripción y luego el nombre: en "Sillones Cuerda" el nombre
    # no debe decidir el material del cuerpo, pero lo que añada no se pierde
    materiales = extraer_materiales(
        f"{descripcion}. {quitar_tildes(fila['name'])}", tipo
    )
    principal = materiales.get("cuerpo", "")
    # El color solo de la descripción: en el nombre "Sofá Esmeralda" es un nombre
    colores = extraer_colores(descripcion, principal, tipo)
    origen_colores = "descripcion"
    if not colores and principal in COLOR_POR_MATERIAL:  # "Cesta de mimbre"
        colores = {"cuerpo": COLOR_POR_MATERIAL[principal]}
        origen_colores = "regla_material"
    peso = extraer_peso(descripcion)
    plazas = extraer_plazas(descripcion)
    forma_sofa, origen_forma = extraer_forma_sofa(tipo, descripcion, plazas)
    es_conjunto, num_piezas, piezas = extraer_conjunto(tipo, fila["description"])
    montaje = extraer_montaje(tipo, texto)

    fila_salida = {
        "id": fila["id"],
        "sku": fila["sku"],
        "nombre": fila["name"],
        "categoria": fila["categoria"],
        "largo_cm": medidas.get("largo_cm"),
        "alto_cm": medidas.get("alto_cm"),
        "ancho_cm": medidas.get("ancho_cm"),
        "plazas": plazas,
        "forma_sofa": forma_sofa,
        "es_conjunto": es_conjunto,
        "num_piezas": num_piezas,
        "piezas": piezas,
        "materiales": json.dumps(materiales, ensure_ascii=False) if materiales else "",
        "colores": json.dumps(colores, ensure_ascii=False) if colores else "",
        "peso_kg": peso,
        "montaje": montaje,
    }
    # Columna `fuente`: de dónde sale cada variable que tiene valor.
    # El montaje sale de una regla por tipo de producto; el resto, del texto.
    origen = {v: "descripcion" for v in VARIABLES}
    origen["montaje"] = "regla_tipo"
    origen["forma_sofa"] = origen_forma
    origen["colores"] = origen_colores
    if es_conjunto == "no":  # solo anotamos los conjuntos, no los 76 "no"
        del origen["es_conjunto"]
    fila_salida["fuente"] = anotar_fuente("", fila_salida, origen)
    return fila_salida


def fase1(entrada: Path, categorias_csv: Path, salida: Path) -> pd.DataFrame:
    for ruta in (entrada, categorias_csv):
        if not ruta.exists():
            raise SystemExit(
                f"No encuentro {ruta}. Genera los CSV primero: "
                "uv run python data/scripts/get_tables.py"
            )
    productos = pd.read_csv(entrada, dtype=str).fillna("")
    # Unimos cada producto con su categoría por category_id (como un JOIN de SQL)
    categorias = pd.read_csv(categorias_csv, dtype=str)[["id", "name"]]
    categorias = categorias.rename(columns={"id": "category_id", "name": "categoria"})
    productos = productos.merge(categorias, on="category_id", how="left")
    productos["categoria"] = productos["categoria"].fillna("")
    resultado = pd.DataFrame([procesar_producto(f) for _, f in productos.iterrows()])
    # Números sin ".0" (45 y no 45.0); las celdas sin valor quedan vacías
    for col in ["largo_cm", "alto_cm", "ancho_cm", "plazas", "num_piezas", "peso_kg"]:
        resultado[col] = resultado[col].map(lambda v: "" if pd.isna(v) else f"{v:g}")
    salida.parent.mkdir(parents=True, exist_ok=True)  # crea data/procesado/
    resultado.to_csv(salida, index=False, encoding="utf-8-sig")
    return resultado


def resumen(df: pd.DataFrame) -> None:
    """Cuántos productos tienen cada variable después de la fase 1."""
    total = len(df)
    print(f"Fase 1 terminada: {total} productos")
    for col in ["largo_cm", "materiales", "colores", "peso_kg", "montaje"]:
        llenos = (df[col].fillna("").astype(str).str.strip() != "").sum()
        print(f"  {col:<20} {llenos:>3} con valor, {total - llenos:>3} para la fase 2")
    # La fase 2 también rellena las celdas que tienen piezas pero no "cuerpo"
    # (Silla Nora: sabemos la pata, no el asiento)
    for col in ["materiales", "colores"]:
        sin_cuerpo = df[col].fillna("").map(lambda c: "cuerpo" not in c).sum()
        print(f"  {col + ' sin cuerpo':<20} {sin_cuerpo:>3} para la fase 2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fase 1: variables desde la descripción"
    )
    parser.add_argument("--entrada", type=Path, default=DATOS_CSV / "products.csv")
    parser.add_argument("--categorias", type=Path, default=DATOS_CSV / "categories.csv")
    parser.add_argument("--salida", type=Path, default=PROCESADO / "fase1.csv")
    args = parser.parse_args()
    resumen(fase1(args.entrada, args.categorias, args.salida))
    print(f"Guardado en {args.salida}")
