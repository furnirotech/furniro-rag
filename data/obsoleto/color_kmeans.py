"""Color de cada producto con k-means (sin CLIP).

Idea, paso a paso, para cada recorte de aislar_objeto.py:
  1. Abrimos el PNG y quitamos el fondo:
       - el gris neutro (128,128,128) que pintó aislar_objeto.py, y
       - si el recorte NO trae ese gris (no hubo máscara de SAM: caja o foto
         entera), el fondo de la foto: el color del borde de la imagen y todo lo
         que se le parece y está pegado al borde.
  2. (opcional, --balance) Corregimos la luz con la foto ORIGINAL: buscamos su
     zona más clara (normalmente la pared o el fondo de estudio, que es blanco)
     y escalamos los colores para que esa zona sea blanca de verdad. Así un
     mueble blanco fotografiado con poca luz deja de parecer gris.
  3. (opcional, --sin-sombras) Quitamos el 20 % de píxeles más oscuros del
     objeto (sombras, huecos) y el 3 % más claro (brillos).
  4. Pasamos los píxeles a LAB, un espacio de color en el que la distancia
     entre dos colores se parece a lo que ve el ojo humano.
  5. k-means agrupa esos píxeles en k colores (k=4 por defecto).
  6. A cada grupo le ponemos la etiqueta de la paleta de fase1 más cercana.
     La distancia puede ser deltaE 76 (la recta de toda la vida en LAB) o
     deltaE 2000 (--de2000), que corrige los fallos de la anterior con los
     colores apagados como el rosa palo, el cobre o el marrón.
  7. Sumamos la proporción de píxeles de cada etiqueta y gana la que más tiene.
     Así, si k-means parte un sofá gris en "gris claro" y "gris oscuro"
     (luz y sombra), los dos grupos votan juntos por "Gris".
  8. (opcional, --clip) Combinamos con CLIP: si el color de CLIP está entre los
     dos primeros de k-means, nos quedamos con el de CLIP; si no, con k-means.

No hace falta GPU ni modelos: solo numpy, pandas, pillow y scipy
(los mismos que ya usa aislar_objeto.py). El k-means está escrito aquí mismo
para no añadir scikit-learn al proyecto.

Lee:
  data/procesado/recortes.csv    (aislar_objeto.py)
  data/imagenes/recortes/*.png   (aislar_objeto.py)
  data/imagenes/originales/*     (aislar_objeto.py, solo con --balance)
  data/procesado/fase1.csv       (fase1_descripcion.py, para comprobar aciertos)
Escribe:
  data/procesado/colores_kmeans.csv
  data/imagenes/kmeans/<sku>.png   (solo con --muestras: recorte + colores encontrados)

Uso (desde la carpeta data/):
  uv run python scripts/color_kmeans.py --comparar      # prueba todas las mejoras y saca una tabla
  uv run python scripts/color_kmeans.py --balance --sin-sombras --de2000 --muestras
  uv run python scripts/color_kmeans.py --k 5           # con 5 grupos
  uv run python scripts/color_kmeans.py --solo FUR-SOF-030,FUR-LAM-057   # solo esos SKU
  uv run python scripts/color_kmeans.py --clip procesado/colores_clip.csv --clip-col color
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
PROCESADO = DATA_DIR / "procesado"
IMAGENES = DATA_DIR / "imagenes"

# --------------------------------------------------------------------------
# Paleta: las MISMAS etiquetas que fase1. Cada etiqueta puede tener varios
# colores de referencia (RGB), porque "Gris" puede ser claro u oscuro y
# "Terracota / Mostaza" son en realidad dos colores.
# Si un color falla mucho, aquí es donde se ajusta.
# "Multicolor" y "Transparente" no tienen un RGB: k-means no puede darlos.
# --------------------------------------------------------------------------
PALETA = {
    "Blanco": [(242, 242, 240), (225, 225, 222)],
    "Beige / Crudo": [(225, 212, 188), (205, 190, 165)],
    "Gris": [(170, 170, 170), (128, 128, 130), (90, 90, 92)],
    "Negro": [(30, 30, 30), (55, 55, 58)],
    "Madera natural": [(205, 165, 115), (180, 140, 95)],
    "Marrón": [(115, 78, 52), (80, 55, 40)],
    "Azul": [(45, 85, 160), (110, 155, 205), (30, 45, 85)],
    "Verde": [(60, 125, 75), (30, 90, 70), (130, 150, 90)],
    "Terracota / Mostaza": [(190, 95, 60), (215, 160, 50), (225, 130, 50)],
    "Rosa": [(232, 175, 185), (205, 135, 155), (195, 150, 145)],  # el último: rosa palo
    "Rojo": [(180, 30, 40), (130, 25, 35)],
    "Dorado": [(200, 165, 80)],
    "Cobre": [(185, 110, 70), (150, 85, 55)],
}


# --------------------------------------------------------------------------
# Conversión RGB -> LAB (fórmulas estándar, iluminante D65)
# --------------------------------------------------------------------------
def rgb_a_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: array (N, 3) con valores 0-255 -> array (N, 3) en LAB."""
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=1)


def lab_a_rgb(lab: np.ndarray) -> np.ndarray:
    """La inversa, solo para guardar el color encontrado en el CSV."""
    lab = np.atleast_2d(lab).astype(float)
    fy = (lab[:, 0] + 16) / 116
    fx = fy + lab[:, 1] / 500
    fz = fy - lab[:, 2] / 200
    f = np.stack([fx, fy, fz], axis=1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787)
    xyz = xyz * np.array([0.95047, 1.0, 1.08883])
    m_inv = np.array([[3.2406, -1.5372, -0.4986],
                      [-0.9689, 1.8758, 0.0415],
                      [0.0557, -0.2040, 1.0570]])
    c = xyz @ m_inv.T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(np.round(c * 255), 0, 255).astype(int)


# --------------------------------------------------------------------------
# Distancias entre colores
# --------------------------------------------------------------------------
def delta_e76(lab: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Distancia en línea recta en LAB entre un color y cada referencia."""
    return np.linalg.norm(refs - lab, axis=1)


def delta_e2000(lab: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """deltaE 2000 (fórmula de la CIE). Más fiel al ojo que la recta, sobre todo
    con colores poco saturados y con tonos parecidos (rosa / cobre / marrón)."""
    L1, a1, b1 = lab
    L2, a2, b2 = refs[:, 0], refs[:, 1], refs[:, 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hs,
                   np.where(np.abs(h1p - h2p) <= 180, hs / 2,
                            np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc = 1 + 0.045 * Cpm
    Sh = 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                   + Rt * (dCp / Sc) * (dHp / Sh))


# Paleta en LAB, preparada una sola vez
_ETIQUETAS = [e for e, refs in PALETA.items() for _ in refs]
_REFS_LAB = rgb_a_lab(np.array([r for refs in PALETA.values() for r in refs]))


def color_mas_cercano(lab: np.ndarray, de2000: bool) -> tuple[str, float]:
    """Etiqueta de la paleta más cercana a un color LAB y su distancia."""
    d = delta_e2000(lab, _REFS_LAB) if de2000 else delta_e76(lab, _REFS_LAB)
    i = int(np.argmin(d))
    return _ETIQUETAS[i], float(d[i])


# --------------------------------------------------------------------------
# k-means (versión sencilla, con inicialización k-means++)
# --------------------------------------------------------------------------
def kmeans(x: np.ndarray, k: int, iteraciones: int = 30, semilla: int = 0):
    """Agrupa los puntos x (N, 3) en k grupos. Devuelve (centros, etiqueta de cada punto)."""
    rng = np.random.default_rng(semilla)
    k = min(k, len(x))
    # k-means++: el primer centro al azar, los siguientes lejos de los que ya hay
    centros = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((x - c) ** 2, axis=1) for c in centros], axis=0)
        if d2.sum() == 0:
            break
        centros.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    centros = np.array(centros)
    for _ in range(iteraciones):
        dist = np.linalg.norm(x[:, None, :] - centros[None, :, :], axis=2)
        etiquetas = dist.argmin(axis=1)
        nuevos = np.array([x[etiquetas == j].mean(axis=0) if np.any(etiquetas == j) else centros[j]
                           for j in range(len(centros))])
        if np.allclose(nuevos, centros):
            break
        centros = nuevos
    return centros, etiquetas


# --------------------------------------------------------------------------
# Quitar el fondo
# --------------------------------------------------------------------------
def mascara_objeto(arr: np.ndarray, fondo, tol_gris: int = 4, tol_borde: float = 6.0):
    """True en los píxeles que son producto. Devuelve (mascara, "gris" | "borde").

    - Siempre quita el gris de fondo que pintó aislar_objeto.py.
    - Si casi no hay gris (no hubo máscara de SAM), quita además el fondo de la
      foto: el color típico del borde y lo que se le parece y está conectado al borde.
    """
    rgb = arr[:, :, :3].astype(int)
    es_gris = np.all(np.abs(rgb - np.array(fondo)) <= tol_gris, axis=2)
    objeto = ~es_gris
    if arr.shape[2] == 4:  # por si algún día el PNG trae transparencia
        objeto &= arr[:, :, 3] > 0
    if es_gris.mean() > 0.03:  # hay fondo gris pintado: con eso basta
        return objeto, "gris"

    alto, ancho = rgb.shape[:2]
    borde = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    lab = rgb_a_lab(rgb.reshape(-1, 3)).reshape(alto, ancho, 3)
    color_borde = rgb_a_lab(np.median(borde, axis=0)[None])[0]
    parecido = np.linalg.norm(lab - color_borde, axis=2) < tol_borde
    # solo lo que está conectado al borde (así no borramos un mueble blanco
    # que está en medio de la foto rodeado de otra cosa)
    etiquetas, _ = ndimage.label(parecido)
    en_borde = np.unique(np.concatenate([etiquetas[0], etiquetas[-1],
                                         etiquetas[:, 0], etiquetas[:, -1]]))
    fondo_foto = np.isin(etiquetas, en_borde[en_borde > 0])
    sin_fondo = objeto & ~fondo_foto
    if sin_fondo.mean() > 0.05:  # si lo borra casi todo, mejor no tocar
        objeto = sin_fondo
    return objeto, "borde"


# --------------------------------------------------------------------------
# Corregir la luz (balance de blancos "white patch")
# --------------------------------------------------------------------------
def ganancia_luz(ruta_original: Path | None, max_ganancia: float = 1.8) -> np.ndarray:
    """Cuánto hay que multiplicar R, G y B para que la zona más clara de la foto
    original (el 1 % de píxeles más claros) sea blanca. Si no hay foto, no toca nada."""
    if ruta_original is None:
        return np.ones(3)
    img = Image.open(ruta_original).convert("RGB")
    img.thumbnail((300, 300))
    px = np.array(img).reshape(-1, 3).astype(float)
    brillo = px.sum(axis=1)
    claros = px[brillo >= np.percentile(brillo, 99)]
    blanco = claros.mean(axis=0)
    return np.clip(245.0 / np.maximum(blanco, 1), 0.8, max_ganancia)


def buscar_original(fila) -> Path | None:
    """La foto original se llama igual que el recorte (cambia la extensión)."""
    stem = Path(str(fila.get("ruta_recorte", "")).replace("\\", "/")).stem
    for p in (IMAGENES / "originales").glob(f"{stem}.*"):
        return p
    return None


def resolver_ruta(ruta: str) -> Path:
    """recortes.csv puede traer rutas absolutas (de otro PC) o relativas a data/."""
    p = Path(ruta)
    for candidata in (p, DATA_DIR / p, IMAGENES / "recortes" / Path(ruta.replace("\\", "/")).name):
        if candidata.exists():
            return candidata
    return p


# --------------------------------------------------------------------------
# Análisis de un producto
# --------------------------------------------------------------------------
def cargar_pixeles(ruta: Path, fondo, lado_max: int = 200) -> dict:
    """Lee el recorte y devuelve los píxeles de objeto (RGB) y la máscara."""
    img = Image.open(ruta)
    img = img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB")
    img.thumbnail((lado_max, lado_max))  # más pequeña = mucho más rápido, mismo color
    arr = np.array(img)
    objeto, metodo = mascara_objeto(arr, fondo)
    return {"img": arr[:, :, :3], "mascara": objeto, "pixeles": arr[:, :, :3][objeto].astype(float),
            "fondo_quitado": metodo}


def analizar(pixeles: np.ndarray, k: int, ganancia: np.ndarray, sin_sombras: bool, de2000: bool) -> dict:
    if len(pixeles) < 50:
        return {"error": "casi no quedan píxeles de objeto"}
    px = np.clip(pixeles * ganancia, 0, 255)
    lab = rgb_a_lab(px)
    if sin_sombras:
        bajo, alto = np.percentile(lab[:, 0], [20, 97])
        lab = lab[(lab[:, 0] >= bajo) & (lab[:, 0] <= alto)]

    centros, etiquetas = kmeans(lab, k)
    tamanos = np.bincount(etiquetas, minlength=len(centros)) / len(etiquetas)
    orden = np.argsort(-tamanos)  # del grupo más grande al más pequeño

    grupos = []
    for j in orden:
        etiqueta, dist = color_mas_cercano(centros[j], de2000)
        r, g, b = lab_a_rgb(centros[j])[0]
        grupos.append({"color": etiqueta, "rgb": f"#{r:02x}{g:02x}{b:02x}",
                       "proporcion": round(float(tamanos[j]), 3), "delta_e": round(dist, 1)})
    # Votación: sumamos la proporción de todos los grupos con la misma etiqueta
    votos = {}
    for g in grupos:
        votos[g["color"]] = votos.get(g["color"], 0) + g["proporcion"]
    votos = sorted(votos.items(), key=lambda kv: -kv[1])
    return {"grupos": grupos, "votos": votos}


def guardar_muestra(sku: str, datos: dict, res: dict, ganancia: np.ndarray, carpeta: Path):
    """Imagen para revisar: recorte (con la luz corregida) | lo que se ha contado | franjas de color."""
    carpeta.mkdir(parents=True, exist_ok=True)
    img = np.clip(datos["img"] * ganancia, 0, 255).astype(np.uint8)
    mask = datos["mascara"]
    alto = mask.shape[0]
    contado = img.copy()
    contado[~mask] = (255, 0, 255)  # en magenta lo que NO se ha contado
    franjas = np.zeros((alto, 60, 3), dtype=np.uint8)
    y = 0
    for g in res["grupos"]:
        h = max(1, round(g["proporcion"] * alto))
        franjas[y:y + h] = [int(g["rgb"][i:i + 2], 16) for i in (1, 3, 5)]
        y += h
    Image.fromarray(np.concatenate([img, contado, franjas], axis=1)).save(carpeta / f"{sku}.png")


def color_fase1(texto: str) -> str:
    try:
        return json.loads(texto).get("cuerpo", "") if texto else ""
    except json.JSONDecodeError:
        return ""


def combinar_con_clip(color: str, color_2: str, clip: str) -> str:
    """Si CLIP elige uno de los dos primeros colores de k-means, gana CLIP."""
    if clip and clip in (color, color_2):
        return clip
    return color


def predecir(productos: list, k: int, balance: bool, sin_sombras: bool, de2000: bool,
             clip: dict | None = None) -> list:
    filas = []
    for p in productos:
        if "error" in p:
            filas.append({**p["base"], "error": p["error"]})
            continue
        ganancia = p["ganancia"] if balance else np.ones(3)
        res = analizar(p["datos"]["pixeles"], k, ganancia, sin_sombras, de2000)
        if "error" in res:
            filas.append({**p["base"], "error": res["error"]})
            continue
        g, v = res["grupos"], res["votos"]
        principal = next(x for x in g if x["color"] == v[0][0])  # su grupo más grande
        fila = {
            **p["base"],
            "color": v[0][0],
            "rgb": principal["rgb"],
            "proporcion": round(v[0][1], 3),
            "delta_e": principal["delta_e"],
            "color_2": v[1][0] if len(v) > 1 else "",
            "proporcion_2": round(v[1][1], 3) if len(v) > 1 else "",
            "grupos": json.dumps(g, ensure_ascii=False),
            "fondo_quitado": p["datos"]["fondo_quitado"],
            "ganancia_luz": ",".join(f"{x:.2f}" for x in ganancia),
        }
        if clip is not None:
            fila["color_clip"] = clip.get(p["base"]["sku"], "")
            fila["color_kmeans"] = fila["color"]
            fila["color"] = combinar_con_clip(fila["color"], fila["color_2"], fila["color_clip"])
        fila["_res"], fila["_ganancia"] = res, ganancia
        filas.append(fila)
    return filas


def aciertos(filas: list, verdad: dict) -> tuple[int, int, int]:
    n = ok = ok2 = 0
    for f in filas:
        v = verdad.get(f["sku"], "")
        if not v or "color" not in f:
            continue
        n += 1
        ok += f["color"] == v
        ok2 += v in (f["color"], f.get("color_kmeans", f["color"]), f["color_2"])
    return ok, ok2, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recortes", type=Path, default=PROCESADO / "recortes.csv")
    p.add_argument("--fase1", type=Path, default=PROCESADO / "fase1.csv")
    p.add_argument("--salida", type=Path, default=PROCESADO / "colores_kmeans.csv")
    p.add_argument("--k", type=int, default=4, help="número de grupos de k-means (4 por defecto)")
    p.add_argument("--fondo", default="128,128,128", help="RGB del gris de fondo de los recortes")
    p.add_argument("--balance", action="store_true", help="corrige la luz con la foto original")
    p.add_argument("--sin-sombras", action="store_true", help="quita el 20%% más oscuro y el 3%% más claro")
    p.add_argument("--de2000", action="store_true", help="usa deltaE 2000 en vez de deltaE 76")
    p.add_argument("--clip", type=Path, help="CSV con el color de CLIP por sku, para combinarlos")
    p.add_argument("--clip-col", default="color", help="columna del color en el CSV de CLIP")
    p.add_argument("--comparar", action="store_true", help="prueba todas las combinaciones y saca una tabla")
    p.add_argument("--muestras", action="store_true", help="guarda imagenes/kmeans/<sku>.png para revisar")
    p.add_argument("--solo", default="", help="SKU separados por comas")
    args = p.parse_args()
    fondo = tuple(int(v) for v in args.fondo.split(","))

    recortes = pd.read_csv(args.recortes, dtype=str, encoding="utf-8-sig").fillna("")
    recortes = recortes[recortes["ruta_recorte"] != ""]
    recortes = recortes.drop_duplicates("sku", keep="first")  # una foto por producto: la primera
    if args.solo:
        recortes = recortes[recortes["sku"].isin([s.strip() for s in args.solo.split(",")])]

    verdad = {}
    if args.fase1.exists():
        f1 = pd.read_csv(args.fase1, dtype=str, encoding="utf-8-sig").fillna("")
        verdad = {r.sku: color_fase1(r.colores) for r in f1.itertuples()}
    else:
        print(f"(No encuentro {args.fase1}: guardo los colores pero no puedo contar aciertos)")

    clip = None
    if args.clip:
        dc = pd.read_csv(args.clip, dtype=str, encoding="utf-8-sig").fillna("")
        clip = dict(zip(dc["sku"], dc[args.clip_col]))

    # 1) Leer cada imagen una sola vez
    productos, sin_original = [], 0
    for _, fila in recortes.iterrows():
        base = {"sku": fila["sku"], "estado": fila.get("estado", ""), "color_fase1": verdad.get(fila["sku"], "")}
        ruta = resolver_ruta(fila["ruta_recorte"])
        if not ruta.exists():
            print(f"  {fila['sku']}: no encuentro la imagen {fila['ruta_recorte']}")
            productos.append({"base": base, "error": "imagen no encontrada"})
            continue
        original = buscar_original(fila) if (args.balance or args.comparar) else None
        sin_original += (args.balance or args.comparar) and original is None
        productos.append({"base": base, "datos": cargar_pixeles(ruta, fondo), "ganancia": ganancia_luz(original)})
    if sin_original:
        print(f"  (aviso: {sin_original} productos sin foto en imagenes/originales/: a esos no se les corrige la luz)")

    # 2) Modo comparar: una tabla con todas las combinaciones
    if args.comparar:
        print(f"\nAciertos sobre los productos con color en fase1 (k={args.k}). CLIP con recorte = 35/48\n")
        print(f"  {'balance':8s} {'sin_sombras':12s} {'de2000':7s} {'aciertos':>9s} {'top-2':>7s}")
        for bal, som, de in itertools.product([False, True], repeat=3):
            ok, ok2, n = aciertos(predecir(productos, args.k, bal, som, de, clip), verdad)
            print(f"  {'sí' if bal else 'no':8s} {'sí' if som else 'no':12s} {'sí' if de else 'no':7s} "
                  f"{ok:>4d}/{n:<4d} {ok2:>3d}/{n}")
        print("\nElige la mejor fila y ejecútala con esas opciones para ver los fallos y guardar el CSV.")
        return

    # 3) Una sola configuración: CSV + detalle de fallos
    filas = predecir(productos, args.k, args.balance, args.sin_sombras, args.de2000, clip)
    if args.muestras:
        for f in filas:
            if "_res" in f:
                prod = next(x for x in productos if x["base"]["sku"] == f["sku"])
                guardar_muestra(f["sku"], prod["datos"], f["_res"], f["_ganancia"], IMAGENES / "kmeans")
    df = pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("_")} for f in filas])
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False, encoding="utf-8-sig")
    print(f"\nGuardado {args.salida} ({len(df)} productos)")

    if not verdad or "color" not in df:
        return
    ok, ok2, n = aciertos(filas, verdad)
    opciones = [o for o, si in (("balance", args.balance), ("sin_sombras", args.sin_sombras),
                                ("de2000", args.de2000), ("clip", clip is not None)) if si]
    print(f"\nACIERTOS k-means (k={args.k}, {', '.join(opciones) or 'sin mejoras'}): "
          f"{ok}/{n}  ({100 * ok / max(n, 1):.0f} %)")
    print(f"Si contamos también el 2º color: {ok2}/{n}")
    print("Referencia: CLIP con recorte = 35/48\n")

    con_verdad = df[(df["color_fase1"].fillna("") != "") & df["color"].notna()].copy()
    con_verdad["acierto"] = con_verdad["color"] == con_verdad["color_fase1"]
    fallos = con_verdad[~con_verdad["acierto"]]
    if len(fallos):
        print("Fallos (sku | fase1 -> k-means [proporción] | 2º color | fondo quitado por):")
        for r in fallos.itertuples():
            print(f"  {r.sku} | {r.color_fase1:20s} -> {r.color:20s} [{r.proporcion:.2f}] "
                  f"| {r.color_2:20s} | {r.fondo_quitado}")

    print("\nAciertos por color de fase1:")
    resumen = con_verdad.groupby("color_fase1")["acierto"].agg(["sum", "count"])
    for color, r in resumen.sort_values("count", ascending=False).iterrows():
        print(f"  {color:20s} {int(r['sum'])}/{int(r['count'])}")


if __name__ == "__main__":
    main()
