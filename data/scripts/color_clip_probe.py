"""Color de cada producto con CLIP (ViT-L-14) + clasificador pequeño + material como pista.

Es lo mismo que hicimos con el material (material_clip_probe.py), aplicado al color:
  1. Pasamos cada recorte por CLIP y guardamos su "huella" (embedding).
     Si ya la calculó material_clip_probe.py con el mismo modelo, la reutilizamos
     (procesado/emb_<modelo>.npz) y no hay que esperar.
  2. Zero-shot: comparamos la huella con frases de color. Dos versiones:
       - genérica:   "a photo of a white object."
       - con objeto: "a photo of a white sofa."   (como el CLIP v3, el de 35/48)
  3. Linear probe: con los productos cuyo color SÍ sabemos (fase1, clave "cuerpo")
     entrenamos una regresión logística y la mezclamos con el zero-shot:
         prob = w * prob_probe + (1 - w) * prob_zero_shot
     Se evalúa con leave-one-out (nunca se examina con un producto que ha visto).
  4. Pista del material (nuevo): si sabemos o hemos predicho el material,
     subimos los colores típicos de ese material y bajamos los imposibles
     (tabla COLOR_SEGUN_MATERIAL). Ejemplo: Madera -> sube Madera natural y Marrón;
     un sofá de tela no puede ser "Madera natural" ni "Transparente".
     El material sale de: fase1 > correcciones_manuales.csv > materiales_probe.csv.
  5. Tabla con los aciertos de cada combinación y, con la mejor, predicción de
     los huecos con su probabilidad (para revisar a mano los dudosos).

Lee:
  data/procesado/recortes.csv             (aislar_objeto.py)
  data/imagenes/recortes/*.png            (aislar_objeto.py)
  data/procesado/fase1.csv                (fase1_descripcion.py)
  data/procesado/materiales_probe.csv     (material_clip_probe.py, opcional)
  data/procesado/correcciones_manuales.csv (revision_materiales.py, opcional)
Escribe:
  data/procesado/colores_probe.csv
  data/procesado/emb_<modelo>.npz         (huellas de las imágenes, compartidas con el de material)
  data/procesado/emb_color_<modelo>.npz   (huellas de las frases de color)

Uso (desde la carpeta data/):
  uv run python scripts/color_clip_probe.py
  uv run python scripts/color_clip_probe.py --modelo laion/CLIP-ViT-B-32-laion2B-s34B-b79K   # el de antes, para comparar
"""

import argparse
import json
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
PROCESADO = DATA_DIR / "procesado"
IMAGENES = DATA_DIR / "imagenes"

MODELO_POR_DEFECTO = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"

# Etiquetas de fase1 -> cómo se lo decimos a CLIP (en inglés funciona mejor).
COLORES = {
    "Blanco": ["white", "bright white"],
    "Beige / Crudo": ["beige", "cream", "ecru", "sand-colored"],
    "Gris": ["grey", "light grey", "dark grey", "silver"],
    "Negro": ["black"],
    "Madera natural": ["natural wood", "light oak wood", "light wooden"],
    "Marrón": ["brown", "dark brown", "walnut brown"],
    "Azul": ["blue", "navy blue", "light blue"],
    "Verde": ["green", "olive green", "emerald green", "sage green"],
    "Terracota / Mostaza": ["terracotta", "mustard yellow", "orange", "burnt orange"],
    "Rosa": ["pink", "dusty pink", "blush pink"],
    "Rojo": ["red", "burgundy"],
    "Dorado": ["gold", "brass"],
    "Cobre": ["copper"],
    "Transparente": ["transparent", "clear glass"],
    "Multicolor": ["multicolored", "patterned", "colorful striped"],
}
PLANTILLAS = [
    "a photo of a {c} {o}.",
    "a product photo of a {c} {o}.",
    "a {o} in {c} color.",
]
CLASES = list(COLORES)

# Tipo de objeto (primera palabra del nombre) -> nombre en inglés para la frase.
OBJETO = {
    "sofa": "sofa", "silla": "chair", "sillon": "armchair", "sillones": "armchairs",
    "butaca": "armchair", "mecedora": "rocking chair", "taburete": "stool", "puf": "pouf",
    "banco": "bench", "mesa": "table", "mesas": "tables", "mesita": "nightstand",
    "consola": "console table", "escritorio": "desk", "comoda": "chest of drawers",
    "armario": "wardrobe", "estanteria": "shelf", "perchero": "coat rack", "cama": "bed",
    "cabecero": "headboard", "cuna": "crib", "lampara": "lamp", "aplique": "wall lamp",
    "flexo": "desk lamp", "espejo": "mirror", "jarron": "vase", "maceta": "plant pot",
    "taza": "mug", "vela": "candle", "lamina": "art print", "cesta": "basket",
    "reloj": "wall clock", "guirnalda": "garland", "alfombra": "rug", "cojin": "cushion",
    "funda": "duvet cover", "sabanas": "bed sheets", "manta": "blanket",
}

# --------------------------------------------------------------------------
# Pista del material. Para cada material:
#   "tipicos":    colores que suben (x fuerza)
#   "imposibles": colores que bajan (x castigo; 0 = prohibido)
# El resto se queda igual. Si una regla está mal, aquí es donde se ajusta.
# (Ojo: la madera puede estar pintada, por eso Blanco o Negro no son imposibles.)
# --------------------------------------------------------------------------
_TEXTIL_NO = ["Madera natural", "Transparente", "Dorado"]
COLOR_SEGUN_MATERIAL = {
    "Madera": {"tipicos": ["Madera natural", "Marrón"], "imposibles": ["Transparente", "Dorado", "Cobre"]},
    "Mimbre / Ratán / Yute": {"tipicos": ["Madera natural", "Beige / Crudo"],
                              "imposibles": ["Transparente", "Dorado", "Cobre"]},
    "Metal": {"tipicos": ["Negro", "Gris", "Dorado", "Cobre", "Blanco"],
              "imposibles": ["Madera natural", "Transparente"]},
    "Tela / Lino": {"tipicos": [], "imposibles": _TEXTIL_NO},
    "Terciopelo / Borreguito": {"tipicos": [], "imposibles": _TEXTIL_NO},
    "Piel / Polipiel": {"tipicos": ["Marrón", "Negro", "Terracota / Mostaza"], "imposibles": _TEXTIL_NO},
    "Lana": {"tipicos": [], "imposibles": _TEXTIL_NO},
    "Cuerda trenzada": {"tipicos": [], "imposibles": ["Transparente", "Dorado"]},
    "Cerámica": {"tipicos": [], "imposibles": ["Madera natural", "Transparente"]},
    "Mármol": {"tipicos": ["Blanco", "Gris", "Negro", "Beige / Crudo"],
               "imposibles": ["Madera natural", "Transparente", "Dorado", "Cobre"]},
    "Cristal / Espejo": {"tipicos": ["Transparente"], "imposibles": ["Madera natural"]},
}
# nombre -> (fuerza de los típicos, castigo de los imposibles)
PISTAS = {"sin pista": (1.0, 1.0), "suave": (1.5, 0.3), "fuerte": (2.5, 0.0)}


def quitar_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def tipo_de(nombre: str) -> str:
    return quitar_tildes(str(nombre).split()[0].lower()) if str(nombre).strip() else ""


def objeto_de(nombre: str, prompt_dino: str) -> str:
    """Nombre en inglés del objeto; si no está en OBJETO, el prompt de Grounding DINO."""
    o = OBJETO.get(tipo_de(nombre))
    if o:
        return o
    p = str(prompt_dino).strip().rstrip(".").strip()
    return p if p and p != "nan" else "object"


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def resolver_ruta(ruta: str) -> Path:
    p = Path(ruta)
    nombre = Path(ruta.replace("\\", "/")).name
    for candidata in (p, DATA_DIR / p, IMAGENES / "recortes" / nombre):
        if candidata.exists():
            return candidata
    return p


def cuerpo(texto) -> str:
    if not isinstance(texto, str) or not texto.strip():
        return ""
    try:
        return json.loads(texto).get("cuerpo", "") or ""
    except json.JSONDecodeError:
        return ""


def cargar_material(df: pd.DataFrame) -> tuple[list, list]:
    """Material del cuerpo de cada producto y de dónde sale."""
    mat = {s: (m, "fase1") for s, m in zip(df["sku"], df["materiales"].map(cuerpo)) if m}
    corr = PROCESADO / "correcciones_manuales.csv"
    if corr.exists():
        c = pd.read_csv(corr, encoding="utf-8-sig")
        for r in c[c["variable"] == "materiales.cuerpo"].itertuples():
            mat.setdefault(r.sku, (r.valor, "correccion"))
    probe = PROCESADO / "materiales_probe.csv"
    if probe.exists():
        p = pd.read_csv(probe)
        for r in p.itertuples():
            mat.setdefault(r.sku, (r.material_pred, "prediccion"))
    else:
        print(f"(No encuentro {probe.name}: solo uso los materiales de fase1)")
    pares = [mat.get(s, ("", "")) for s in df["sku"]]
    return [m for m, _ in pares], [f for _, f in pares]


def cargar_productos(recortes_csv: Path, fase1_csv: Path) -> pd.DataFrame:
    rec = pd.read_csv(recortes_csv).drop_duplicates("sku")
    if "prompt" not in rec.columns:
        rec["prompt"] = ""
    f1 = pd.read_csv(fase1_csv, encoding="utf-8-sig")
    df = f1[["sku", "nombre", "materiales", "colores"]].merge(
        rec[["sku", "ruta_recorte", "prompt"]], on="sku", how="inner")
    # "Gris; Blanco" -> vale cualquiera de los dos; para entrenar usamos el primero
    df["reales"] = df["colores"].map(lambda t: [c.strip() for c in cuerpo(t).split(";") if c.strip()])
    df["real"] = df["reales"].map(lambda r: r[0] if r else "")
    df["objeto"] = [objeto_de(n, p) for n, p in zip(df["nombre"], df["prompt"])]
    df["ruta"] = df["ruta_recorte"].astype(str).map(resolver_ruta)
    faltan = df[~df["ruta"].map(Path.exists)]
    if len(faltan):
        print(f"AVISO: no encuentro {len(faltan)} recortes, los salto: {', '.join(faltan.sku)}")
        df = df[df["ruta"].map(Path.exists)]
    raros = sorted({c for r in df["reales"] for c in r if c not in CLASES})
    if raros:
        print(f"AVISO: colores de fase1 que no están en COLORES (no se pueden acertar): {', '.join(raros)}")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# CLIP
# --------------------------------------------------------------------------
_modelo_cargado = {}


def cargar_clip(modelo: str):
    if modelo not in _modelo_cargado:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        disp = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Cargando {modelo} en {disp} (la primera vez descarga el modelo, ~1,7 GB el ViT-L)...")
        _modelo_cargado[modelo] = (CLIPModel.from_pretrained(modelo).to(disp).eval(),
                                   CLIPProcessor.from_pretrained(modelo), disp)
    return _modelo_cargado[modelo]


def huellas_imagenes(rutas: list, modelo: str) -> np.ndarray:
    """Huellas de las imágenes. Reutiliza las de material_clip_probe.py si están."""
    cache = PROCESADO / f"emb_{modelo.split('/')[-1]}.npz"
    clave = [str(r) for r in rutas]
    guardadas = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        guardadas = dict(zip([str(r) for r in z["rutas"]], z["img"]))
    if all(c in guardadas for c in clave):
        print(f"Uso las huellas de imagen guardadas en {cache.name}")
        return np.stack([guardadas[c] for c in clave])

    import torch
    from PIL import Image

    model, proc, disp = cargar_clip(modelo)
    img = []
    with torch.no_grad():
        for i in range(0, len(rutas), 16):
            lote = [Image.open(r).convert("RGB") for r in rutas[i:i + 16]]
            x = proc(images=lote, return_tensors="pt").to(disp)
            e = model.visual_projection(model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
            img.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
            print(f"  imágenes {min(i + 16, len(rutas))}/{len(rutas)}")
    img = np.concatenate(img)
    # se guarda en el mismo formato que material_clip_probe.py (sin sus frases si no estaban)
    txt = np.load(cache, allow_pickle=True)["txt"] if cache.exists() else np.zeros((0,))
    np.savez(cache, img=img, txt=txt, rutas=np.array(clave, dtype=object))
    return img


def huellas_frases(objetos: list, modelo: str) -> dict:
    """{objeto: array [clases, d]} con la media de las frases de cada color.
    El objeto "" es la versión genérica ("object")."""
    cache = PROCESADO / f"emb_color_{modelo.split('/')[-1]}.npz"
    firma = json.dumps([COLORES, PLANTILLAS], ensure_ascii=False)
    hechas = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["firma"]) == firma:
            hechas = dict(zip([str(o) for o in z["objetos"]], z["txt"]))
    faltan = [o for o in objetos if o not in hechas]
    if faltan:
        import torch

        model, proc, disp = cargar_clip(modelo)
        print(f"Calculando frases de color para {len(faltan)} tipos de objeto...")
        with torch.no_grad():
            for o in faltan:
                filas = []
                for clase in CLASES:
                    frases = [p.format(c=c, o=o or "object") for c in COLORES[clase] for p in PLANTILLAS]
                    x = proc(text=frases, return_tensors="pt", padding=True).to(disp)
                    t = model.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"])
                    e = torch.nn.functional.normalize(model.text_projection(t.pooler_output), dim=-1).mean(0)
                    filas.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
                hechas[o] = np.stack(filas)
        np.savez(cache, objetos=np.array(list(hechas), dtype=object),
                 txt=np.stack(list(hechas.values())), firma=np.array(firma))
    return hechas


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def prob_zero_shot(img: np.ndarray, objetos: list, frases: dict) -> np.ndarray:
    logits = np.stack([100.0 * img[i] @ frases[o].T for i, o in enumerate(objetos)])
    return softmax(logits)


# --------------------------------------------------------------------------
# Pista del material
# --------------------------------------------------------------------------
def factores_material(materiales: list, fuerza: float, castigo: float) -> np.ndarray:
    f = np.ones((len(materiales), len(CLASES)))
    for i, m in enumerate(materiales):
        regla = COLOR_SEGUN_MATERIAL.get(m)
        if not regla:
            continue
        for c in regla["tipicos"]:
            f[i, CLASES.index(c)] = fuerza
        for c in regla["imposibles"]:
            f[i, CLASES.index(c)] = castigo
    return f


def aplicar_pista(prob: np.ndarray, f: np.ndarray) -> np.ndarray:
    p = prob * f
    suma = p.sum(axis=1, keepdims=True)
    return np.where(suma > 0, p / np.where(suma > 0, suma, 1), prob)


# --------------------------------------------------------------------------
# Linear probe
# --------------------------------------------------------------------------
def prob_probe(x_train, y_train, x_test, C: float) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    clf.fit(x_train, y_train)
    p = np.zeros((len(x_test), len(CLASES)))
    p[:, [CLASES.index(c) for c in clf.classes_]] = clf.predict_proba(x_test)
    return p


def loo_probe(x: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    out = np.zeros((len(x), len(CLASES)))
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        out[i] = prob_probe(x[m], y[m], x[i:i + 1], C)[0]
    return out


def aciertos(prob: np.ndarray, reales: list) -> int:
    pred = np.array(CLASES)[prob.argmax(1)]
    return sum(p in r for p, r in zip(pred, reales))


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recortes", type=Path, default=PROCESADO / "recortes.csv")
    p.add_argument("--fase1", type=Path, default=PROCESADO / "fase1.csv")
    p.add_argument("--modelo", default=MODELO_POR_DEFECTO)
    p.add_argument("--salida", type=Path, default=PROCESADO / "colores_probe.csv")
    args = p.parse_args()

    df = cargar_productos(args.recortes, args.fase1)
    df["material"], df["material_fuente"] = cargar_material(df)
    img = huellas_imagenes(list(df["ruta"]), args.modelo)
    frases = huellas_frases(sorted(set(df["objeto"])) + [""], args.modelo)
    zs = {"genérica": prob_zero_shot(img, [""] * len(df), frases),
          "con objeto": prob_zero_shot(img, list(df["objeto"]), frases)}

    conocido = (df["real"] != "").to_numpy()
    x, y = img[conocido], df.loc[conocido, "real"].to_numpy()
    reales = list(df.loc[conocido, "reales"])
    n = len(y)
    print(f"\n{n} productos con color conocido, {(~conocido).sum()} huecos.")
    print("Clases:", ", ".join(f"{c} ({(y == c).sum()})" for c in CLASES if (y == c).any()))
    print("Material usado como pista:", ", ".join(f"{k} {v}" for k, v in
                                                 df["material_fuente"].replace("", "ninguno").value_counts().items()))
    sin_obj = sorted({tipo_de(nm) for nm in df["nombre"] if tipo_de(nm) not in OBJETO})
    if sin_obj:
        print("Tipos sin nombre en inglés (uso el prompt de Grounding DINO):", ", ".join(sin_obj))

    # ---- Comparación con leave-one-out ----
    pesos = [0.0, 0.25, 0.5, 0.75]  # 0 = solo zero-shot
    loos = {C: loo_probe(x, y, C) for C in [0.1, 1.0, 10.0]}
    tabla = []
    for frase, z in zs.items():
        for pista, (fuerza, castigo) in PISTAS.items():
            f = factores_material(list(df.loc[conocido, "material"]), fuerza, castigo)
            for w in pesos:
                for C in (loos if w > 0 else [1.0]):
                    mezcla = w * loos[C] + (1 - w) * z[conocido]
                    tabla.append({"frase": frase, "pista": pista, "w_probe": w, "C": C,
                                  "aciertos": aciertos(aplicar_pista(mezcla, f), reales)})
    t = pd.DataFrame(tabla)
    mejores_C = t.groupby(["frase", "pista", "w_probe"])["aciertos"].max().unstack("w_probe")
    print(f"\n== Aciertos de {n} (leave-one-out; para w>0, el mejor C) ==")
    print("Referencia: CLIP v3 (B-32 con recorte y objeto) = 35/48;  k-means = 29/48")
    print(mejores_C.to_string())

    # el mejor; a igualdad, menos peso del probe y pista más suave (más prudente)
    orden_pista = {k: i for i, k in enumerate(PISTAS)}
    t["_p"] = t["pista"].map(orden_pista)
    mejor = t.sort_values(["aciertos", "w_probe", "_p"], ascending=[False, True, True]).iloc[0]
    frase, pista, w, C = mejor.frase, mejor.pista, float(mejor.w_probe), float(mejor.C)
    print(f"\nMejor: frase {frase}, pista {pista}, w_probe={w}, C={C} -> {int(mejor.aciertos)}/{n}")
    print("(Con tan pocos productos, 1-2 aciertos de diferencia pueden ser suerte.)")

    fuerza, castigo = PISTAS[pista]
    f_todos = factores_material(list(df["material"]), fuerza, castigo)
    z = zs[frase]
    loo = aplicar_pista(w * loos.get(C, 0) + (1 - w) * z[conocido], f_todos[conocido])
    pred = np.array(CLASES)[loo.argmax(1)]
    print("\nFallos (sku | nombre | real -> predicho | material):")
    for s_, nm, r, q, m in zip(df.loc[conocido, "sku"], df.loc[conocido, "nombre"], reales, pred,
                               df.loc[conocido, "material"]):
        if q not in r:
            print(f"  {s_} | {nm} | {'; '.join(r)} -> {q} | {m or '-'}")

    # ---- Modelo final con todos los conocidos y predicción de los huecos ----
    probe_todos = prob_probe(x, y, img, C) if w > 0 else 0
    final = aplicar_pista(w * probe_todos + (1 - w) * z, f_todos)
    final[conocido] = loo  # para los conocidos, la predicción "sin haberlo visto"
    orden = np.argsort(-final, axis=1)
    fila = np.arange(len(df))
    res = pd.DataFrame({
        "sku": df["sku"],
        "nombre": df["nombre"],
        "tipo": np.where(conocido, "conocido", "hueco"),
        "color_real": df["reales"].map("; ".join),
        "color_pred": np.array(CLASES)[orden[:, 0]],
        "prob": final[fila, orden[:, 0]].round(3),
        "color_pred_2": np.array(CLASES)[orden[:, 1]],
        "prob_2": final[fila, orden[:, 1]].round(3),
        # prob. de CLIP solo (sin probe ni pista) para el color elegido: la más honesta
        "prob_sin_reglas": z[fila, orden[:, 0]].round(3),
        "color_zero_shot": np.array(CLASES)[z.argmax(1)],
        "material": df["material"],
        "material_fuente": df["material_fuente"],
        "modelo": args.modelo,
    })
    res.to_csv(args.salida, index=False, encoding="utf-8")
    print(f"\nHuecos predichos ({(~conocido).sum()}):")
    print(res[~conocido][["sku", "nombre", "color_pred", "prob", "prob_sin_reglas", "color_pred_2", "material"]]
          .sort_values("prob", ascending=False).to_string(index=False))
    print(f"\nGuardado: {args.salida}")


if __name__ == "__main__":
    main()
