"""Material de cada producto con un clasificador pequeño sobre CLIP (linear probe).

Idea, paso a paso:
  1. Pasamos cada recorte (imagenes/recortes/*.png) por el codificador de imagen
     de CLIP y guardamos su "huella" (embedding) normalizada. Se guarda en
     procesado/ para no recalcularla la próxima vez.
  2. Zero-shot (lo de siempre): comparamos la huella con frases tipo
     "a photo of a wooden piece of furniture" y gana la más parecida.
  3. Linear probe: con los 48 productos cuyo material SÍ sabemos (fase1, clave
     "cuerpo"), entrenamos una regresión logística que aprende a pasar de la
     huella al material. class_weight="balanced" para que "Madera" (16 casos)
     no se coma a las clases pequeñas.
  4. Lo evaluamos con leave-one-out: 48 veces entrenamos con 47 y preguntamos
     por el que falta. Así nunca se examina con un producto que ya ha visto.
     OJO: Mármol, Cera y Papel / Lienzo tienen 1 solo ejemplo. Al dejarlo fuera
     la regresión no conoce esa clase y es imposible que acierte; el zero-shot
     sí puede. Por eso probamos también la MEZCLA:
         prob = w * prob_probe + (1 - w) * prob_zero_shot
  5. (nuevo) Restricción por tipo: según la primera palabra del nombre
     (Sofá, Jarrón, Espejo...) quitamos los materiales imposibles (tabla
     POSIBLES). Se mide con y sin restricción.
  6. Sacamos una tabla con los aciertos de cada opción y, con la mejor, entrenamos
     con los 48 y predecimos los 32 huecos con su probabilidad.

Lee:
  data/procesado/recortes.csv    (aislar_objeto.py)
  data/imagenes/recortes/*.png   (aislar_objeto.py)
  data/procesado/fase1.csv       (fase1_descripcion.py)
Escribe:
  data/procesado/materiales_probe.csv
  data/procesado/emb_<modelo>.npz   (caché de embeddings)

Necesita scikit-learn (una vez):  uv add scikit-learn

Uso (desde la carpeta data/):
  uv run python scripts/material_clip_probe.py
  uv run python scripts/material_clip_probe.py --modelo laion/CLIP-ViT-L-14-laion2B-s32B-b82K
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# sklearn >= 1.10 avisa de que "C" pasará a llamarse "alpha"; funciona igual.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
PROCESADO = DATA_DIR / "procesado"
IMAGENES = DATA_DIR / "imagenes"

MODELO_POR_DEFECTO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"

# Etiquetas de fase1 -> cómo se lo decimos a CLIP (en inglés funciona mejor).
MATERIALES = {
    "Madera": ["wood", "solid wood", "wooden"],
    "Tela / Lino": ["fabric", "linen", "cotton upholstery"],
    "Terciopelo / Borreguito": ["velvet", "boucle", "sherpa fleece"],
    "Piel / Polipiel": ["leather", "faux leather"],
    "Metal": ["metal", "steel", "iron"],
    "Mimbre / Ratán / Yute": ["wicker", "rattan", "jute"],
    "Cuerda trenzada": ["braided rope", "woven cord"],
    "Mármol": ["marble", "travertine stone"],
    "Cerámica": ["ceramic", "glazed clay", "stoneware"],
    "Cristal / Espejo": ["glass", "mirror"],
    "Lana": ["wool", "knitted wool"],
    "Papel / Lienzo": ["paper", "canvas print"],
    "Cera": ["wax", "candle wax"],
}
PLANTILLAS = [
    "a photo of a {} object.",
    "a product photo of something made of {}.",
    "a close-up of {} texture.",
]
CLASES = list(MATERIALES)


# --------------------------------------------------------------------------
# Materiales posibles según el tipo de objeto (primera palabra del nombre).
# Un sofá no puede ser de cera ni una vela de mármol: así evitamos fallos
# absurdos. Si un tipo no está aquí, puede ser cualquier material.
# Si una regla está mal, aquí es donde se ajusta.
# --------------------------------------------------------------------------
_MADERA_METAL = ["Madera", "Metal"]
_TAPIZADO = ["Tela / Lino", "Terciopelo / Borreguito", "Piel / Polipiel"]
_TEXTIL = _TAPIZADO + ["Lana", "Mimbre / Ratán / Yute", "Cuerda trenzada"]
_LUZ = ["Metal", "Cerámica", "Cristal / Espejo", "Mimbre / Ratán / Yute", "Papel / Lienzo",
        "Madera", "Tela / Lino", "Mármol"]
_RECIPIENTE = ["Cerámica", "Cristal / Espejo", "Mimbre / Ratán / Yute", "Metal", "Mármol"]
POSIBLES = {
    # muebles de "estructura"
    **{t: _MADERA_METAL + ["Mármol", "Cristal / Espejo", "Mimbre / Ratán / Yute"]
       for t in ["mesa", "mesas", "mesita", "consola"]},
    **{t: _MADERA_METAL + ["Cristal / Espejo"] for t in ["escritorio"]},
    **{t: _MADERA_METAL + ["Mimbre / Ratán / Yute"] for t in ["comoda", "armario", "perchero", "cuna"]},
    "estanteria": _MADERA_METAL,
    **{t: _MADERA_METAL + ["Mimbre / Ratán / Yute"] + _TAPIZADO for t in ["cama", "cabecero", "banco"]},
    # asientos: el "cuerpo" de un sofá o sillón es la tapicería
    **{t: _TAPIZADO for t in ["sofa", "butaca"]},
    "puf": _TAPIZADO + ["Lana", "Mimbre / Ratán / Yute", "Cuerda trenzada"],
    **{t: _TAPIZADO + _MADERA_METAL + ["Mimbre / Ratán / Yute", "Cuerda trenzada"]
       for t in ["silla", "sillon", "sillones", "taburete", "mecedora"]},
    **{t: _TEXTIL for t in ["cojin", "funda", "sabanas", "manta", "alfombra"]},
    # luz
    "lampara": _LUZ,
    "aplique": ["Metal", "Cerámica", "Cristal / Espejo", "Mimbre / Ratán / Yute", "Madera"],
    "flexo": _MADERA_METAL,
    # decoración
    **{t: _RECIPIENTE for t in ["jarron", "maceta", "taza"]},
    "espejo": ["Cristal / Espejo"],
    "vela": ["Cera"],
    "lamina": ["Papel / Lienzo"],
    "cesta": ["Mimbre / Ratán / Yute", "Cuerda trenzada", "Tela / Lino", "Metal"],
    "reloj": ["Madera", "Metal", "Cristal / Espejo", "Cerámica", "Mármol"],
    "guirnalda": ["Papel / Lienzo", "Tela / Lino", "Metal", "Mimbre / Ratán / Yute", "Cristal / Espejo"],
}


def tipo_de(nombre: str) -> str:
    import unicodedata
    palabra = str(nombre).split()[0].lower() if str(nombre).strip() else ""
    return "".join(c for c in unicodedata.normalize("NFD", palabra) if unicodedata.category(c) != "Mn")


def mascara_por_tipo(nombres) -> np.ndarray:
    """1 si el material es posible para ese tipo de objeto, 0 si no."""
    m = np.ones((len(nombres), len(CLASES)))
    for i, nombre in enumerate(nombres):
        posibles = POSIBLES.get(tipo_de(nombre))
        if posibles:
            m[i] = [c in posibles for c in CLASES]
    return m


def restringir(prob: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Pone a 0 los materiales imposibles y vuelve a repartir la probabilidad."""
    p = prob * mascara
    suma = p.sum(axis=1, keepdims=True)
    return np.where(suma > 0, p / np.where(suma > 0, suma, 1), prob)


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def resolver_ruta(ruta: str) -> Path:
    """recortes.csv puede traer rutas absolutas (de otro PC) o relativas a data/."""
    p = Path(ruta)
    nombre = Path(ruta.replace("\\", "/")).name
    for candidata in (p, DATA_DIR / p, IMAGENES / "recortes" / nombre):
        if candidata.exists():
            return candidata
    return p


def material_cuerpo(texto) -> str:
    if not isinstance(texto, str) or not texto.strip():
        return ""
    try:
        return json.loads(texto).get("cuerpo", "") or ""
    except json.JSONDecodeError:
        return ""


def cargar_productos(recortes_csv: Path, fase1_csv: Path) -> pd.DataFrame:
    rec = pd.read_csv(recortes_csv).drop_duplicates("sku")
    f1 = pd.read_csv(fase1_csv, encoding="utf-8-sig")
    df = f1[["sku", "nombre", "materiales"]].merge(rec[["sku", "ruta_recorte"]], on="sku", how="inner")
    df["real"] = df["materiales"].map(material_cuerpo)
    df["ruta"] = df["ruta_recorte"].astype(str).map(resolver_ruta)
    faltan = df[~df["ruta"].map(Path.exists)]
    if len(faltan):
        print(f"AVISO: no encuentro {len(faltan)} recortes, los salto: {', '.join(faltan.sku)}")
        df = df[df["ruta"].map(Path.exists)]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# CLIP
# --------------------------------------------------------------------------
def embeddings_clip(rutas: list, modelo: str, cache: Path):
    """Devuelve (emb_imagenes [n, d], emb_texto [clases, d]), ambos normalizados."""
    clave = [str(r) for r in rutas]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["rutas"]) == clave:
            print(f"Uso los embeddings guardados en {cache.name}")
            return z["img"], z["txt"]

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    disp = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cargando {modelo} en {disp} (la primera vez descarga el modelo)...")
    model = CLIPModel.from_pretrained(modelo).to(disp).eval()
    proc = CLIPProcessor.from_pretrained(modelo)

    img = []
    with torch.no_grad():
        for i in range(0, len(rutas), 16):
            lote = [Image.open(r).convert("RGB") for r in rutas[i:i + 16]]
            x = proc(images=lote, return_tensors="pt").to(disp)
            # vision_model + proyección a mano: funciona igual en transformers 4 y 5
            e = model.visual_projection(model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
            img.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
            print(f"  imágenes {min(i + 16, len(rutas))}/{len(rutas)}")
        txt = []
        for clase in CLASES:
            frases = [p.format(m) for m in MATERIALES[clase] for p in PLANTILLAS]
            x = proc(text=frases, return_tensors="pt", padding=True).to(disp)
            t = model.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"])
            e = torch.nn.functional.normalize(model.text_projection(t.pooler_output), dim=-1).mean(0)
            txt.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    img, txt = np.concatenate(img), np.stack(txt)
    np.savez(cache, img=img, txt=txt, rutas=np.array(clave, dtype=object))
    return img, txt


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def prob_zero_shot(img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    return softmax(100.0 * img @ txt.T)  # 100 = la "temperatura" habitual de CLIP


# --------------------------------------------------------------------------
# Linear probe
# --------------------------------------------------------------------------
def prob_probe(x_train, y_train, x_test, C: float) -> np.ndarray:
    """Entrena la regresión y devuelve probabilidades sobre TODAS las CLASES
    (las que no vio en el entrenamiento quedan a 0)."""
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    clf.fit(x_train, y_train)
    p = np.zeros((len(x_test), len(CLASES)))
    p[:, [CLASES.index(c) for c in clf.classes_]] = clf.predict_proba(x_test)
    return p


def loo_probe(x: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    """Leave-one-out: probabilidades de cada producto sin haberlo visto."""
    out = np.zeros((len(x), len(CLASES)))
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        out[i] = prob_probe(x[m], y[m], x[i:i + 1], C)[0]
    return out


def aciertos(prob: np.ndarray, y: np.ndarray) -> int:
    return int((np.array(CLASES)[prob.argmax(1)] == y).sum())


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recortes", type=Path, default=PROCESADO / "recortes.csv")
    p.add_argument("--fase1", type=Path, default=PROCESADO / "fase1.csv")
    p.add_argument("--modelo", default=MODELO_POR_DEFECTO)
    p.add_argument("--salida", type=Path, default=PROCESADO / "materiales_probe.csv")
    args = p.parse_args()

    df = cargar_productos(args.recortes, args.fase1)
    cache = PROCESADO / f"emb_{args.modelo.split('/')[-1]}.npz"
    img, txt = embeddings_clip(list(df["ruta"]), args.modelo, cache)

    conocido = (df["real"] != "").to_numpy()
    x, y = img[conocido], df.loc[conocido, "real"].to_numpy()
    zs = prob_zero_shot(img, txt)
    mascara = mascara_por_tipo(df["nombre"])
    n = len(y)
    print(f"\n{n} productos con material conocido, {(~conocido).sum()} huecos.")
    print("Clases:", ", ".join(f"{c} ({(y == c).sum()})" for c in CLASES if (y == c).any()))
    sin_tipo = sorted({tipo_de(nm) for nm in df["nombre"] if tipo_de(nm) not in POSIBLES})
    if sin_tipo:
        print("Tipos sin restricción (pueden ser cualquier material):", ", ".join(sin_tipo))

    # ---- Comparación con leave-one-out ----
    pesos = [0.0, 0.25, 0.5, 0.75, 1.0]  # 0 = solo zero-shot, 1 = solo probe
    tabla, loos = [], {}
    for C in [0.1, 1.0, 10.0]:
        loos[C] = loo_probe(x, y, C)
        for w in pesos:
            mezcla = w * loos[C] + (1 - w) * zs[conocido]
            for restr in (False, True):
                p_ = restringir(mezcla, mascara[conocido]) if restr else mezcla
                tabla.append({"tipo": restr, "C": C, "w_probe": w, "aciertos": aciertos(p_, y)})
    t = pd.DataFrame(tabla)
    for restr, titulo in ((False, "SIN restringir por tipo"), (True, "CON restricción por tipo de objeto")):
        tt = t[t.tipo == restr]
        zs_ok = int(tt.loc[tt.w_probe == 0, "aciertos"].iloc[0])
        print(f"\n== {titulo} ==  (aciertos de {n}, leave-one-out)")
        print(f"Solo zero-shot: {zs_ok}/{n}   (referencia anterior: 35/{n})")
        print(tt[tt.w_probe > 0].pivot(index="C", columns="w_probe", values="aciertos").to_string())

    # el mejor; a igualdad, preferimos restringir y menos peso del probe (más prudente)
    mejor = t.sort_values(["aciertos", "tipo", "w_probe"], ascending=[False, False, True]).iloc[0]
    C, w, restr = float(mejor.C), float(mejor.w_probe), bool(mejor.tipo)
    print(f"\nMejor: {'con' if restr else 'sin'} restricción, C={C}, w_probe={w} -> {int(mejor.aciertos)}/{n}")
    print("(Con solo 48 productos, una diferencia de 1-2 aciertos puede ser suerte.)")

    def ajustar(p_, m_):
        return restringir(p_, m_) if restr else p_

    loo = ajustar(w * loos[C] + (1 - w) * zs[conocido], mascara[conocido])
    pred = np.array(CLASES)[loo.argmax(1)]
    fallos = [(s_, r, q) for s_, r, q in zip(df.loc[conocido, "sku"], y, pred) if r != q]
    print(f"\nFallos ({len(fallos)}):")
    for s_, r, q in fallos:
        print(f"  {s_}: real={r}, predicho={q}")

    # ---- Modelo final con los 48 y predicción de los huecos ----
    final = ajustar(w * prob_probe(x, y, img, C) + (1 - w) * zs, mascara)
    final[conocido] = loo  # para los conocidos guardamos la predicción "sin haberlo visto"
    orden = np.argsort(-final, axis=1)
    res = pd.DataFrame({
        "sku": df["sku"],
        "nombre": df["nombre"],
        "tipo": np.where(conocido, "conocido", "hueco"),
        "material_real": df["real"],
        "material_pred": np.array(CLASES)[orden[:, 0]],
        "prob": final[np.arange(len(df)), orden[:, 0]].round(3),
        "material_pred_2": np.array(CLASES)[orden[:, 1]],
        "prob_2": final[np.arange(len(df)), orden[:, 1]].round(3),
        # la prob. de arriba se reparte solo entre los materiales posibles, así que
        # sale "inflada"; esta es la de CLIP sin reglas para el mismo material
        "prob_sin_reglas": zs[np.arange(len(df)), orden[:, 0]].round(3),
        "material_zero_shot": np.array(CLASES)[zs.argmax(1)],
        "modelo": args.modelo,
    })
    res.to_csv(args.salida, index=False, encoding="utf-8")
    print(f"\nHuecos predichos ({(~conocido).sum()}):")
    print(res[~conocido][["sku", "nombre", "material_pred", "prob", "prob_sin_reglas", "material_pred_2"]]
          .sort_values("prob", ascending=False).to_string(index=False))
    print(f"\nGuardado: {args.salida}")


if __name__ == "__main__":
    main()
