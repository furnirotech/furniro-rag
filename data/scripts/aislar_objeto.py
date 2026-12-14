"""Aislar el producto de cada foto antes de pasarla a CLIP.

Para cada foto de products:
  1. Grounding DINO (zero-shot) busca el objeto usando como texto el subtipo
     que ya conocemos (p. ej. silla_comedor -> "chair.").
  2. SAM recorta la silueta exacta dentro de esa caja (máscara).
  3. Se guarda el recorte con el fondo pintado de gris neutro, listo para CLIP
     (la parte de CLIP, color y material, va en otro script).

No se entrena nada: todo es zero-shot con modelos preentrenados de Hugging Face.

Lee:
  data/datos_csv/product_images.csv   (get_tables.py)
  data/procesado/medidas.csv          (medidas.py, columna subtipo)
Escribe:
  data/imagenes/originales/<fichero>.jpg      (caché de descargas)
  data/imagenes/recortes/<fichero>.png        (recorte para CLIP)
  data/imagenes/revision/<fichero>.jpg        (foto con la caja dibujada, para revisar)
  data/procesado/recortes.csv                 (una fila por foto)

Columnas de recortes.csv (las que necesita el script de CLIP):
  sku, product_id, image_id, subtipo, prompt,
  ruta_recorte  -> PNG a pasar a CLIP (relativa a data/)
  caja          -> [x0, y0, x1, y1] en píxeles de la foto original
  confianza     -> score de Grounding DINO (0-1)
  mascara       -> sam | caja (sam descartada: la máscara parecía mala) | caja (sin SAM)
  estado        -> ok | sin_deteccion (se usó la foto entera) | error_descarga
                   | foto_entera / caja_manual (decididas a mano; --retocar no las toca)

Uso (desde la carpeta data/):
  uv run python scripts/aislar_objeto.py --limite 5      # prueba rápida
  uv run python scripts/aislar_objeto.py                 # todas las fotos
  uv run python scripts/aislar_objeto.py --sin-sam       # solo caja, sin máscara
  uv run python scripts/aislar_objeto.py --retocar       # rehace solo las de confianza < 0.6
  uv run python scripts/aislar_objeto.py --retocar 0.5   # o con otro corte
  uv run python scripts/aislar_objeto.py --rehacer FUR-CAB-068,FUR-SOF-012  # solo esos SKU
  uv run python scripts/aislar_objeto.py --rehacer FUR-FLE-062 --sin-mascara FUR-FLE-062  # solo caja
  uv run python scripts/aislar_objeto.py --foto-entera FUR-MAN-072           # sin recortar
  uv run python scripts/aislar_objeto.py --caja FUR-MAN-072=100,260,1000,750 # caja a mano
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
DATOS_CSV = DATA_DIR / "datos_csv"
PROCESADO = DATA_DIR / "procesado"
IMAGENES = DATA_DIR / "imagenes"

MODELO_DINO = "IDEA-Research/grounding-dino-tiny"
MODELO_SAM = "facebook/sam-vit-base"

# ---------------------------------------------------------------------------
# Texto que le damos a Grounding DINO para cada subtipo.
# Grounding DINO funciona mejor con nombres cortos en inglés terminados en ".".
# ---------------------------------------------------------------------------
PROMPT_SUBTIPO = {
    "silla_comedor": "chair.",
    "silla_plegable": "folding chair.",
    "taburete_alto": "bar stool.",
    "taburete_bajo": "stool.",
    "sillon_orejero": "armchair.",
    "butaca": "armchair.",
    "mecedora": "rocking chair.",
    "puf": "pouf.",
    "sofa_3_plazas": "sofa.",
    "sofa_2_plazas": "sofa.",
    "sofa_4_plazas": "sofa.",
    "sofa_chaise_longue": "sofa.",
    "sofa_rinconera": "sofa.",
    "sofa_rinconera_5": "sofa.",
    "sofa_cama": "sofa bed.",
    "sofa_exterior_2_plazas": "sofa.",
    "sillon_exterior": "armchair.",
    "conjunto_exterior": "sofa. armchair. table.",
    "pareja_sillones_exterior": "armchair.",
    "mesa_comedor_4": "table.",
    "mesa_comedor_6": "table.",
    "mesa_comedor_8": "table.",
    "mesa_comedor_extensible": "table.",
    "mesa_comedor_redonda_4": "round table.",
    "mesa_centro_redonda": "coffee table.",
    "mesa_centro_pequena": "coffee table.",
    "mesa_centro_exterior": "coffee table.",
    "mesa_auxiliar_redonda": "side table.",
    "mesa_auxiliar_grande": "side table.",
    "mesa_auxiliar_pequena": "side table.",
    "mesa_jardin_plegable": "table.",
    "set_mesas_centro": "coffee table.",
    "set_mesas_nido": "side table.",
    "escritorio": "desk.",
    "escritorio_doble": "desk.",
    "escritorio_elevable": "desk.",
    "consola": "console table.",
    "cama_matrimonio": "bed.",
    "cama_individual": "bed.",
    "cabecero": "headboard.",
    "cuna": "crib.",
    "banco_dormitorio": "bench.",
    "mesita_noche": "nightstand.",
    "comoda": "chest of drawers.",
    "armario_2_puertas": "wardrobe.",
    "estanteria": "shelf.",
    "perchero_pared": "coat rack.",
    "lampara_techo": "pendant lamp.",
    "lampara_pie": "floor lamp.",
    "lampara_mesa": "table lamp.",
    "flexo": "desk lamp.",
    "aplique_pared": "wall lamp.",
    "guirnalda_luces": "string lights.",
    "alfombra": "rug.",
    "cojin": "cushion.",
    "manta": "blanket.",
    "funda_nordica": "bedding.",
    "juego_sabanas": "bed sheets.",
    "espejo_rectangular": "mirror.",
    "espejo_redondo": "round mirror.",
    "lamina": "framed picture.",
    "reloj_pared": "clock.",
    "jarron": "vase.",
    "maceta": "plant pot.",
    "cesta": "basket.",
    "taza": "mug.",
    "vela": "candle.",
}

# Subtipos que son varias piezas en la foto: juntamos todas las cajas.
SUBTIPOS_CONJUNTO = {
    "conjunto_exterior",
    "pareja_sillones_exterior",
    "set_mesas_centro",
    "set_mesas_nido",
}

# Si no hay subtipo, usamos la primera palabra del nombre (como tipo_de_producto()).
PROMPT_TIPO = {
    "silla": "chair.", "sillon": "armchair.", "butaca": "armchair.",
    "sofa": "sofa.", "mesa": "table.", "mesita": "nightstand.",
    "escritorio": "desk.", "cama": "bed.", "lampara": "lamp.",
    "alfombra": "rug.", "cojin": "cushion.", "espejo": "mirror.",
    "estanteria": "shelf.", "armario": "wardrobe.", "comoda": "chest of drawers.",
    "taburete": "stool.", "puf": "pouf.", "jarron": "vase.",
}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def elegir_dispositivo() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def quitar_tildes(texto: str) -> str:
    import unicodedata
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


def prompt_para(subtipo: str, nombre: str) -> str:
    if subtipo in PROMPT_SUBTIPO:
        return PROMPT_SUBTIPO[subtipo]
    primera = quitar_tildes(str(nombre).split()[0].lower()) if nombre else ""
    return PROMPT_TIPO.get(primera, "furniture.")


def descargar(url: str, carpeta: Path) -> Path:
    """Descarga la foto una sola vez (si ya está, la reutiliza)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / Path(urlparse(url).path).name
    if not ruta.exists():
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        ruta.write_bytes(r.content)
    return ruta


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
class Aislador:
    def __init__(self, usar_sam: bool, umbral: float, umbral_texto: float):
        self.dev = elegir_dispositivo()
        print(f"Dispositivo: {self.dev}")
        print(f"Cargando {MODELO_DINO} ...")
        self.dino_proc = AutoProcessor.from_pretrained(MODELO_DINO)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(MODELO_DINO).to(self.dev).eval()
        self.umbral, self.umbral_texto = umbral, umbral_texto
        self.sam = None
        if usar_sam:
            print(f"Cargando {MODELO_SAM} ...")
            self.sam_proc = SamProcessor.from_pretrained(MODELO_SAM)
            self.sam = SamModel.from_pretrained(MODELO_SAM).to(self.dev).eval()

    @torch.no_grad()
    def detectar(self, imagen: Image.Image, prompt: str):
        """Devuelve [(score, [x0, y0, x1, y1]), ...] ordenado de mayor a menor score."""
        entradas = self.dino_proc(images=imagen, text=prompt, return_tensors="pt").to(self.dev)
        salidas = self.dino(**entradas)
        res = self.dino_proc.post_process_grounded_object_detection(
            salidas,
            entradas["input_ids"],
            threshold=self.umbral,
            text_threshold=self.umbral_texto,
            target_sizes=[imagen.size[::-1]],
        )[0]
        cajas = [(float(s), [float(v) for v in b]) for s, b in zip(res["scores"].cpu(), res["boxes"].cpu())]
        return sorted(cajas, key=lambda x: -x[0])

    @torch.no_grad()
    def segmentar(self, imagen: Image.Image, cajas: list):
        """Máscara booleana (alto x ancho) de los objetos dentro de las cajas.

        SAM da 3 máscaras por caja. Probamos de la mejor a la peor y nos quedamos con la
        primera que pasa mascara_sospechosa(). Si ninguna pasa, usamos la caja entera.
        Devuelve (mascara, metodo) con metodo = "sam" o "caja (sam descartada)".
        """
        entradas = self.sam_proc(imagen, input_boxes=[cajas], return_tensors="pt").to(self.dev)
        salidas = self.sam(**entradas)
        mascaras = self.sam_proc.image_processor.post_process_masks(
            salidas.pred_masks.cpu(),
            entradas["original_sizes"].cpu(),
            entradas["reshaped_input_sizes"].cpu(),
        )[0]  # (num_cajas, 3, alto, ancho)
        orden = salidas.iou_scores[0].cpu().argsort(dim=-1, descending=True)  # (num_cajas, 3)
        pixeles = np.array(imagen)
        final = np.zeros(mascaras.shape[-2:], dtype=bool)
        metodo = "sam"
        for i, caja in enumerate(cajas):
            x0, y0, x1, y1 = (int(round(v)) for v in caja)
            dentro = np.zeros_like(final)
            dentro[y0:y1, x0:x1] = True
            elegida = None
            for j in orden[i].tolist():
                m = mascaras[i, j].numpy().astype(bool) & dentro  # nada fuera de la caja
                m = limpiar_mascara(m)
                motivo = mascara_sospechosa(m, pixeles, (x0, y0, x1, y1))
                if motivo is None:
                    elegida = m
                    break
            if elegida is None:  # ninguna máscara convence: usamos la caja tal cual
                print(f"    SAM descartada ({motivo}): se usa la caja")
                elegida, metodo = dentro, "caja (sam descartada)"
            final |= elegida
        return final, metodo


def limpiar_mascara(mascara: np.ndarray, min_relativo: float = 0.2) -> np.ndarray:
    """Quita los trozos sueltos de la máscara (un interruptor, un trozo de pared...).

    Se queda con el trozo conectado más grande y con los que midan al menos un 20 %
    de ese (por si el objeto sale partido, p. ej. el pie de una lámpara tapado).
    """
    etiquetas, n = ndimage.label(mascara, structure=np.ones((3, 3)))
    if n <= 1:
        return mascara
    tamanos = ndimage.sum(mascara, etiquetas, index=range(1, n + 1))
    grandes = [k + 1 for k, t in enumerate(tamanos) if t >= min_relativo * tamanos.max()]
    return np.isin(etiquetas, grandes)


def mascara_sospechosa(mascara: np.ndarray, pixeles: np.ndarray, caja) -> str | None:
    """Devuelve el motivo si la máscara de SAM parece mala, o None si parece buena.

    Fallo típico con objetos finos (flexos, lámparas, percheros): SAM se queda con la
    pared de detrás, que llena casi toda la caja, toca todo el borde y es clara y lisa.
    """
    x0, y0, x1, y1 = caja
    trozo = mascara[y0:y1, x0:x1]
    if trozo.size == 0:
        return "caja vacía"
    ocupa = trozo.mean()
    if ocupa < 0.05:
        return f"la máscara ocupa solo el {ocupa:.0%} de la caja"
    # Qué parte del borde de la caja toca la máscara (el objeto suele tocar poco borde)
    borde = np.concatenate([trozo[:3].ravel(), trozo[-3:].ravel(), trozo[:, :3].ravel(), trozo[:, -3:].ravel()])
    toca_borde = borde.mean()
    colores = pixeles[y0:y1, x0:x1][trozo].astype(float)
    claro = colores.mean() > 200          # casi blanco
    liso = colores.std(axis=0).mean() < 18  # casi sin textura ni variación de color
    if toca_borde > 0.6 and claro and liso:
        return f"parece la pared: toca el {toca_borde:.0%} del borde y es clara y lisa"
    if ocupa > 0.97 and liso:
        return "la máscara es toda la caja y de un color uniforme"
    return None


def elegir_cajas(cajas: list, conjunto: bool, ancho: int, alto: int) -> list:
    """Una sola caja (la de más score) o, si es un conjunto, todas."""
    area_foto = ancho * alto
    # Descartamos cajas que ocupan casi toda la foto (suelen ser "toda la escena").
    utiles = [c for c in cajas if (c[1][2] - c[1][0]) * (c[1][3] - c[1][1]) < 0.95 * area_foto] or cajas
    if not utiles:
        return []
    if conjunto:
        return utiles
    return utiles[:1]


def recortar(imagen: Image.Image, mascara: np.ndarray, caja: list, fondo, margen: float = 0.05):
    """Pinta el fondo de un color neutro y recorta a la caja con un pequeño margen."""
    arr = np.array(imagen)
    if mascara is not None:
        arr[~mascara] = fondo
    x0, y0, x1, y1 = caja
    mx, my = (x1 - x0) * margen, (y1 - y0) * margen
    x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
    x1, y1 = min(arr.shape[1], int(x1 + mx)), min(arr.shape[0], int(y1 + my))
    return Image.fromarray(arr[y0:y1, x0:x1])


def union_cajas(cajas: list) -> list:
    return [min(c[0] for c in cajas), min(c[1] for c in cajas),
            max(c[2] for c in cajas), max(c[3] for c in cajas)]


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def cargar_fotos(imagenes_csv: Path, medidas_csv: Path, solo_principal: bool) -> pd.DataFrame:
    fotos = pd.read_csv(imagenes_csv, dtype=str, encoding="utf-8-sig").fillna("")
    prods = pd.read_csv(medidas_csv, dtype=str, encoding="utf-8-sig").fillna("")
    prods = prods[["id", "sku", "nombre", "subtipo"]].rename(columns={"id": "product_id"})
    df = fotos.merge(prods, on="product_id", how="left").fillna("")
    df["sort_order"] = pd.to_numeric(df["sort_order"], errors="coerce").fillna(0).astype(int)
    if solo_principal:
        df = df.sort_values("sort_order").groupby("product_id", as_index=False).head(1)
    return df.sort_values(["sku", "sort_order"]).reset_index(drop=True)


# Textos alternativos para el modo --retocar (se prueban todos y gana el de más confianza).
# La clave es el comienzo del subtipo: "mesa_centro" vale para mesa_centro_redonda, etc.
# Solo sinónimos del MISMO objeto: nada de "bed." para un cabecero ni "furniture.",
# porque encuentran algo más grande (la cama entera) y el recorte se contamina.
PROMPTS_ALTERNATIVOS = {
    "banco": ["bench.", "upholstered bench.", "ottoman bench."],
    "lampara_techo": ["pendant lamp.", "ceiling lamp.", "lampshade.", "lamp."],
    "lampara_pie": ["floor lamp.", "standing lamp.", "lamp."],
    "lampara_mesa": ["table lamp.", "lamp."],
    "mesa_centro": ["coffee table.", "low table.", "table."],
    "mesa_comedor": ["dining table.", "round table.", "table."],
    "mesa_auxiliar": ["side table.", "small table.", "table."],
    "mesita": ["nightstand.", "bedside table.", "small table."],
    "set_mesas": ["coffee table.", "side table.", "table."],
    "manta": ["blanket.", "throw blanket.", "knitted blanket."],
    "funda_nordica": ["bedding.", "duvet.", "duvet cover."],
    "juego_sabanas": ["bed sheets.", "folded sheets.", "bedding."],
    "sofa": ["sofa.", "couch."],
    "puf": ["pouf.", "ottoman.", "stool."],
    "butaca": ["armchair.", "chair."],
    "sillon": ["armchair.", "chair."],
    "silla": ["chair.", "dining chair."],
    "armario": ["wardrobe.", "closet.", "cabinet."],
    "comoda": ["chest of drawers.", "dresser.", "cabinet."],
    "conjunto": ["sofa. armchair. table.", "patio furniture."],
    "pareja": ["armchair.", "chair."],
    "cama": ["bed.", "bed frame."],
    "cabecero": ["headboard.", "rattan headboard.", "wicker headboard."],
}


def prompts_retoque(subtipo: str, prompt_original: str) -> list:
    """El texto original + los alternativos de su familia (sin repetir)."""
    lista = [prompt_original]
    for clave, alternativos in PROMPTS_ALTERNATIVOS.items():
        if subtipo.startswith(clave):
            lista += alternativos
            break
    return list(dict.fromkeys(lista))


# Una caja alternativa solo vale si cae dentro de la caja del texto original:
MAX_FUERA = 0.15     # como mucho un 15 % de la caja nueva puede quedar fuera de la original
MIN_TAMANO = 0.40    # y no puede ser menos del 40 % del tamaño de la original


def area(caja) -> float:
    return max(0.0, caja[2] - caja[0]) * max(0.0, caja[3] - caja[1])


def dentro_de(nueva, referencia) -> bool:
    """True si la caja nueva es básicamente el mismo objeto que la de referencia."""
    inter = [max(nueva[0], referencia[0]), max(nueva[1], referencia[1]),
             min(nueva[2], referencia[2]), min(nueva[3], referencia[3])]
    a_nueva, a_ref = area(nueva), area(referencia)
    if a_nueva == 0 or a_ref == 0:
        return False
    fuera = 1 - area(inter) / a_nueva
    return fuera <= MAX_FUERA and a_nueva >= MIN_TAMANO * a_ref


def procesar_foto(aislador, fila, prompts: list, fondo) -> dict:
    """Detecta (probando cada texto y quedándose con el de más confianza), segmenta y recorta.

    El primer texto es el de referencia. Los demás solo se aceptan si su caja cae
    dentro de la de referencia (así 'bed.' no puede comerse a un cabecero).
    """
    base = {"image_id": fila["image_id"], "product_id": fila["product_id"], "sku": fila["sku"],
            "nombre": fila["nombre"], "subtipo": fila["subtipo"], "url": fila["url"],
            "sort_order": fila["sort_order"], "prompt": prompts[0]}
    try:
        ruta = descargar(fila["url"], IMAGENES / "originales")
        imagen = Image.open(ruta).convert("RGB")
    except Exception as e:  # foto rota o sin red
        return {**base, "estado": f"error_descarga: {e}", "confianza": 0.0, "ruta_recorte": ""}

    ancho, alto = imagen.size
    conjunto = fila["subtipo"] in SUBTIPOS_CONJUNTO
    mejor = None  # (score, prompt, cajas, elegidas)
    referencia = None  # caja del texto original
    for k, prompt in enumerate(prompts):
        cajas = aislador.detectar(imagen, prompt)
        elegidas = elegir_cajas(cajas, conjunto, ancho, alto)
        score = max((c[0] for c in elegidas), default=0.0)
        if k == 0 and elegidas:
            referencia = union_cajas([c[1] for c in elegidas])
        elif k > 0 and elegidas and referencia is not None:
            if not dentro_de(union_cajas([c[1] for c in elegidas]), referencia):
                print(f"    '{prompt}' descartado: su caja se sale de la del texto original")
                continue
        if mejor is None or score > mejor[0]:
            mejor = (score, prompt, cajas, elegidas)
    score, prompt, cajas, elegidas = mejor
    base["prompt"] = prompt

    if elegidas:
        caja = union_cajas([c[1] for c in elegidas])
        score, estado = round(score, 3), "ok"
    else:  # no lo encuentra: usamos la foto entera y lo marcamos para revisar
        caja, score, estado = [0, 0, ancho, alto], 0.0, "sin_deteccion"

    sin_mascara = fila["sku"] in getattr(aislador, "skus_sin_mascara", set())
    if aislador.sam is not None and elegidas and not sin_mascara:
        mascara, metodo = aislador.segmentar(imagen, [c[1] for c in elegidas])
    else:  # sin SAM: todo lo que hay dentro de la caja cuenta como objeto
        mascara = np.zeros((alto, ancho), dtype=bool)
        x0, y0, x1, y1 = (int(v) for v in caja)
        mascara[y0:y1, x0:x1] = True
        metodo = "caja"

    nombre_fichero = Path(ruta).stem
    ruta_recorte = IMAGENES / "recortes" / f"{nombre_fichero}.png"
    recortar(imagen, mascara if metodo == "sam" else None, caja, fondo).save(ruta_recorte)

    # Foto con las cajas dibujadas, para revisar a ojo
    revision = imagen.copy()
    dibujo = ImageDraw.Draw(revision)
    for s, b in cajas[:5]:
        dibujo.rectangle(b, outline=(255, 160, 0), width=2)
    dibujo.rectangle(caja, outline=(255, 0, 0), width=4)
    revision.save(IMAGENES / "revision" / f"{nombre_fichero}.jpg", quality=85)

    return {
        **base,
        "estado": estado,
        "confianza": score,
        "num_detecciones": len(cajas),
        "caja": json.dumps([round(v) for v in caja]),
        "area_objeto_pct": round(100 * mascara.mean(), 1),
        "mascara": metodo,
        "ruta_recorte": str(ruta_recorte.relative_to(DATA_DIR)),
    }


def retocar(aislador, args, fondo):
    """Reprocesa solo las filas de recortes.csv con confianza baja o sin detección."""
    if not args.salida.exists():
        raise SystemExit(f"No existe {args.salida}: lanza antes el script sin --retocar")
    df = pd.read_csv(args.salida, dtype=str, encoding="utf-8-sig").fillna("")
    conf = pd.to_numeric(df["confianza"], errors="coerce").fillna(0.0)
    if args.rehacer:
        # Lista de SKU: se rehacen desde cero y se sobrescriben siempre
        skus = {s.strip() for s in args.rehacer.split(",") if s.strip()}
        pendientes = df[df["sku"].isin(skus)]
        faltan = skus - set(pendientes["sku"])
        if faltan:
            print(f"Aviso: estos SKU no están en {args.salida.name}: {', '.join(sorted(faltan))}")
        print(f"Fotos a rehacer: {len(pendientes)} de {len(df)}")
    else:
        fijadas = df["estado"].isin(["foto_entera", "caja_manual"])  # decididas a mano: no se tocan
        pendientes = df[((conf < args.retocar) | (df["estado"] != "ok")) & ~fijadas]
        print(f"Fotos a retocar (confianza < {args.retocar} o sin detección): {len(pendientes)} de {len(df)}")
    aislador.umbral = args.umbral_retoque  # aceptamos detecciones algo más flojas

    for col in ("retocada", "mascara"):
        if col not in df.columns:
            df[col] = ""
    mejoradas = 0
    for n, (i, fila) in enumerate(pendientes.iterrows(), start=1):
        antes = conf[i]
        # Partimos siempre del texto original del subtipo, no del último que se usó
        prompts = prompts_retoque(fila["subtipo"], prompt_para(fila["subtipo"], fila["nombre"]))
        # Copia de seguridad del recorte actual, por si el retoque no mejora
        copias = []
        if fila["ruta_recorte"]:
            stem = Path(fila["ruta_recorte"]).stem
            for f in (DATA_DIR / fila["ruta_recorte"], IMAGENES / "revision" / f"{stem}.jpg"):
                if f.exists():
                    copias.append((f, f.read_bytes()))
        nueva = procesar_foto(aislador, fila, prompts, fondo)
        if args.rehacer or nueva["confianza"] > antes:
            for col, valor in nueva.items():
                df.at[i, col] = str(valor)
            df.at[i, "retocada"] = "rehecha" if args.rehacer else "si"
            mejoradas += 1
            print(f"[{n}/{len(pendientes)}] {fila['sku']}: {antes} -> {nueva['confianza']} con '{nueva['prompt']}'")
        else:
            # No mejora: dejamos la fila y sus imágenes como estaban
            for f, contenido in copias:
                f.write_bytes(contenido)
            df.at[i, "retocada"] = "no_mejora"
            print(f"[{n}/{len(pendientes)}] {fila['sku']}: sigue en {antes} (marcada para revisar a ojo)")

    df.to_csv(args.salida, index=False, encoding="utf-8-sig")
    print(f"\nActualizadas {mejoradas} de {len(pendientes)}. Guardado {args.salida}")
    print("Revisa a ojo las que siguen bajas en imagenes/revision/ (columna retocada = no_mejora).")


def fijar_a_mano(args, fondo):
    """--foto-entera / --caja: sin modelos, usamos la foto entera o una caja escrita a mano."""
    if not args.salida.exists():
        raise SystemExit(f"No existe {args.salida}: lanza antes el script normal")
    df = pd.read_csv(args.salida, dtype=str, encoding="utf-8-sig").fillna("")
    pedidos = {}  # sku -> caja o None (foto entera)
    for sku in (x.strip() for x in args.foto_entera.split(",")):
        if sku:
            pedidos[sku] = None
    for trozo in args.caja:
        sku, _, numeros = trozo.partition("=")
        caja = [float(v) for v in numeros.split(",")]
        if len(caja) != 4:
            raise SystemExit(f"--caja mal escrita: '{trozo}' (formato SKU=x0,y0,x1,y1)")
        pedidos[sku.strip()] = caja

    for sku, caja in pedidos.items():
        filas = df.index[df["sku"] == sku]
        if len(filas) == 0:
            print(f"Aviso: {sku} no está en {args.salida.name}")
            continue
        for i in filas:
            ruta = descargar(df.at[i, "url"], IMAGENES / "originales")
            imagen = Image.open(ruta).convert("RGB")
            ancho, alto = imagen.size
            estado = "foto_entera" if caja is None else "caja_manual"
            c = [0, 0, ancho, alto] if caja is None else caja
            stem = Path(ruta).stem
            ruta_recorte = IMAGENES / "recortes" / f"{stem}.png"
            recortar(imagen, None, c, fondo, margen=0).save(ruta_recorte)
            revision = imagen.copy()
            ImageDraw.Draw(revision).rectangle(c, outline=(0, 200, 0), width=4)
            revision.save(IMAGENES / "revision" / f"{stem}.jpg", quality=85)
            df.at[i, "estado"] = estado
            df.at[i, "confianza"] = "1.0"
            df.at[i, "caja"] = json.dumps([round(v) for v in c])
            df.at[i, "prompt"] = ""
            df.at[i, "num_detecciones"] = ""
            df.at[i, "area_objeto_pct"] = str(round(100 * area(c) / (ancho * alto), 1))
            df.at[i, "ruta_recorte"] = str(ruta_recorte.relative_to(DATA_DIR))
            if "retocada" in df.columns:
                df.at[i, "retocada"] = "a_mano"
            print(f"{sku}: {estado} {json.dumps([round(v) for v in c])}")

    df.to_csv(args.salida, index=False, encoding="utf-8-sig")
    print(f"Guardado {args.salida}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imagenes", type=Path, default=DATOS_CSV / "product_images.csv")
    p.add_argument("--medidas", type=Path, default=PROCESADO / "medidas.csv")
    p.add_argument("--salida", type=Path, default=PROCESADO / "recortes.csv")
    p.add_argument("--limite", type=int, default=0, help="procesar solo N fotos (para probar)")
    p.add_argument("--solo-principal", action="store_true", help="solo la primera foto de cada producto")
    p.add_argument("--sin-sam", action="store_true", help="no usar SAM: recorte por caja, sin máscara")
    p.add_argument("--umbral", type=float, default=0.30, help="score mínimo de Grounding DINO")
    p.add_argument("--umbral-texto", type=float, default=0.25)
    p.add_argument("--fondo", default="128,128,128", help="color RGB del fondo del recorte")
    p.add_argument("--retocar", type=float, nargs="?", const=0.6, default=None,
                   help="solo reprocesa las filas de recortes.csv con confianza menor que este valor (0.6 por defecto)")
    p.add_argument("--rehacer", default="",
                   help="lista de SKU separados por comas: rehace solo esas filas y las sobrescribe")
    p.add_argument("--foto-entera", default="",
                   help="SKU separados por comas: no se recortan, se usa la foto entera")
    p.add_argument("--caja", action="append", default=[],
                   help="caja escrita a mano: SKU=x0,y0,x1,y1 en píxeles (se puede repetir)")
    p.add_argument("--sin-mascara", default="",
                   help="SKU separados por comas a los que no se aplica SAM (solo la caja)")
    p.add_argument("--umbral-retoque", type=float, default=0.20,
                   help="score mínimo de Grounding DINO al retocar")
    args = p.parse_args()

    fondo = tuple(int(v) for v in args.fondo.split(","))
    for sub in ("originales", "recortes", "revision"):
        (IMAGENES / sub).mkdir(parents=True, exist_ok=True)

    if args.foto_entera or args.caja:
        fijar_a_mano(args, fondo)
        return

    if args.rehacer and args.retocar is None:
        args.retocar = 0.6
    if args.retocar is not None:
        aislador = Aislador(not args.sin_sam, args.umbral, args.umbral_texto)
        aislador.skus_sin_mascara = {x.strip() for x in args.sin_mascara.split(",") if x.strip()}
        retocar(aislador, args, fondo)
        return

    df = cargar_fotos(args.imagenes, args.medidas, args.solo_principal)
    df = df.rename(columns={"id": "image_id"})
    if args.limite:
        df = df.head(args.limite)
    print(f"Fotos a procesar: {len(df)}")

    aislador = Aislador(not args.sin_sam, args.umbral, args.umbral_texto)
    aislador.skus_sin_mascara = {x.strip() for x in args.sin_mascara.split(",") if x.strip()}
    filas = []
    for n, (_, fila) in enumerate(df.iterrows(), start=1):
        prompt = prompt_para(fila["subtipo"], fila["nombre"])
        filas.append(procesar_foto(aislador, fila, [prompt], fondo))
        r = filas[-1]
        print(f"[{n}/{len(df)}] {fila['sku']} '{prompt}' -> {r['estado']} score={r['confianza']}")

    salida = pd.DataFrame(filas)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    salida.to_csv(args.salida, index=False, encoding="utf-8-sig")
    print(f"\nGuardado {args.salida} ({len(salida)} filas)")
    print(salida["estado"].value_counts().to_string())


if __name__ == "__main__":
    main()
