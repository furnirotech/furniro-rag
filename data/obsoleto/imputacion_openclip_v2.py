#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Name: imputacion_openclip.py

Description: Script para enriquecimiento basado en imágenes usando OpenClip.

Author:
Date: 10 dic 2026

Version: 1.2.
"""
#Cargamos librerias
import io
import re
import pandas as pd
import torch
import urllib.request
from pathlib import Path
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# 1. Cargar modelo open source (licencia MIT) en local una sola vez
MODEL_ID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
MODEL = CLIPModel.from_pretrained(MODEL_ID).eval()
PROCESSOR = CLIPProcessor.from_pretrained(MODEL_ID)


# 2. Definir rutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LINKS_PATH = PROJECT_ROOT / "datos_csv" / "product_images.csv"
PRODUCTS_PATH = PROJECT_ROOT / "datos_csv" / "products.csv"
REFERENCIA_OBJETO_PATH = PROJECT_ROOT / "referencias" / "referencias_objeto_english.csv"
REFERENCIA_COLORES_PATH = PROJECT_ROOT / "referencias" / "referencias_colores.csv"
REFERENCIA_MATERIALES_PATH = PROJECT_ROOT / "referencias" / "referencias_materiales.csv"
OUT_PATH = PROJECT_ROOT / "procesado"
OUT_PATH.mkdir(parents=True, exist_ok=True)
RECORTES_PATH = PROJECT_ROOT / "procesado" / "recortes.csv"

# Funciones
def codificar_descripciones(lista_descripciones):
    inputs = PROCESSOR(text=lista_descripciones, return_tensors="pt", padding=True)
    with torch.no_grad():
        salida = MODEL.get_text_features(**inputs)
        # Extraemos el tensor si viene envuelto en BaseModelOutputWithPooling
        text_features = salida.pooler_output if hasattr(salida, "pooler_output") else salida
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features

def codificar_imagen(origen: str) -> torch.Tensor:
    if origen.startswith(("http://", "https://")):
        # Descarga la imagen directamente en memoria sin guardarla en disco
        req = urllib.request.Request(origen, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as respuesta:
            datos = respuesta.read()
        imagen = Image.open(io.BytesIO(datos)).convert("RGB")
    else:
        # Carga desde ruta local en disco
        imagen = Image.open(origen).convert("RGB")

    # Extrae y normaliza el embedding visual usando las constantes globales
    inputs = PROCESSOR(images=imagen, return_tensors="pt")
    with torch.no_grad():
        salida = MODEL.get_image_features(**inputs)
        # Extraemos el tensor si viene envuelto en BaseModelOutputWithPooling
        img_features = salida.pooler_output if hasattr(salida, "pooler_output") else salida
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        
    return img_features

def obtener_mejor_descripcion(img_features, lista_descripciones, text_features):
    with torch.no_grad():
        similitud = (100.0 * img_features @ text_features.T).softmax(dim=-1)[0]
    
    idx_ganador = similitud.argmax().item()
    descripcion_ganadora = lista_descripciones[idx_ganador]
    confianza = round(similitud[idx_ganador].item(), 4)
    
    return descripcion_ganadora, confianza

def clasificacion(links_processed_df, reference_df, outfile_name, object_ends=True):
    ## Conseguir lista descripciones raw
    descriptions_list_raw = reference_df["description"].astype(str).tolist()
    #Inicializar resultados
    resultados = []
    cache_vectores = {}
    for col, fila in links_processed_df.iterrows():
        id_producto = fila["product_id"]
        url_imagen = fila["url"]
        object_english = fila["object_english"]
        objeto_spanish = fila["objeto"]

        # 1. Construimos la lista exacta de textos que verá el modelo
        if object_ends:
            descriptions_list = [f"{item} {object_english}" for item in descriptions_list_raw]
        else:
            descriptions_list = [f"a {object_english} {item}" for item in descriptions_list_raw]

        # 2. Usamos caché de vectores por tipo de objeto
        if object_english not in cache_vectores:
            cache_vectores[object_english] = codificar_descripciones(descriptions_list)
            
        vect_descriptions = cache_vectores[object_english]

        #Vectorizamos imagen
        try:
            vec_foto = codificar_imagen(url_imagen)
            prediccion, confianza = obtener_mejor_descripcion(vec_foto, descriptions_list, vect_descriptions)

            # Recuperamos la posición para saber cuál era su texto original en el CSV
            idx = descriptions_list.index(prediccion)
            valor_objeto = reference_df.iloc[idx, 1]
            
            resultados.append({
                    "id": id_producto,
                    "url":url_imagen,
                    "prediccion": prediccion,
                    "valor": valor_objeto,
                    "confianza": confianza,
                    "object_english": object_english,
                    "objeto_spanish": objeto_spanish,
                })
        except Exception as e:
            print(f"Error procesando ID {id_producto}: {e}")
            resultados.append({
                    "id": id_producto,
                    "url":url_imagen,
                    "prediccion": None,
                    "valor": None,
                    "confianza": 0.0,
                    "object_english": object_english,
                    "objeto_spanish": objeto_spanish,
                    })
    
    # 3. Convertimos la lista de resultados a DataFrame y guardamos
    df_resultados = pd.DataFrame(resultados)    
    df_resultados.to_csv(OUT_PATH/ outfile_name, index=False)

# Programa principal
def main():
    #1. Leer tablas
    referencia_objetos = pd.read_csv(REFERENCIA_OBJETO_PATH)
    products = pd.read_csv(PRODUCTS_PATH)
    links = pd.read_csv(LINKS_PATH)
    referencia_colores = pd.read_csv(REFERENCIA_COLORES_PATH)
    referencia_materiales = pd.read_csv(REFERENCIA_MATERIALES_PATH)

    #2. Definir lista de links enriquecida (nombres en inglés)
    ##Creamos el patrón regex con los objetos
    #patron = "(" + "|".join(referencia_objetos["objeto"]) + ")"
    patron = r"^(" + "|".join(map(re.escape, referencia_objetos["objeto"].dropna())) + r")\s"
    ##Extraemos el tipo de objeto en 'products' a partir de la columna name
    products["objeto"] = products["name"].str.extract(patron, flags=re.IGNORECASE, expand=False)
    ##Cruzamos 'products' con 'referencia_objetos' para obtener la columna 'object_english' en inglés
    products_merged = pd.merge(products[["id", "objeto"]], referencia_objetos, on="objeto", how="left")
    ##Pegamos 'object_english' directamente en 'links' usando 'product_id'
    links_merged = pd.merge(links, products_merged[["id", "object_english", "objeto"]], left_on="product_id", right_on="id", how="left")
    # Evitamos 'nan' si algún producto no hizo match con el regex
    links_merged["object_english"] = links_merged["object_english"].fillna("object")
    links_merged["objeto"] = links_merged["objeto"].fillna("Objeto Desconocido")


    #3. Filtramos para quedarnos con las imágenes principales
    csv_links_main_image = links_merged[links_merged["sort_order"] == 0]

    recortes = pd.read_csv(RECORTES_PATH)
    sku_por_id = dict(zip(products["id"], products["sku"]))
    recorte_por_sku = dict(zip(recortes["sku"], recortes["ruta_recorte"]))
    def a_recorte(fila):
        ruta = recorte_por_sku.get(sku_por_id.get(fila["product_id"]))
        if ruta and (PROJECT_ROOT / ruta).exists():
            return str(PROJECT_ROOT / ruta)
        return fila["url"]

    csv_links_main_image = csv_links_main_image.copy()
    csv_links_main_image["url"] = csv_links_main_image.apply(a_recorte, axis=1)
    print("Usando recorte:", (~csv_links_main_image["url"].str.startswith("http")).sum(), "de", len(csv_links_main_image))

    #4. Clasificamos colores
    clasificacion(csv_links_main_image, referencia_colores, "imputacion_colores_v3_recorte.csv", object_ends=True)
    #5. Clasificacion materiales
    clasificacion(csv_links_main_image, referencia_materiales, "imputacion_materiales_v3_recorte.csv", object_ends=False)

if __name__ == "__main__":
    main()