#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Name: enriquecimiento_openclip.py

Description: Script para enriquecimiento basado en imágenes usando OpenClip

Author:
Date: 10 dic 2026

Version: 1.0.
"""
#Cargamos librerias
import io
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
REFERENCIA_PATH = PROJECT_ROOT / "referencias" / "referencias_colores.csv"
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

# 3. Extraer el vector de la imagen una sola vez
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

# 4. Función principal: devuelve solo la 'description' ganadora y su confianza
def obtener_mejor_descripcion(img_features, lista_descripciones, text_features):
    with torch.no_grad():
        similitud = (100.0 * img_features @ text_features.T).softmax(dim=-1)[0]
    
    idx_ganador = similitud.argmax().item()
    descripcion_ganadora = lista_descripciones[idx_ganador]
    confianza = round(similitud[idx_ganador].item(), 4)
    
    return descripcion_ganadora, confianza

# Porgrama principal
def main():
    #Lear tablas
    csv_referencia = pd.read_csv(REFERENCIA_PATH)
    csv_links = pd.read_csv(LINKS_PATH)

    recortes = pd.read_csv(RECORTES_PATH)
    recorte_por_sku = dict(zip(recortes["sku"], recortes["ruta_recorte"]))
    productos = pd.read_csv(PROJECT_ROOT / "datos_csv" / "products.csv")
    sku_por_id = dict(zip(productos["id"], productos["sku"]))

    #Conseguir lista de descripciones
    descriptions_list = csv_referencia["description"].astype(str).tolist()
    #Codificamos a vectores
    vect_descriptions = codificar_descripciones(descriptions_list)

    #Procesamos imagenes princiaples iterando el CSV LINKS
    csv_links_main_image = csv_links[csv_links["sort_order"] == 0]
    resultados = []
    for col, fila in csv_links_main_image.iterrows():
        id_producto = fila["product_id"]
        sku = sku_por_id.get(id_producto)
        ruta = recorte_por_sku.get(sku)
        if ruta and (PROJECT_ROOT / ruta).exists():
            url_imagen = str(PROJECT_ROOT / ruta)   # recorte local
        else:
            url_imagen = fila["url"]                # si no hay recorte, la foto original

        print(sku, "->", "recorte" if url_imagen != fila["url"] else "URL")

        #Vectorizamos imagen
        try:
            vec_foto = codificar_imagen(url_imagen)
            prediccion, confianza = obtener_mejor_descripcion(vec_foto, descriptions_list, vect_descriptions)
        
            resultados.append({
                "id": id_producto,
                "url":url_imagen,
                "prediccion": prediccion,
                "confianza": confianza,

            })
        except Exception as e:
            print(f"Error procesando ID {id_producto}: {e}")
            resultados.append({
                "id": id_producto,
                "url":url_imagen,
                "prediccion": None,
                "confianza": 0.0
                })

    # 3. Convertimos la lista de resultados a DataFrame y guardamos
    df_resultados = pd.DataFrame(resultados)

    df_final = pd.merge(
    df_resultados, 
    csv_referencia,
    left_on="prediccion", 
    right_on="description", 
    how="left")

    df_final.to_csv(PROJECT_ROOT / "procesado" / "resultados_colores_recorte.csv", index=False)

if __name__ == "__main__":
    main()