# data/

| Fichero | Qué es |
|---|---|
| `seed.sql` | Copia del seed del equipo de FullStack ([`furniro-bootcamp-fullstack/database/seed.sql`](https://github.com/migueldonaire/furniro-bootcamp-fullstack/tree/main/database), licencia MIT). De aquí salen los 80 productos y sus 6 categorías. |
| `politicas/` | Políticas y preguntas frecuentes de la tienda, en markdown. Cada `## ` es una sección y se indexa como un fragmento. |
| `datos_csv/` | Las tablas del seed en CSV (`products`, `categories`, `product_images`), generadas por `get_tables.py`. |
| `scripts/` | Los scripts del pipeline de enriquecimiento (ver abajo). |
| `procesado/` | Salidas del pipeline. La tabla final es **`procesado/data_final.csv`**. |
| `referencias/` | Medidas, peso y reglas de cada subtipo de producto (`referencias_subtipo.csv`, `reglas_subtipo.csv`). |
| `imagenes/` | Fotos originales descargadas y recortes del producto (`recortes/`). |
| `obsoleto/` | Experimentos superados (k-means, OpenCLIP v1/v2). Se guardan para la memoria, no se usan. |

## El catálogo

- 80 productos (74 a la venta y 6 descatalogados) en 6 categorías.
- Cada producto tiene nombre, una descripción corta (unas 7 palabras), SKU, precio **sin IVA**, IVA, stock y estado.
- **El seed no trae medidas, materiales, colores, peso ni montaje.** Los añade el pipeline de enriquecimiento (ver abajo) en `procesado/data_final.csv`.
- Las fotos están en el repo de FullStack (`database/images/`) y sus URLs en la tabla `product_images` del seed.
- El seed es una **foto fija**. Si FullStack cambia el catálogo, vuelve a copiarlo o, mejor, lee el catálogo de su API.

## La API de FullStack (pública)

| Endpoint | Devuelve |
|---|---|
| `GET /api/v1/products?page=1` | Productos a la venta, de 16 en 16: `id`, nombre, descripción, precio, stock, imagen principal. Sin SKU ni categoría. |
| `GET /api/v1/products/:id` | Detalle de un producto a la venta: incluye `sku` y categoría. |
| `GET /api/v1/categories` | Las categorías. |

Pedid las URLs de staging y producción al equipo de FullStack. Comprobad la forma exacta de las respuestas en su Swagger antes de programar contra ella.

## Las políticas

`pedidos-y-envios.md` es un ejemplo escrito a partir de cómo funciona de verdad la tienda (envío fijo de 8 €, IVA, estados de un pedido). Las demás las escribís vosotros: devoluciones, garantía, plazos de entrega, montaje, cuidado de materiales, pagos... Que no contradigan lo que muestra la tienda.

## Pipeline de enriquecimiento del catálogo

Un solo comando rehace todo el enriquecimiento y deja la tabla final para el equipo de Asistente en `data/procesado/data_final.csv`.

```bash
cd data
uv run python scripts/pipeline.py            # lanza lo que falte
uv run python scripts/pipeline.py --listar   # qué pasos están hechos y cuáles faltan
```

### Qué hace, paso a paso

| # | Paso | Script | Lee | Escribe |
|---|------|--------|-----|---------|
| 1 | tablas | `get_tables.py` | `seed.sql` | `datos_csv/products.csv`, `categories.csv`, `product_images.csv` |
| 2 | fase1 | `fase1_descripcion.py` | `datos_csv/` | `procesado/fase1.csv` (medidas, plazas, materiales y colores que dice el texto) |
| 3 | subtipos | `medidas.py --entrada fase1.csv` | `fase1.csv` | `procesado/subtipos.csv` (solo para el subtipo que necesita el recorte) |
| 4 | recortes | `aislar_objeto.py` | fotos + `subtipo` | `procesado/recortes.csv`, `imagenes/recortes/*.png` |
| 5 | materiales | `material_clip_probe.py` (CLIP ViT-L-14) | recortes + `fase1.csv` | `procesado/materiales_probe.csv` |
| 6 | rev_materiales | `revision_materiales.py` | `materiales_probe.csv` | `procesado/correcciones_manuales.csv` (**revisión a mano**) |
| 7 | colores | `color_clip_probe.py` (CLIP ViT-L-14) | recortes + `fase1.csv` + material | `procesado/colores_probe.csv` |
| 8 | rev_colores | `revision_colores.py` | `colores_probe.csv` | `procesado/correcciones_manuales.csv` (**revisión a mano**) |
| 9 | juntar | `juntar_enriquecido.py` | fase1 + CLIP + correcciones | `procesado/fase1_fase2_enriquecida.csv` |
| 10 | medidas | `medidas.py` | `fase1_fase2_enriquecida.csv` | **`procesado/data_final.csv`** (tabla final) + comprobaciones |

Prioridad de cada valor: **corrección a mano > lo que dice la descripción (fase 1) > CLIP** (solo si su probabilidad ≥ 0.5). La columna `fuente` dice de dónde sale cada valor.

### Cómo se comporta al relanzarlo

- **fase1 y subtipos**: solo se rehacen si cambió su script o sus datos de entrada (como `make`). Antes de rehacer `fase1.csv` se guarda una copia en `fase1_antes.csv`.
- **juntar y medidas**: se rehacen siempre, tardan segundos.
- **Pasos pesados** (tablas, recortes, materiales, colores): se saltan si su salida ya existe. Para rehacer uno: `--forzar colores` (o varios separados por comas).
- **Recortes**: no se rehacen nunca solos, porque `recortes.csv` guarda los arreglos a mano por SKU (`--caja`, `--foto-entera`, `--rehacer`). Con `--forzar recortes` se guarda una copia en `recortes_antes.csv`, pero esos arreglos hay que repetirlos.
- **Correcciones a mano**: viven en `procesado/correcciones_manuales.csv` y nunca se borran. Una vez hecha una revisión, el pipeline no la vuelve a pedir.

### Las dos paradas para revisar a mano

El pipeline se para, imprime las instrucciones y, al volver a lanzarlo, sigue desde ahí.

1. **Materiales**: abre `procesado/revision_materiales.html` para ver las fotos, rellena la columna `valor` de `procesado/revision_materiales.csv` (`1`, `2`, un material o vacío) y relanza.
2. **Colores**: abre `procesado/revision_colores.html`, cambia los desplegables que estén mal, pulsa **Descargar CSV** y relanza. El pipeline encuentra el CSV en Descargas.

**Arreglos a mano de la fase 1** (plazas, forma_sofa, medidas...): no edites `procesado/fase1.csv`, porque `fase1_descripcion.py` lo regenera y se pierden. Añade una fila a `procesado/correcciones_fase1.csv`:

```csv
sku,variable,valor,origen,motivo
FUR-SOF-030,plazas,2,revisado_foto,"2 cojines de asiento, proporción corta"
```

El pipeline la vuelve a poner en `fase1.csv` justo después del paso 2, y en `fuente` añade `plazas:revisado_foto`.

Para fijar un color o material suelto sin revisar nada: `uv run python scripts/juntar_enriquecido.py --poner FUR-SIL-001 materiales.cuerpo "Plástico"` y después `uv run python scripts/pipeline.py --desde juntar`.

### Opciones

| Opción | Para qué |
|--------|----------|
| `--listar` | ver el estado de cada paso |
| `--desde PASO` / `--hasta PASO` | lanzar solo un tramo (p. ej. `--desde juntar`) |
| `--forzar PASO,PASO` | rehacer pasos aunque su salida exista |
| `--revisado materiales` | aplicar la revisión aunque no hayas tocado ninguna fila |
| `--modelo NOMBRE` | otro modelo de CLIP (por defecto `laion/CLIP-ViT-L-14-laion2B-s32B-b82K`) |

### Requisitos

`uv sync` y `uv add scikit-learn` (una vez). `medidas.py` necesita `data/referencias/referencias_subtipo.csv`. La primera ejecución descarga Grounding DINO, SAM y CLIP de Hugging Face (varios GB) y tarda bastante; las siguientes reutilizan la caché de imágenes y de embeddings (`procesado/emb_*.npz`).
