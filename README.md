# Furni · Asistente de atención al cliente de Furniro (RAG)

**Furni** es el chatbot de atención al cliente de **Furniro**, una tienda online de muebles. Responde sobre el catálogo (medidas, materiales, colores, peso, precio y stock) y sobre las políticas de la tienda (envíos, devoluciones, garantía, pagos…). Cuando no puede resolver algo, deriva al cliente a una persona.

Lo ha desarrollado **Furnirotech**, el departamento de I+D de Furniro formado por el grupo de Data Science del bootcamp. Se sirve como **API** para que la tienda del equipo de FullStack, y en el futuro otras tiendas, lo integre en su web.

El enunciado del proyecto está en [`ENUNCIADO.ipynb`](ENUNCIADO.ipynb).

## Resultados

Comparamos el chatbot inicial (**V0**) con la versión entregada (**V3**) usando las mismas 80 preguntas de cliente, repartidas en 8 temas.

| Métrica | V0 · Inicial | V3 · Final |
|---|---:|---:|
| Respuestas con texto | 61/80 | **69/80** |
| Respuestas vacías | 19 | **10** |
| Adecuadas según el juez (muestra de 16) | 7/16 | **9/16** |
| Latencia mediana | 2,28 s | 2,35 s |

- **Devoluciones, cancelaciones y cambios:** de 4/10 a 10/10 respuestas.
- **Garantía, incidencias y atención al cliente:** de 5/10 a 10/10 respuestas.
- **Políticas indexadas:** el índice pasó de 4 a 38 fragmentos.
- **Catálogo:** los 80 productos tienen ahora medidas, peso, materiales y colores. El catálogo original no traía ninguno de esos datos.

Detalle por tema y respuestas pregunta a pregunta en [`eval/benchmark_cliente/RESULTADOS.md`](eval/benchmark_cliente/RESULTADOS.md).

## Cómo funciona

```mermaid
flowchart LR
    C[Cliente en la web] -->|pregunta| API[API FastAPI<br/>POST /api/query]
    API --> LLM[LLM con herramientas]
    LLM -->|search_products| P[(ChromaDB<br/>80 productos)]
    LLM -->|search_policies| PO[(ChromaDB<br/>políticas)]
    P -.precio y stock en vivo.-> FS[API de FullStack]
    LLM -->|respuesta + fuentes| API --> C
```

1. **Recuperación:** el modelo decide qué herramienta usar. Busca productos (con filtros de precio, medidas, peso, material, color y stock) o secciones de políticas en ChromaDB.
2. **Aumento:** lo recuperado se añade al prompt junto a la pregunta y al historial de la conversación.
3. **Generación:** el modelo redacta la respuesta y la API devuelve también las fuentes usadas.

### Qué sabe hacer

- **Búsqueda con filtros reales:** precio con IVA, largo, ancho, alto, peso, material, color, solo en stock y orden por precio.
- **Precio y stock en vivo** desde la API de FullStack. Si no responde, usa el catálogo del seed.
- **Productos descatalogados:** avisa de que ya no se venden y propone hasta 3 alternativas disponibles.
- **Memoria de la conversación:** recuerda las últimas 6 preguntas y entiende respuestas como «sí», «ese» o «el más barato».
- **Descarta resultados poco relacionados** con un umbral de distancia (`MAX_DISTANCE`, 0,35 por defecto).
- **Prompt protegido** frente a instrucciones inyectadas. Lo que no puede resolver lo deriva al equipo de atención al cliente.
- **Funciona con cualquier proveedor compatible con la API de OpenAI** (Gemini por defecto; también Claude, OpenRouter, Hugging Face, Groq, Ollama…), cambiando solo el `.env`.

## Puesta en marcha

Requisitos: [uv](https://docs.astral.sh/uv/) y Python 3.12, que uv instala solo si no lo tienes.

```bash
uv sync                      # instala dependencias
cp .env.example .env         # pon tu API key de Gemini en LLM_API_KEY y EMBEDDING_API_KEY
PORT=8000 ./run.sh           # o: cd backend && uv run uvicorn app:app --reload --port 8000
```

- **Chat de Furni:** http://localhost:8000
- **Documentación de la API (Swagger):** http://localhost:8000/docs

La primera vez se indexan el catálogo y las políticas, con unas pocas llamadas a la API de embeddings. Cada persona necesita **su propio proyecto y API key de Gemini** ([AI Studio](https://aistudio.google.com)): los límites de la capa gratuita son por proyecto y los comparten el modelo y los embeddings.

En Windows sin Git Bash: `cd backend` y `uv run uvicorn app:app --reload --port 8000`.

## Comandos

```bash
uv run python backend/ingest.py            # reconstruye el índice (tras cambiar datos, embeddings o chunking)
uv run python eval/eval_retrieval.py       # evalúa la búsqueda (hit@K, MRR) y las respuestas
uv run python eval/eval_judge.py           # revisa las respuestas con un juez LLM
uv run python eval/finalizar_benchmark.py  # benchmark final V0 frente a V3 (ver eval/README.md)
uv sync --group dev && uv run pytest       # tests (sin red ni API key: modelo y embeddings simulados)
./scripts/format.sh                        # isort, black, flake8 y mypy
```

## Usar la API desde la tienda

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <API_KEY del .env>" \
  -d '{"query": "¿Tenéis sofás de lino?", "session_id": null}'
```

Respuesta:

```json
{"answer": "...", "sources": ["Sofá Asgaard (FUR-SOF-011)", "..."], "session_id": "..."}
```

Para seguir la conversación, se reenvía el `session_id`.

| Endpoint | Para qué |
|---|---|
| `POST /api/query` | Pregunta al asistente. Pide `X-API-Key` si `API_KEY` está configurada. |
| `POST /api/clear-session` | Borra el historial de una conversación. |
| `GET /api/catalog` | Productos, fragmentos de políticas y categorías indexados. |
| `GET /health` | Comprobación de salud para el despliegue. |

**Límite de peticiones:** 10 por minuto por clave o IP (`RATE_LIMIT_MAX`, `RATE_LIMIT_WINDOW`). Al superarlo, la API responde 429.

**Antes de publicar:**

- Define una `API_KEY`.
- Pon las URLs de la tienda en `CORS_ORIGINS`.
- El chat de `frontend/` no envía la cabecera `X-API-Key`. Si activas la clave, tendrá que añadirla quien lo integre.

### El chat de Furni

`frontend/` es el widget del chat, con la estética de la tienda: letra Poppins y colores dorado y beige. Está pensado para ir dentro del recuadro del asistente en la web de Furniro, de unos 475 × 665 px.

- **Al abrirse:** muestra a Furni, un saludo y preguntas frecuentes en las que se puede hacer clic.
- **Respuestas:** salen en Markdown, saneado con DOMPurify, y con las fuentes plegadas debajo.

## Configuración

Todo se lee del `.env`; los ejemplos están en [`.env.example`](.env.example).

| Variable | Por defecto | Para qué |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Gemini (`gemini-3.8-flash`) | Modelo de lenguaje (cualquier API compatible con OpenAI). |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY` | `gemini`, `gemini-embedding-001` | Embeddings. Si cambian, el índice se reconstruye solo. |
| `MAX_TOOL_ROUNDS` | 2 | Rondas de herramientas por pregunta. |
| `MAX_PRODUCT_RESULTS` | 5 | Productos que devuelve una búsqueda. |
| `MAX_DISTANCE` | 0,35 | Distancia máxima para considerar un resultado relacionado. |
| `MAX_HISTORY` | 6 | Pares pregunta-respuesta que se recuerdan. |
| `FULLSTACK_API_URL` | vacío | API de FullStack para precio y stock en vivo. Si está vacía, se usa el seed. |
| `API_KEY` | vacío | Clave de la API. Si está vacía, `/api/query` queda abierta. |
| `CORS_ORIGINS` | `*` | Orígenes permitidos, separados por comas. |

**Gemini 3 o posterior:** en cada llamada a herramienta, Gemini devuelve una firma de razonamiento (`thought_signature`) que hay que reenviarle tal cual, o responde con un error 400. `ai_generator.py` ya lo hace.

## Datos

El seed de FullStack trae 80 productos (74 a la venta y 6 descatalogados) con descripciones de unas 7 palabras, **sin medidas, materiales, colores ni peso**. El grupo de Datos los ha añadido con un pipeline que se lanza con un solo comando:

```bash
cd data
uv run python scripts/pipeline.py            # lanza lo que falte
uv run python scripts/pipeline.py --listar   # estado de cada paso
```

| Paso | Cómo |
|---|---|
| Lo que dice la descripción | Reglas sobre el texto (`fase1_descripcion.py`). |
| Aislar el mueble en la foto | Grounding DINO + SAM (`aislar_objeto.py`). |
| Materiales y colores | CLIP ViT-L-14 sobre el recorte, con **revisión a mano** de los casos dudosos. |
| Medidas y peso | Referencias realistas por tipo de mueble y material (`medidas.py`, `referencias/referencias_subtipo.csv`). |

Prioridad de cada dato: **corrección a mano › descripción › CLIP** (solo si su probabilidad es ≥ 0,5). La columna `fuente` indica de dónde sale cada valor. La tabla final, que usa el asistente, es [`data/procesado/data_final.csv`](data/procesado/data_final.csv).

Las políticas están en [`data/politicas/`](data/politicas/): 6 documentos en Markdown, cada sección `##` es un fragmento.

Más detalle en [`data/README.md`](data/README.md). El diario de trabajo del grupo está en [`data/BITACORA.md`](data/BITACORA.md).

## Evaluación

- **Benchmark final** ([`eval/README.md`](eval/README.md)): 80 preguntas de cliente en 8 temas. Mide V0 frente a V3 con respuestas con texto, respuestas vacías, errores, latencia y el veredicto de un juez LLM sobre una muestra de 16 casos.
- **Evaluación de la búsqueda** (`eval/eval_retrieval.py`): 50 preguntas (30 de productos y 20 de políticas). Mide hit@K, MRR y reglas de texto sobre las respuestas.
- **Juez LLM** (`eval/eval_judge.py`): revisa las respuestas guardadas y compara su veredicto con las reglas automáticas.

## Estructura

```text
backend/
  app.py               API FastAPI, límite de peticiones y servidor del chat
  rag_system.py        orquestador: índice, herramientas, modelo y sesiones
  ai_generator.py      cliente compatible con OpenAI y bucle de herramientas
  search_tools.py      search_products (con filtros) y search_policies
  vector_store.py      ChromaDB: colecciones products y policies
  embeddings.py        embeddings por API (Gemini) o modelo local
  catalog.py           carga del seed, de las políticas y del catálogo enriquecido
  fullstack_client.py  precio y stock en vivo desde la API de FullStack
  models.py            Product y PolicyChunk (qué texto se convierte en embedding)
  session_manager.py   historial de cada conversación
  security.py          API key
  rate_limits.py       límite de peticiones
  config.py            configuración (todo se lee del .env)
  ingest.py            reconstruir el índice
  tests/               tests con pytest, sin red
data/
  seed.sql             seed de FullStack (80 productos, 6 categorías)
  politicas/           políticas de la tienda en Markdown
  scripts/             pipeline de enriquecimiento (pipeline.py lo lanza entero)
  procesado/           salidas del pipeline; data_final.csv es la tabla final
  referencias/         medidas, peso y reglas por tipo de mueble
  obsoleto/            experimentos superados (k-means, OpenCLIP)
eval/
  preguntas_eval.json  50 preguntas de evaluación de la búsqueda
  benchmark_cliente/   resultados finales V0 frente a V3
frontend/              chat de Furni (HTML, CSS y JS)
```

## Despliegue

Pensado para Render (instancias de 512 MB):

- Los embeddings se calculan por API, así que no ocupan memoria en el servidor.
- `run.sh` arranca en el puerto de la variable `PORT`, que Render define automáticamente.
- Al arrancar, si el índice está vacío, se construye solo.

## Limitaciones conocidas

- **Medidas y pesos estimados:** la mayoría salen de referencias por tipo de mueble, no del fabricante.
- **Dependencias pesadas:** PyTorch, transformers y otras librerías del pipeline de datos están en las dependencias principales. Para un despliegue de 512 MB conviene moverlas a un grupo opcional.
- **Estado en memoria:** las sesiones y el límite de peticiones se pierden al reiniciar y no se comparten entre instancias.
- **Plan gratuito de Render:** el servicio se duerme tras unos minutos sin uso, así que la primera respuesta es lenta.

## Créditos

- **Base del proyecto:** proyecto final del curso [Claude Code: A Highly Agentic Coding Assistant](https://github.com/https-deeplearning-ai/ragchatbot-codebase) de DeepLearning.AI, adaptado a Furniro.
- **Catálogo:** seed del repositorio [furniro-bootcamp-fullstack](https://github.com/migueldonaire/furniro-bootcamp-fullstack) (licencia MIT).
