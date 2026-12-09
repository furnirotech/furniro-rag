# Furniro · Asistente de atención al cliente (RAG)

Punto de partida del proyecto del **departamento de I+D de Furniro**: un chatbot de atención al cliente que responde sobre el catálogo y las políticas de la tienda, servido como API para que la tienda del equipo de FullStack (y, en el futuro, otros clientes) lo integre.

Está construido sobre el proyecto final del curso [Claude Code: A Highly Agentic Coding Assistant](https://github.com/https-deeplearning-ai/ragchatbot-codebase) de DeepLearning.AI, adaptado a Furniro.

El enunciado del proyecto está en [`ENUNCIADO.ipynb`](ENUNCIADO.ipynb).

## Qué hace ya

- Indexa en **ChromaDB** los 80 productos del seed de FullStack y las políticas de `data/politicas/`.
- **Embeddings con la API de Gemini** (`gemini-embedding-001`, multilingüe): no ocupan memoria en el servidor, así que la API cabe en las instancias de 512 MB de Render. Los modelos locales (sentence-transformers) quedan como opción para experimentos.
- Un **agente con herramientas**: el modelo decide cuándo llamar a `search_products` (con filtro por categoría) y a `search_policies`, hasta 2 rondas por pregunta.
- **Cualquier proveedor compatible con la API de OpenAI**: Gemini por defecto (capa gratuita), y Claude, Hugging Face, Ollama, Groq... cambiando solo el `.env`.
- **API** con FastAPI: `POST /api/query`, protegida con API key opcional (`X-API-Key`) y CORS configurable.
- **Demo web** en `http://localhost:8000` y documentación de la API en `/docs`.
- **Evaluación del retrieval** (`eval/eval_retrieval.py`): hit@K y MRR sobre un set de preguntas.
- **Tests** con pytest que no gastan cuota: el modelo y los embeddings se simulan.

## Qué responde mal todavía (y es vuestro trabajo)

Arrancadlo y preguntad "¿cabe en un hueco de 2 metros?", "¿de qué material es?" o "¿puedo devolverlo?". No lo sabe, porque **los datos no existen**: las descripciones tienen unas 7 palabras, no hay medidas ni materiales y solo hay una política de ejemplo. Lo que mejoréis a partir de aquí, medidlo con la evaluación.

Buscad `TODO (students)` en el código para ver los puntos de extensión.

## Puesta en marcha

Requisitos: Python 3.12.10 (uv la instala sola si no la tenéis) y [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # instala dependencias
cp .env.example .env         # y pon tu API key de Gemini en LLM_API_KEY y EMBEDDING_API_KEY (https://aistudio.google.com)
./run.sh                     # o: cd backend && uv run uvicorn app:app --reload --port 8000
```

En Windows sin Git Bash: `cd backend` y `uv run uvicorn app:app --reload --port 8000`.

La primera vez indexa el catálogo (unas pocas llamadas a la API de embeddings). Cada uno con **su propio proyecto y API key de Gemini**: los límites de la capa gratuita son por proyecto, no por clave, y los comparten el modelo de lenguaje y los embeddings.

## Comandos

```bash
uv run python backend/ingest.py          # reconstruye el índice (tras cambiar datos, embeddings o chunking)
uv run python eval/eval_retrieval.py     # evalúa el retrieval con K = 1, 3, 5
uv sync --group dev && uv run pytest     # tests
./scripts/format.sh                      # isort + black + flake8 + mypy
```

## Estructura

```text
backend/
  app.py              API FastAPI (/api/query, /api/catalog, /health) + demo web
  rag_system.py       orquestador: índice, herramientas, modelo, sesiones
  ai_generator.py     llamadas al modelo (API compatible con OpenAI) y bucle de herramientas
  embeddings.py       embeddings: API de Gemini (por defecto) o modelo local
  search_tools.py     herramientas: search_products, search_policies
  vector_store.py     ChromaDB: colecciones products y policies
  catalog.py          carga del seed.sql de FullStack y de las políticas en markdown
  models.py           Product, PolicyChunk (aquí se decide qué texto se convierte en embedding)
  security.py         API key
  config.py           configuración (todo se lee del .env)
  ingest.py           reconstruir el índice
  tests/
data/
  seed.sql            copia del seed de FullStack (80 productos, 6 categorías)
  politicas/          políticas y FAQs en markdown (una de ejemplo)
eval/
  preguntas_eval.json set de evaluación (7 ejemplos: ampliadlo)
  eval_retrieval.py   hit@K y MRR; guarda el detalle en eval/resultados/
frontend/             demo web
```

## Integración con la tienda (FullStack)

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <API_KEY del .env>" \
  -d '{"query": "¿Tenéis sofás de lino?", "session_id": null}'
```

Respuesta: `{"answer": "...", "sources": ["Sofá Asgaard (FUR-SOF-011)", ...], "session_id": "..."}`. Para seguir la conversación, se reenvía el `session_id`. Antes de dársela a FullStack, poned una `API_KEY` y sus URLs en `CORS_ORIGINS`.

## Cambiar de modelo

Solo el `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`); en `.env.example` hay ejemplos para Gemini, Claude, Hugging Face y Ollama. Comparar modelos con el mismo set de evaluación es uno de los experimentos del proyecto.

Los embeddings se cambian igual (`EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`). Para probar modelos locales como `paraphrase-multilingual-MiniLM-L12-v2` o EmbeddingGemma: `uv sync --extra local-embeddings` y `EMBEDDING_PROVIDER=sentence-transformers`. Al cambiar de modelo, el índice se reconstruye solo. Los modelos locales necesitan PyTorch y no caben en Render free ni Starter: son para experimentar en vuestro equipo.

Con Gemini 3 o posterior hay un detalle: en cada llamada a herramienta devuelve una "firma de razonamiento" (`thought_signature`) que hay que reenviarle tal cual, o responde con error 400. `ai_generator.py` ya lo hace; si lo reescribís, no lo perdáis.

## Datos

Ver [`data/README.md`](data/README.md): qué trae el catálogo, qué le falta y la API pública de FullStack.
