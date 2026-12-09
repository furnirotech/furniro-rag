# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

Customer-service RAG chatbot for Furniro, a furniture e-commerce built by another team (FullStack). Python 3.12.10, FastAPI, ChromaDB, any OpenAI-compatible LLM (Gemini by default), embeddings from Gemini's API by default. Production runs on Render free/Starter (512 MB RAM): do not add PyTorch or local models to the main dependencies (they live in the `local-embeddings` extra). Docs, prompts and user-facing text are in Spanish; code and comments in English.

## Commands

Always use `uv` (never pip):

```bash
uv sync                                   # install
uv add <package>                          # add a dependency
cd backend && uv run uvicorn app:app --reload --port 8000   # run (http://localhost:8000, /docs)
uv run python backend/ingest.py           # rebuild the vector index
uv run python eval/eval_retrieval.py      # retrieval evaluation (hit@K, MRR)
uv sync --group dev && uv run pytest      # tests (no network, no API key needed)
./scripts/format.sh                       # isort, black, flake8, mypy
```

Requires a `.env` (copy `.env.example`) with `LLM_API_KEY` and `EMBEDDING_API_KEY` (the same Gemini key by default).

## Architecture

- `backend/rag_system.py` orchestrates everything: `build_index()` loads `data/seed.sql` (FullStack's seed, parsed by `catalog.py`) and the markdown policies in `data/politicas/` into ChromaDB; `query()` runs the model with tools and keeps the session history.
- `backend/ai_generator.py`: OpenAI-compatible chat client with a tool loop (`MAX_TOOL_ROUNDS`, default 2), then a final call without tools. It sends the assistant message back with `model_dump()` to keep Gemini's `extra_content.google.thought_signature` (missing it gives a 400).
- `backend/search_tools.py`: tools in OpenAI function-calling format. `search_products` (query + optional category enum) and `search_policies`. Sources are collected per query by `ToolManager`.
- `backend/embeddings.py`: `make_embedding_function(config)` returns the Chroma embedding function: `OpenAICompatibleEmbeddingFunction` (default, Gemini `gemini-embedding-001`, batches of 100) or sentence-transformers. `VectorStore` stores `provider:model` in each collection's metadata and rebuilds a collection built with other embeddings.
- `backend/vector_store.py`: collections `products` (one doc per product, id = SKU; metadata sku, name, category, price_eur with VAT, stock, status) and `policies` (one chunk per `## ` section). Cosine distance.
- `backend/models.py`: `Product.to_document()` decides what text is embedded. Price and stock are metadata, not embedded.
- `backend/app.py`: `POST /api/query` (optional `X-API-Key`, see `security.py`), `GET /api/catalog`, `POST /api/clear-session`, `GET /health`; serves `frontend/` at `/`. Indexes on startup if the index is empty.
- All settings live in `backend/config.py` and are read from `.env`.

## Data facts

- FullStack stores `base_price` WITHOUT VAT; the customer sees `base_price * (1 + tax_rate/100)`.
- 80 products, 6 of them `INACTIVE` (discontinued). The bot must say they are no longer sold.
- The catalog has no dimensions, materials or colours: enrichment is part of the project.

## Tests

`backend/tests/conftest.py` replaces `embeddings.make_embedding_function` with a deterministic fake and provides `FakeLLM` (scripted OpenAI-compatible responses). Keep tests offline.
