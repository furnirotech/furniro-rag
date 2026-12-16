#!/bin/bash
# Arranca la API y la demo en http://localhost:8000 (Swagger en /docs).
# La primera vez indexa el catálogo y descarga el modelo de embeddings.

if [ ! -f ".env" ]; then
    echo "Falta el fichero .env: cópialo de .env.example y pon tu API key de Gemini en LLM_API_KEY y EMBEDDING_API_KEY"
    exit 1
fi

cd backend && uv run uvicorn app:app --host 0.0.0.0 --port $PORT
