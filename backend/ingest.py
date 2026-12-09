"""Rebuild the vector index from scratch.

    uv run python backend/ingest.py

Run it after changing the data (catalog, enrichment, policies), the embedding
model or the chunking. The API also indexes on startup if the index is empty.
"""

from config import config
from rag_system import RAGSystem

if __name__ == "__main__":
    rag = RAGSystem(config)
    print(f"Embeddings: {config.EMBEDDING_PROVIDER} / {config.EMBEDDING_MODEL}")
    print("Indexed:", rag.build_index(clear_existing=True))
