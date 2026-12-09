"""Embedding functions for ChromaDB.

- "gemini" (default): any OpenAI-compatible embeddings API, Gemini by default.
  Nothing runs on the server, so it fits in Render's 512 MB instances.
- "sentence-transformers": a local model (needs PyTorch, ~1 GB of RAM).
  Install it with `uv sync --extra local-embeddings`. Useful for experiments,
  not for Render's small instances.

Changing provider or model changes the vectors: VectorStore notices it and
rebuilds the index (see VectorStore._create_collection).
"""

import time
from typing import Any, Dict, List

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from openai import OpenAI

# Gemini's OpenAI-compatible endpoint accepts up to 100 texts per call
BATCH_SIZE = 100


class OpenAICompatibleEmbeddingFunction(EmbeddingFunction):
    """Embeddings from an OpenAI-compatible API (Gemini, OpenAI, Ollama...)."""

    def __init__(self, model: str, api_key: str, base_url: str, timeout: float = 30):
        self.model = model
        self.base_url = base_url
        self.client = OpenAI(
            api_key=api_key or "missing-key", base_url=base_url, timeout=timeout
        )

    def __call__(self, input: Documents) -> Embeddings:  # type: ignore[override]
        vectors: List[List[float]] = []
        texts = list(input)
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = self._create_with_retry(batch)
            data = list(response.data)
            if len(data) != len(batch):
                raise RuntimeError(
                    f"Embeddings API returned {len(data)} vectors for {len(batch)} texts"
                )
            # OpenAI returns an index per item; Gemini's endpoint may leave it
            # as None, in which case the response order is the input order.
            if all(item.index is not None for item in data):
                data.sort(key=lambda d: d.index)
            vectors.extend(item.embedding for item in data)
        return vectors  # type: ignore[return-value]

    def _create_with_retry(self, batch: List[str], attempts: int = 3) -> Any:
        """Retry briefly on rate limits: the free tier allows few calls per minute."""
        for attempt in range(attempts):
            try:
                return self.client.embeddings.create(model=self.model, input=batch)
            except Exception as e:  # openai.RateLimitError, timeouts...
                if attempt == attempts - 1 or "429" not in str(e):
                    raise
                time.sleep(2 ** (attempt + 2))

    @staticmethod
    def name() -> str:
        return "openai-compatible"

    def get_config(self) -> Dict[str, Any]:
        return {"model": self.model, "base_url": self.base_url}

    @staticmethod
    def build_from_config(
        config: Dict[str, Any],
    ) -> "OpenAICompatibleEmbeddingFunction":
        from config import config as app_config

        return OpenAICompatibleEmbeddingFunction(
            model=config["model"],
            api_key=app_config.EMBEDDING_API_KEY,
            base_url=config["base_url"],
        )


def make_embedding_function(cfg) -> EmbeddingFunction:
    """Build the embedding function selected in the .env."""
    if cfg.EMBEDDING_PROVIDER == "sentence-transformers":
        try:
            from chromadb.utils import embedding_functions
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("ChromaDB not installed") from e
        try:
            import sentence_transformers  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=sentence-transformers needs PyTorch: "
                "run `uv sync --extra local-embeddings`"
            ) from e
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=cfg.EMBEDDING_MODEL
        )
    return OpenAICompatibleEmbeddingFunction(
        model=cfg.EMBEDDING_MODEL,
        api_key=cfg.EMBEDDING_API_KEY,
        base_url=cfg.EMBEDDING_BASE_URL,
    )


def embedding_signature(cfg) -> str:
    """Identifies the vectors' space: provider + model."""
    return f"{cfg.EMBEDDING_PROVIDER}:{cfg.EMBEDDING_MODEL}"
