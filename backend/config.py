import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from the .env file in the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class Config:
    """Settings for the Furniro customer-service RAG system.

    Everything that changes between machines or experiments is read from
    the environment (.env), so the code does not need to change.
    """

    # --- LLM (any OpenAI-compatible provider: Gemini, Claude, HF, Ollama...) ---
    LLM_BASE_URL: str = os.getenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.8-flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "800"))
    LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
    LLM_EXTRA_BODY: str = os.getenv("LLM_EXTRA_BODY", "")
    MAX_TOOL_ROUNDS: int = int(os.getenv("MAX_TOOL_ROUNDS", "2"))
    MAX_SORT_CANDIDATES: int = int(os.getenv("MAX_SORT_CANDIDATES", "50"))
    # --- Embeddings (multilingual: the customers write in Spanish) ---
    # "gemini": OpenAI-compatible embeddings API, nothing runs on the server
    #           (fits in Render's 512 MB). Same Gemini key as the LLM by default.
    # "sentence-transformers": local model, needs `uv sync --extra local-embeddings`
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "gemini")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    EMBEDDING_BASE_URL: str = os.getenv(
        "EMBEDDING_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    EMBEDDING_API_KEY: str = (
        os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY") or ""
    )

    # --- Retrieval and conversation ---
    MAX_RESULTS: int = int(os.getenv("MAX_RESULTS", "5"))
    MAX_PRODUCT_RESULTS: int = int(os.getenv("MAX_PRODUCT_RESULTS", "5"))
    # Cosine distance above which a product is discarded as "not related" (0 = off).
    # 0.35 was measured with gemini-embedding-001: good matches reach 0.30 and
    # unrelated questions start at 0.38. If the embedding model changes, measure again.
    MAX_DISTANCE: float = float(os.getenv("MAX_DISTANCE", "0.35"))
    MAX_HISTORY: int = int(os.getenv("MAX_HISTORY", "6"))  # question/answer pairs

    # --- Policies (markdown) chunking ---
    POLICY_CHUNK_SIZE: int = int(os.getenv("POLICY_CHUNK_SIZE", "800"))

    # --- Data and storage ---
    SEED_PATH: str = os.getenv("SEED_PATH", str(PROJECT_ROOT / "data" / "seed.sql"))
    POLICIES_PATH: str = os.getenv(
        "POLICIES_PATH", str(PROJECT_ROOT / "data" / "politicas")
    )
    ENRICHMENT_PATH: str = os.getenv(
        "ENRICHMENT_PATH",
        str(PROJECT_ROOT / "data" / "procesado" / "data_final.csv"),
    )
    FULLSTACK_API_URL: str = os.getenv("FULLSTACK_API_URL", "")
    CHROMA_PATH: str = os.getenv(
        "CHROMA_PATH", str(PROJECT_ROOT / "backend" / "chroma_db")
    )

    # --- API security: if empty, /api/query is open (local demo) ---
    API_KEY: str = os.getenv("API_KEY", "")
    CORS_ORIGINS: list = field(
        default_factory=lambda: [
            o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
        ]
    )

    RATE_LIMIT_MAX: int = int(os.getenv("RATE_LIMIT_MAX", "10"))
    RATE_LIMIT_WINDOW: int = int(os.getenv("RATE_LIMIT_WINDOW", 60))


config = Config()
