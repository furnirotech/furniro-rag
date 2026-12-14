"""Shared fixtures.

Tests never download an embedding model nor call a real LLM:
- FakeEmbedding: deterministic bag-of-words vectors (good enough for lexical matches).
- FakeLLM: an OpenAI-compatible client that replies with scripted messages.
"""

import hashlib
import os
import re
import tempfile
import unicodedata
from types import SimpleNamespace

# Isolate the tests from the real index and .env before anything imports config
os.environ["CHROMA_PATH"] = tempfile.mkdtemp(prefix="chroma_test_")
os.environ["API_KEY"] = ""

import embeddings  # noqa: E402
import pytest  # noqa: E402
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings  # noqa: E402

DIM = 256


class FakeEmbedding(EmbeddingFunction):
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, input: Documents) -> Embeddings:  # type: ignore[override]
        vectors = []
        for text in input:
            text = unicodedata.normalize("NFKD", text.lower())
            text = "".join(c for c in text if not unicodedata.combining(c))
            vec = [0.0] * DIM
            for word in re.findall(r"\w{3,}", text):
                stem = word[:5]  # crude stemming: silla/sillas, azul/azules
                vec[int(hashlib.md5(stem.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors  # type: ignore[return-value]

    @staticmethod
    def name() -> str:
        return "fake-bag-of-words"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FakeEmbedding()


# Any code that asks for the configured embeddings gets the fake ones
embeddings.make_embedding_function = lambda cfg: FakeEmbedding()  # type: ignore


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def completion(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeLLM:
    """Returns the scripted responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        return self.responses.pop(0)


@pytest.fixture
def fake_embedding():
    return FakeEmbedding()


@pytest.fixture
def test_config(tmp_path):
    from config import Config

    cfg = Config()
    cfg.CHROMA_PATH = str(tmp_path / "chroma")
    cfg.FULLSTACK_API_URL = ""  # los tests no llaman a la API real
    return cfg


@pytest.fixture
def indexed_store(test_config, fake_embedding):
    """A VectorStore with the real seed and policies indexed (fake embeddings)."""
    from catalog import load_policy_chunks, load_products_from_seed
    from vector_store import VectorStore

    store = VectorStore(
        test_config.CHROMA_PATH, fake_embedding, 5, embedding_signature="fake"
    )
    store.add_products(load_products_from_seed(test_config.SEED_PATH))
    store.add_policy_chunks(load_policy_chunks(test_config.POLICIES_PATH))
    return store
