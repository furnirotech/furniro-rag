from types import SimpleNamespace

from conftest import FakeEmbedding
from embeddings import OpenAICompatibleEmbeddingFunction, BATCH_SIZE
from vector_store import VectorStore


class FakeEmbeddingsAPI:
    """Mimics client.embeddings.create: one vector per text, returned shuffled."""

    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):
        self.calls.append(len(input))
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t)), 1.0])
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))


def test_api_embeddings_keep_order_and_batch():
    ef = OpenAICompatibleEmbeddingFunction("gemini-embedding-001", "k", "http://x/v1/")
    api = FakeEmbeddingsAPI()
    ef.client = api  # type: ignore[assignment]
    ef._esperar_turno = lambda n: None  # type: ignore[method-assign]
    texts = ["a" * n for n in range(1, 251)]
    vectors = ef(texts)
    assert [v[0] for v in vectors] == [float(n) for n in range(1, 251)]
    assert api.calls == [BATCH_SIZE, BATCH_SIZE, len(texts) - 2 * BATCH_SIZE]  # antes era ==[100, 100, 50]


def test_api_embeddings_without_index_keep_response_order():
    """Gemini's OpenAI-compatible endpoint returns index=None."""

    def create(model, input):
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=None, embedding=[float(len(t)), 1.0])
                for t in input
            ]
        )

    ef = OpenAICompatibleEmbeddingFunction("gemini-embedding-001", "k", "http://x/v1/")
    ef.client = SimpleNamespace(embeddings=SimpleNamespace(create=create))  # type: ignore[assignment]
    vectors = ef(["a", "bbb", "cc"])
    assert [v[0] for v in vectors] == [1.0, 3.0, 2.0]


def test_changing_embeddings_rebuilds_the_index(tmp_path):
    path = str(tmp_path / "chroma")
    store = VectorStore(path, FakeEmbedding(), embedding_signature="gemini:a")
    store.policies.add(ids=["1"], documents=["envío gratis"])
    same = VectorStore(path, FakeEmbedding(), embedding_signature="gemini:a")
    assert same.policies.count() == 1
    other = VectorStore(path, FakeEmbedding(), embedding_signature="gemini:b")
    assert other.policies.count() == 0
