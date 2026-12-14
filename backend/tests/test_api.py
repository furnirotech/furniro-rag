import pytest
from conftest import FakeLLM, completion, tool_call
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    import app as app_module

    with TestClient(app_module.app) as test_client:  # runs startup (indexing)
        yield test_client, app_module


def test_health(client):
    test_client, _ = client
    assert test_client.get("/health").json() == {"status": "ok"}


def test_catalog_stats(client):
    test_client, _ = client
    data = test_client.get("/api/catalog").json()
    assert data["products"] == 80
    assert "Sofás" in data["categories"]


def test_query_end_to_end_with_fake_llm(client):
    test_client, app_module = client
    # Los embeddings falsos no sirven para medir distancias: se apaga el umbral
    app_module.rag_system.vector_store.max_distance = 0
    app_module.rag_system.ai_generator.client = FakeLLM(
        [
            completion(
                tool_calls=[
                    tool_call("search_products", '{"query": "sofá lino beige"}')
                ]
            ),
            completion("Tenemos el Sofá Asgaard."),
        ]
    )
    response = test_client.post("/api/query", json={"query": "¿Tenéis sofás de lino?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Tenemos el Sofá Asgaard."
    assert any("FUR-SOF-011" in s for s in body["sources"])
    assert body["session_id"]


def test_api_key_required_when_configured(client, monkeypatch):
    test_client, app_module = client
    monkeypatch.setattr(app_module.config, "API_KEY", "secreto")
    assert test_client.post("/api/query", json={"query": "hola"}).status_code == 401

    app_module.rag_system.ai_generator.client = FakeLLM([completion("Hola")])
    ok = test_client.post(
        "/api/query", json={"query": "hola"}, headers={"X-API-Key": "secreto"}
    )
    assert ok.status_code == 200


def test_empty_query_rejected(client):
    test_client, _ = client
    assert test_client.post("/api/query", json={"query": ""}).status_code == 422
