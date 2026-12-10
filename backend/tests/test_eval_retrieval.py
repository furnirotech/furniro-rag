from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

import eval_retrieval  # noqa: E402


def test_answer_matches_required_and_forbidden_terms():
    question = {
        "debe_contener": ["14 días naturales"],
        "debe_contener_alguno": ["entrega", "recibí"],
        "debe_evitar": ["30 días"],
    }

    assert eval_retrieval.answer_matches(
        question,
        "Tienes 14 días naturales desde la entrega.",
    )
    assert not eval_retrieval.answer_matches(
        question,
        "Tienes 14 días naturales, pero el plazo máximo es de 30 días.",
    )


def test_evaluation_set_has_exact_balanced_count():
    questions = eval_retrieval.json.loads(
        eval_retrieval.QUESTIONS_PATH.read_text(encoding="utf-8")
    )["preguntas"]

    products = [q for q in questions if q["tipo"] == "producto"]
    policies = [q for q in questions if q["tipo"] == "politica"]

    assert len(questions) == 50
    assert len(products) == 30
    assert len(policies) == 20


def test_availability_answer_classification():
    assert eval_retrieval.answer_availability(
        "La silla está agotada y no tiene stock."
    ) == "agotado"
    assert eval_retrieval.answer_availability(
        "El sofá está descatalogado y ya no se vende."
    ) == "descatalogado"
    assert eval_retrieval.answer_availability(
        "No tenemos la manta en nuestro catálogo."
    ) == "descatalogado"
    assert eval_retrieval.answer_availability(
        "El cojín está disponible y hay unidades en stock."
    ) == "disponible"


def test_catalog_availability_uses_status_before_stock(indexed_store):
    descatalogado = {
        "tipo": "producto",
        "esperado": ["FUR-SOF-014"],
    }
    agotado = {
        "tipo": "producto",
        "esperado": ["FUR-SOF-013"],
    }
    disponible = {
        "tipo": "producto",
        "esperado": ["FUR-SOF-011"],
    }

    assert eval_retrieval.catalog_availability(
        indexed_store, descatalogado
    ) == "descatalogado"
    assert eval_retrieval.catalog_availability(
        indexed_store, agotado
    ) == "agotado"
    assert eval_retrieval.catalog_availability(
        indexed_store, disponible
    ) == "disponible"
