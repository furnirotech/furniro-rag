"""Retrieval and answer evaluation.

    uv run python eval/eval_retrieval.py            # K = 1, 3, 5
    uv run python eval/eval_retrieval.py --k 1 3 10
    uv run python eval/eval_retrieval.py --answers   # also generate and check answers

For each question in eval/preguntas_eval.json it searches products or policies
and checks whether the expected SKU / policy section shows up in the top-K results.

Metrics:
- hit@K: share of questions with at least one expected result in the top K.
- MRR: mean of 1/position of the first expected result (0 if missing).
With --answers, answer correctness is checked against required and forbidden
phrases declared in each question.
For product questions, the answer mode also verifies whether the chatbot
distinguishes available, out-of-stock and discontinued products.

Prints a summary and saves the detail to eval/resultados/retrieval_<date>.csv,
so you can compare runs before and after each change (embeddings, chunking,
enrichment...). Adapted from the AI Engineering bootcamp (Sprint 9).

"""

import argparse
import csv
import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import embeddings  # noqa: E402
from config import config  # noqa: E402
from vector_store import VectorStore  # noqa: E402
from openai import OpenAIError  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "preguntas_eval.json"
RESULTS_DIR = ROOT / "eval" / "resultados"


def result_ids(store: VectorStore, question: dict, k: int) -> list:
    """IDs of the top-k results: SKUs for products, file and section for policies."""
    if question["tipo"] == "producto":
        results = store.search_products(question["pregunta"], limit=k)
        return [m["sku"] for m in results.metadata]
    results = store.search_policies(question["pregunta"], limit=k)
    return [policy_id(m) for m in results.metadata]


def policy_id(metadata: dict) -> str:
    return f'{metadata["source"]}#{metadata["section"]}'


def first_hit_rank(found: list, expected: list) -> int:
    """1-based position of the first expected id, 0 if none is found."""
    for position, item in enumerate(found, start=1):
        if item in expected:
            return position
    return 0


def normalize_answer(text: str) -> str:
    """Lowercase and strip accents for robust phrase checks."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return " ".join(normalized.split())


NEGATIVE_OUT_OF_STOCK = (
    "agotado",
    "agotada",
    "sin stock",
    "no hay stock",
    "no queda stock",
    "no quedan unidades",
    "sin existencias",
)

DISCONTINUED_TERMS = (
    "descatalogado",
    "descatalogada",
    "desactivado",
    "desactivada",
    "ya no se vende",
    "no se sigue vendiendo",
    "ya no esta disponible",
    "no esta disponible",
)

AVAILABLE_TERMS = (
    "disponible",
    "en stock",
    "hay stock",
    "hay unidades",
    "todavia se vende",
    "se puede comprar",
    "a la venta",
)


def catalog_availability(store: VectorStore, question: dict) -> str:
    """Read the real availability state of the expected SKU."""
    if question["tipo"] != "producto":
        return "sin_aplicar"

    sku = question["esperado"][0]
    try:
        data = store.products.get(ids=[sku], include=["metadatas"])
        metadata = (data.get("metadatas") or [None])[0]
    except Exception:
        metadata = None
    if not metadata:
        return "desconocido"
    if metadata.get("status") != "ACTIVE":
        return "descatalogado"
    if int(metadata.get("stock", 0)) <= 0:
        return "agotado"
    return "disponible"


def answer_availability(answer: str) -> str:
    """Classify availability language in a generated answer."""
    text = normalize_answer(answer)

    if "no tenemos" in text and "catalogo" in text:
        return "descatalogado"
    if any(term in text for term in DISCONTINUED_TERMS):
        return "descatalogado"
    if any(term in text for term in NEGATIVE_OUT_OF_STOCK):
        return "agotado"
    if any(term in text for term in AVAILABLE_TERMS):
        return "disponible"
    return "ambiguo"


def availability_matches(expected: str, answer: str) -> int:
    """Check that the answer communicates the correct availability state."""
    if expected == "sin_aplicar" or expected == "desconocido":
        return -1
    actual = answer_availability(answer)
    return int(actual == expected)


def answer_matches(q: dict, answer: str) -> int:
    """Check an answer against required, alternative and forbidden phrases."""
    text = normalize_answer(answer)
    required = [normalize_answer(term) for term in q.get("debe_contener", [])]
    alternatives = [
        normalize_answer(term) for term in q.get("debe_contener_alguno", [])
    ]
    forbidden = [normalize_answer(term) for term in q.get("debe_evitar", [])]

    if required and not all(term in text for term in required):
        return 0
    if alternatives and not any(term in text for term in alternatives):
        return 0
    if forbidden and any(term in text for term in forbidden):
        return 0
    return 1


def evaluate(
    store: VectorStore,
    questions: list,
    ks: list,
    rag_system=None,
) -> list:
    rows = []
    max_k = max(ks)
    policy_sections = {
        policy_id(m)
        for m in store.policies.get(include=["metadatas"])["metadatas"]
    } if any(q["tipo"] == "politica" for q in questions) else set()
    for q in questions:
        expected = q["esperado"]
        if q["tipo"] == "politica":
            expected = [
                policy_id({"source": source, "section": q["seccion_esperada"]})
                for source in expected
            ]
        covered = q["tipo"] != "politica" or bool(policy_sections.intersection(expected))
        found = result_ids(store, q, max_k) if covered else []
        rank = first_hit_rank(found, expected) if covered else None
        row = {
            "id": q["id"],
            "tipo": q["tipo"],
            "pregunta": q["pregunta"],
            "esperado": "|".join(expected),
            "cobertura": "disponible" if covered else "sin_evidencia_indexada",
            "rank": rank,
            "top": "|".join(found[:max_k]),
        }
        for k in ks:
            row[f"hit@{k}"] = int(0 < rank <= k) if covered else None

        if rag_system is not None:
            try:
                answer, sources = rag_system.query(q["pregunta"])
            except OpenAIError as error:
                answer = f"Error al generar la respuesta: {error}"
                sources = []
            row["respuesta_generada"] = answer
            row["fuentes_generadas"] = "|".join(sources)
            row["respuesta_correcta"] = answer_matches(q, answer)
            catalog_state = catalog_availability(store, q)
            row["estado_catalogo"] = catalog_state
            row["estado_respuesta"] = (
                answer_availability(answer)
                if catalog_state not in ("sin_aplicar", "desconocido")
                else "sin_aplicar"
            )
            row["disponibilidad_correcta"] = (
                availability_matches(catalog_state, answer)
                if catalog_state not in ("sin_aplicar", "desconocido")
                else -1
            )
        rows.append(row)
    return rows


def summarize(rows: list, ks: list) -> None:
    n = len(rows)
    print(
        f"\nPreguntas: {n}   Embeddings: {config.EMBEDDING_PROVIDER} / {config.EMBEDDING_MODEL}\n"
    )
    print(f"{'id':<6}{'tipo':<10}{'rank':>5}  pregunta")
    for r in rows:
        mark = "N/A" if r["rank"] is None else str(r["rank"] or "X")
        print(f"{r['id']:<6}{r['tipo']:<10}{mark:>5}  {r['pregunta']}")
    print()
    for tipo in ("producto", "politica", None):
        subset = [r for r in rows if tipo is None or r["tipo"] == tipo]
        print(f"Cobertura {tipo or 'TOTAL'}: {sum(r['rank'] is not None for r in subset)}/{len(subset)}")
        subset = [r for r in subset if r["rank"] is not None]
        if not subset:
            continue
        label = tipo or "TOTAL"
        hits = "  ".join(
            f"hit@{k}={sum(r[f'hit@{k}'] for r in subset) / len(subset):.2f}"
            for k in ks
        )
        mrr = sum(1 / r["rank"] for r in subset if r["rank"]) / len(subset)
        print(f"{label:<9} n={len(subset):<3} {hits}  MRR={mrr:.2f}")
    if rows and "respuesta_correcta" in rows[0]:
        answered = sum(r["respuesta_correcta"] for r in rows)
        print(f"\nRespuestas correctas: {answered}/{n} ({answered / n:.2f})")
        applicable = [
            r for r in rows if r["disponibilidad_correcta"] >= 0
        ]
        if applicable:
            availability = sum(
                r["disponibilidad_correcta"] for r in applicable
            )
            print(
                "Disponibilidad correcta: "
                f"{availability}/{len(applicable)} ({availability / len(applicable):.2f})"
            )


def save_csv(rows: list) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(
    ks: list,
    store: Optional[VectorStore] = None,
    rag_system=None,
) -> list:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["preguntas"]
    if not questions:
        sys.exit("El dataset está vacío.")
    if not ks or min(ks) < 1:
        sys.exit("K debe ser positivo.")
    store = store or VectorStore(
        config.CHROMA_PATH,
        embeddings.make_embedding_function(config),
        embedding_signature=embeddings.embedding_signature(config),
    )
    if store.get_counts()["products"] == 0:
        sys.exit("El índice está vacío: ejecuta antes  uv run python backend/ingest.py")
    rows = evaluate(store, questions, ks, rag_system=rag_system)
    summarize(rows, ks)
    print(f"\nDetalle guardado en {save_csv(rows).relative_to(ROOT)}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument(
        "--answers",
        action="store_true",
        help="Genera respuestas con el RAG y las compara con los criterios esperados.",
    )
    args = parser.parse_args()

    evaluation_store = VectorStore(
        config.CHROMA_PATH,
        embeddings.make_embedding_function(config),
        embedding_signature=embeddings.embedding_signature(config),
    )
    answer_system = None
    if args.answers:
        if not config.LLM_API_KEY:
            sys.exit("LLM_API_KEY no está configurada: no se pueden generar respuestas")
        from rag_system import RAGSystem

        answer_system = RAGSystem(
            config,
            embedding_function=evaluation_store.embedding_function,
        )

    main(sorted(args.k), store=evaluation_store, rag_system=answer_system)
