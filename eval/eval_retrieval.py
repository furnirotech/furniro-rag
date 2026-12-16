"""Retrieval and answer evaluation.

    uv run python eval/eval_retrieval.py            # K = 1, 3, 5
    uv run python eval/eval_retrieval.py --k 1 3 10
    uv run python eval/eval_retrieval.py --retrieval-only   # skip answer generation

For each question in eval/preguntas_eval.json it searches products or policies
and checks whether the expected SKU / policy section shows up in the top-K results.

Metrics:
- hit@K: share of questions with at least one expected result in the top K.
- MRR: mean of 1/position of the first expected result (0 if missing).
Answers are generated and evaluated by default. --retrieval-only disables this step.
Answer correctness is checked against required and forbidden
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
import math
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from catalog import (
    apply_enrichment,
    load_enrichment,
    load_policy_chunks,
    load_products_from_seed,
)
import embeddings  # noqa: E402
from config import config  # noqa: E402
from openai import OpenAIError  # noqa: E402
from vector_store import VectorStore  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "preguntas_eval.json"
RESULTS_DIR = ROOT / "eval" / "resultados"


def result_ids(store: VectorStore, question: dict, k: int) -> list:
    """IDs of the top-k results: SKUs for products, file and section for policies."""
    if question["tipo"] == "producto":
        results = store.search_products(question["pregunta"], limit=k)
        return [m["sku"] for m in results.metadata]
    results = store.search_policies(question["pregunta"], limit=k)
    return [policy_id(m, question, doc) for m, doc in zip(results.metadata, results.documents)]


def policy_id(metadata: dict, question: Optional[dict] = None, document: str = "") -> str:
    source, section = metadata["source"], metadata["section"]
    if (
        question
        and source in question["esperado"]
        and section == question.get("seccion_alternativa")
        and question.get("evidencia_alternativa")
        and normalize_answer(question["evidencia_alternativa"]) in normalize_answer(document)
    ):
        section = question["seccion_esperada"]
    return f"{source}#{section}"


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
    indexed_policies = (
        store.policies.get(include=["metadatas", "documents"])
        if any(q["tipo"] == "politica" for q in questions)
        else {"metadatas": [], "documents": []}
    )
    policy_chunks = list(zip(indexed_policies["metadatas"], indexed_policies["documents"]))
    for position, q in enumerate(questions, start=1):
        expected = q["esperado"]
        if q["tipo"] == "politica":
            expected = [
                policy_id({"source": source, "section": q["seccion_esperada"]})
                for source in expected
            ]
        covered = q["tipo"] != "politica" or any(
            policy_id(metadata, q, document) in expected
            for metadata, document in policy_chunks
        )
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
            progress = f"[{position}/{len(questions)}] {q['id']}"
            print(f"{progress} · generando respuesta…", flush=True)
            error_type = ""
            started = time.perf_counter()
            try:
                answer, sources = rag_system.query(q["pregunta"])
            except OpenAIError as error:
                error_type = type(error).__name__
                answer, sources = "", []
            elapsed_ms = (time.perf_counter() - started) * 1000
            row["latencia_respuesta_ms"] = round(elapsed_ms, 2)
            row["error_respuesta"] = error_type
            status = f"error ({error_type})" if error_type else "completada"
            print(f"{progress} · {status} en {elapsed_ms / 1000:.2f} s", flush=True)
            row["respuesta_generada"] = answer
            row["fuentes_generadas"] = "|".join(sources)
            row["respuesta_correcta"] = None if error_type else answer_matches(q, answer)
            catalog_state = catalog_availability(store, q)
            row["estado_catalogo"] = catalog_state
            row["estado_respuesta"] = (
                answer_availability(answer)
                if not error_type and catalog_state not in ("sin_aplicar", "desconocido")
                else "sin_aplicar"
            )
            row["disponibilidad_correcta"] = (
                availability_matches(catalog_state, answer)
                if not error_type and catalog_state not in ("sin_aplicar", "desconocido")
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
        successful = [r for r in rows if not r["error_respuesta"]]
        print(f"\nErrores de respuesta: {n - len(successful)}/{n}")
        if successful:
            answered = sum(r["respuesta_correcta"] for r in successful)
            print(f"Respuestas correctas: {answered}/{len(successful)} ({answered / len(successful):.2f})")
            latencies = sorted(r["latencia_respuesta_ms"] for r in successful)
            p95 = latencies[math.ceil(0.95 * len(latencies)) - 1]
            print(f"Latencia de respuestas exitosas: p50={median(latencies):.2f} ms  p95={p95:.2f} ms")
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


def sync_collection(collection, expected, add):
    current = collection.get(include=["documents", "metadatas"])
    stored = dict(zip(current["ids"], zip(current["documents"], current["metadatas"])))
    changed = [
        item for key, (item, document, metadata) in expected.items()
        if stored.get(key) != (document, metadata)
    ]
    if changed:
        add(changed)
    obsolete = sorted(stored.keys() - expected.keys())
    if obsolete:
        collection.delete(ids=obsolete)
    print(f"{collection.name}: {len(changed)} actualizados, {len(obsolete)} retirados.", flush=True)


def sync_index(store):
    products = load_products_from_seed(config.SEED_PATH)
    if not products or not Path(config.POLICIES_PATH).is_dir():
        raise ValueError("Revisa las rutas del catálogo y las políticas antes de sincronizar.")
    products = apply_enrichment(products, load_enrichment(config.ENRICHMENT_PATH))
    chunks = load_policy_chunks(config.POLICIES_PATH, config.POLICY_CHUNK_SIZE)
    if not chunks:
        raise ValueError("La carpeta de políticas no contiene fragmentos para evaluar.")
    product_records = {
        p.sku: (p, p.to_document(), store._product_metadata(p)) for p in products
    }
    policy_records = {
        f"{c.source}#{c.chunk_index}": (c, c.content, {
            "source": c.source, "title": c.title, "section": c.section or "",
            "chunk_index": c.chunk_index,
        }) for c in chunks
    }
    print(f"Sincronizando índice: {config.CHROMA_PATH}", flush=True)
    sync_collection(store.products, product_records, store.add_products)
    sync_collection(store.policies, policy_records, store.add_policy_chunks)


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
        max_distance=config.MAX_DISTANCE,
        max_product_results=config.MAX_PRODUCT_RESULTS,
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--answers", dest="answers", action="store_true", help="Generar respuestas (por defecto).")
    modes.add_argument("--retrieval-only", dest="answers", action="store_false", help="Evaluar solo la búsqueda.")
    parser.set_defaults(answers=True)
    args = parser.parse_args()

    if args.answers and not config.LLM_API_KEY:
        sys.exit("Configura LLM_API_KEY o usa --retrieval-only.")
    evaluation_store = VectorStore(
        config.CHROMA_PATH,
        embeddings.make_embedding_function(config),
        embedding_signature=embeddings.embedding_signature(config),
        max_distance=config.MAX_DISTANCE,
        max_product_results=config.MAX_PRODUCT_RESULTS,
    )
    sync_index(evaluation_store)
    answer_system = None
    if args.answers:
        from rag_system import RAGSystem

        answer_system = RAGSystem(
            config,
            embedding_function=evaluation_store.embedding_function,
        )

    main(sorted(args.k), store=evaluation_store, rag_system=answer_system)
