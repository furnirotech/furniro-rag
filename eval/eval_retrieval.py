"""Retrieval evaluation (no LLM involved).

    uv run python eval/eval_retrieval.py            # K = 1, 3, 5
    uv run python eval/eval_retrieval.py --k 1 3 10

For each question in eval/preguntas_eval.json it searches products or policies
and checks whether the expected SKU / file shows up in the top-K results.

Metrics:
- hit@K: share of questions with at least one expected result in the top K.
- MRR: mean of 1/position of the first expected result (0 if missing).

Prints a summary and saves the detail to eval/resultados/retrieval_<date>.csv,
so you can compare runs before and after each change (embeddings, chunking,
enrichment...). Adapted from the AI Engineering bootcamp (Sprint 9).

TODO (students): add the evaluation of the generated answers (faithfulness,
correctness, refusal / hand-off), e.g. with an LLM as judge or Ragas.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import embeddings  # noqa: E402
from config import config  # noqa: E402
from vector_store import VectorStore  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "preguntas_eval.json"
RESULTS_DIR = ROOT / "eval" / "resultados"


def result_ids(store: VectorStore, question: dict, k: int) -> list:
    """IDs of the top-k results: SKUs for products, file names for policies."""
    if question["tipo"] == "producto":
        results = store.search_products(question["pregunta"], limit=k)
        return [m["sku"] for m in results.metadata]
    results = store.search_policies(question["pregunta"], limit=k)
    return [m["source"] for m in results.metadata]


def first_hit_rank(found: list, expected: list) -> int:
    """1-based position of the first expected id, 0 if none is found."""
    for position, item in enumerate(found, start=1):
        if item in expected:
            return position
    return 0


def evaluate(store: VectorStore, questions: list, ks: list) -> list:
    rows = []
    max_k = max(ks)
    for q in questions:
        found = result_ids(store, q, max_k)
        rank = first_hit_rank(found, q["esperado"])
        row = {
            "id": q["id"],
            "tipo": q["tipo"],
            "pregunta": q["pregunta"],
            "esperado": "|".join(q["esperado"]),
            "rank": rank,
            "top": "|".join(found[:max_k]),
        }
        for k in ks:
            row[f"hit@{k}"] = int(0 < rank <= k)
        rows.append(row)
    return rows


def summarize(rows: list, ks: list) -> None:
    n = len(rows)
    print(
        f"\nPreguntas: {n}   Embeddings: {config.EMBEDDING_PROVIDER} / {config.EMBEDDING_MODEL}\n"
    )
    print(f"{'id':<6}{'tipo':<10}{'rank':>5}  pregunta")
    for r in rows:
        mark = "✗" if r["rank"] == 0 else str(r["rank"])
        print(f"{r['id']:<6}{r['tipo']:<10}{mark:>5}  {r['pregunta']}")
    print()
    for tipo in ("producto", "politica", None):
        subset = [r for r in rows if tipo is None or r["tipo"] == tipo]
        if not subset:
            continue
        label = tipo or "TOTAL"
        hits = "  ".join(
            f"hit@{k}={sum(r[f'hit@{k}'] for r in subset) / len(subset):.2f}"
            for k in ks
        )
        mrr = sum(1 / r["rank"] for r in subset if r["rank"]) / len(subset)
        print(f"{label:<9} n={len(subset):<3} {hits}  MRR={mrr:.2f}")


def save_csv(rows: list) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(ks: list, store: Optional[VectorStore] = None) -> list:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["preguntas"]
    store = store or VectorStore(
        config.CHROMA_PATH,
        embeddings.make_embedding_function(config),
        embedding_signature=embeddings.embedding_signature(config),
    )
    if store.get_counts()["products"] == 0:
        sys.exit("El índice está vacío: ejecuta antes  uv run python backend/ingest.py")
    rows = evaluate(store, questions, ks)
    summarize(rows, ks)
    print(f"\nDetalle guardado en {save_csv(rows).relative_to(ROOT)}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    main(sorted(parser.parse_args().k))
