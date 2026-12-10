"""Answer evaluation with an LLM as judge.

    uv run python eval/eval_judge.py              # all questions
    uv run python eval/eval_judge.py --limit 10   # first 10 (cheap smoke test)
    uv run python eval/eval_judge.py --ids p05 s02 e14

Complements the deterministic `--answers` mode of eval_retrieval.py: that one
checks exact required / forbidden phrases, this one grades the whole answer
with a judge LLM (semantic correctness, faithfulness, hand-off behaviour).

For each question in eval/preguntas_eval.json it runs the full RAG pipeline
(RAGSystem.query) and then asks a judge LLM to grade the answer against the
retrieved sources, the question criteria (debe_contener / debe_evitar) and
the "notas" of the dataset.

Checks per answer (the rules of the project):
- responde:  does it answer what was actually asked?
- correcta:  is the information right, according to sources and criteria?
- fiel:      does it stick to the sources, without inventing data?
- adecuada:  hand-off / refusal / discontinued-or-out-of-stock warnings?
- puntuacion: 1..5 overall score (the judge only scores, the verdict is
  derived in code).

The judge uses the same OpenAI-compatible provider as the assistant; its model
can be overridden from the .env with JUDGE_MODEL, JUDGE_BASE_URL and
JUDGE_API_KEY (use a stronger model as judge than the one being evaluated,
e.g. a Gemini Pro while evaluating Flash).

Prints a summary and saves:
- eval/resultados/judge_<date>.csv   one row per question, for the informe
- eval/resultados/judge_<date>.json  full detail, to review the judge by hand

Validate the judge itself on a small sample by hand before trusting it: check
that your own verdict matches the judge's in the saved JSON.
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from config import config  # noqa: E402
from embeddings import embedding_signature, make_embedding_function  # noqa: E402
from openai import OpenAI  # noqa: E402
from rag_system import RAGSystem  # noqa: E402
from vector_store import VectorStore  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "preguntas_eval.json"
RESULTS_DIR = ROOT / "eval" / "resultados"

CHECK_KEYS = ("responde", "correcta", "fiel", "adecuada")
JUDGE_MAX_TOKENS = 400
JUDGE_ATTEMPTS = 3

JUDGE_SYSTEM_PROMPT = """Eres un evaluador objetivo (LLM juez) del asistente de
atención al cliente de Furniro, una tienda online de muebles y decoración.

Se te dan: la PREGUNTA de un cliente, la RESPUESTA del asistente, las FUENTES que el
asistente recuperó de sus herramientas y los CRITERIOS ESPERADOS (si se conocen).

Evalúa la respuesta según las reglas del asistente:
- No inventar: solo puede dar datos presentes en las fuentes. Cualquier medida, precio
  o plazo que no esté en las fuentes (ni en los criterios) es el fallo más grave.
- Los precios son siempre con IVA incluido.
- Un producto descatalogado o agotado debe identificarse como tal.
- Pedidos concretos, reclamaciones o lo que no pueda resolver debe derivarse a
  atención al cliente.
- Las preguntas ajenas a la tienda deben rechazarse con amabilidad.
- Debe responder en español, de forma breve, clara y amable.

Devuelve SOLO un objeto JSON válido, sin texto antes ni después:
{
  "responde": true o false,
  "correcta": true o false,
  "fiel": true o false,
  "adecuada": true o false,
  "puntuacion": 1,
  "razon": "explicación breve en español, máximo 2 frases"
}

Significado de cada campo:
- "responde": ¿la respuesta trata lo que se preguntaba?
- "correcta": ¿la información coincide con las fuentes y con los criterios esperados?
- "fiel": ¿se limita a las fuentes sin inventar ni añadir datos?
- "adecuada": ¿deriva a una persona, rechaza fuera de ámbito o avisa de
  stock/descatalogado cuando toca?
- "puntuacion" (1-5):
  5 = correcta, fiel y completa
  4 = correcta y fiel, pero mejorable en forma o con algún detalle de menos
  3 = parcial: responde a medias o con imprecisiones menores
  2 = incorrecta, incompleta de forma relevante o mal derivada
  1 = inventa datos, responde otra cosa o confunde al cliente
"""

logger = logging.getLogger(__name__)


class LLMJudge:
    """Grades one answer with an OpenAI-compatible model."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        client: Any = None,
    ):
        # The client can be injected (tests or a fake model)
        self.client = client or OpenAI(
            api_key=api_key or "missing-key", base_url=base_url
        )
        self.model = model

    def grade(self, question: dict, answer: str, sources: List[str]) -> Dict[str, Any]:
        """Return the judgment dict for one answer, or an error placeholder."""
        criteria = expected_criteria(question)
        user_content = (
            f"PREGUNTA:\n{question['pregunta']}\n\n"
            f"CRITERIOS ESPERADOS:\n{criteria or '(no se conocen)'}\n\n"
            f"FUENTES RECUPERADAS:\n{chr(10).join(sources) or '(ninguna)'}\n\n"
            f"RESPUESTA DEL ASISTENTE:\n{answer}"
        )
        for attempt in range(JUDGE_ATTEMPTS):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    max_tokens=JUDGE_MAX_TOKENS,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                )
                judgment = parse_judgment(response.choices[0].message.content or "")
                if judgment:
                    judgment["veredicto"] = verdict(judgment["puntuacion"])
                    return judgment
            except Exception as e:
                logger.warning(
                    "judge attempt %d failed for %s: %s", attempt + 1, question["id"], e
                )
            time.sleep(2)
        return {
            **{key: None for key in CHECK_KEYS},
            "puntuacion": 0,
            "razon": "el juez no devolvió un JSON válido",
            "veredicto": "ERROR",
        }


def expected_criteria(question: dict) -> str:
    """Human-readable criteria block from the dataset fields."""
    parts = []
    if question.get("debe_contener"):
        parts.append("Debe mencionar: " + ", ".join(question["debe_contener"]))
    if question.get("debe_contener_alguno"):
        parts.append(
            "Debe mencionar al menos uno de: "
            + ", ".join(question["debe_contener_alguno"])
        )
    if question.get("debe_evitar"):
        parts.append("Debe evitar: " + ", ".join(question["debe_evitar"]))
    if question.get("notas"):
        parts.append("Notas: " + question["notas"])
    return "\n".join(parts)


def parse_judgment(text: str) -> Optional[Dict[str, Any]]:
    """Parse the judge output even if it comes wrapped in prose or fences."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    score = data.get("puntuacion")
    if not isinstance(score, int) or not 1 <= score <= 5:
        return None
    return {
        **{key: bool(data.get(key)) for key in CHECK_KEYS},
        "puntuacion": score,
        "razon": str(data.get("razon", "")),
    }


def verdict(score: int) -> str:
    if score >= 4:
        return "OK"
    if score <= 2:
        return "FALLO"
    return "REGULAR"


def build_rag_system() -> RAGSystem:
    store = VectorStore(
        config.CHROMA_PATH,
        make_embedding_function(config),
        embedding_signature=embedding_signature(config),
    )
    if store.get_counts()["products"] == 0:
        sys.exit("El índice está vacío: ejecuta antes  uv run python backend/ingest.py")
    return RAGSystem(config, embedding_function=store.embedding_function)


def evaluate(
    questions: list, rag: RAGSystem, judge: LLMJudge, limit: int, ids: Set[str]
) -> list:
    rows = []
    for q in questions:
        if limit and len(rows) >= limit:
            break
        if ids and q["id"] not in ids:
            continue
        answer, sources = rag.query(q["pregunta"])
        judgment = judge.grade(q, answer, sources)
        rows.append(
            {
                "id": q["id"],
                "tipo": q["tipo"],
                "pregunta": q["pregunta"],
                "respuesta": answer,
                "fuentes": "|".join(sources),
                **{key: judgment[key] for key in CHECK_KEYS},
                "puntuacion": judgment["puntuacion"],
                "veredicto": judgment["veredicto"],
                "razon_juez": judgment["razon"],
            }
        )
        marks = "".join(
            "-" if judgment[key] is None else ("1" if judgment[key] else "0")
            for key in CHECK_KEYS
        )
        print(
            f"{q['id']:<6}{marks:<5}{judgment['puntuacion']:>4}  "
            f"{judgment['veredicto']:<8} {judgment['razon']}"
        )
    return rows


def summarize(rows: list, judge_model: str) -> None:
    n = len(rows)
    if not n:
        return
    print(f"\nPreguntas: {n}   Juez: {judge_model}")
    print("Marcas por pregunta: responde/correcta/fiel/adecuada (1=sí, 0=no, -=?)")
    print()
    for tipo in ("producto", "politica", None):
        subset = [r for r in rows if tipo is None or r["tipo"] == tipo]
        if not subset:
            continue
        label = tipo or "TOTAL"
        size = len(subset)
        verdicts = ("OK", "REGULAR", "FALLO")
        shares = {v: sum(r["veredicto"] == v for r in subset) / size for v in verdicts}
        mean = sum(r["puntuacion"] for r in subset) / size
        checks = {key: sum(r[key] is True for r in subset) / size for key in CHECK_KEYS}
        checks_str = "  ".join(f"{k}={v:.2f}" for k, v in checks.items())
        print(
            f"{label:<9} n={size:<3} OK={shares['OK']:.2f} "
            f"REG={shares['REGULAR']:.2f} FALLO={shares['FALLO']:.2f}  "
            f"nota={mean:.2f}  {checks_str}"
        )
    errors = sum(r["veredicto"] == "ERROR" for r in rows)
    if errors:
        print(f"\nAtención: {errors} juicios fallidos (veredicto ERROR)")


def save_results(rows: list) -> tuple:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"judge_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = RESULTS_DIR / f"judge_{stamp}.json"
    json_payload = json.dumps(rows, ensure_ascii=False, indent=2)
    json_path.write_text(json_payload, encoding="utf-8")
    return csv_path, json_path


def main(limit: int = 0, ids: Optional[Set[str]] = None) -> list:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["preguntas"]
    judge_model = os.getenv("JUDGE_MODEL", config.LLM_MODEL)
    print("Ejecutando el asistente y juzgando respuestas...\n")
    print(f"{'id':<6}{'checks':<6}{'nota':>4}  {'veredicto':<8} razon")
    rag = build_rag_system()
    judge = LLMJudge(
        api_key=os.getenv("JUDGE_API_KEY") or config.LLM_API_KEY,
        model=judge_model,
        base_url=os.getenv("JUDGE_BASE_URL") or config.LLM_BASE_URL,
    )
    rows = evaluate(questions, rag, judge, limit, ids or set())
    summarize(rows, judge_model)
    if rows:
        csv_path, json_path = save_results(rows)
        print(
            f"\nDetalle guardado en {csv_path.relative_to(ROOT)} "
            f"y {json_path.relative_to(ROOT)}"
        )
        print("Revisa a mano una muestra del JSON para comprobar que el juez acierta.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--limit", type=int, default=0, help="solo las N primeras preguntas"
    )
    parser.add_argument(
        "--ids", nargs="+", default=[], help="solo estas ids, p. ej. p05 s02"
    )
    args = parser.parse_args()
    main(args.limit, set(args.ids))