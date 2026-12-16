"""Review saved retrieval answers with an LLM and compare algorithm judgments.

Reads the latest dated retrieval CSV in eval/revisiones by default.
Use --input-csv for another file or --generate to query the assistant afresh.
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
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from config import config  # noqa: E402
from embeddings import embedding_signature, make_embedding_function  # noqa: E402
from openai import OpenAI  # noqa: E402
from rag_system import RAGSystem  # noqa: E402
from vector_store import VectorStore  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "preguntas_eval.json"
RESULTS_DIR = ROOT / "eval" / "revisiones"

CHECK_KEYS = ("responde", "correcta", "fiel", "adecuada")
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
        self.replicate = client is None and urlsplit(base_url or "").hostname == "api.replicate.com"
        self.api_key = api_key
        self.client = client
        if not self.replicate and self.client is None:
            self.client = OpenAI(api_key=api_key or "missing-key", base_url=base_url)
        self.model = model
        self.max_tokens = int(os.getenv("JUDGE_MAX_TOKENS", "1024"))

    def _replicate_text(self, user_content: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", self.model):
            raise ValueError("JUDGE_MODEL debe tener el formato propietario/modelo.")
        url = f"https://api.replicate.com/v1/models/{self.model}/predictions"
        payload = json.dumps({"input": {
            "prompt": f"{JUDGE_SYSTEM_PROMPT}\n\n{user_content}",
            "max_tokens": self.max_tokens,
            "temperature": 0,
        }}).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        request = Request(url, data=payload, headers={**headers, "Prefer": "wait=30"})
        deadline = time.monotonic() + 120
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Replicate no terminó la predicción a tiempo.")
            with urlopen(request, timeout=min(remaining, 40)) as response:
                prediction = json.load(response)
            status = prediction["status"]
            if status == "succeeded":
                output = prediction["output"]
                return output if isinstance(output, str) else "".join(output)
            if status not in {"starting", "processing"}:
                raise RuntimeError(f"Predicción de Replicate: {status}")
            prediction_id = prediction["id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", prediction_id):
                raise ValueError("ID de predicción inválido.")
            time.sleep(2)
            request = Request(
                f"https://api.replicate.com/v1/predictions/{prediction_id}",
                headers=headers,
            )

    def grade(self, question: dict, answer: str, sources: List[str]) -> Dict[str, Any]:
        """Return the judgment dict for one answer, or an error placeholder."""
        criteria = expected_criteria(question)
        user_content = (
            f"PREGUNTA:\n{question['pregunta']}\n\n"
            f"CRITERIOS ESPERADOS:\n{criteria or '(no se conocen)'}\n\n"
            f"FUENTES RECUPERADAS:\n{chr(10).join(sources) or '(ninguna)'}\n\n"
            f"RESPUESTA DEL ASISTENTE:\n{answer}"
        )
        attempts = 1 if self.replicate else JUDGE_ATTEMPTS
        reason = "El juez no devolvió un JSON válido con nota de 1 a 5."
        for attempt in range(attempts):
            try:
                if self.replicate:
                    text = self._replicate_text(user_content)
                else:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        temperature=0,
                        max_tokens=self.max_tokens,
                        messages=[
                            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                            {"role": "user", "content": user_content},
                        ],
                    )
                    text = response.choices[0].message.content or ""
                judgment = parse_judgment(text)
                if judgment:
                    judgment["veredicto"] = verdict(judgment["puntuacion"])
                    return judgment
                finish = None if self.replicate else getattr(response.choices[0], "finish_reason", None)
                if finish == "length":
                    reason = "Salida truncada por el límite de tokens."
                elif not text.strip():
                    reason = "El proveedor devolvió una respuesta vacía."
                else:
                    reason = "El juez no devolvió un JSON válido con nota de 1 a 5."
            except Exception as error:
                status = error.code if isinstance(error, HTTPError) else getattr(error, "status_code", None)
                reason = f"HTTP {status}" if status is not None else f"Error del proveedor: {type(error).__name__}"
                if status in {400, 401, 402, 403, 404, 429}:
                    break
            logger.warning("%s, intento %d: %s", question["id"], attempt + 1, reason)
            if attempt + 1 < attempts:
                time.sleep(2)
        return {
            **{key: None for key in CHECK_KEYS},
            "puntuacion": 0,
            "razon": reason,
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
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            data, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        score = data.get("puntuacion")
        if isinstance(score, str) and score in {"1", "2", "3", "4", "5"}:
            score = int(score)
        if type(score) is not int or not 1 <= score <= 5:
            continue
        return {
            **{key: data.get(key) if isinstance(data.get(key), bool) else None
               for key in CHECK_KEYS},
            "puntuacion": score,
            "razon": str(data.get("razon", "")),
        }
    return None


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


REVIEW_FIELDS = (
    "id", "pregunta", "respuesta_generada", "respuesta_correcta",
    "puntuacion_juez", "juicio_respuesta", "juicio_respuesta_juez", "razon_juez",
)
JUDGE_FIELDS = ("puntuacion_juez", "juicio_respuesta_juez", "razon_juez")


def write_review(path: Path, rows: list) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_results(rows: list) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path = RESULTS_DIR / f"judge_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def latest_review() -> Path:
    candidates = []
    for path in RESULTS_DIR.glob("retrieval_*.csv"):
        match = re.match(r"retrieval_(\d{8}_\d{6})(?:_|$)", path.stem)
        if match:
            candidates.append((match[1], path.name, path))
    if not candidates:
        sys.exit("Falta un retrieval_AAAAMMDD_HHMMSS*.csv en eval/revisiones. Usa --input-csv para elegir otro.")
    return max(candidates)[2]


def grade_csv(path: Path, questions: list, judge: LLMJudge, limit: int, ids: Set[str], retry_errors: bool = False, checkpoint: Optional[Path] = None, resume: bool = False):
    criteria = {q["id"]: q for q in questions}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=";" if header.count(";") > header.count(",") else ",")
        required = {"id", "pregunta", "respuesta_generada", "fuentes_generadas"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Faltan columnas en {path.name}: {sorted(missing)}")
        if retry_errors and "veredicto_juez" not in (reader.fieldnames or []):
            raise ValueError("--retry-errors requiere un judge_*.csv con veredicto_juez.")
        rows = [r for r in reader if checkpoint is not None or retry_errors or not ids or r["id"] in ids]
    if resume:
        with checkpoint.open(encoding="utf-8-sig", newline="") as stream:
            previous = {row["id"]: row for row in csv.DictReader(stream)}
        stable_fields = set(REVIEW_FIELDS) - set(JUDGE_FIELDS)
        for row in rows:
            saved = previous.get(row["id"])
            if saved is None or any(saved.get(key, "") != row.get(key, "") for key in stable_fields):
                raise ValueError(f"{row['id']} no coincide con el CSV de revisión. Usa el archivo original.")
            row.update({key: saved[key] for key in JUDGE_FIELDS})
        if len(previous) != len(rows):
            raise ValueError("El CSV de revisión contiene un conjunto de IDs diferente.")
    pending = [
        row for row in rows
        if (not retry_errors or row["veredicto_juez"] == "ERROR")
        and (not resume or not row.get("puntuacion_juez"))
        and (not ids or row["id"] in ids)
    ]
    if limit:
        pending = pending[:limit]
        if not retry_errors and checkpoint is None:
            rows = pending
    for row in rows:
        question = criteria.get(row["id"])
        if question is None or question["pregunta"] != row["pregunta"]:
            raise ValueError(f"Pregunta distinta o desconocida: {row['id']}. Revisa la versión del dataset.")
    if checkpoint is not None:
        write_review(checkpoint, rows)
    for position, row in enumerate(pending, start=1):
        print(f"[{position}/{len(pending)}] {row['id']}", flush=True)
        if row.get("error_respuesta") or not row["respuesta_generada"].strip():
            score, label, reason = None, "SIN_RESPUESTA", "Consulta sin respuesta válida"
        else:
            result = judge.grade(
                criteria[row["id"]], row["respuesta_generada"],
                [source for source in row["fuentes_generadas"].split("|") if source],
            )
            label, reason = result["veredicto"], result["razon"]
            score = result["puntuacion"] if label != "ERROR" else None
        algorithm = (row.get("respuesta_correcta") or "").strip()
        judge_binary = int(score >= 4) if score is not None else None
        algorithm_review = ""
        if algorithm in {"0", "1"} and judge_binary is not None:
            algorithm_review = "correcto" if int(algorithm) == judge_binary else "incorrecto"
        row.update(
            juicio_respuesta_juez=algorithm_review,
            puntuacion_juez=score,
            veredicto_juez=label,
            correcta_juez=judge_binary,
            razon_juez=reason,
        )
        if checkpoint is not None:
            write_review(checkpoint, rows)
        if label == "ERROR" and reason in {"HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "HTTP 429"}:
            print(f"Se pausa el lote por {reason}. Se conservan las notas anteriores.")
            break
    return rows


def main(limit: int = 0, ids: Optional[Set[str]] = None, input_csv: Optional[Path] = None, generate: bool = False, retry_errors: bool = False, resume_csv: Optional[Path] = None) -> list:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["preguntas"]
    if retry_errors and (generate or input_csv is None):
        sys.exit("--retry-errors requiere --input-csv con un CSV del juez.")
    if not generate:
        input_csv = input_csv or latest_review()
        if not input_csv.is_file():
            sys.exit(f"CSV no encontrado: {input_csv}")
        print(f"CSV seleccionado: {input_csv}", flush=True)
    if resume_csv is not None and (generate or retry_errors or not resume_csv.is_file()):
        sys.exit("--resume-csv requiere un CSV de revisión existente en modo lectura de respuestas.")
    if resume_csv is not None and resume_csv.resolve() == input_csv.resolve():
        sys.exit("El CSV original y el de revisión deben ser archivos distintos.")
    judge_model = os.getenv("JUDGE_MODEL", config.LLM_MODEL)
    judge = LLMJudge(
        api_key=os.getenv("JUDGE_API_KEY") or config.LLM_API_KEY,
        model=judge_model,
        base_url=os.getenv("JUDGE_BASE_URL") or config.LLM_BASE_URL,
    )
    if input_csv is not None:
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        checkpoint = resume_csv or RESULTS_DIR / f"revision_{stamp}.csv"
        print(f"CSV de revisión: {checkpoint}", flush=True)
        rows = grade_csv(input_csv, questions, judge, limit, ids or set(),
                         retry_errors, checkpoint, resume_csv is not None)
        comparable = [r for r in rows if (r.get("juicio_respuesta") or "").strip().lower()
                      in {"correcto", "incorrecto"} and r.get("juicio_respuesta_juez")]
        differences = [r["id"] for r in comparable
                       if r["juicio_respuesta"].strip().lower() != r["juicio_respuesta_juez"]]
        print(f"Coincidencias: {len(comparable) - len(differences)}/{len(comparable)} filas comparables.")
        print("IDs discrepantes:", ", ".join(differences) or "ninguno")
    else:
        rows = evaluate(questions, build_rag_system(), judge, limit, ids or set())
        summarize(rows, judge_model)
    if rows:
        print("CSV guardado:", checkpoint if input_csv is not None else save_results(rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--limit", type=int, default=0, help="solo las N primeras preguntas"
    )
    parser.add_argument(
        "--ids", nargs="+", default=[], help="solo estas ids, p. ej. p05 s02"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true", help="Generar respuestas nuevas")
    mode.add_argument("--input-csv", type=Path, help="Puntuar las respuestas guardadas del benchmark")
    parser.add_argument("--retry-errors", action="store_true", help="Reintentar solo las filas ERROR de un CSV del juez")
    parser.add_argument("--resume-csv", type=Path, help="Continuar un CSV de revisión sin repetir notas válidas")
    args = parser.parse_args()
    main(args.limit, set(args.ids), args.input_csv, args.generate, args.retry_errors, args.resume_csv)
