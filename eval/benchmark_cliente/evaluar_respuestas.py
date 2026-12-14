"""Puntúa las respuestas guardadas del benchmark de cliente."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ("version", "id", "pregunta", "respuesta", "accion_esperada", "puntuacion", "adecuada", "razon")


def grade_saved(version, row, reference, judge):
    question = {"id": row["id"], "pregunta": row["pregunta"],
                "notas": reference["criterio"]}
    score, passed = "", ""
    if row["estado_respuesta"] == "error":
        reason = "ERROR de ejecución del chatbot"
    elif row["estado_respuesta"] == "sin_respuesta":
        passed, reason = 0, "El chatbot no devolvió texto"
    else:
        judgment = judge.grade(question, row["respuesta"], row["fuentes"].split("|") if row["fuentes"] else [])
        reason = judgment["razon"]
        if judgment["veredicto"] != "ERROR":
            score = judgment["puntuacion"]
            passed = int(score >= 4)
        else:
            reason = f"ERROR del juez: {reason}"
    return {"version": version, "id": row["id"], "pregunta": row["pregunta"],
            "respuesta": row["respuesta"], "accion_esperada": reference["accion"],
            "puntuacion": score, "adecuada": passed, "razon": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", required=True, help="IDs comunes a las tres versiones")
    parser.add_argument("--run-dir", type=Path, default=ROOT,
                        help="Carpeta de la ejecución que contiene v0.csv, v1.csv y v2.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "valoracion_juez.csv")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT.parent))
    from eval_judge import LLMJudge, config

    reference = json.loads((ROOT / "referencias_cliente_v1.json").read_text(encoding="utf-8"))
    refs = {item["id"]: item for item in reference["referencias"]}
    inputs = []
    for version in reference["versiones"]:
        with (args.run_dir / f"{version}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["id"]: row for row in csv.DictReader(stream)}
        for key in dict.fromkeys(args.ids):
            if key not in rows or key not in refs or rows[key]["criterio"] != refs[key][version]["criterio"]:
                parser.error(f"{version}/{key}: fila ausente o referencia distinta.")
            inputs.append((version, rows[key], refs[key][version]))
    judge = LLMJudge(os.getenv("JUDGE_API_KEY") or config.LLM_API_KEY,
                     os.getenv("JUDGE_MODEL") or config.LLM_MODEL,
                     os.getenv("JUDGE_BASE_URL") or config.LLM_BASE_URL)
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for version, row, ref in inputs:
            writer.writerow(grade_saved(version, row, ref, judge))
            stream.flush()
    print(args.output)


if __name__ == "__main__":
    main()
