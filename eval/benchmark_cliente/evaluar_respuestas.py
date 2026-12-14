"""Puntúa las respuestas guardadas del benchmark de cliente."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ("version", "id", "pregunta", "respuesta", "accion_esperada", "puntuacion", "adecuada", "razon")

PILOT_EVIDENCE = {
    ("v1", "c012"): (
        "El seed.sql incluye el Escritorio Fiord, pero su descripción carece de dimensiones. "
        "Los límites son largo ≤ 120 cm y fondo ≤ 60 cm. La ausencia de medidas impide "
        "confirmar el encaje o descartar todo el catálogo."
    ),
    ("v2", "c012"): (
        "Ficha verificada FUR-ESC-044 (seed.sql y data_final.csv): Escritorio Fiord, "
        "120 cm de largo, 50 cm de fondo, 75 cm de alto, metal, blanco, "
        "235,95 € con IVA y 6 unidades en el snapshot. La referencia interpreta las dos "
        "medidas de la pregunta como máximos: largo ≤ 120 cm y fondo ≤ 60 cm."
    ),
    ("v2", "c043"): (
        "Entrega y montaje, sección Entrega: lámparas, 3 a 5 días laborables desde la compra. "
        "Esa sección menciona 8 € con IVA. Pedidos y envíos, Coste del envío, "
        "indica gratuidad por encima de 150 €. Distingue el plazo correcto de "
        "una afirmación demasiado general sobre el precio."
    ),
}


def grade_saved(version, row, reference, judge):
    instructions = (
        "Los nombres de las fuentes identifican documentos o productos; su texto completo no está "
        "disponible. Usa los criterios y la evidencia verificada de esta versión para valorar los "
        "hechos. No presupongas que un dato es falso por no aparecer en un nombre. "
        "Distingue reconocer que falta información de afirmar que un producto no existe."
        " Interpreta «hasta» y «como máximo» como límites inclusivos, «menos de» como "
        "límite estricto y «exactamente» como igualdad. Convierte unidades antes de comparar."
    )
    evidence = PILOT_EVIDENCE.get((version, row["id"]))
    question = {"id": row["id"], "pregunta": row["pregunta"],
                "notas": f"{instructions}\nCriterio: {reference['criterio']}"}
    if evidence:
        question["notas"] += f"\nEvidencia verificada en los datos: {evidence}"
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
    parser.add_argument("--ids", nargs="+", help="Seleccionar IDs; por defecto se usa la muestra fija")
    parser.add_argument("--candidate-dir", type=Path, help="Carpeta que contiene candidato.csv de V3")
    parser.add_argument("--resume", action="store_true", help="Añadir solo las filas pendientes al CSV existente")
    parser.add_argument("--run-dir", type=Path, default=ROOT,
                        help="Carpeta de la ejecución que contiene v0.csv, v1.csv y v2.csv")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "resultados" / "valoracion_muestra.csv")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT.parent))
    from eval_judge import LLMJudge, config

    reference = json.loads((ROOT / "referencias_cliente_v1.json").read_text(encoding="utf-8"))
    refs = {item["id"]: item for item in reference["referencias"]}
    ids = args.ids or json.loads((ROOT / "muestra_juez.json").read_text(encoding="utf-8"))["ids"]
    inputs = []
    versions = {v: args.run_dir / f"{v}.csv" for v in reference["versiones"]}
    if args.candidate_dir:
        versions["v3"] = args.candidate_dir / "candidato.csv"
    for version, path in versions.items():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["id"]: row for row in csv.DictReader(stream)}
        for key in dict.fromkeys(ids):
            ref = refs[key]["v2" if version == "v3" else version]
            if key not in rows or rows[key]["criterio"] != ref["criterio"]:
                parser.error(f"{version}/{key}: fila ausente o referencia distinta.")
            inputs.append((version, rows[key], ref))
    previous = {}
    if args.resume:
        with args.output.open(encoding="utf-8-sig", newline="") as stream:
            previous = {(r["version"], r["id"]): r for r in csv.DictReader(stream)}
        for version, row, _ in inputs:
            saved = previous.get((version, row["id"]))
            if saved is not None and saved["respuesta"] != row["respuesta"]:
                parser.error(f"{version}/{row['id']}: la respuesta cambió; usa otro CSV de salida.")
    judge = LLMJudge(os.getenv("JUDGE_API_KEY") or config.LLM_API_KEY,
                     os.getenv("JUDGE_MODEL") or config.LLM_MODEL,
                     os.getenv("JUDGE_BASE_URL") or config.LLM_BASE_URL)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("a" if args.resume else "x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not args.resume:
            writer.writeheader()
        for version, row, ref in inputs:
            if (version, row["id"]) in previous:
                continue
            result = grade_saved(version, row, ref, judge)
            print(version, row["id"], result["adecuada"], flush=True)
            if result["razon"].startswith("ERROR del juez"):
                print(result["razon"], "Se conserva el progreso. Reanuda cuando esté resuelto.")
                break
            writer.writerow(result)
            stream.flush()
    print(args.output)


if __name__ == "__main__":
    main()
