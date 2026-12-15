"""Publica una comparativa legible de V0 y V3 a partir de resultados guardados."""

import argparse
import csv
import json
import statistics
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BASELINE = "d01651e5bcb359ed6df1f402b02bedc53fca12157644fe58c7c61e3ad75e94ed"
SETTINGS = ("modelo", "proveedor_llm", "embeddings", "configuracion")
FIELDS = ("version", "id", "pregunta", "respuesta", "estado", "latencia_ms",
          "accion_esperada", "puntuacion_juez", "adecuada_juez", "razon_juez",
          "commit", "configuracion", "origen")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def consolidate(candidate, judgments, output):
    versions = {
        "v0": (ROOT / "v0.csv", ROOT / "v0_config.json"),
        "v3": (candidate / "candidato.csv", candidate / "candidato_config.json"),
    }
    manifests = {v: read_json(paths[1]) for v, paths in versions.items()}
    if any(m.get("modo") != "real" for m in manifests.values()):
        raise ValueError("Se requieren dos ejecuciones reales.")
    if any(manifests["v0"][key] != manifests["v3"][key] for key in SETTINGS):
        raise ValueError("Las configuraciones de V0 y V3 difieren.")

    sample = set(read_json(ROOT / "muestra_juez.json")["ids"])
    questions = [(q["id"], q["pregunta"]) for q in read_json(ROOT / "preguntas_cliente_v1.json")["preguntas"]]
    notes = {}
    for row in read_csv(judgments):
        key = (row["version"], row["id"])
        if key[0] in versions:
            if key in notes:
                raise ValueError(f"Nota duplicada: {key}")
            notes[key] = row

    combined, metrics = [], {}
    for version, (source, _) in versions.items():
        rows = read_csv(source)
        if [(r["id"], r["pregunta"]) for r in rows] != questions:
            raise ValueError(f"{version}: preguntas ausentes o distintas.")
        times = []
        approved = 0
        blanks = errors = 0
        for row in rows:
            qid = row["id"]
            status = row["estado_respuesta"]
            if status == "con_respuesta":
                times.append(float(row["latencia_ms"]) / 1000)
            elif status == "sin_respuesta":
                blanks += 1
            else:
                errors += 1
            note = notes.get((version, qid), {}) if qid in sample else {}
            if qid in sample and (note.get("respuesta") != row["respuesta"] or note.get("adecuada") not in {"0", "1"}):
                raise ValueError(f"{version}/{qid}: falta una nota válida sobre esta respuesta.")
            approved += note.get("adecuada") == "1"
            combined.append(dict(
                version=version, id=qid, pregunta=row["pregunta"], respuesta=row["respuesta"],
                estado=status, latencia_ms=row["latencia_ms"], accion_esperada=row["accion_esperada"],
                puntuacion_juez=note.get("puntuacion", ""), adecuada_juez=note.get("adecuada", ""),
                razon_juez=note.get("razon", ""),
                commit=manifests[version]["commit"],
                configuracion=json.dumps({k: manifests[version][k] for k in SETTINGS}, ensure_ascii=False),
                origen=f"{BASELINE}:eval/benchmark_cliente/v0.csv" if version == "v0" else str(source.relative_to(REPO)),

            ))
        metrics[version] = (len(times), blanks, errors, f"{statistics.median(times):.2f} s" if times else "—", approved)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "resultados.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(combined)
    a, b = metrics["v0"], metrics["v3"]
    lines = [
        "# Furniro · Versión inicial y final", "",
        f"Las dos versiones recibieron las mismas {len(questions)} consultas. El juez valoró la misma muestra de {len(sample)} por versión.", "",
        "| Métrica | V0 · Inicial | V3 · Final |", "|---|---:|---:|",
        f"| Respuestas con texto | {a[0]}/{len(questions)} | {b[0]}/{len(questions)} |",
        f"| Respuestas vacías | {a[1]} | {b[1]} |",
        f"| Errores técnicos | {a[2]} | {b[2]} |",
        f"| Latencia mediana con texto | {a[3]} | {b[3]} |",
        f"| Adecuadas según el juez, en la muestra | {a[4]}/{len(sample)} | {b[4]}/{len(sample)} |", "",
        "Recibir texto mide la ejecución. La calidad automática se estima sobre la muestra. "
        "Si cambiaron los datos en V3, los criterios de esa versión deben haberse revisado antes de puntuar.", "",
        "[Datos, configuración y procedencia](resultados.csv)", "",
    ]
    (output / "RESULTADOS.md").write_text("\n".join(lines), encoding="utf-8")



def main():
    global ROOT
    parser = argparse.ArgumentParser(description="Ejecutar V3 y reunir las métricas de V0 y V3.")
    parser.add_argument("--candidate", required=True, help="Rama o hash de la versión final.")
    args = parser.parse_args()
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--verify", f"{args.candidate}^{{commit}}"], text=True
    ).strip()
    work = REPO / "eval" / "resultados" / f"final_{commit[:12]}"
    work.mkdir(parents=True, exist_ok=True)
    marker = work / "commit.txt"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() != commit:
        parser.error("La carpeta pertenece a otro commit.")
    marker.write_text(commit, encoding="utf-8")
    ROOT = work / "eval" / "benchmark_cliente"
    if not (ROOT / "v0.csv").is_file():
        archive = work / "benchmark_original.tar"
        subprocess.run(["git", "-C", str(REPO), "archive", "-o", str(archive), BASELINE,
                        "eval/benchmark_cliente"], check=True)
        with tarfile.open(archive) as stream:
            stream.extractall(work, filter="data")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "eval")
    env["JUDGE_MAX_TOKENS"] = "2048"
    runs = ROOT.parent / "resultados"
    # The archived runner accepts a pre-created, empty destination.
    run = runs / "piloto_real_v3"
    csv_path = run / "candidato.csv"
    already_done = csv_path.is_file() and len(read_csv(csv_path)) == 80
    if not already_done:
        subprocess.run([sys.executable, "-B", str(ROOT / "ejecutar_benchmark.py"),
                        "--repo", str(REPO), "--candidate", commit, "--real", "--full",
                        "--continue-run", str(run)], check=True)
    notes = work / "notas_juez.csv"
    if not notes.exists():
        notes.write_bytes((ROOT / "valoracion_juez_v0_v2.csv").read_bytes())
    subprocess.run([sys.executable, "-B", str(ROOT / "evaluar_respuestas.py"),
                    "--candidate-dir", str(run), "--output", str(notes), "--resume"],
                   env=env, check=True)
    consolidate(run, notes, REPO / "eval" / "benchmark_cliente")
    print("Resultados en eval/benchmark_cliente/RESULTADOS.md y resultados.csv")


if __name__ == "__main__":
    main()
