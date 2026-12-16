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
FIELDS = ("respuesta", "estado", "latencia_ms",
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
    bank = read_json(ROOT / "preguntas_cliente_v1.json")["preguntas"]
    questions = [(q["id"], q["pregunta"]) for q in bank]
    topics = dict.fromkeys(q["tema"] for q in bank)
    details = {q["id"]: dict(id=q["id"], tema=q["tema"], pregunta=q["pregunta"]) for q in bank}
    notes = {}
    for row in read_csv(judgments):
        key = (row["version"], row["id"])
        if key[0] in versions:
            if key in notes:
                raise ValueError(f"Nota duplicada: {key}")
            notes[key] = row


    for version, (source, _) in versions.items():
        rows = read_csv(source)
        if [(r["id"], r["pregunta"]) for r in rows] != questions:
            raise ValueError(f"{version}: preguntas ausentes o distintas.")
        for row in rows:
            qid = row["id"]
            status = row["estado_respuesta"]
            note = notes.get((version, qid), {}) if qid in sample else {}
            if qid in sample and (note.get("respuesta") != row["respuesta"] or note.get("adecuada") not in {"0", "1"}):
                raise ValueError(f"{version}/{qid}: falta una nota válida sobre esta respuesta.")
            values = dict(
                respuesta=row["respuesta"],
                estado=status, latencia_ms=row["latencia_ms"], accion_esperada=row["accion_esperada"],
                puntuacion_juez=note.get("puntuacion", ""), adecuada_juez=note.get("adecuada", ""),
                razon_juez=note.get("razon", ""),
                commit=manifests[version]["commit"],
                configuracion=json.dumps({k: manifests[version][k] for k in SETTINGS}, ensure_ascii=False),
                origen=f"{BASELINE}:eval/benchmark_cliente/v0.csv" if version == "v0" else str(source.relative_to(REPO)),
            )
            details[qid].update({f"{version}_{field}": value for field, value in values.items()})

    samples = list(details.values())
    summary = [summarize(topic, [row for row in samples if row["tema"] == topic]) for topic in topics]
    total = summarize("Total", samples)
    summary.append(total)

    output.mkdir(parents=True, exist_ok=True)
    fields = ("id", "tema", "pregunta") + tuple(f"{version}_{field}" for field in FIELDS for version in versions)
    write_csv(output / "resultados.csv", fields, samples)
    write_csv(output / "resumen_por_tema.csv", total.keys(), summary)

    def global_cell(version):
        return (
            total[f"{version}_con_texto"], total[f"{version}_vacias"], total[f"{version}_errores"],
            total[f"{version}_latencia_mediana_s"] or "-", total[f"{version}_adecuadas_juez"],
        )

    a, b = global_cell("v0"), global_cell("v3")
    table = [
        "| Tema | Con texto V0 | Con texto V3 | Adecuadas V0 | Adecuadas V3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        n = row["preguntas"]
        coverage = [f'{row[f"{v}_con_texto"]}/{n}' for v in versions]
        quality = [
            f'{row[f"{v}_adecuadas_juez"]}/{row[f"{v}_revisadas_juez"]}'
            if row[f"{v}_revisadas_juez"] else "—"
            for v in versions
        ]
        table.append("| " + " | ".join([row["tema"], *coverage, *quality]) + " |")

    lines = [
        "# Furniro · Versión inicial y final", "",
        f"Las dos versiones recibieron las mismas {len(questions)} consultas. El juez valoró la misma muestra de {len(sample)} por versión.", "",
        "| Métrica | V0 · Inicial | V3 · Final |", "|---|---:|---:|",
        f"| Respuestas con texto | {a[0]}/{len(questions)} | {b[0]}/{len(questions)} |",
        f"| Respuestas vacías | {a[1]} | {b[1]} |",
        f"| Errores técnicos | {a[2]} | {b[2]} |",
        f"| Latencia mediana con texto | {a[3]} s | {b[3]} s |",
        f"| Adecuadas según el juez, en la muestra | {a[4]}/{len(sample)} | {b[4]}/{len(sample)} |", "",
        "Recibir texto mide la ejecución. La calidad automática se estima sobre la muestra. "
        "Si cambiaron los datos en V3, los criterios de esa versión deben haberse revisado antes de puntuar.", "",
        "## Desglose por tema", "",
        *table, "",
        "Los veredictos por tema describen solo los casos revisados. La muestra fue intencional.", "",
        "[Respuestas y procedencia](resultados.csv) · [Métricas por tema](resumen_por_tema.csv)", "",
    ]
    (output / "RESULTADOS.md").write_text("\n".join(lines), encoding="utf-8")



def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(topic, rows):
    result = {"tema": topic, "preguntas": len(rows)}
    for version in ("v0", "v3"):
        times = [
            float(row[f"{version}_latencia_ms"]) / 1000
            for row in rows if row[f"{version}_estado"] == "con_respuesta"
        ]
        blanks = sum(row[f"{version}_estado"] == "sin_respuesta" for row in rows)
        notes = [row[f"{version}_adecuada_juez"] for row in rows]
        result.update({
            f"{version}_con_texto": len(times),
            f"{version}_vacias": blanks,
            f"{version}_errores": len(rows) - len(times) - blanks,
            f"{version}_latencia_mediana_s": f"{statistics.median(times):.2f}" if times else "",
            f"{version}_revisadas_juez": sum(note in {"0", "1"} for note in notes),
            f"{version}_adecuadas_juez": notes.count("1"),
        })
    return result


def main():
    global ROOT
    parser = argparse.ArgumentParser(description="Ejecutar V3 y reunir las métricas de V0 y V3.")
    parser.add_argument("--candidate", help="Rama o hash. Por defecto, el último commit publicado en develop.")
    args = parser.parse_args()
    git = ["git", "-C", str(REPO)]
    candidate = args.candidate
    try:
        if candidate is None:
            subprocess.run(
                [*git, "fetch", "origin", "refs/heads/develop:refs/remotes/origin/develop"],
                check=True,
            )
            candidate = "refs/remotes/origin/develop"
        commit = subprocess.check_output(
            [*git, "rev-parse", "--verify", f"{candidate}^{{commit}}"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        parser.exit(1, "No se pudo seleccionar V3. Revisa la salida de Git.\n")
    print(f"V3: {commit} ({candidate})", flush=True)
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
    print("Resultados en eval/benchmark_cliente/ (RESULTADOS.md, resultados.csv y resumen_por_tema.csv)")


if __name__ == "__main__":
    main()
