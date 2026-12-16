"""Rebuild the published V0-V3 comparison including every version (V0, V1, V2, V3).

Reads:
- eval/benchmark_cliente/versiones/v{0,1,2}.csv        (80 real answers each)
- eval/benchmark_cliente/versiones/v{0,1,2}_config.json
- eval/benchmark_cliente/versiones/juez_v0_v2.csv      (judge notes, v0/v1/v2)
- eval/benchmark_cliente/resultados.csv                (v3 columns + id->tema)

Writes (overwrites, review with git diff before committing):
- eval/benchmark_cliente/RESULTADOS.md
- eval/benchmark_cliente/resultados.csv
- eval/benchmark_cliente/resumen_por_tema.csv

Usage:
    uv run python eval/consolidar_versiones.py
"""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BC = ROOT / "benchmark_cliente"
VERSIONS = ("v0", "v1", "v2", "v3")
FIELDS = ("respuesta", "estado", "latencia_ms", "accion_esperada",
          "puntuacion_juez", "adecuada_juez", "razon_juez",
          "commit", "configuracion", "origen")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_inputs():
    published = read_csv(BC / "resultados.csv")
    rows_v3 = {r["id"].strip(): r for r in published}

    answers, configs = {}, {}
    for v in ("v0", "v1", "v2"):
        answers[v] = {r["id"]: r for r in read_csv(BC / "versiones" / f"{v}.csv")}
        configs[v] = json.loads(
            (BC / "versiones" / f"{v}_config.json").read_text(encoding="utf-8"))
    answers["v3"] = rows_v3

    notes = {}
    for r in read_csv(BC / "versiones" / "juez_v0_v2.csv"):
        key = (r["version"], r["id"])
        if key in notes:
            raise ValueError(f"Nota duplicada: {key}")
        notes[key] = r
    return rows_v3, answers, configs, notes


def build_details(rows_v3, answers, configs, notes):
    details = {}
    for rid, row_v3 in rows_v3.items():
        details[rid] = dict(id=rid, tema=row_v3["tema"],
                            pregunta=row_v3["pregunta"])
    for v in VERSIONS:
        if v == "v3":
            commit = row_v3["v3_commit"]
            config = row_v3["v3_configuracion"]
            origen = row_v3["v3_origen"]
        else:
            commit = configs[v]["commit"][:12] + "…"
            config = json.dumps(
                {k: configs[v][k] for k in
                 ("modelo", "proveedor_llm", "embeddings", "configuracion")},
                ensure_ascii=False)
            origen = f"eval/benchmark_cliente/versiones/{v}.csv"
        for rid, detail in details.items():
            if v == "v3":
                row = rows_v3[rid]
                answer = dict(respuesta=row["v3_respuesta"],
                              estado=row["v3_estado"],
                              latencia_ms=row["v3_latencia_ms"],
                              accion_esperada=row["v3_accion_esperada"],
                              puntuacion_juez=row["v3_puntuacion_juez"],
                              adecuada_juez=row["v3_adecuada_juez"],
                              razon_juez=row["v3_razon_juez"])
            else:
                row = answers[v][rid]
                note = notes.get((v, rid), {})
                answer = dict(respuesta=row["respuesta"],
                              estado=row["estado_respuesta"],
                              latencia_ms=row["latencia_ms"],
                              accion_esperada=row["accion_esperada"],
                              puntuacion_juez=note.get("puntuacion", ""),
                              adecuada_juez=note.get("adecuada", ""),
                              razon_juez=note.get("razon", ""))
            answer.update(commit=commit, configuracion=config, origen=origen)
            detail.update({f"{v}_{f}": answer[f] for f in FIELDS})
    return details


def summarize(topic, rows):
    result = {"tema": topic, "preguntas": len(rows)}
    for v in VERSIONS:
        times = [float(r[f"{v}_latencia_ms"]) / 1000 for r in rows
                 if r[f"{v}_estado"] == "con_respuesta"]
        result.update({
            f"{v}_con_texto": len(times),
            f"{v}_vacias": sum(r[f"{v}_estado"] == "sin_respuesta" for r in rows),
            f"{v}_errores": len(rows) - len(times) -
                            sum(r[f"{v}_estado"] == "sin_respuesta" for r in rows),
            f"{v}_latencia_mediana_s": f"{statistics.median(times):.2f}" if times else "",
            f"{v}_revisadas_juez": sum(r[f"{v}_adecuada_juez"] in ("0", "1")
                                       for r in rows),
            f"{v}_adecuadas_juez": sum(r[f"{v}_adecuada_juez"] == "1"
                                       for r in rows),
        })
    return result


def write_outputs(details):
    fields = ["id", "tema", "pregunta"] + [
        f"{v}_{f}" for v in VERSIONS for f in FIELDS]
    samples = list(details.values())
    write_csv(BC / "resultados.csv", fields, samples)

    topics = list(dict.fromkeys(r["tema"] for r in samples if r["tema"]))
    summary = [summarize(t, [r for r in samples if r["tema"] == t])
               for t in topics]
    total = summarize("Total", samples)
    summary.append(total)
    write_csv(BC / "resumen_por_tema.csv", total.keys(), summary)

    n = len(samples)
    lines = [
        "# Furniro · Evolución completa V0 → V3", "",
        f"Las cuatro versiones recibieron las mismas {n} consultas. "
        "El juez valoró la misma muestra de 16 por versión.", "",
        "| Métrica | " + " | ".join(f"{v.upper()}" for v in VERSIONS) + " |",
        "|---|" + "---:|" * len(VERSIONS),
    ]
    for label, key, suffix in (
            ("Respuestas con texto", "con_texto", f"/{n}"),
            ("Respuestas vacías", "vacias", ""),
            ("Errores técnicos", "errores", ""),
            ("Latencia mediana con texto (s)", "latencia_mediana_s", ""),
            ("Adecuadas según el juez, en la muestra", "adecuadas_juez", "/16")):
        cells = []
        for v in VERSIONS:
            cell = total[f"{v}_{key}"]
            if key == "latencia_mediana_s":
                cells.append(f"{cell} s" if cell else "-")
            elif key == "adecuadas_juez":
                cells.append(f"{cell}/{total[f'{v}_revisadas_juez']}")
            elif suffix:
                cells.append(f"{cell}{suffix}")
            else:
                cells.append(str(cell))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Recibir texto mide la ejecución. La calidad automática se estima "
        "sobre la muestra. Cuando el juez no devolvió puntuación "
        "(c012/c028/c038/c052 en V0, c028 en V1 y V2, c005 en V3) la respuesta "
        "se contó como no adecuada.", "",
        "## Desglose por tema", "",
        "| Tema | " +
        " | ".join(f"Con texto {v.upper()}" for v in VERSIONS) + " | " +
        " | ".join(f"Adecuadas {v.upper()}" for v in VERSIONS) + " |",
        "|---|" + "---:|" * 8,
    ]
    for row in summary[:-1]:
        k = row["preguntas"]
        cov = [f"{row[f'{v}_con_texto']}/{k}" for v in VERSIONS]
        quality = [f"{row[f'{v}_adecuadas_juez']}/{row[f'{v}_revisadas_juez']}"
                   if row[f"{v}_revisadas_juez"] else "—" for v in VERSIONS]
        lines.append("| " + " | ".join([row["tema"], *cov, *quality]) + " |")
    lines += [
        "", "| **Total** | " + " | ".join(
            f"{total[f'{v}_con_texto']}/{n}" for v in VERSIONS) + " | " +
        " | ".join(f"{total[f'{v}_adecuadas_juez']}/"
                   f"{total[f'{v}_revisadas_juez']}" for v in VERSIONS) + " |", "",
        "Procedencia: V0 `d3b0941`, V1 `05cd414`, V2 `ed8c4c1`, V3 `887a6e4` "
        "(ver `versiones/*_config.json` y `resultados.csv`).", "",
        "[Respuestas y procedencia](resultados.csv) · "
        "[Métricas por tema](resumen_por_tema.csv)", "",
    ]
    (BC / "RESULTADOS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    details = build_details(*load_inputs())
    write_outputs(details)
    print(f"Actualizados RESULTADOS.md, resultados.csv y resumen_por_tema.csv "
          f"con {len(details)} preguntas × {len(VERSIONS)} versiones.")


if __name__ == "__main__":
    main()