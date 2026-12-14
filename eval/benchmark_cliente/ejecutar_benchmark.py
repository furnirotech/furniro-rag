"""Prueba comparativa aislada del benchmark de Furniro."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
COMMON = {
    "LLM_TEMPERATURE": "0",
    "LLM_MAX_TOKENS": "800",
    "MAX_TOOL_ROUNDS": "2",
    "MAX_RESULTS": "5",
    "MAX_PRODUCT_RESULTS": "5",
    "POLICY_CHUNK_SIZE": "800",
    "FULLSTACK_API_URL": "",
}
PILOT_IDS = ("c041", "c043", "c012", "c038", "c080")
EXPECTED_COUNTS = {"v0": (80, 4), "v1": (80, 21), "v2": (80, 38)}


def build_pilot_index(rag, version):
    store = rag.vector_store
    expected_products, expected_policies = EXPECTED_COUNTS.get(version, (None, None))

    def resumable_add(collection, add, expected):
        def upsert(items):
            if expected is not None and len(items) != expected:
                raise ValueError(f"{collection.name}: se esperaban {expected} registros y hay {len(items)}.")
            if expected is not None and collection.count() == expected:
                print(f"{version}: se conserva {collection.name} ({expected} registros).", flush=True)
                return
            for attempt in range(3):
                try:
                    add(items)
                    return
                except Exception as error:
                    if getattr(error, "status_code", None) != 429 or attempt == 2:
                        raise
                    print(f"{version}: Gemini limitó {collection.name}. Esperando 65 segundos.", flush=True)
                    time.sleep(65)
        return upsert

    store.add_products = resumable_add(store.products, store.add_products, expected_products)
    store.add_policy_chunks = resumable_add(store.policies, store.add_policy_chunks, expected_policies)
    return rag.build_index()


def load_inputs(full=False):
    questions = json.loads((ROOT / "preguntas_cliente_v1.json").read_text(encoding="utf-8"))["preguntas"]
    gold = json.loads((ROOT / "referencias_cliente_v1.json").read_text(encoding="utf-8"))
    refs = {item["id"]: item for item in gold["referencias"]}
    if len(questions) != 80 or len(refs) != 80 or set(refs) != {q["id"] for q in questions}:
        raise ValueError("El cuestionario y las referencias deben compartir los 80 IDs.")
    by_id = {q["id"]: q for q in questions}
    return questions if full else [by_id[i] for i in PILOT_IDS], refs, gold["versiones"]


def run_version(snapshot, run_dir, repo, version, commit, live, full=False):
    from dotenv import dotenv_values

    env_file = dotenv_values(repo / ".env") if live else {}
    settings = {key: value for key, value in env_file.items()
                if key in {"LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "EMBEDDING_PROVIDER",
                           "EMBEDDING_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY"}
                and value is not None}
    if live and not all(settings.get(key) for key in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL")):
        raise ValueError("Configura LLM_API_KEY, LLM_MODEL y LLM_BASE_URL en el .env.")
    os.environ.update({
        **settings, **COMMON,
        "SEED_PATH": str(snapshot / "data" / "seed.sql"),
        "POLICIES_PATH": str(snapshot / "data" / "politicas"),
        "ENRICHMENT_PATH": str(snapshot / "data" / "procesado" / "data_final.csv"),
        "CHROMA_PATH": str(snapshot / "benchmark_index"),
    })
    sys.path.insert(0, str(snapshot / "backend"))
    from config import config
    from rag_system import RAGSystem

    questions, references, _ = load_inputs(full)
    options = {}
    if not live:
        sys.path.insert(0, str(snapshot / "backend" / "tests"))
        from conftest import FakeEmbedding, FakeLLM, completion
        options = {
            "embedding_function": FakeEmbedding(),
            "llm_client": FakeLLM([completion(content=f"Respuesta simulada {q['id']}") for q in questions]),
        }
    rag = RAGSystem(config, **options)
    counts = build_pilot_index(rag, version)
    info = {
        "version": version, "commit": commit, "modo": "real" if live else "simulado",
        "modelo": config.LLM_MODEL if live else "simulado",
        "proveedor_llm": urlsplit(config.LLM_BASE_URL).hostname if live else None,
        "embeddings": config.EMBEDDING_MODEL if live else "simulados",
        "configuracion": COMMON,
        "indice": counts,
        "referencias": "V2 provisionales; revisar si cambiaron los datos" if version == "candidato" else version,
    }
    (run_dir / f"{version}_config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(version, counts, flush=True)
    columns = ["id", "pregunta", "accion_esperada", "criterio", "respuesta", "fuentes", "latencia_ms", "error",
               "estado_respuesta", "ranking", "error_ranking"]
    result_path = run_dir / f"{version}.csv"
    previous = {}
    if result_path.exists():
        with result_path.open(encoding="utf-8-sig", newline="") as stream:
            previous = {row["id"]: row for row in csv.DictReader(stream)}
    for q in questions:
            reference = references[q["id"]]["v2" if version == "candidato" else version]
            row = previous.get(q["id"], {})
            if row.get("pregunta") != q["pregunta"] or row.get("error"):
                started = time.perf_counter()
                try:
                    answer, sources = rag.query(q["pregunta"])
                    error = ""
                except Exception as exc:
                    answer, sources, error = "", [], type(exc).__name__
                row = {"respuesta": answer, "fuentes": "|".join(sources),
                       "latencia_ms": round((time.perf_counter() - started) * 1000, 2), "error": error}
            status = "error" if row["error"] else "con_respuesta" if row["respuesta"].strip() else "sin_respuesta"
            row.update(id=q["id"], pregunta=q["pregunta"], accion_esperada=reference["accion"],
                       criterio=reference["criterio"], estado_respuesta=status)
            source = references[q["id"]]["fuente"] or ""
            if full and reference["accion"] == "resolver" and source and (not row.get("ranking") or row.get("error_ranking")):
                try:
                    store = rag.vector_store
                    found = (store.search_products if "seed.sql" in source else store.search_policies)(q["pregunta"], limit=5)
                    row["ranking"] = json.dumps([
                        {"metadata": metadata, "fragmento": document}
                        for metadata, document in zip(found.metadata, found.documents)
                    ], ensure_ascii=False)
                    row["error_ranking"] = str(getattr(found, "error", "") or "")
                except Exception as exc:
                    row["error_ranking"] = type(exc).__name__
            previous[q["id"]] = row
            temporary = result_path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(previous[x["id"]] for x in questions if x["id"] in previous)
            temporary.replace(result_path)
            print(f"{version} {q['id']}: {status}", flush=True)
            if live and full:
                time.sleep(2)


def write_comparison(run_dir):
    fields = ("version", "commit", "preguntas", "con_texto", "vacias", "errores", "latencia_mediana_ms")
    questions, _, _ = load_inputs(full=True)
    expected_ids = [q["id"] for q in questions]
    compared = []
    baseline_settings = None
    for version in ("v0", "v1", "v2", "candidato"):
        directory = run_dir if version == "candidato" else ROOT
        with (directory / f"{version}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [row["id"] for row in rows] != expected_ids:
            raise ValueError(f"{version}: faltan preguntas o el orden difiere.")
        config = json.loads((directory / f"{version}_config.json").read_text(encoding="utf-8"))
        settings = tuple(config[key] for key in ("modo", "modelo", "proveedor_llm", "embeddings", "configuracion"))
        if baseline_settings is None:
            baseline_settings = settings
        elif settings != baseline_settings:
            raise ValueError(f"{version}: la configuración difiere. El CSV individual queda guardado.")
        answered = [float(row["latencia_ms"]) for row in rows if row["estado_respuesta"] == "con_respuesta"]
        compared.append(dict(
            version="v3" if version == "candidato" else version, commit=config["commit"],
            preguntas=len(rows), con_texto=len(answered),
            vacias=sum(row["estado_respuesta"] == "sin_respuesta" for row in rows),
            errores=sum(row["estado_respuesta"] == "error" for row in rows),
            latencia_mediana_ms=round(statistics.median(answered), 2) if answered else "",
        ))
    target = run_dir / "comparacion_v0_v3.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(compared)
    print("Comparación guardada:", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO, type=Path)
    parser.add_argument("--real", action="store_true", help="Usar el LLM y los embeddings del .env")
    parser.add_argument("--candidate", help="Evaluar únicamente este commit nuevo con las mismas preguntas")
    parser.add_argument("--full", action="store_true", help="Ejecutar las 80 preguntas y guardar el ranking")
    parser.add_argument("--continue-run", type=Path, help="Reusar la carpeta de un piloto del mismo modo")
    parser.add_argument("--worker", nargs=4, metavar=("SNAPSHOT", "RESULTADO", "VERSION", "COMMIT"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.worker:
        snapshot, run_dir, version, commit = args.worker
        run_version(Path(snapshot), Path(run_dir), repo, version, commit, args.real, args.full)
        return
    _, _, versions = load_inputs()
    if args.candidate:
        versions = {"candidato": args.candidate}
    prefix = f"piloto_{'real' if args.real else 'simulado'}_"
    output_root = (ROOT.parent / "resultados").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = args.continue_run or output_root / f"{prefix}{time.time_ns()}"
    run_dir = run_dir.resolve()
    if args.continue_run and (run_dir.parent != output_root or not run_dir.name.startswith(prefix)):
        parser.error("--continue-run debe identificar un piloto del mismo modo en eval/resultados.")
    run_dir.mkdir(exist_ok=bool(args.continue_run))
    ran_version = False
    for version, revision in versions.items():
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", revision], text=True).strip()
        marker = run_dir / f"{version}_commit.txt"
        if marker.exists() and marker.read_text(encoding="utf-8").strip() != commit:
            parser.error("La carpeta pertenece a otro commit. Empieza una ejecución nueva.")
        marker.write_text(commit, encoding="utf-8")
        result = run_dir / f"{version}.csv"
        manifest = run_dir / f"{version}_config.json"
        if args.continue_run and result.is_file() and manifest.is_file():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            with result.open(encoding="utf-8-sig", newline="") as stream:
                previous = list(csv.DictReader(stream))
            if not args.full and saved["commit"] == commit and tuple(row["id"] for row in previous) == PILOT_IDS and all(not row["error"] for row in previous):
                print(f"{version}: se conserva el CSV completo.", flush=True)
                continue
        if args.real and ran_version:
            print("Esperando 65 segundos antes de indexar la siguiente versión.", flush=True)
            time.sleep(65)
        snapshot = run_dir / version
        snapshot.mkdir(exist_ok=True)
        archive = snapshot / "snapshot.tar"
        subprocess.run(["git", "-C", str(repo), "archive", "-o", str(archive), commit, "backend", "data"], check=True)
        with tarfile.open(archive) as source:
            source.extractall(snapshot, filter="data")
        flags = ["--real"] if args.real else []
        if args.full:
            flags.append("--full")
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--repo", str(repo),
                        *flags, "--worker", str(snapshot), str(run_dir), version, commit], check=True)
        ran_version = True
    if args.candidate and args.full and args.real:
        write_comparison(run_dir)
    print("Resultados:", run_dir)


if __name__ == "__main__":
    main()
