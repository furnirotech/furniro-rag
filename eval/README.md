# Evaluación de Furniro

[Resultados V0–V2](RESULTADOS.md). Las tres versiones y sus 240 respuestas ya están guardadas en `benchmark_cliente/`.

## 1. Añadir V3

Desde la raíz del proyecto y con `eval` actualizada, configura el `.env` con los mismos modelos de chatbot y embeddings que las ejecuciones anteriores. Si el candidato final está en `develop`:

```powershell
git fetch origin
$v3 = git rev-parse --verify origin/develop
uv run python eval/benchmark_cliente/ejecutar_benchmark.py --candidate $v3 --real --full
```

Si está en otra rama, cambia la referencia antes de obtener el hash. Solo se generan las 80 respuestas de V3. El script imprime la carpeta donde quedan `candidato.csv` y `comparacion_v0_v3.csv`, que compara respuestas con texto, vacías, errores y latencia. Si se interrumpe, repite el comando con el mismo hash y añade `--continue-run "RUTA_DE_LA_EJECUCIÓN"`.

## 2. Añadir las notas del juez de V3

Las 48 decisiones de V0–V2 ya están guardadas. Si todavía no hay una copia de trabajo en `eval/resultados/`:

```powershell
New-Item -ItemType Directory -Force eval/resultados | Out-Null
if (!(Test-Path eval/resultados/valoracion_muestra.csv)) {
    Copy-Item eval/benchmark_cliente/valoracion_juez_v0_v2.csv eval/resultados/valoracion_muestra.csv
}
$env:JUDGE_MAX_TOKENS = "2048"
uv run python eval/benchmark_cliente/evaluar_respuestas.py --candidate-dir "RUTA_DE_LA_EJECUCIÓN_V3" --resume
```

Reemplaza la ruta por la que imprimió el primer comando y usa el mismo modelo de juez que en la muestra anterior. Solo se puntúan las **16 preguntas de V3**. Si cambian las políticas o los datos, verifica primero las referencias de V2 usadas como punto de partida para V3. Las notas del juez son una segunda valoración, separada de las métricas de ejecución.
