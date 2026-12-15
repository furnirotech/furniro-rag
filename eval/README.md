# Evaluación final de Furniro

Cuando se confirme el commit final, ejecuta desde la raíz de Furniro en la rama `eval` con el `.env` configurado como en el benchmark histórico:

```powershell
git fetch origin
$v3 = git rev-parse --verify origin/develop
uv run python eval/finalizar_benchmark.py --candidate $v3
```

Si la versión final está en otra rama, sustituye `origin/develop` por la referencia acordada. El script recupera V0 y las notas previas desde el commit histórico, ejecuta las 80 consultas de V3 y añade las notas de V3 sobre las mismas 16 preguntas. Si se interrumpe, repite el comando con el mismo hash.

Al terminar, abre `benchmark_cliente/RESULTADOS.md` para la exposición y `benchmark_cliente/resultados.csv` para ver las 80 preguntas con las respuestas de V0 y V3 lado a lado y su procedencia. El archivo `benchmark_cliente/resumen_por_tema.csv` contiene los ocho bloques y el total, con los recuentos de ejecución y del juez. Los archivos de trabajo se guardan en `eval/resultados/`.

Las notas de V3 usan las referencias de V2 como punto de partida. Si cambian las políticas o los datos que sustentan una respuesta esperada, revisa esa valoración antes de presentarla. La muestra del juez es una evaluación de 16 consultas por versión.
