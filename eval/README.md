# Evaluación final de Furniro

## Qué comparamos

Comparamos el chatbot inicial (**V0**) con el chatbot de la entrega (**V3**) usando las **mismas 80 preguntas**, repartidas en ocho temas de diez preguntas. V0 es un resultado real ya guardado en el historial del repositorio. V3 se ejecuta con el código y los datos del commit que el script selecciona de `origin/develop`.

El script comprueba que coincidan las preguntas, el modelo y proveedor del bot, el modelo de embeddings y los ajustes del benchmark registrados. Las diferencias reflejan el efecto conjunto de los cambios en el código y los datos. El benchmark no separa cuánto aporta cada cambio.

## Cómo ejecutarlo

1. Confirma con el equipo que la entrega está publicada en `develop`.
2. Desde la raíz de `furniro-rag`, usa la rama `eval` actualizada. Necesitas Git, `uv`, Python 3.12 o superior y un `.env` con credenciales válidas para el bot, los embeddings y el juez. El baseline usó `openai/gpt-oss-20b` en OpenRouter y `gemini-embedding-001`. Usa la configuración acordada por el equipo para el juez, igual a la usada para calificar V0.
3. Ejecuta estos comandos desde PowerShell.

```powershell
git switch eval
git pull --ff-only origin eval
uv run python eval/finalizar_benchmark.py
```

El script actualiza `origin/develop`, imprime el hash elegido y guarda el trabajo por commit en `eval/resultados/`. Para escoger otra versión o reanudar el mismo candidato aunque `develop` haya avanzado, usa `uv run python eval/finalizar_benchmark.py --candidate HASH_DE_V3`, sustituyendo `HASH_DE_V3` por el hash que imprimió. El juez reanuda desde los veredictos ya guardados. Si el CSV de V3 ya contiene las 80 filas, el script lo reutiliza, incluso si alguna fila registró un error técnico.

## Métricas e interpretación

| Métrica | Qué mide |
|---|---|
| Respuestas con texto | Consultas en las que el bot produjo texto. El denominador es 80 en el total y 10 por tema. |
| Respuestas vacías | Consultas que terminaron sin texto y sin un error técnico registrado. |
| Errores técnicos | Consultas que fallaron durante la generación de la respuesta. |
| Latencia mediana con texto | Tiempo central, en segundos, de las consultas que devolvieron texto. La mediana del total se calcula sobre todas esas consultas. |
| Adecuadas según el juez | Respuestas que el juez marcó como adecuadas entre las revisadas. Se reutilizan las notas de V0 y se valoran los mismos 16 casos en V3, dos por tema. |

Una respuesta con texto puede ser incorrecta. La muestra del juez es intencional y describe el resultado de esos 16 casos, con dos por tema. Los veredictos se leen como recuentos, por ejemplo, **1 de 2**, y el campo queda vacío para las preguntas fuera de la muestra. V3 usa las referencias de V2 como punto de partida. Si cambió una política o un dato que afecta a una respuesta esperada, revisa ese caso antes de presentar la nota.

## Dónde están los resultados

Al terminar, abre `eval/benchmark_cliente/`:

| Archivo | Contenido |
|---|---|
| `resultados.csv` | 80 filas, una por pregunta, con tema, respuestas de V0 y V3 lado a lado, estado, latencia, veredicto cuando corresponda y procedencia. |
| `resumen_por_tema.csv` | Nueve filas de datos. Incluye los ocho temas y el total, con las métricas de ambas versiones. |
| `RESULTADOS.md` | Tabla global y desglose de respuestas con texto y veredictos por tema, listo para consultar en la presentación. |

Una ejecución completada con otro commit de V3 reemplaza estos tres informes. Los datos de trabajo del candidato anterior siguen en `eval/resultados/`.
