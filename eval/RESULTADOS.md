# Furniro · Resultados V0–V2

Las tres versiones respondieron al mismo cuestionario de **80 consultas** con los mismos modelos del chatbot y de embeddings.

| Métrica | V0 · Starter | V1 · Políticas ampliadas | V2 · Catálogo enriquecido |
|---|---:|---:|---:|
| Consultas que la rúbrica considera resolubles con los datos disponibles | 27/80 | 50/80 | 62/80 |
| Respuestas con texto | 61/80 | 78/80 | 74/80 |
| Respuestas vacías | 19 | 2 | 6 |
| Latencia mediana entre respuestas con texto | 2,28 s | 2,43 s | 2,66 s |
| Respuestas adecuadas según el juez, en la muestra | 7/16 | 9/16 | 10/16 |

**Conclusión.** V2 puede responder más tipos de consulta. Por ejemplo, recomienda el escritorio Fiord con medidas verificadas. V1 devuelve texto más veces. Las notas del juez favorecen a V2 en esta muestra, pero siguen siendo una valoración automática. El juez penalizó abstenciones válidas en preguntas de medidas, por lo que su puntuación no sustituye la revisión humana.

La muestra contiene dos preguntas por tema. Se completó reanudando con un límite de salida de 2.048 tokens tras detectar respuestas truncadas con el límite de 1.024. Las 48 decisiones quedaron registradas. Hit@5 y la calidad sobre las 80 consultas quedan pendientes de puntuación.

**Datos y reproducción.** Véase [README.md](README.md). Los CSV, configuraciones y resultados del juez se conservan en `benchmark_cliente/`.
