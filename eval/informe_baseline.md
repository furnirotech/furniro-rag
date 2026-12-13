# Evaluación de Furniro frente al starter

## Método

El 10 de diciembre (segundo día de trabajo) evaluamos el chatbot original del commit `d3b0941623e31ef6074ea05466fbc890be2d6e5fb1a22c0d81ceb8b78ba42d48` en una carpeta independiente extraída con `git archive`. Reconstruimos ChromaDB con los datos del commit mediante `python backend/ingest.py`. La ingesta confirmó 80 productos y cuatro fragmentos de políticas, lo que había por defecto en un principio. La primera versión ampliada tenía 80 productos y 21 fragmentos, después de que el equipo de data añadiera nuevos datos sobre políticas.

En la copia del starter usamos el evaluador y las mismas 50 preguntas de la versión ampliada (30 de producto y 20 de políticas). Cada ejecución de `python eval/eval_retrieval.py --answers` generó su propio CSV. El evaluador busca el SKU esperado o la sección de política esperada. Si una sección falta en el índice, registra la pregunta como sin cobertura para retrieval, aunque sí genera y puntúa su respuesta.

La [ficha del baseline](baseline/baseline_provenance.json) registra el commit, la configuración y las huellas SHA-256 del evaluador, el cuestionario y los datos. El comando original reutilizó el entorno Python y la configuración local del proyecto, con rutas de datos e índice propias de la copia.

## Resultados

| Métrica | Starter | Versión ampliada |
|---|---:|---:|
| Cobertura total | 32/50 (64 %) | 50/50 (100 %) |
| Cobertura de políticas | 2/20 (10 %) | 20/20 (100 %) |
| Respuestas que cumplen las reglas de texto | 23/50 (46 %) | 29/50 (58 %) |
| Hit@1 sobre las 32 preguntas con cobertura en ambas versiones | 30/32 (93,8 %) | 29/32 (90,6 %) |
| Hit@3 sobre esas 32 preguntas | 32/32 (100 %) | 31/32 (96,9 %) |
| Hit@5 sobre esas 32 preguntas | 32/32 (100 %) | 31/32 (96,9 %) |
| MRR@5 sobre esas 32 preguntas | 0,969 | 0,938 |

La versión ampliada aporta evidencia indexada para 18 preguntas adicionales y registra seis aciertos más según las reglas de texto (+12 puntos porcentuales). En el subconjunto compartido, los resultados de esta ejecución no muestran una mejora de retrieval. La comparación recoge el efecto conjunto de los cambios entre versiones.

Las reglas de texto pueden penalizar paráfrasis o aceptar afirmaciones incorrectas que incluyan los términos esperados. En las preguntas sin evidencia, una abstención adecuada también puede incumplir una regla que exija el dato. La puntuación por sección tampoco verifica que el fragmento contenga el detalle exacto. Se necesita revisión humana o un juez validado para medir la calidad semántica.

- [CSV generado por el starter](baseline/retrieval_20261210_153309.csv)
- [CSV generado por la versión ampliada](baseline/retrieval_20261210_150109.csv)
