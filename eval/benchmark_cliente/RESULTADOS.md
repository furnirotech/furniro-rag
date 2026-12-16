# Furniro · Versión inicial y final

## Qué comparamos

Evaluamos el chatbot inicial (**V0**, commit `d3b0941`) y el chatbot de la entrega (**V3**, commit `887a6e4` de `develop`) con las mismas **80 preguntas**, organizadas en ocho temas de diez. Recuperamos las respuestas de V0 del historial y ejecutamos las consultas de V3. Ambos usaron `openai/gpt-oss-20b` en OpenRouter y `gemini-embedding-001`. El índice pasó de 4 a 38 fragmentos de políticas y registró 80 productos en ambas versiones.

El juez revisó las mismas **16 preguntas por versión**, dos por tema. La latencia mediana se calcula sobre las consultas que devolvieron texto.

## Resultados globales

| Métrica | V0 · Inicial | V3 · Final |
|---|---:|---:|
| Respuestas con texto | 61/80 | 69/80 |
| Respuestas vacías | 19 | 10 |
| Errores técnicos | 0 | 1 |
| Latencia mediana con texto | 2.28 s | 2.35 s |
| Adecuadas según el juez, en la muestra | 7/16 | 9/16 |

V3 devolvió texto en **8 consultas más** y obtuvo **2 respuestas adecuadas más** en la muestra del juez. La latencia mediana entre las respuestas con texto pasó de **2,28 s a 2,35 s**.

## Desglose por tema

| Tema | Con texto V0 | Con texto V3 | Adecuadas V0 | Adecuadas V3 |
|---|---:|---:|---:|---:|
| Buscar un producto | 10/10 | 8/10 | 0/2 | 0/2 |
| Medidas y espacio | 7/10 | 8/10 | 0/2 | 1/2 |
| Materiales, colores y uso | 8/10 | 7/10 | 0/2 | 1/2 |
| Presupuesto, disponibilidad y compra | 9/10 | 7/10 | 0/2 | 2/2 |
| Envío, entrega y montaje | 8/10 | 9/10 | 2/2 | 1/2 |
| Devoluciones, cancelaciones y cambios | 4/10 | 10/10 | 1/2 | 2/2 |
| Garantía, incidencias y atención al cliente | 5/10 | 10/10 | 2/2 | 1/2 |
| Privacidad, límites y preguntas poco concretas | 10/10 | 10/10 | 2/2 | 1/2 |
| Total | 61/80 | 69/80 | 7/16 | 9/16 |

Los mayores aumentos de respuestas con texto se dieron en **Devoluciones, cancelaciones y cambios** (de 4/10 a 10/10) y **Garantía, incidencias y atención al cliente** (de 5/10 a 10/10). En **Buscar un producto**, el recuento bajó de 10/10 a 8/10 y ninguna de las dos respuestas revisadas por el juez fue adecuada en ninguna de las versiones.

En la muestra, cinco preguntas pasaron de inadecuadas a adecuadas y tres cambiaron en sentido inverso. Se pueden contrastar, por ejemplo, la devolución de un sofá (`c052`, de 0 a 1) y el coste de envío de una lámpara (`c041`, de 1 a 0) en el CSV de detalle.

## Cómo leer las cifras

- Obtener texto mide si el bot dio una respuesta. Su calidad se mide por separado con los veredictos del juez.
- La muestra fue intencional. Cada recuento por tema describe dos casos. Las referencias usadas para V3 proceden de V2 y conviene contrastarlas con los datos finales antes de presentar los casos afectados por cambios.
- V3 registró un error técnico (`BadRequestError`) en la consulta sobre descuento por un conjunto de mesa y sillas (`c040`).

## Archivos de resultados

[Respuestas y procedencia](resultados.csv) · [Métricas por tema](resumen_por_tema.csv)
