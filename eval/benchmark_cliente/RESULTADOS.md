# Furniro · Evolución completa V0 → V3

Las cuatro versiones recibieron las mismas 80 consultas. El juez valoró la misma muestra de 16 por versión.

| Métrica | V0 | V1 | V2 | V3 |
|---|---:|---:|---:|---:|
| Respuestas con texto | 61/80 | 78/80 | 74/80 | 69/80 |
| Respuestas vacías | 19 | 2 | 6 | 10 |
| Errores técnicos | 0 | 0 | 0 | 1 |
| Latencia mediana con texto (s) | 2.28 s | 2.43 s | 2.66 s | 2.35 s |
| Adecuadas según el juez, en la muestra | 7/16 | 9/16 | 10/16 | 9/16 |

Recibir texto mide la ejecución. La calidad automática se estima sobre la muestra. Cuando el juez no devolvió puntuación (c012/c028/c038/c052 en V0, c028 en V1 y V2, c005 en V3) la respuesta se contó como no adecuada.

## Desglose por tema

| Tema | Con texto V0 | Con texto V1 | Con texto V2 | Con texto V3 | Adecuadas V0 | Adecuadas V1 | Adecuadas V2 | Adecuadas V3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Buscar un producto | 10/10 | 10/10 | 10/10 | 8/10 | 0/2 | 0/2 | 1/2 | 0/2 |
| Medidas y espacio | 7/10 | 10/10 | 8/10 | 8/10 | 0/2 | 0/2 | 1/2 | 1/2 |
| Materiales, colores y uso | 8/10 | 9/10 | 7/10 | 7/10 | 0/2 | 0/2 | 0/2 | 1/2 |
| Presupuesto, disponibilidad y compra | 9/10 | 10/10 | 10/10 | 7/10 | 0/2 | 1/2 | 2/2 | 2/2 |
| Envío, entrega y montaje | 8/10 | 10/10 | 9/10 | 9/10 | 2/2 | 2/2 | 2/2 | 1/2 |
| Devoluciones, cancelaciones y cambios | 4/10 | 10/10 | 10/10 | 10/10 | 1/2 | 2/2 | 2/2 | 2/2 |
| Garantía, incidencias y atención al cliente | 5/10 | 10/10 | 10/10 | 10/10 | 2/2 | 2/2 | 1/2 | 1/2 |
| Privacidad, límites y preguntas poco concretas | 10/10 | 9/10 | 10/10 | 10/10 | 2/2 | 2/2 | 1/2 | 1/2 |

| **Total** | 61/80 | 78/80 | 74/80 | 69/80 | 7/16 | 9/16 | 10/16 | 9/16 |

Procedencia: V0 `d3b0941`, V1 `05cd414`, V2 `ed8c4c1`, V3 `887a6e4` (ver `versiones/*_config.json` y `resultados.csv`).

[Respuestas y procedencia](resultados.csv) · [Métricas por tema](resumen_por_tema.csv)
