# data/

| Fichero | Qué es |
|---|---|
| `seed.sql` | Copia del seed del equipo de FullStack ([`furniro-bootcamp-fullstack/database/seed.sql`](https://github.com/migueldonaire/furniro-bootcamp-fullstack/tree/main/database), licencia MIT). De aquí salen los 80 productos y sus 6 categorías. |
| `politicas/` | Políticas y preguntas frecuentes de la tienda, en markdown. Cada `## ` es una sección y se indexa como un fragmento. |

## El catálogo

- 80 productos (74 a la venta y 6 descatalogados) en 6 categorías.
- Cada producto tiene nombre, una descripción corta (unas 7 palabras), SKU, precio **sin IVA**, IVA, stock y estado.
- **No hay medidas, materiales, colores, peso ni montaje.** Eso lo tenéis que añadir vosotros (enriquecimiento).
- Las fotos están en el repo de FullStack (`database/images/`) y sus URLs en la tabla `product_images` del seed.
- El seed es una **foto fija**. Si FullStack cambia el catálogo, vuelve a copiarlo o, mejor, lee el catálogo de su API.

## La API de FullStack (pública)

| Endpoint | Devuelve |
|---|---|
| `GET /api/v1/products?page=1` | Productos a la venta, de 16 en 16: `id`, nombre, descripción, precio, stock, imagen principal. Sin SKU ni categoría. |
| `GET /api/v1/products/:id` | Detalle de un producto a la venta: incluye `sku` y categoría. |
| `GET /api/v1/categories` | Las categorías. |

Pedid las URLs de staging y producción al equipo de FullStack. Comprobad la forma exacta de las respuestas en su Swagger antes de programar contra ella.

## Las políticas

`pedidos-y-envios.md` es un ejemplo escrito a partir de cómo funciona de verdad la tienda (envío fijo de 8 €, IVA, estados de un pedido). Las demás las escribís vosotros: devoluciones, garantía, plazos de entrega, montaje, cuidado de materiales, pagos... Que no contradigan lo que muestra la tienda.
