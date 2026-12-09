# Pedidos y envíos

<!--
Ejemplo de política. Todo lo que pone aquí sale de cómo funciona de verdad
la tienda de FullStack (seed.sql, schema.sql y la variable SHIPPING_COST).
El resto de políticas (devoluciones, garantía, montaje, plazos, cuidado de
materiales, pagos...) las tenéis que escribir vosotros, coherentes con esto.
-->

## Coste del envío

Todos los pedidos tienen un coste de envío fijo de 8 €, con el IVA incluido. El coste se muestra en el carrito antes de pagar y no depende del número de productos ni de su tamaño.

## Precios e IVA

Los precios que se muestran en la tienda incluyen el IVA (21 %).

## Estados de un pedido

Un pedido pasa por estos estados:

- **Pendiente**: el pedido está pagado y los productos ya están reservados para ti.
- **Enviado**: el pedido ha salido del almacén.
- **Entregado**: el pedido ha llegado a la dirección de envío.
- **Cancelado**: el pedido se ha cancelado y los productos han vuelto al stock.

Puedes consultar el estado de tus pedidos en la sección "Mis pedidos" de tu cuenta.

## Cancelar un pedido

Solo se puede cancelar un pedido mientras está en estado Pendiente, es decir, antes de que se envíe. La cancelación la hace el equipo de atención al cliente: escríbenos indicando el número de pedido. Una vez enviado, ya no se puede cancelar.
