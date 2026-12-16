# Bitácora del grupo de Datos

Diario de trabajo: qué se hizo cada día, por qué, qué resultado dio y qué queda pendiente.
Sirve para que quien entre en Datos tras la rotación sepa dónde estamos.

## 9-12-2026 

### 1. Política de entrega y montaje
- **Fichero:** `data/politicas/entrega-y-montajes.md`
- **Qué es:** el texto que el bot consulta para responder sobre plazos de entrega,
  subida a casa, pedidos que no llegan, productos agotados y montaje.
- **Cómo se hizo:** cada sección `##` responde a una pregunta típica del cliente,
  porque el buscador trocea el fichero por `##` y recupera cada trozo por separado.
- **De dónde salen los datos** (está en el comentario de arriba del fichero):
  - De la tienda: envío fijo de 8 € con IVA y estados del pedido.
  - De la ley estatal (RDL 1/2007): entrega en 30 días como máximo, 14 días
    para desistir y 3 años de garantía.
  - De la ley valenciana (DL 1/2019), porque la tienda es de Valencia: no cambia plazos
    ni garantía, pero el cliente puede escribir en valenciano y tiene hojas de reclamaciones.
  - Decisión del equipo, inspirada en IKEA, Leroy Merlin y Sklum: plazos de 3 a 5 días
    para productos pequeños y de 7 a 10 para grandes, subida hasta la entrada de casa
    y sin servicio de montaje.

### 2. Preguntas de evaluación
- **Fichero:** `eval/preguntas_eval.json`, preguntas e01 a e14.
- **Qué son:** preguntas de cliente con el fichero que el buscador debería encontrar.
  Sirven para medir si la política se recupera bien.
- **Variedad:** incluyen preguntas con faltas de ortografía ("el sillon hay que montarlo??")
  y preguntas trampa ("¿cuánto cuesta el montaje?", cuando no hay montaje).

### 3. Resultado de la evaluación
- Ejecutado con `uv run python eval/eval_retrieval.py` sobre 43 preguntas.
- **Políticas:** hit@1 = 0,95 y MRR = 0,97.
  - hit@1 = 0,95: en el 95 % de las preguntas, el fichero correcto sale el primero.
  - MRR = 0,97: de media, la respuesta correcta sale casi siempre en primera posición (1 es perfecto).
- **Las 14 preguntas de entrega y montaje salen todas en primera posición.**
- Antes, con una sola política, el bot no podía responder a casi nada de esto.

### 4. Problemas encontrados
- **Error 429 al reconstruir el índice:** el plan gratuito de Gemini solo permite
  100 embeddings por minuto. Si el ingest falla a medias, el índice se queda sin políticas
  y la evaluación da 0 en todo. Solución: esperar un minuto, repetir hasta ver
  `Indexed: {'products': 80, 'policy_chunks': 21}` y volver a evaluar.
- **Sección duplicada:** "Qué hago si el mueble llega dañado" está en
  `entrega-y-montajes.md` y en `pedidos-y-envios.md`. Por eso la pregunta s23
  ("faltan tornillos") sale en cuarta posición. Hay que dejarla solo en uno de los dos.

### 5. Pendiente
- Quitar la sección duplicada de uno de los dos ficheros (decidir con la compañera de devoluciones).
- Preguntas de producto del día 1: preguntar al bot por mesas y dormitorio y anotar sus respuestas (la foto del "antes").
- Enriquecer `mesas.csv` y `dormitorio.csv`, con las columnas acordadas con la Persona C.

### 6. Dudas para FullStack
- ¿La subida de muebles grandes hasta casa está incluida en los 8 €?
- ¿Los armarios traen kit antivuelco para fijarlos a la pared?
- ¿El envío a Baleares y Canarias también cuesta 8 €?

### 7. Foto del "antes": preguntas de producto (mesas y dormitorio)
- 10 preguntas sobre medidas, materiales y colores.
- 2 aciertos, solo cuando el dato ya estaba en la descripción (roble, madera clara).
- 7 "no dispongo de esa información": no inventa, pero no ayuda.
- 1 falso negativo: dice que no hay mesita de 40 cm, cuando existe la Mesita Alba (FUR-MES-066).
- Conclusión: hace falta enriquecer el catálogo con medidas y materiales. Tras el CSV, repetir las mismas 10 preguntas y comparar.

| SKU | Pregunta | Respuesta del bot (9-12-2026) | Resultado |
|---|---|---|---|
| FUR-MES-006 | ¿Cuánto mide la mesa Asgaard extendida? | No dispone de las medidas, deriva a atención al cliente | Sin información |
| FUR-MES-041 | ¿De qué madera es la mesa para 8 personas? | De roble | Acierto |
| FUR-MES-047 | Busco una mesa redonda para 4 que quepa en 1 metro | Encuentra la Mesa Lago, pero no sabe la medida | Sin información |
| FUR-MES-007 | ¿La mesa de centro de nogal es maciza? | No dispone de esa información | Sin información |
| FUR-MES-042 | ¿Las mesas de mármol aguantan peso? | No dispone de esa información | Sin información |
| FUR-CAM-065 | ¿Qué medidas tiene la cama de pino? ¿Vale para colchón de 150? | No dispone de esa información | Sin información |
| FUR-CAM-019 | ¿De qué color es el cabecero de la cama Ottawa? | No dispone de esa información | Sin información |
| FUR-MES-066 | ¿Tenéis una mesita de noche de 40 cm? | "No tenemos mesitas de 40 cm" | Falso negativo |
| FUR-ARM-067 | ¿Cuánto mide de alto el armario blanco? | No dispone de esa información | Sin información |
| FUR-COM-021 | ¿La cómoda Oslo es de madera maciza? | Madera clara, no indica si es maciza | Acierto parcial |

### 8. Políticas de devoluciones y garantía
- **Fichero:** `data/politicas/pedidos-y-envios.md`, secciones `## Devoluciones` y `## Garantía`.
- **Qué es:** el texto que el bot consulta para responder sobre devoluciones, reembolsos,
  cambios, garantía y productos que llegan dañados o equivocados.
- **Cómo se hizo:** se añadió a la política que ya existía, con la misma estructura (`##` por tema)
  y un subapartado en negrita por pregunta típica del cliente (cómo devolver, coste, reembolso,
  qué cubre la garantía, cómo reclamar...).
- **De dónde salen los datos:**
  - De la ley estatal (RDL 1/2007, compras a distancia): 14 días naturales para desistir sin dar
    motivo, reembolso en 14 días con el mismo método de pago y excepción de los productos
    precintados por higiene (textiles de cama abiertos).
  - De la garantía legal (RDL 1/2007 con la reforma del RDL 7/2021): 3 años desde la entrega;
    reparación o sustitución gratis y, si no es posible, rebaja o reembolso.
  - De la tienda: envío fijo de 8 € con IVA, estados del pedido y cancelación solo en Pendiente.
    Las devoluciones solo se aceptan en pedidos Entregados.
  - Decisiones del equipo: recogida a domicilio de 8 € (igual que el envío) y gratuita si el
    producto llega dañado; 7 días para avisar de daños en el transporte (después sigue cubierto);
    sin cambios directos (se devuelve y se hace un pedido nuevo); las vetas y diferencias de tono de
    los materiales naturales (madera, ratán, mármol...) no son defectos.
  - El asistente no tramita devoluciones ni reclamaciones: siempre deriva a atención al cliente.

### 9. Preguntas de evaluación de devoluciones y garantía
- **Fichero:** `eval/preguntas_eval.json`, preguntas s03 a s24 (22 preguntas).
- **Qué miden:** si el buscador encuentra `pedidos-y-envios.md` para preguntas sobre devoluciones
  (10) y garantía (12).
- **Variedad:** 5 con faltas de ortografía ("me arrepenti de la compra puedo devolverla??"),
  preguntas coloquiales ("Ya monté la cómoda y no me convence") y 6 en las que el bot debe derivar
  a una persona (reclamar la garantía, un pedido concreto, un producto que llega roto...).
  En `notas` está lo que debería responder el bot, para evaluar luego la respuesta.
- **Resultado:** entran en la evaluación del día (43 preguntas, hit@1 = 0,95 en políticas).


## 10-12-2026 

### 1. Reorganización de carpetas de `data/`
- `seed.sql`: origen (no se mueve, el bot lo lee de aquí).
- `datos_csv/`: tablas extraídas del seed (`products`, `categories`, `product_images`).
- `procesado/`: resultados de cada fase del pipeline.
- `scripts/`: código del pipeline.

### 2. Fase 0: `scripts/get_tables.py`
- Extrae las tablas del `seed.sql` con `sqlglot` y las guarda como CSV en `datos_csv/`.
- Se añadieron `sqlglot` y `pandas` como dependencias.

### 3. Fase 1: `scripts/fase1_descripcion.py` → `procesado/fase1.csv`
- **Qué hace:** saca de la descripción todo lo que el texto dice, con reglas y regex. No inventa nada: lo que falta queda vacío para la fase 2 (OpenCLIP sobre la foto).
- **Variables:** largo/alto/ancho (cm), plazas, forma_sofa, es_conjunto, num_piezas, piezas, materiales y colores (diccionario pieza → valor, p. ej. `{"cuerpo": "Rojo", "pata": "Negro"}`), peso_kg, montaje (si/no).
- **Columna `fuente`:** origen de cada dato (`descripcion` o `regla_tipo`). La fase 2 añade las suyas al final (`estimado_clip`).
- **Resultado (80 productos):** 5 con medidas, 11 con plazas, 4 conjuntos, la mayoría con color y material, 0 con peso, 80 con montaje.
- **Decisiones:** categorías leídas del CSV (nada escrito a mano); color y material por pieza para no confundir el mueble con sus patas o su cojín; el montaje es una regla por tipo de producto, por eso cuenta como estimado.

### 4. Problemas y cómo se resolvieron
- Al juntar cambios con un compañero en `get_tables.py` se perdió la ruta `datos_csv`: se corrigió y se avisó.
- GitHub Desktop guardó cambios en "Stashed Changes" al hacer el merge: se recuperaron con Restore.

### 5. Medidas del catálogo
- **Objetivo:** que cada producto tenga largo, ancho y alto, para que el bot pueda responder a
  "¿cuánto mide?" y "¿me cabe?" (la política de entrega pide comprobar que el mueble cabe por
  puertas y pasillos).
- **Cómo se hizo (de más a menos fiable):**
  1. Medidas escritas en la descripción: solo 5 productos (cojín 45x45, alfombras 160x230 y 200x300,
     lámina 50x70 y espejo de 60 cm). Las saca la fase 1 y no se tocan.
  2. Tipo de objeto de cada producto (61 tipos): silla de comedor, sofá de 3 plazas, mesa de
     comedor para 8, lámpara de pie...
  3. Medida de referencia de cada tipo, **contrastada con productos reales** (sobre todo IKEA, más
     Sklum y El Corte Inglés): valor central redondeado a 5 cm. Las URLs de cada referencia están en
     `referencias_subtipo.csv`.
- **Resultado:** 5 productos con medidas de la descripción, 40 con medida contrastada y 35 con medida
  genérica sin contrastar (sobre todo decoración, lámparas y textiles).
- **Decisiones:**
  - Todos los productos del mismo tipo comparten medida (las sillas de comedor miden todas igual):
    no sabemos más y así es honesto.
  - Camas para colchón de 150x190 (el estándar en España).
  - Perchero Árbol: es de pared (lo dice la descripción); la tabla anterior lo medía como perchero de pie de 175 cm.
  - Cabecero Sol: medio sol de 160 cm de ancho, por eso 80 de alto.
  - Mesita Alba: 40 cm de ancho. Con esto el bot ya podría encontrarla (era el falso negativo de la foto del "antes").

### 6. Fase 2 de medidas: `scripts/medidas.py` → `procesado/medidas.csv` 
- **Qué hace:** lee `procesado/fase1.csv`, decide qué objeto es cada producto y rellena las medidas
  que la fase 1 deja vacías. Lo de la fase 1 nunca se sobrescribe.
- **Cómo decide el objeto:**
  1. Con la fase 1 y unas reglas dentro del script (`REGLAS`): tipo (primera palabra del nombre),
     pistas de la descripción ("de pie", "extensible"...), plazas y forma del sofá.
  2. Si quedan varias opciones, la IA (`enriquecimiento.py`, CLIP sobre la foto) elige, pero solo
     entre esas opciones.
  3. Sin IA, se usa la primera opción y se marca para revisar.
- **Conjuntos:** las medidas van por pieza en la columna `componentes` (JSON con unidades y medidas
  de cada pieza). Las piezas están en `CONJUNTOS` dentro del script.
- **Referencia:** `referencias/referencias_objeto.csv`, con el mismo formato que las de colores y
  materiales (`description`, `objeto`, `largo_cm`, `ancho_cm`, `alto_cm`): 67 filas, 4 conjuntos
  sin medidas y 6 piezas de conjunto con las suyas.
- **Columna `fuente`:** añade `objeto:fase1`, `objeto:estimado_clip` o `objeto:por_defecto` y
  `largo_cm:referencia_objeto` (o la medida que sea) sin borrar lo de la fase 1.
- **Resultado sin IA (80 productos):** 74 se deciden con la fase 1 y 6 necesitan la IA (sofás Tortuga,
  Otoño, Esmeralda, Habana y Arena, y Escritorio Fiord). Todas las comprobaciones salen OK (todos
  tienen medidas o piezas, largo ≥ ancho, más plazas = sofá más largo, mesas y escritorios de 65 a
  80 cm de alto).
- **Tests:** `uv run pytest data/scripts` (13 tests, sin red ni IA).

### 7. `scripts/enriquecimiento.py`, parte del objeto
- Elige el objeto con CLIP a partir de las descripciones de `referencias_objeto.csv` y solo devuelve
  el nombre (ni medidas ni piezas). Colores y materiales no se han tocado.
- Se quitó el ajuste de las medidas por la proporción de la foto: depende del encuadre, no del mueble.
- Para pruebas: `--limite 5`, `--skus ...` y `--comparar` (porcentaje de acierto de la IA frente a otro CSV).

### 8. Problemas encontrados
- Regla mal ordenada: la Lámpara Tierra ("de mesa con pie de cerámica") salía como lámpara de pie.
  Se corrigió buscando frases ("de pie", "de mesa") en vez de palabras sueltas.
- `get_tables.py` deja vacía la columna `is_primary` de las imágenes: la foto principal se elige
  con `sort_order = 0`.
- flake8 marca que a `fase1_descripcion.py` le falta un salto de línea al final.
- CLIP no se ha podido probar todavía (hay que descargar el modelo).
- **La versión de `medidas.py` subida no es la última:** busca `objeto.csv` en lugar de
  `referencias_objeto.csv`, espera columnas que ya no están en el CSV y todavía usa el archivo de
  correcciones, que se ha eliminado. Así no funciona.

### 9. Corrección a mano de 3 sofás en `procesado/fase1.csv`
- **Problema:** la descripción de cuatro sofás no dice cuántas plazas tienen (Otoño, Esmeralda,
  Habana y Arena). Sin ese dato, `medidas.py` tiene varias opciones y usa la primera
  (`sofa_3_plazas`), marcándolo para revisar. En el Sofá Otoño eso daba unos 215 cm de largo
  en vez de unos 170.
- **Cómo se decidió:** mirando la foto principal de cada sofá.
  - Sofá Otoño (FUR-SOF-030): 2 plazas (2 cojines de asiento, proporción corta).
  - Sofá Esmeralda (FUR-SOF-051) y Sofá Habana (FUR-SOF-052): 3 plazas (sofás largos, el ancho
    es unas 3 veces el alto).
  - Sofá Arena (FUR-SOF-054): la foto es un primer plano y no permite saberlo, así que no se toca
    y sigue marcado para revisar.
- **Qué se cambió:** en `procesado/fase1.csv`, `plazas` y `forma_sofa = lineal` de esos tres
  sofás. En `fuente` se añadió `plazas:revisado_foto; forma_sofa:revisado_foto`, para que se
  sepa que no sale de la descripción.
- **Resultado:** `medidas.py` ya decide esos tres sofás con la fase 1. Quedan 3 productos para
  revisar: Sofá Tortuga, Sofá Arena y Escritorio Fiord.
- **Ojo:** si se vuelve a ejecutar `fase1_descripcion.py`, regenera `fase1.csv` y **estos
  cambios se pierden**. Hay que volver a hacerlos a mano, o pasarlos a un sitio que el script
  no sobrescriba.
  
### Pendiente
- Fase 2 (compañeros de deep learning): acordar el orden de medidas, leer los diccionarios con `fusionar_piezas()` y añadir Rojo y Cobre a sus colores.
- `pipeline.py` que lance la fase 0, la 1 y la 2 seguidas.
- Sección de daños duplicada (s23).
- Dudas para FullStack: subida sin coste, kit antivuelco, envíos a Baleares y Canarias.
- Repetir las 10 preguntas de producto del "antes" cuando el enriquecimiento esté en el bot.
- Subir la última versión de `medidas.py`, `test_medidas.py` y `enriquecimiento.py`, con la ruta
  `referencias_objeto.csv`.
- Ejecutar `medidas.py` con IA y revisar los 6 productos dudosos.
- Estimar el peso a partir del objeto, las medidas y el material.
- Decidir si se borran `referencias_subtipo.csv` y `reglas_subtipo.csv` (ya no los usa ningún
  script) y dónde se guardan las URLs de las referencias para el informe.

## 11-12-2026 

### 1. Peso de los productos
- **Objetivo:** que cada producto tenga un peso aproximado, para que el bot pueda responder
  "¿cuánto pesa?", "¿lo puedo subir solo por la escalera?" o "¿cuántas personas hacen falta
  para moverlo?". La fase 1 no saca el peso de ningún producto, porque ninguna descripción lo dice.
- **Dónde está:** dentro de `scripts/medidas.py`, en la misma pasada que las medidas. El resultado
  va en la columna `peso_kg` de `procesado/medidas.csv`. Solo se rellena si la fase 1 lo deja vacío.
- **Referencias:** tres columnas nuevas en `referencias/referencias_subtipo.csv`:
  `peso_kg`, `estado_peso` y `referencias_peso` (con las URLs de los productos reales).
  - 14 subtipos con **peso neto contrastado** (el del mueble, sin embalaje): sofás, sillas,
    sillón orejero, camas, cómodas, escritorios y mesas de comedor. Fuentes: Kave Home, Sklum,
    IKEA (peso neto), El Corte Inglés, Leroy Merlin y Carrefour.
  - Las mesas de comedor salen de una mesa real de 180x90 cm (47,7 kg) escalada según la
    superficie de cada una.
  - 43 subtipos con peso **genérico sin contrastar** (decoración, lámparas, textiles, armario,
    mecedora...).
  - 4 conjuntos: su peso es la suma de sus piezas (`CONJUNTOS` en `medidas.py`).
- **Cómo se calcula:**
  1. Peso de referencia del subtipo.
  2. Ajuste por el material del cuerpo (columna `materiales` de la fase 1): mármol ×1,3;
     mimbre, ratán o yute ×0,7. El resto, sin ajuste, porque el peso de referencia ya es el del
     material habitual.
  3. Ajuste por tamaño si la fase 1 trae medidas propias: por ejemplo, la Alfombra Sahara
     (160x230) sale con 7,4 kg y la Bereber (200x300) con 12 kg.
  4. Los conjuntos suman sus piezas por sus unidades. Cada pieza lleva su peso dentro de
     `componentes`.
- **Columna `fuente`:** `peso_kg:referencia_contrastada`, `referencia_generica` o
  `suma_de_piezas`, con el añadido `_ajustada` cuando se aplica el material o el tamaño.
- **Decisión:** es un peso **aproximado**. El bot debe decirlo así ("unos 45 kg").
- **Problema encontrado:** IKEA suele dar el peso de los paquetes (con embalaje), no el del mueble.
  Se usaron solo pesos netos (IKEA Islas los publica) o el "peso del producto" de otras tiendas.

### 2. Resultado
- Los 80 productos tienen peso: 41 contrastados, 35 genéricos y 4 conjuntos por suma de piezas.
- Comprobaciones OK: todos tienen peso y, a más plazas, el sofá pesa más.
- Tests: `uv run pytest data/scripts` (18 tests, 6 de ellos del peso).


### 9. Corrección a mano de 3 sofás (plazas y forma)
- **Problema:** la descripción de cuatro sofás no dice cuántas plazas tienen (Otoño, Esmeralda,
  Habana y Arena). Sin ese dato, `medidas.py` tiene varias opciones y usa la primera
  (`sofa_3_plazas`), marcándolo para revisar. En el Sofá Otoño eso daba unos 215 cm de largo
  en vez de unos 170.
- **Cómo se decidió:** mirando la foto principal de cada sofá.
  - Sofá Otoño (FUR-SOF-030): 2 plazas (2 cojines de asiento, proporción corta).
  - Sofá Esmeralda (FUR-SOF-051) y Sofá Habana (FUR-SOF-052): 3 plazas (sofás largos, el ancho
    es unas 3 veces el alto).
  - Sofá Arena (FUR-SOF-054): la foto es un primer plano y no permite saberlo, así que no se toca
    y sigue marcado para revisar.
- **Dónde se guarda:** en `procesado/correcciones_fase1.csv` (sku, variable, valor, origen, motivo),
  con `plazas` y `forma_sofa = lineal` de esos tres sofás. No se edita `fase1.csv` a mano porque
  `fase1_descripcion.py` lo regenera y los cambios se perdían (pasó al lanzar el pipeline por
  primera vez).
- **Cómo se aplica:** `pipeline.py` vuelve a poner estas correcciones en `fase1.csv` justo después
  de la fase 1, cada vez que se ejecuta. En `fuente` se añade
  `plazas:revisado_foto; forma_sofa:revisado_foto`, para que se sepa que no sale de la descripción.
- **Resultado:** `medidas.py` ya decide esos tres sofás con la fase 1. Quedan 3 productos para
  revisar: Sofá Tortuga, Sofá Arena y Escritorio Fiord.
