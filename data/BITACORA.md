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

### Pendiente
- Fase 2 (compañeros de deep learning): acordar el orden de medidas, leer los diccionarios con `fusionar_piezas()` y añadir Rojo y Cobre a sus colores.
- `pipeline.py` que lance la fase 0, la 1 y la 2 seguidas.
- Sección de daños duplicada (s23).
- Dudas para FullStack: subida sin coste, kit antivuelco, envíos a Baleares y Canarias.
- Repetir las 10 preguntas de producto del "antes" cuando el enriquecimiento esté en el bot.