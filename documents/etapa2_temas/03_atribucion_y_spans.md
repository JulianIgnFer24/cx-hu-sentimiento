# Etapa 2 · 3. Clasificación, grupos, atribución y spans (Pasos 1 a 4)

> **Corrección del 2026-12-01.** El Hospital es **ambulatorio**: no tiene internación con pernocte, sino sala de día para cirugías ambulatorias. Se reescribieron 123 de los 431 comentarios (fuentes: [área quirúrgica](https://hospital.uncuyo.edu.ar/area-quirurgica-e-internacion), [demanda espontánea](https://hospital.uncuyo.edu.ar/demanda-espontanea7481), [servicios](https://hospital.uncuyo.edu.ar/nuestros-servicios)). Se volvió a correr todo con los mismos hiperparámetros y nuevas fusiones y nombres.
> Los conteos y ejemplos de este documento son de la corrida del 2026-11-28; los vigentes están en [05](05_resultados_y_validacion.md).

## Paso 1 · Clasificar
- **Implementación:** `src/cxhu/temas/clasificar.py`.
- **Proceso:** cada comentario pasa por el mismo preprocesamiento de la etapa 1 y por el modelo de referencia. Se guardan `pred`, `p_neg`, `p_neu`, `p_pos`, `logit_neg`, `logit_neu` y `logit_pos` en `data/etapa2/clasificados.parquet`.
- **Verificaciones al cargar:** que el tokenizer sea *fast*, que la arquitectura sea `model.roberta` y que las etiquetas estén en `id2label`.

## Paso 2 · Grupos de tratamiento
Implementación en `grupos.py`. Umbral de confianza: **0,8**. **Ningún comentario se descarta.**

| Grupo | Condición | Comentarios (corrida actual) | Cómo se recortan los spans |
|---|---|---|---|
| NEG confiable | pred = NEG y p_neg ≥ 0,8 | 86 | IG sobre NEG − POS |
| POS confiable | pred = POS y p_pos ≥ 0,8 | 85 | IG sobre POS − NEG |
| NEU | pred = NEU | 158 | Todas las cláusulas con contenido |
| Incierto | NEG o POS con confianza < 0,8 | 102 | Todas las cláusulas con contenido |

Que haya **102 comentarios inciertos (24 %)** muestra que el modelo, entrenado con tweets, tiene menos confianza con comentarios de hospital. Fuente: `results/etapa2/grupos_resumen.json`.

## Paso 3 · Integrated Gradients
Implementación en `atribucion.py`, con Captum `LayerIntegratedGradients` sobre `model.roberta.embeddings.word_embeddings`.
- **Qué se explica:** una **diferencia de logits**, nunca probabilidades. Para los NEG, `logit(NEG) − logit(POS)`; para los POS, `logit(POS) − logit(NEG)`. En los dos casos, una atribución positiva significa "es parte del motivo".
- **Neutros:** no se les corre IG (no hay una opinión que explicar).
- **Parámetros:** `n_steps = 50`. Si |delta| / |f(x) − f(baseline)| > 0,05, se reintenta con 150 y después con 300 pasos. Se pasan `attention_mask` y `position_ids` como argumentos adicionales e `internal_batch_size = 50`.
- **Por token y por palabra:** la atribución se suma sobre la dimensión del *embedding* (un valor por token) y las subwords se unen en palabras con `word_ids()`, sin los tokens especiales.
- **`position_ids` explícitos:** RoBERTa calcula las posiciones a partir de los `input_ids`, y a los `<pad>` les asigna la posición de *padding*. Se fijan las de la entrada real para que la entrada y el *baseline* usen las mismas posiciones.

### Desvío: el *baseline* es `<mask>`, no `<pad>`
Con el *baseline* del plan (`<s>` + `<pad>`… + `</s>`), **IG no convergía**. Para un comentario de 25 tokens, el delta era 163 veces la diferencia de logits con 50 pasos y todavía 6,8 veces con 300. El integrando llegaba a valores de alrededor de 26.000 en algunos puntos del camino. El problema no estaba en la atención (pasaba igual con `eager` y con `sdpa`).

La causa probable es que **el vector de `<pad>` nunca se entrenó** (es el `padding_idx` del *embedding*): está fuera de la región que el modelo conoce, y el camino recto desde ahí cruza una zona donde el gradiente se dispara.

Prueba con 7 comentarios: |delta| / |f(x) − f(b)| con 50 → 300 pasos.

| *Baseline* | Peor caso con 50 pasos | Peor caso con 300 pasos |
|---|---|---|
| `<pad>` | 163,3 | 6,8 |
| `<unk>` | 0,16 | 0,00 |
| **`<mask>`** | 0,14 | **0,00** |

Se eligió **`<mask>`**: es el token de "información ausente" del preentrenamiento (*masked language modeling*), así que es una referencia natural de "sin texto". Es configurable en `ig.baseline_token`.

**Resultado en la corrida completa:** convergió el **100 %** de los 171 comentarios. 105 usaron 50 pasos y 66 necesitaron 150. La mediana de |delta| / |f(x) − f(b)| es 0,010 y el máximo, 0,050.

### Alineación con el texto original
El modelo ve el texto preprocesado: `@user` pasa a `@usuario`, `😡` a `emoji cara enojada emoji` y `http` a `url`. Pero los spans se recortan sobre el **texto original**. Por eso se construye un mapa de caracteres preprocesado → original con `difflib.SequenceMatcher`. Las partes que el preprocesamiento reemplazó se mapean al bloque original: por ejemplo, "cara enojada" se mapea a "😡". Hay un test en `tests/test_spans.py`.

## Paso 4 · Spans
Implementación en `spans.py`.

**Cláusulas** (sobre el texto original):
- Se corta en `, . ; : ! ? ¿ ¡` y en los conectores *pero, aunque, además, encima, sin embargo, en cambio, mientras que, porque*. "y encima" y "y además" cuentan como un solo corte.
- **Corte en "y":** solo si lo que sigue empieza una cláusula nueva (artículo, pronombre o negación) **y** los dos lados tienen al menos 2 palabras de contenido. Así se separa "tardaron una hora en traerla | el mozo nos ignoró", pero no "los médicos y las enfermeras fueron excelentes". Esta regla se agregó porque la primera versión partía las enumeraciones.

**Selección de spans:**
- **NEG/POS confiables:** el puntaje de cada cláusula es la suma de las atribuciones **positivas** de sus palabras. Se conservan las que tienen al menos el **25 %** del total del comentario.
- **NEU e inciertos:** se conservan las cláusulas con al menos **2 palabras de contenido** (las stopwords de NLTK en español no cuentan).
- **Respaldo:** si no queda ningún span, el comentario completo pasa a ser el span. Pasó en 17 comentarios.

**Genéricos:** son los spans cuyas palabras de contenido están todas en `configs/palabras_sentimiento.txt` (un archivo editable). No entran al modelo de temas.
- El comentario recibe "Elogio genérico", "Queja genérica" o "Comentario genérico" **solo si no tiene ningún otro span con tema**. Si lo tiene, el span genérico no agrega información.
- Después de la primera corrida se agregaron a la lista **adjetivos evaluativos sin tema** (útil, correcto, humano, profesional, amable, divino, grosero…). Esos fragmentos ("re útil", "muy claro y muy humano") formaban un *cluster* propio sin información.

**Resultado:** 541 spans de 431 comentarios (1,26 por comentario); 40 genéricos y 501 que pasan al modelo de temas.

**Ejemplos del plan,** verificados en `tests/test_spans.py`:
- "la comida estaba rica, pero tardaron una hora en traerla y el mozo nos ignoró" → "la comida estaba rica" · "tardaron una hora en traerla" · "el mozo nos ignoró".
- "¿hacen envíos a Luján? ¿aceptan tarjeta?" → "hacen envíos a Luján" · "aceptan tarjeta".

**Consecuencia del diseño:** en los comentarios NEG/POS confiables solo quedan las cláusulas que **explican la polaridad**. Por ejemplo, en "No conseguí turno con cardiología en todo el mes y el estacionamiento es imposible", la cláusula del estacionamiento tuvo menos del 25 % de la atribución y no generó tema. Si interesa capturar todos los temas mencionados, se puede bajar `fraccion_minima`.
