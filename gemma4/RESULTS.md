# Gemma 4 E4B · sentimiento con QLoRA y causas raíz

Dataset: `cardiffnlp/tweet_sentiment_multilingual` (español), con sus particiones oficiales. No se usan datos sintéticos. El test se usó una sola vez, en `evaluate_final.py`.

## Diseño (opción B: generativo, logits de un solo token)
- **Modelo:** `google/gemma-4-E4B-it` (rev `4ecc2ba6`), cargado en 4 bits NF4 con doble cuantización y cómputo en bf16, solo la parte de texto (`key_mapping` de `model.language_model.*` a `model.*`).
- **Clasificación:** sin cabeza de clasificación. transformers 5.24.1 no trae `Gemma4ForSequenceClassification`, así que se pide la etiqueta en el chat. La predicción se lee de los logits de 3 tokens (`Negative` / `Neutral` / `Positive`) en la última posición del prompt, con una sola pasada hacia adelante y sin generar texto.
- **Por qué esas palabras:** `NEU` se tokeniza en dos piezas (`NE` + `U`). Las palabras en inglés son un token cada una, distintas entre sí.
- **Pérdida:** entropía cruzada solo sobre la respuesta (`Etiqueta<turn|>`, 2 tokens).
- **Entrenamiento:** bucle propio, sin trl.
- **Mismo modelo, dos tareas:**
  - con el adaptador LoRA, el modelo da el sentimiento;
  - con el adaptador apagado (`disable_adapter()`), el mismo Gemma genera las causas raíz con el prompt `prompts/clasificacion_causas.txt`.

## Búsqueda genética de hiperparámetros (`search_ga.py`, `config.yaml`)
- **Configuración del genético:** población de 8 y 5 generaciones (0 a 4), torneo k = 3, elitismo 2, cruce BLX-α y mutación gaussiana. Hizo 29 evaluaciones en unas 6 h (19:22 a 01:26).
- **Fitness:** F1 macro medio en validación con las semillas 42 y 43, a 2 épocas.
- **Reselección:** las 3 mejores se vuelven a evaluar con las semillas 44 y 45, y gana la mejor media de 4 semillas.

| Configuración | lr | r | alpha | módulos | lote | F1 val |
|---|---|---|---|---|---|---|
| Referencia (documento) | 2e-4 | 16 | 32 | atención + MLP | 32 | 0,715 (2 semillas) |
| **Elegida por el genético** | **8,1e-5** | **64** | **256** | **MLP** | **64** | **0,727 ± 0,012** (4 semillas) |
| Finalista 2 | 8,1e-5 | 64 | 128 | MLP | 64 | 0,721 ± 0,010 |
| Finalista 3 | 8,1e-5 | 64 | 128 | MLP | 64 | 0,720 ± 0,010 |

La configuración elegida además usa dropout 0,061, warmup 0,053, weight decay 0,087, *scheduler* coseno y paged AdamW 8 bits.

## Resultado final (`results/gemma4/final/resultados.json`)
La configuración elegida se entrenó con 3 semillas, hasta 3 épocas, quedándose con la mejor época en validación.

| Modelo | F1 macro val | F1 macro test | Accuracy test |
|---|---|---|---|
| Gemma 4 E4B sin fine-tuning | 0,669 | 0,671 | 0,677 |
| **Gemma 4 E4B + QLoRA (genético)** | **0,724 ± 0,005** | **0,746 ± 0,006** | **0,745 ± 0,005** |

Por semilla, en test:

| Semilla | F1 test | Mejor época |
|---|---|---|
| 42 | 0,753 | 2 |
| 43 | 0,745 | 3 |
| 44 | 0,741 | 3 |

F1 por clase en test (semilla 42):

| Clase | F1 |
|---|---|
| NEG | 0,79 |
| NEU | 0,67 |
| POS | 0,79 |

El neutro es la clase difícil. Casi todos los errores son NEU↔NEG y NEU↔POS; NEG↔POS es raro (10 + 4 de 870).

**Costos** (RTX 5060 Ti de 16 GB):
- **VRAM pico:** 10,9 GB entrenando y 9,9 GB en inferencia.
- **Tiempo de entrenamiento:** unos 165 s por época y ~8,3 min por modelo de 3 épocas.
- **Latencia con lote 1:** 71 ms por comentario sin adaptador y unos 94 ms con adaptador.
- **Adaptadores:** `outputs/gemma4-e4b-sentiment/seed{42,43,44}`. Para inferencia se recomienda **seed43**, el de mejor validación.

**Errores:** los 50 errores más confiados están en `results/gemma4/final/errores_mas_confiados.csv`.

## Causas raíz (`infer_gemma4_sentiment.py --causas`)
- **Flujo:**
  1. Se arman las candidatas: e5 top-12, más las 4 causas más frecuentes.
  2. Gemma genera la respuesta sin el adaptador.
  3. Se valida en código: JSON, evidencia literal, nombre neutro y consistencia de la decisión.
  4. Si la causa es nueva, se compara con la taxonomía usando e5. Si la similitud supera el umbral, se fusiona y queda como alias.
- **Umbral de fusión calibrado en 0,92** (antes 0,88), con `calibrar_umbral.py`. e5 da similitudes altas incluso entre causas distintas: entre 10 causas hospitalarias distintas, la mediana es 0,885 y el máximo 0,917. Entre sinónimos, la mediana es 0,946.

  | Umbral | Pares distintos fusionados | Sinónimos detectados |
  |---|---|---|
  | 0,88 | 24 / 45 | 6 / 6 |
  | 0,92 | **0 / 45** | **5 / 6** |

  En la prueba, con 0,88 `limpieza_instalaciones` y `tiempo_espera` terminaban fusionadas dentro de `atencion_personal`. Con 0,92 quedan separadas.
- **Prueba con 5 comentarios inventados** (`results/gemma4/prueba_inferencia/`):
  - Taxonomía resultante: `atencion_personal` ×3, `limpieza_instalaciones`, `tiempo_espera`, `gestion_cita`.
  - Un comentario multi-tema ("la enfermera es un amor, pero el baño estaba sucio") salió con 2 menciones de polaridad opuesta y sentimiento general NEU.
  - En un caso ("La comida llegó fría y tardaron mucho"), Gemma devolvió dos veces una decisión inconsistente. La validación la rechazó y el comentario quedó **en revisión, sin menciones**: no se inventa una causa.
- **Pendiente:** medir la calidad de las causas sobre una muestra etiquetada a mano. No hay *ground truth* de causas en Cardiff.

## Clase «No aplica» (comentarios que no hablan del hospital)
Sugerencia del profesor. **No se agrega una cuarta clase al clasificador ni se reentrena.** Cardiff no tiene ejemplos de esa clase: todos sus tweets "no hablan del hospital", así que no se podría entrenar ni evaluar.

**Cómo funciona:** la decisión se toma en la etapa de causas, en la misma llamada y sin costo extra.
- El prompt (`prompts/clasificacion_causas.txt`) pide primero `es_sobre_el_hospital` (true/false). Si es false, también pide `motivo_no_aplica`, con las menciones vacías. Ante la duda, true.
- La validación en código exige un booleano. Si es false, no puede haber menciones y tiene que haber motivo.
- El sentimiento se sigue calculando y guardando, pero un comentario «No aplica» no cuenta en el panel (distribución, serie diaria, canales) ni crea temas.
- En la base son las columnas `analisis.aplica` y `analisis.motivo_no_aplica`. `NULL` quiere decir que el análisis quedó en revisión.

**Prueba** (`probar_no_aplica.py` con llama.cpp, `results/gemma4/evaluacion/prueba_no_aplica.json`):

| Grupo | n | Sobre el hospital | No aplica | En revisión |
|---|---|---|---|---|
| Opiniones del hospital (base) | 10 | 8 | 0 | 2 |
| Tweets de test de Cardiff | 15 | 0 | 15 | 0 |
| Casos borde | 8 | 5 | 3 | 0 |

- **Revisiones:** los 2 comentarios en revisión fallaron otra validación (la lista de candidatas), no la decisión de aplicabilidad.
- **Casos borde:**
  - "hola", "prueba" y "Compro dólares…" salieron «No aplica».
  - "Gracias por todo", "¿A qué hora abre la farmacia del hospital?" y "Mi hijo estuvo internado en neo…" salieron sobre el hospital.
  - "El médico de mi obra social no atiende los viernes" salió sobre el hospital. Es discutible: puede no ser del Hospital Universitario.
- **Limitación:** es una prueba chica, sin etiquetas a mano. Para medirla bien hace falta una muestra de comentarios reales del hospital mezclada con comentarios ajenos, etiquetada a mano.

## Evaluación del anteproyecto (`evaluar_anteproyecto.py`, `results/gemma4/evaluacion/`)
**Referencia sin genético, 3 semillas** (`evaluate_reference.py`):
- Validación: 0,722 ± 0,011.
- Test: 0,730 ± 0,015 (por semilla 0,713, 0,740 y 0,736).
- Accuracy en test: 0,732 ± 0,013.

**Bootstrap pareado** (10.000 remuestreos del test, F1 medio de las semillas):

| Diferencia | Valor | IC 95 % |
|---|---|---|
| Ajustado − sin ajuste | +0,075 | [0,050; 0,101] |
| Ajustado − referencia | +0,017 | [0,004; 0,029] |
| Referencia − sin ajuste | +0,058 | [0,034; 0,083] |

**Fidelidad de IG** (100 tweets de test, borrando el 20 % de palabras de mayor atribución frente a borrar al azar):
- Caída de la probabilidad: 0,365 contra 0,160. Diferencia 0,205 [0,142; 0,268].
- Por clase predicha: NEG 0,28, NEU −0,03, POS 0,32. En los neutros no se cumple.
- |delta| de convergencia: mediana 1,3, p90 4,5, máximo 16 logits.

**Causas** (60 tweets + 60 comentarios sintéticos de hospital de Claude Haiku, llama.cpp, taxonomía vacía):
- **Tweets:** 56 «No aplica» y 3 falsos positivos.
- **Hospital, validación:** 40 pasan y 20 quedan en revisión. 17 de esas revisiones son por `evaluacion_candidatas no cubre exactamente las candidatas`, sobre todo con la taxonomía grande y en comentarios multi-aspecto.
- **Hospital, sentimiento:** coincide con el del generador en 57 de 60.
- **Coherencia IG–causas:** 35 de 40.
- **Evidencia literal:** 100 %.
- **Taxonomía:** 14 temas. La única fusión fue errónea (horarios → ubicación, 0,939).
- **Revisión manual precargada** (`causas_revision_manual.csv`, 40 comentarios de hospital): 33 correctas, 6 parciales y 1 incorrecta. Falta alguna causa en 4. Las 47 polaridades son correctas.

## Explicabilidad (IG, `--ig`)
- **Método:** Integrated Gradients sobre `embed_tokens`. La línea de base reemplaza los tokens del texto por pad. Los *embeddings* por capa de Gemma no se interpolan.
- **Qué mide:** cuánto empuja cada palabra hacia la clase elegida. Es una estimación.
- **Lo que se vio:**
  - En "excelente el trato" pesan *trato* y *excelente*.
  - En el comentario NEU mixto, *sucio*, *pero* y *habitación* empujan en contra de NEU, es decir, hacia NEG.
- **Cuidado:** el error de completitud (*delta*) es grande, entre 0,5 y 14 logits. Como los *embeddings* por capa no se interpolan, la suma de atribuciones no reproduce exactamente la diferencia de logits. Se usa como métrica cualitativa (qué palabras pesan más), no como una descomposición exacta.

## Desvíos respecto del pedido original
- No se usa trl: el bucle de entrenamiento es propio, para calcular la pérdida solo sobre la respuesta.
- No hay cabeza de clasificación, porque la clase no existe para Gemma 4. Se leen los logits de 3 tokens.
- Etiquetas en inglés de un solo token en lugar de POS / NEU / NEG.
- Para entrar en el presupuesto de ~12 h: búsqueda con 2 épocas y 2 semillas, y final con 3 épocas y 3 semillas.
- La comparación con BERT / RoBERTuito no está incluida en este documento.

## Latencias (RTX 5060 Ti 16 GB)
Por comentario, en la app, el tiempo es casi todo la generación de causas raíz. Esa etapa escribe un JSON de entre 300 y 1.500 tokens.

**Etapa de causas sobre los mismos 19 comentarios** (`results/gemma4/latencias/`):

| Motor de generación | s por comentario (media · mediana · máx.) | tokens/s | Con reintento | Válidos |
|---|---|---|---|---|
| transformers 5.24 + bitsandbytes NF4 | 40,0 · 37,6 · 91,8 | ~14 | 4 de 19 | sin dato (corrida cortada) |
| **llama.cpp (CUDA sm_120) · GGUF Q4_K_M** | **7,5 · 6,9 · 16,9** | **~95** | **1 de 19** | **18 de 19** |

Ambos motores usan el mismo modelo, el mismo prompt, decodificación determinista y la misma validación. El GGUF se convirtió desde `models/gemma-4-e4b-it` con `gemma4/convertir_gguf.py` y se cuantizó con `llama-quantize` a Q4_K_M. La etapa de causas no usa el adaptador, así que no hace falta llevar el LoRA a llama.cpp.

**Cómo queda la app:**
- El sentimiento sigue en transformers con el adaptador LoRA (~0,1 s).
- Las causas van a `llama-server` (`gemma4/llama_servidor.sh`) si está levantado; si no, vuelven a transformers.
- VRAM total: ~13,3 GB (9,6 GB transformers + 3,7 GB llama.cpp).
- El primer comentario después de cargar tarda más (~24 s) por el calentamiento. Después, entre 4 y 12 s.

**API y base de datos** (p50, 50 pedidos):

| Endpoint | Latencia |
|---|---|
| Panel (`/api/resumen`) | 65 ms |
| Lista de comentarios | 40 ms |
| Detalle de un comentario | 51 ms |
| Temas | 26 ms |
