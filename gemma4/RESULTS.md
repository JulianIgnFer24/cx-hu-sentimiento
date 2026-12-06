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
