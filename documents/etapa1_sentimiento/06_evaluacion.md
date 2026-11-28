# 6. Evaluación

## Métricas
Se calculan en `src/cxhu/metrics.py`.

| Métrica | Rol | Por qué |
|---|---|---|
| **F1 macro** | **Principal**: *fitness* del algoritmo genético, selección de época y reporte final | Promedia el F1 de las tres clases con el mismo peso. No deja que una clase fácil esconda una difícil (el neutro) |
| *Recall* de la clase negativa | Secundaria, la más importante para el Hospital | Un comentario negativo no detectado es una queja que nadie atiende |
| *Accuracy* | Secundaria | Permite comparar con lo publicado (Cardiff/XLM-T reporta *accuracy*) |
| F1 por clase | Análisis | Muestra qué clase falla |
| Matriz de confusión | Análisis de errores | Muestra hacia dónde se equivoca el modelo, por ejemplo neutro ↔ negativo |

**Referencias:**
- **Piso por clase mayoritaria:** F1 macro = 0,167 y *accuracy* = 0,333, porque las clases están balanceadas.
- **Publicado para el mismo *test*:** el modelo `cardiffnlp/xlm-v-base-tweet-sentiment-es` (XLM-V base ajustado con este *dataset*) reporta alrededor de **0,63 de *accuracy*** en *test*.

## Protocolo
1. **Búsqueda:** el algoritmo genético solo ve *train* y *validation* (ver [Algoritmo genético](05_algoritmo_genetico.md)).
2. **Re-selección:** los 3 mejores genomas se evalúan con 3 semillas nuevas en *validation*, y se elige el de mejor media.
3. **Entrenamiento final:** la configuración elegida se entrena con **5 semillas** (1 a 5). En cada corrida se elige la mejor época por *validation*.
4. **Evaluación en *test*:** se hace **una sola vez** y se reporta **media ± desvío** de las 5 semillas. `scripts/etapa1/train_final.py` se niega a volver a evaluar en *test* si el resultado ya existe, salvo con `--force`, y eso queda registrado en el JSON.
5. **Modelo publicado:** se guarda el de la semilla con mejor F1 en *validation*, no en *test*, para no usar el *test* al elegir.
6. **Referencia sin búsqueda:** la misma evaluación con `reference_hparams`, para medir cuánto aporta el algoritmo genético.

## Por qué varias semillas
Con 1.839 ejemplos de entrenamiento, el resultado del ajuste depende de la inicialización de la cabeza, del orden de los lotes y del *dropout*. Una sola corrida puede variar varios puntos de F1. Reportar media ± desvío de 5 semillas muestra el rendimiento esperado y no un resultado afortunado.

## Resultados (2026-11-28)
Fuentes: `results/etapa1/final/referencia.json` y `results/etapa1/final/robertuito_ga.json`. Son 5 semillas por configuración, con media ± desvío. Cada configuración se evaluó **una sola vez** en *test*.

| Configuración | F1 macro (*validation*) | F1 macro (*test*) | *Accuracy* (*test*) | *Recall* negativo (*test*) |
|---|---|---|---|---|
| Piso: clase mayoritaria | — | 0,167 | 0,333 | — |
| Publicado: XLM-V base ajustado (Cardiff) | — | — | ≈ 0,63 | — |
| **Referencia (sin búsqueda)** | 0,712 ± 0,006 | **0,713 ± 0,014** | **0,717 ± 0,012** | **0,813 ± 0,021** |
| Algoritmo genético (elegida) | 0,710 ± 0,012 | 0,705 ± 0,011 | 0,706 ± 0,013 | 0,737 ± 0,073 |

**F1 por clase en *test*** (media de 5 semillas):

| Configuración | Negativo | Neutro | Positivo |
|---|---|---|---|
| Referencia | 0,769 | 0,602 | 0,769 |
| Algoritmo genético | 0,744 | 0,607 | 0,764 |

**Matriz de confusión media en *test*, configuración de referencia** (filas: clase real; columnas: predicción; 290 ejemplos por clase):

| | negativo | neutro | positivo |
|---|---|---|---|
| **negativo** | 235,8 | 42,0 | 12,2 |
| **neutro** | 70,0 | 164,0 | 56,0 |
| **positivo** | 17,8 | 48,6 | 223,6 |

**Matriz de confusión media en *test*, algoritmo genético:**

| | negativo | neutro | positivo |
|---|---|---|---|
| **negativo** | 213,6 | 62,0 | 14,4 |
| **neutro** | 55,8 | 176,6 | 57,6 |
| **positivo** | 13,8 | 52,2 | 224,0 |

## Análisis
1. **RoBERTuito ajustado supera claramente lo publicado** para este *test*. Con cualquiera de las dos configuraciones, la *accuracy* está entre 0,71 y 0,72, contra alrededor de 0,63 del modelo de referencia de Cardiff (XLM-V base). Esto respalda la elección de un modelo preentrenado con texto informal en español.
2. **El algoritmo genético no mejoró a la configuración de referencia en *test*.** El F1 macro dio 0,705 contra 0,713. La diferencia (−0,008) es menor que el desvío entre semillas (0,011 a 0,014), así que **no es significativa**. En *recall* negativo, la configuración del algoritmo genético es peor (0,737 contra 0,813) y mucho más inestable (desvío de 0,073).
3. **Por qué pasó.** Las diferencias de *fitness* entre las buenas configuraciones (alrededor de 0,01) **son del mismo tamaño que el ruido entre semillas** (alrededor de 0,01) con un conjunto de validación de 324 ejemplos. El algoritmo sí descartó las regiones malas (ver [Algoritmo genético](05_algoritmo_genetico.md)), pero la configuración de referencia ya estaba en la región buena. Entre configuraciones buenas, la búsqueda en parte siguió ruido. La re-selección lo mostró: el mejor de la búsqueda cayó 2,4 puntos con semillas nuevas.
4. **Efecto del *label smoothing* y del congelamiento:** la configuración elegida (*label smoothing* de 0,106 y 3 capas congeladas) predice "neutro" más seguido. Mejora apenas el neutro (0,607 contra 0,602) a costa de pasar negativos a neutro (62 contra 42 por semilla). Para el Hospital es el **peor intercambio posible**, porque son quejas que no se detectan.
5. **El neutro es la clase más difícil** en las dos configuraciones: F1 de alrededor de 0,60, contra alrededor de 0,77 de negativo y positivo. Se confunde hacia los dos lados, sobre todo hacia el negativo (70 casos de 290 en la referencia).

## Ejemplos de comentarios de pacientes
Escritos a mano para probar el modelo. **No forman parte de ningún conjunto de evaluación.**

| Comentario | Referencia (semilla 42) | Algoritmo genético (modelo guardado, semilla 3) |
|---|---|---|
| "El hospital es excelente, pero estuve esperando 3 horas para que me atendieran" | Neutro (89 %) | Neutro (63 %) |
| "No me gustó la atención" | **Negativo (92 %)** | Neutro (54 %); negativo 42 % |
| "Muy buen servicio, los doctores muy amables!" | Positivo (99 %) | Positivo (90 %) |

- El **sentimiento mixto** (elogio más queja) se resuelve como neutro. Esto justifica el análisis por aspecto como trabajo futuro.
- Con el modelo del algoritmo genético, la queja "No me gustó la atención" pasa a neutro. Es coherente con su menor *recall* negativo en *test*.

## Conclusiones de esta etapa y próximos pasos
- **Para el Hospital conviene, por ahora, la configuración de referencia:** tiene el mismo F1 y detecta más negativos.
- **Para que la búsqueda genética aporte, hace falta un *fitness* menos ruidoso.** Las opciones:
  - *Fitness* por validación cruzada de *k* particiones sobre *train* + *validation*.
  - Más semillas por evaluación.
  - Incluir el *recall* negativo en el *fitness*, si la prioridad del Hospital es detectar quejas.
- **Honestidad metodológica:** el *test* ya se usó una vez con cada configuración. Si se repite la búsqueda con un *fitness* nuevo, hay que decidirlo sin mirar el *test* y declararlo en el informe como segunda iteración del protocolo.

> PENDIENTE: análisis de errores con ejemplos concretos del *test* (sarcasmo, negaciones, sentimiento mixto).

## Etapa siguiente (fuera de este alcance)
- Comparación con la clase mayoritaria, TF-IDF con regresión logística, LSTM bidireccional, `robertuito-sentiment-analysis` y un LLM *zero-shot*, todos sobre el mismo *test*.
- Cambio de dominio: evaluación sobre COPOS (opiniones de pacientes) y sobre comentarios del Hospital.
