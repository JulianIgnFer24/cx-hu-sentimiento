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
4. **Evaluación en *test*:** se hace **una sola vez** y se reporta **media ± desvío** de las 5 semillas. `scripts/train_final.py` se niega a volver a evaluar en *test* si el resultado ya existe, salvo con `--force`, y eso queda registrado en el JSON.
5. **Modelo publicado:** se guarda el de la semilla con mejor F1 en *validation*, no en *test*, para no usar el *test* al elegir.
6. **Referencia sin búsqueda:** la misma evaluación con `reference_hparams`, para medir cuánto aporta el algoritmo genético.

## Por qué varias semillas
Con 1.839 ejemplos de entrenamiento, el resultado del ajuste depende de la inicialización de la cabeza, del orden de los lotes y del *dropout*. Una sola corrida puede variar varios puntos de F1. Reportar media ± desvío de 5 semillas muestra el rendimiento esperado y no un resultado afortunado.

## Resultados
> PENDIENTE: completar con `results/final/robertuito_ga.json` y `results/final/referencia.json`.

| Configuración | F1 macro (*test*) | *Accuracy* (*test*) | *Recall* negativo (*test*) |
|---|---|---|---|
| Referencia (sin búsqueda) | PENDIENTE | PENDIENTE | PENDIENTE |
| Algoritmo genético (elegida) | PENDIENTE | PENDIENTE | PENDIENTE |

> PENDIENTE: análisis de errores.
> - Matriz de confusión media en *test*.
> - Ejemplos mal clasificados por tipo de error.
> - Tweets con sarcasmo, sentimiento mixto o negaciones.

## Etapa siguiente (fuera de este alcance)
- Comparación con la clase mayoritaria, TF-IDF con regresión logística, LSTM bidireccional, `robertuito-sentiment-analysis` y un LLM *zero-shot*, todos sobre el mismo *test*.
- Cambio de dominio: evaluación sobre COPOS (opiniones de pacientes) y sobre comentarios del Hospital.
