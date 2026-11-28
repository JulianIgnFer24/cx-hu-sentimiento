# 4. Entrenamiento (fine-tuning)

Implementación en `src/cxhu/transformer.py`, función `train_and_eval(hparams, seed)`. Usa el `Trainer` de Hugging Face Transformers (versión 5).

## Esquema
1. Se fija la semilla (Python, NumPy y PyTorch).
2. Se carga RoBERTuito con la cabeza de 3 clases y el *dropout* del genoma, y se congelan `freeze_layers` capas.
3. Se entrena sobre *train* con la pérdida de entropía cruzada, con *label smoothing* opcional.
4. Al final de cada época se evalúa en *validation*. Se guardan **en memoria** los pesos de la época con mejor F1 macro.
5. Si el F1 de *validation* no mejora durante **2 épocas seguidas**, el entrenamiento se corta (*early stopping*).
6. Se restauran los pesos de la mejor época y se calculan las métricas.

Los pesos de la mejor época se guardan en RAM y no en disco. Así se evita escribir un *checkpoint* de 435 MB por época en cada una de las aproximadamente 160 corridas de la búsqueda.

## Parámetros fijos
Están en `FIXED`, dentro de `transformer.py`.

| Parámetro | Valor | Justificación |
|---|---|---|
| Optimizador | AdamW (`adamw_torch_fused`) | Estándar para *fine-tuning* de transformers; la versión *fused* es más rápida en GPU |
| *Scheduler* | Lineal con *warmup* | Sube de 0 al *learning rate* durante el *warmup* y baja linealmente a 0. Es el esquema habitual para modelos tipo BERT |
| Recorte de gradiente | Norma máxima 1,0 | Estabilidad en los primeros pasos |
| Precisión | bfloat16 mixta (`bf16=True`) | La RTX 5060 Ti la soporta; es más rápida y usa menos memoria sin perder estabilidad |
| Largo máximo | 128 tokens | Límite del modelo; ningún tweet lo supera (ver Datos) |
| Lote de evaluación | 64 | Solo afecta la velocidad |
| Paciencia del *early stopping* | 2 épocas | Corta las corridas que ya empezaron a sobreajustar |
| Selección de época | Mejor F1 macro en *validation* | La misma métrica que optimiza el algoritmo genético |

## Hiperparámetros que busca el algoritmo genético
Rangos en `configs/robertuito.yaml`.

| Hiperparámetro | Rango | Qué controla |
|---|---|---|
| `learning_rate` | 1e-5 a 1e-4 (escala log) | Tamaño de los pasos. Muy alto destruye el preentrenamiento; muy bajo no llega a adaptarse |
| `batch_size` | {8, 16, 32} | Ruido del gradiente y pasos por época |
| `num_epochs` | 2 a 6 | Máximo de épocas; el *early stopping* puede cortar antes |
| `warmup_ratio` | 0 a 0,2 | Proporción de pasos de calentamiento del *learning rate* |
| `weight_decay` | 0 a 0,1 | Regularización L2 desacoplada de AdamW |
| `dropout` | 0,05 a 0,3 | *Dropout* de las capas ocultas y de la cabeza (por defecto, 0,1) |
| `label_smoothing` | 0 a 0,15 | Suaviza las etiquetas para que el modelo no se sobreconfíe; útil si hay ruido de anotación |
| `freeze_layers` | 0 a 6 | Capas inferiores congeladas (más los *embeddings* si es > 0) |

**Configuración de referencia** (`reference_hparams`): son los valores habituales para *fine-tuning* de modelos tipo BERT, sin búsqueda. Sirve para medir cuánto aporta el algoritmo genético.
- `learning_rate` = 3e-5, `batch_size` = 16, `num_epochs` = 4.
- `warmup_ratio` = 0,1, `weight_decay` = 0,01, `dropout` = 0,1.
- `label_smoothing` = 0, `freeze_layers` = 0.

## Medición preliminar (prueba del pipeline)
Con la configuración de referencia y la semilla 42, sobre *validation*:
- F1 macro: **0,712** en la mejor época (la 3).
- *Accuracy*: 0,716.
- *Recall* de la clase negativa: 0,806.
- Duración: **18 s** para 4 épocas en la RTX 5060 Ti.

Matriz de confusión en *validation* (filas: clase real; columnas: predicción):

| | negativo | neutro | positivo |
|---|---|---|---|
| **negativo** | 87 | 18 | 3 |
| **neutro** | 28 | 59 | 21 |
| **positivo** | 6 | 16 | 86 |

Se confirma que **el neutro es la clase más difícil**: el modelo lo confunde hacia los dos lados.

Esta medición se tomó **antes** de agregar la normalización `http → url`. Con esa normalización, la misma configuración y la misma semilla dan **F1 macro 0,704** (mejor época: la 4). Esa diferencia está dentro de la variación esperable entre corridas.

Es una sola corrida en *validation* y no es un resultado final. Los resultados con varias semillas y en *test* están en [Evaluación](06_evaluacion.md).

## Costo computacional
- **Una corrida:** unos 18 s con lote de 16 y 4 épocas, más o menos 4 s por época. Con lote de 8 tarda más y con capas congeladas, menos.
- **Una evaluación del algoritmo genético:** son 2 semillas, así que unos 30 a 60 s.

- **Tiempo real de la búsqueda completa: 45,6 minutos**, para 70 evaluaciones (140 *fine-tunings*) más la re-selección.
- **Entrenamiento final con 5 semillas:** 1,4 minutos con la referencia y 2,1 minutos con la configuración del algoritmo genético. Esta última tarda más porque usa lote de 8.
