# 5. Algoritmo genético para la búsqueda de hiperparámetros

Implementación **desde cero** en `src/cxhu/ga.py`, sin librerías como DEAP u Optuna, para poder explicar y justificar cada componente. Los parámetros están en `configs/robertuito.yaml` y el script es `scripts/etapa1/search_ga.py`.

## Por qué un algoritmo genético
- El *fitness* (F1 de validación después de entrenar) **no es derivable** respecto de los hiperparámetros y tiene **ruido**: cambia con la semilla.
- El espacio mezcla genes **continuos** (en escala logarítmica), **enteros** y **categóricos**, y tiene interacciones entre ellos. Por ejemplo, el *learning rate* óptimo depende del tamaño de lote.
- La búsqueda en grilla crece exponencialmente con 8 hiperparámetros. La búsqueda aleatoria no aprovecha lo que ya aprendió. Un algoritmo genético **recombina las configuraciones buenas** y concentra las evaluaciones en las regiones prometedoras.

## Representación (genoma)
Cada individuo es un diccionario con 8 genes. Están definidos en `search_space` y su significado está en [Entrenamiento](04_entrenamiento.md).

| Gen | Tipo | Rango | Escala |
|---|---|---|---|
| `learning_rate` | float | 1e-5 a 1e-4 | logarítmica |
| `batch_size` | categórico | {8, 16, 32} | — |
| `num_epochs` | entero | 2 a 6 | lineal |
| `warmup_ratio` | float | 0 a 0,2 | lineal |
| `weight_decay` | float | 0 a 0,1 | lineal |
| `dropout` | float | 0,05 a 0,3 | lineal |
| `label_smoothing` | float | 0 a 0,15 | lineal |
| `freeze_layers` | entero | 0 a 6 | lineal |

**Escala logarítmica:** el *learning rate* se muestrea, se cruza y se muta sobre `log10(lr)`. Así, pasar de 1e-5 a 2e-5 pesa lo mismo que pasar de 5e-5 a 1e-4: lo que importa es la proporción, no la diferencia absoluta.

**Justificación de los rangos:**
- **`learning_rate`:** los valores habituales para BERT/RoBERTa van de 1e-5 a 5e-5. El rango se extiende hasta 1e-4 para que la búsqueda pueda descubrirlo si con capas congeladas conviene un paso mayor.
- **`num_epochs`:** con pocos datos, más de 6 épocas sobreajusta. Además, el *early stopping* corta antes.
- **`freeze_layers`:** se limita a la mitad inferior del encoder (6 de 12). Congelar más dejaría muy poca capacidad de adaptación.
- **Pesos por clase:** estaban en el diseño original, pero se **eliminaron** porque el *dataset* está perfectamente balanceado y los pesos serían todos 1.

## Función de *fitness*
**F1 macro en *validation*, promedio de 2 semillas** (`fitness_seeds: [42, 43]`). Cada evaluación hace un *fine-tuning* completo por semilla.
- **Por qué F1 macro:** pondera igual las tres clases. Es la métrica principal del proyecto (ver [Evaluación](06_evaluacion.md)).
- **Por qué 2 semillas:** con 324 ejemplos de validación, una sola semilla da un *fitness* ruidoso, y el algoritmo podría premiar la suerte de una inicialización. Promediar dos semillas reduce ese ruido a cambio de duplicar el costo. Como cada corrida tarda unos 18 s, el costo es aceptable.
- **El *test* nunca se usa durante la búsqueda.**

## Operadores

| Operador | Implementación | Parámetro |
|---|---|---|
| Población inicial | Muestreo uniforme en cada rango (en log para el *learning rate*) | 12 individuos |
| Selección | **Torneo**: se eligen k individuos al azar y gana el de mayor *fitness* | k = 3 |
| Elitismo | Los mejores pasan sin cambios a la siguiente generación (no se re-evalúan) | 2 |
| Cruce | Genes float: **BLX-α**, el hijo sale uniforme de `[mín − α·d, máx + α·d]` con `d = |p1 − p2|`. Enteros y categóricos: **uniforme**, se toma el gen de uno de los dos padres | probabilidad 0,8; α = 0,5 |
| Mutación | Cada gen muta con cierta probabilidad. Numéricos: ruido **gaussiano** con desvío del 10 % del rango, y los enteros se mueven al menos un paso. Categóricos: **re-muestreo** entre las otras opciones. Después se recorta al rango | probabilidad 0,2 por gen; σ = 0,1 |
| Parada | Al llegar al número de generaciones o tras 3 generaciones sin mejorar el mejor *fitness* | 8 generaciones; paciencia 3 |

**Por qué BLX-α:** con α = 0,5, el hijo puede caer un poco **fuera** del intervalo entre los padres. Así el cruce explora además de interpolar, y se evita que la población se encierre en el rango inicial.

**Por qué torneo con k = 3:** es una presión selectiva moderada. Los buenos tienen ventaja, pero los individuos medios también pueden reproducirse, lo que conserva diversidad. Además, no depende de la escala del *fitness*.

## Seudocódigo

```
población ← 12 genomas aleatorios
evaluar cada genoma (F1 macro en validation, promedio de 2 semillas)
mejor ← el de mayor fitness
para generación = 1 … 8:
    si pasaron 3 generaciones sin mejorar a `mejor`: terminar
    hijos ← los 2 mejores de la población (elitismo)
    mientras |hijos| < 12:
        p1 ← torneo(k=3);  p2 ← torneo(k=3)
        hijo ← cruce(p1, p2) con prob. 0,8;  si no, copia de p1
        hijo ← mutación(hijo)
        agregar hijo
    evaluar los hijos (los genomas ya evaluados salen de la caché)
    actualizar `mejor`
re-selección: los 3 mejores genomas se re-evalúan con 3 semillas nuevas
devolver el de mayor media
```

## Control del sobreajuste a *validation*
Si se evalúan unas 80 configuraciones sobre los mismos 324 ejemplos, la mejor puede ser mejor "por suerte" con esas semillas y ese conjunto. Para reducir ese sesgo:
1. **Re-selección:** los 3 mejores genomas de toda la búsqueda se re-entrenan con **3 semillas nuevas** (100, 101 y 102), y se elige el de mejor media.
2. **Test intacto:** la configuración elegida se entrena con 5 semillas más y se evalúa **una sola vez** en *test*. `train_final.py` se niega a re-evaluar sin `--force`, y si se fuerza queda registrado en el resultado.

## Detalles de implementación
- **Caché:** cada genoma tiene una clave (los floats se redondean a 4 cifras significativas). Si un hijo es idéntico a un genoma ya evaluado (por ejemplo, un élite o una copia sin mutación), no se vuelve a entrenar.
- **Historial:** cada evaluación se agrega a `results/etapa1/ga/<exp>/history.jsonl` con el genoma, el *fitness*, el F1 por semilla, la mejor época y la duración. Cada generación se agrega a `generations.jsonl` con el mejor, la media, el peor y la diversidad.
- **Diversidad:** es el desvío estándar medio de los genes normalizados a [0, 1]. Si cae a 0, la población convergió (o colapsó).
- **Reanudación:** `state.json` guarda la población, el mejor individuo, el contador de paciencia y el estado del generador aleatorio. Si la búsqueda se corta, se vuelve a correr el mismo comando y retoma desde ahí sin repetir evaluaciones.
- **Reproducibilidad:** el algoritmo usa su propio `random.Random(seed=2026)`, independiente de las semillas de entrenamiento.
- **Memoria:** la memoria de GPU se libera entre evaluaciones.
- **Tests:** `tests/test_ga.py` verifica que los operadores respeten los rangos, que el algoritmo encuentre el óptimo conocido de una función sintética y que la reanudación no repita evaluaciones.

## Presupuesto y duración
- **Evaluaciones:** 12 individuos más hasta 8 generaciones de 10 hijos nuevos, es decir hasta unas 92 evaluaciones (menos si hay caché o parada temprana).
- **Corridas de entrenamiento:** cada evaluación son 2 corridas, unas 184. Se suman 9 de la re-selección y 5 del modelo final.
- **Duración estimada:** alrededor de **1 hora** en la RTX 5060 Ti, a partir de los 18 s medidos por corrida.

## Resultados de la búsqueda (experimento `robertuito_ga`, 2026-11-28)
Fuentes: `results/etapa1/ga/robertuito_ga/` (`best.json`, `history.jsonl`, `generations.jsonl` y `run.log`).

- **Duración real: 45,6 minutos** para **70 evaluaciones** distintas (140 *fine-tunings*), incluida la re-selección.
- **Parada temprana** en la generación 6, tras 3 generaciones sin mejorar el mejor *fitness*.

| Generación | Mejor | Media | Peor | Diversidad |
|---|---|---|---|---|
| 0 | 0,7189 | 0,6938 | 0,6540 | 0,273 |
| 1 | 0,7189 | 0,7065 | 0,6882 | 0,219 |
| 2 | 0,7203 | 0,7147 | 0,7070 | 0,168 |
| 3 | **0,7351** | 0,7147 | 0,7012 | 0,133 |
| 4 | 0,7351 | 0,7158 | 0,6986 | 0,175 |
| 5 | 0,7351 | 0,7159 | 0,7035 | 0,138 |
| 6 | 0,7351 | 0,7182 | 0,7001 | 0,115 |

Figuras: `figs/fitness_por_generacion.png`, `figs/fitness_por_evaluacion.png` y `figs/diversidad.png`.

**Qué hizo bien el algoritmo:** la población pasó de una media de 0,694 con un peor caso de 0,654 a una media de 0,718 con un peor caso de 0,700. **Eliminó rápido las regiones malas del espacio.** Las peores configuraciones tenían lote de 32, *learning rate* bajo (1,3e-5 a 1,7e-5) y pocas épocas o muchas capas congeladas. La diversidad bajó de 0,27 a 0,12, lo que muestra que la población convergió.

**Hacia dónde convergió:** los 6 mejores genomas comparten:
- `batch_size` = 8 y `num_epochs` = 5.
- `freeze_layers` = 3, con un caso de 4.
- `learning_rate` entre 5e-5 y 8e-5.
- `label_smoothing` entre 0,10 y 0,14 y `dropout` alrededor de 0,12.

Es una región coherente: lotes chicos con más pasos de actualización, *learning rate* más alto compensado por congelar la parte inferior del encoder, y *label smoothing* como regularización.

**Re-selección (3 semillas nuevas: 100, 101 y 102):**

| Candidato | *Fitness* en la búsqueda (semillas 42 y 43) | Re-selección (media ± desvío) |
|---|---|---|
| 1.º de la búsqueda (lr 7,9e-5) | 0,7351 | 0,7109 ± 0,0045 |
| **2.º de la búsqueda (elegido)** | 0,7304 | **0,7185 ± 0,0066** |
| 3.º de la búsqueda | 0,7274 | 0,7141 ± 0,0196 |

El mejor de la búsqueda **perdió 2,4 puntos** con semillas nuevas: una parte de su *fitness* venía de la suerte de las semillas 42 y 43 (el sesgo del ganador). Por eso se eligió el segundo.

**Configuración elegida:**
- `learning_rate` = 5,17e-5, `batch_size` = 8, `num_epochs` = 5.
- `warmup_ratio` = 0,148, `weight_decay` = 0,064, `dropout` = 0,119.
- `label_smoothing` = 0,106, `freeze_layers` = 3.

Cómo rinde en *test* y la comparación con la configuración de referencia están en [Evaluación](06_evaluacion.md). **Conclusión adelantada:** en *test* no supera a la referencia.
