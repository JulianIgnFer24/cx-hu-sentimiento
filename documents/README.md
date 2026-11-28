# Documentación de diseño · CX-HU

Esta carpeta reúne las decisiones de diseño, los parámetros y el protocolo experimental del clasificador de sentimiento de CX-HU. Cada documento corresponde a una sección del informe final de **Inteligencia Artificial II** (sección 1.3 de las condiciones de la cátedra).

Lo que todavía no se midió aparece marcado como `> PENDIENTE:` y se completa cuando corren los experimentos. No hay números inventados: todos los valores que aparecen salen de `results/` o de las fuentes citadas.

| # | Documento | Sección del informe | Estado |
|---|---|---|---|
| 1 | [Objetivo y alcance](01_objetivo_y_alcance.md) | Introducción | Completo |
| 2 | [Datos](02_datos.md) | Datos | Completo (EDA medido) |
| 3 | [Modelo](03_modelo.md) | Metodología: arquitectura y diagrama en bloques | Completo |
| 4 | [Entrenamiento](04_entrenamiento.md) | Metodología: entrenamiento e hiperparámetros | Completo |
| 5 | [Algoritmo genético](05_algoritmo_genetico.md) | Metodología: búsqueda de hiperparámetros | Completo (búsqueda ejecutada) |
| 6 | [Evaluación](06_evaluacion.md) | Resultados | Resultados en *test*; falta el análisis de errores con ejemplos |
| 7 | [Reproducibilidad](07_reproducibilidad.md) | Repositorio, datos y modelos (sección 1.2) | Completo |
| 8 | [Ética, licencias y uso de IA](08_etica_licencias_y_uso_de_IA.md) | Discusión y declaración de uso de IA | Completo; revisar antes de entregar |
| — | [Registro de decisiones](registro_de_decisiones.md) | Transversal | Se actualiza con cada decisión |

## Resumen en una línea
Se ajusta **RoBERTuito** (`pysentimiento/robertuito-base-uncased`), un modelo de lenguaje en español preentrenado con tweets, para clasificar textos como **negativo, neutro o positivo**. Se entrena con los tweets en español de **Cardiff NLP** (`tweet_sentiment_multilingual`) y sus hiperparámetros se eligen con un **algoritmo genético implementado desde cero**.
