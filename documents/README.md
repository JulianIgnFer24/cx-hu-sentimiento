# Documentación · CX-HU

Decisiones de diseño, parámetros, resultados y protocolo experimental del análisis de comentarios de pacientes del Hospital Universitario (UNCuyo). También es la base del informe final de **Inteligencia Artificial II**.

Ningún número está inventado: todos salen de `results/` o de las fuentes citadas. Lo que falta medir o revisar aparece como `PENDIENTE` o como `revisado: false`.

## Etapas del proyecto

| Etapa | Qué resuelve | Estado | Documentos | Código |
|---|---|---|---|---|
| **1 · Sentimiento** | Clasificar cada comentario como negativo, neutro o positivo con RoBERTuito ajustado e hiperparámetros elegidos por un algoritmo genético | ✅ Hecha. *Test*: F1 macro 0,713 (referencia) | [`etapa1_sentimiento/`](etapa1_sentimiento/) | `src/cxhu/*.py`, `scripts/etapa1/` |
| **2 · Temas por polaridad** | Etiquetar cada comentario con uno o más temas y medir cada tema del lado de los elogios, de las críticas y de los neutros | ✅ Primera iteración con datos sintéticos. Nombres de temas pendientes de revisión humana | [`etapa2_temas/`](etapa2_temas/) | `src/cxhu/temas/`, `scripts/etapa2/` |
| 3 · Comparación de modelos | Líneas base del sentimiento: clase mayoritaria, TF-IDF con regresión logística, LSTM, `robertuito-sentiment-analysis`, LLM *zero-shot* | Pendiente | — | — |
| 4 · Datos reales | Comentarios del Hospital (anonimizados y con autorización) o COPOS: cambio de dominio del sentimiento y nuevo ajuste de los temas | Pendiente: faltan los datos | — | — |
| 5 · Taxonomía fija (opcional) | Asignar spans nuevos a la lista de temas aprobada, para comparar entre períodos | Pendiente | — | — |

El [registro de decisiones](registro_de_decisiones.md) es común a todas las etapas.

## Etapa 1 · Sentimiento
| # | Documento | Sección del informe |
|---|---|---|
| 1 | [Objetivo y alcance](etapa1_sentimiento/01_objetivo_y_alcance.md) | Introducción |
| 2 | [Datos](etapa1_sentimiento/02_datos.md) | Datos |
| 3 | [Modelo](etapa1_sentimiento/03_modelo.md) | Metodología: arquitectura y diagrama en bloques |
| 4 | [Entrenamiento](etapa1_sentimiento/04_entrenamiento.md) | Metodología: entrenamiento |
| 5 | [Algoritmo genético](etapa1_sentimiento/05_algoritmo_genetico.md) | Metodología: búsqueda de hiperparámetros |
| 6 | [Evaluación](etapa1_sentimiento/06_evaluacion.md) | Resultados |
| 7 | [Reproducibilidad](etapa1_sentimiento/07_reproducibilidad.md) | Repositorio (sección 1.2) |
| 8 | [Ética, licencias y uso de IA](etapa1_sentimiento/08_etica_licencias_y_uso_de_IA.md) | Discusión y declaración de uso de IA |

## Etapa 2 · Temas por polaridad
| # | Documento | Contenido |
|---|---|---|
| 1 | [Objetivo y adaptaciones](etapa2_temas/01_objetivo_y_adaptaciones.md) | Objetivo, diagrama del pipeline y qué se adaptó del plan |
| 2 | [Datos sintéticos](etapa2_temas/02_datos_sinteticos.md) | Por qué sintéticos, contenido y limitaciones |
| 3 | [Atribución y spans](etapa2_temas/03_atribucion_y_spans.md) | Pasos 1 a 4: grupos, Integrated Gradients (*baseline* `<mask>`), cláusulas y genéricos |
| 4 | [Modelo de temas](etapa2_temas/04_modelo_de_temas.md) | Pasos 5 y 6: e5, proyección de polaridad, BERTopic y temas descubiertos |
| 5 | [Resultados y validación](etapa2_temas/05_resultados_y_validacion.md) | Pasos 7 a 9: métricas por tema, tablas, *deletion test*, SHAP y temas vs. referencia |
| 6 | [Uso y limitaciones](etapa2_temas/06_uso_y_limitaciones.md) | Cómo correrlo, archivos editables, limitaciones y próximos pasos |
