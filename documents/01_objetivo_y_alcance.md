# 1. Objetivo y alcance

## Problema
El Hospital Universitario (UNCuyo) quiere conocer la experiencia de sus pacientes. En el plan de trabajo de IA del Hospital, el proyecto **CX-HU (experiencia del paciente)** propone una encuesta corta por QR y WhatsApp, y un modelo de IA que clasifique los comentarios para alertar al área correspondiente.

Leer y clasificar a mano todos los comentarios no escala. Además, un comentario negativo que nadie lee es una queja que no se atiende.

## Motivación
- **Para el Hospital:** detectar automáticamente los comentarios negativos permite priorizar las respuestas y medir la experiencia de forma continua.
- **Para la materia:** es un problema de clasificación de texto con transformers preentrenados y *fine-tuning*. Cubre los contenidos de *Deep Learning for Text*, NLP y LLMs de Inteligencia Artificial II.

## Objetivo general
Construir un clasificador de sentimiento en español que asigne a cada comentario una de tres clases (**negativo**, **neutro** o **positivo**), ajustando un modelo de lenguaje preentrenado y eligiendo sus hiperparámetros de forma sistemática.

## Objetivos específicos
1. Ajustar **RoBERTuito** para clasificar sentimiento en tres clases con el *dataset* público de tweets en español de Cardiff NLP.
2. Implementar **desde cero** un **algoritmo genético** que busque los hiperparámetros del ajuste, maximizando el F1 macro en validación.
3. Evaluar el modelo final **una sola vez** sobre el conjunto de prueba, con varias semillas, y reportar media y desvío.
4. Dejar un pipeline reproducible (código, entorno y documentación), listo para la etapa siguiente con comentarios reales del Hospital.

## Alcance de esta etapa
**Incluido:**
- El modelo propuesto: RoBERTuito con *fine-tuning*.
- La búsqueda genética de hiperparámetros.
- La evaluación en el conjunto de prueba de Cardiff (español).

**Queda para etapas siguientes:**
- **Comparación con otros modelos:**
  - Clase mayoritaria.
  - TF-IDF con regresión logística regularizada.
  - LSTM bidireccional.
  - `robertuito-sentiment-analysis` ya ajustado.
  - LLM *zero-shot*.
- **Cambio de dominio:**
  - Evaluación sobre opiniones de pacientes (corpus COPOS).
  - Evaluación sobre comentarios reales del Hospital, anonimizados y con autorización.
- **Análisis de errores en profundidad,** sobre todo de los comentarios con sentimiento mixto (por ejemplo: "los médicos excelentes, pero esperé tres horas").
- **Trabajo futuro:** análisis de sentimiento por aspecto (atención, espera, limpieza), que es lo que el Hospital necesita para derivar las alertas a cada área.

## Estado del arte (resumen)
- **Modelos tipo BERT/RoBERTa:** el *fine-tuning* de modelos preentrenados es el enfoque estándar para clasificar texto con pocos datos etiquetados.
- **Modelos para español:** BETO, RoBERTa-BNE, BERTIN y RoBERTuito. En su artículo, RoBERTuito supera a los demás en tareas de texto de redes sociales, entre ellas sentimiento (TASS 2020), con F1 macro de 0,707 (Pérez et al., 2022).
- **XLM-T:** unificó un benchmark multilingüe de sentimiento en Twitter. Su parte en español viene de InterTASS 2017, y es el *dataset* que se usa acá (Barbieri et al., 2022).

> PENDIENTE: ampliar el estado del arte para el informe (trabajos de sentimiento en opiniones de pacientes; búsqueda de hiperparámetros con algoritmos evolutivos frente a búsqueda aleatoria o bayesiana).
