# Etapa 2 · 1. Objetivo y adaptaciones del plan

> **Corrección del 2026-12-01.** El Hospital es **ambulatorio**: no tiene internación con pernocte, sino sala de día para cirugías ambulatorias. Se reescribieron 123 de los 431 comentarios (fuentes: [área quirúrgica](https://hospital.uncuyo.edu.ar/area-quirurgica-e-internacion), [demanda espontánea](https://hospital.uncuyo.edu.ar/demanda-espontanea7481), [servicios](https://hospital.uncuyo.edu.ar/nuestros-servicios)). Se volvió a correr todo con los mismos hiperparámetros y nuevas fusiones y nombres.
> Los conteos y ejemplos de este documento son de la corrida del 2026-11-28; los vigentes están en [05](05_resultados_y_validacion.md).

## Objetivo
A partir de comentarios ya clasificados por el modelo de sentimiento de la etapa 1 (POS, NEG o NEU):
1. **Etiquetar cada comentario con uno o más temas** ("Tiempos de espera", "Enfermería", "Turnos"…), sin importar su polaridad, para poder filtrar por tema y por polaridad.
2. **Medir cada tema de los dos lados:** qué porcentaje de las críticas, de los elogios y de los comentarios neutros habla de él, con ejemplos reales.

Se usa **un solo modelo de temas** para todas las polaridades. Así hay una única lista de temas y cada uno se puede comparar entre positivos, negativos y neutros.

El plan original es "Plan del agente: temas en comentarios positivos, negativos y neutros" (28/11/2026). Esta implementación lo sigue paso por paso. Los desvíos están justificados abajo y en el [registro de decisiones](../registro_de_decisiones.md).

## Pipeline

```mermaid
flowchart LR
    A[Comentarios] --> P1["1 · Clasificar<br/>RoBERTuito (etapa 1)"]
    P1 --> P2{"2 · Grupo"}
    P2 -- "NEG/POS con p ≥ 0,8" --> P3["3 · Integrated Gradients<br/>NEG−POS / POS−NEG"]
    P2 -- "NEU o incierto" --> P4b["4 · Cláusulas con<br/>≥ 2 palabras de contenido"]
    P3 --> P4a["4 · Cláusulas con<br/>≥ 25 % de la atribución"]
    P4a --> G{"¿Genérico?"}
    P4b --> G
    G -- sí --> GEN["Elogio / Queja / Comentario genérico"]
    G -- no --> P5["5 · Embeddings e5<br/>sin componente de polaridad"]
    P5 --> P6["6 · BERTopic<br/>UMAP + HDBSCAN + c-TF-IDF"]
    P6 --> P7["7 · Nombres y métricas<br/>pct_neg · pct_pos · balance"]
    P7 --> P8["8 · Tablas para filtrar"]
    P8 --> P9["9 · Validación"]
```

Código: un módulo por paso en `src/cxhu/temas/`. El script `scripts/etapa2/pipeline.py` corre los pasos con `--desde` y `--hasta`. Los umbrales están en `configs/temas.yaml`.

## Adaptaciones del plan al modelo de este proyecto
El plan es genérico (los ejemplos son de restaurantes, con BERT). Para RoBERTuito y el Hospital se ajustó lo siguiente:

| Punto del plan | En este proyecto | Motivo |
|---|---|---|
| Arquitectura `model.bert` / marcador `##` o `Ġ` | **RoBERTa**: `model.roberta.embeddings.word_embeddings`. Subwords de SentencePiece (`▁`), unidas con `word_ids()` | Se verificó con el tokenizer *fast* (`is_fast=True`) |
| Etiquetas NEG/NEU/POS | `id2label` = `negativo`/`neutro`/`positivo`, mapeadas a NEG/NEU/POS | Verificado en `model.config` |
| *Baseline* `[CLS]` + `[PAD]` + `[SEP]` | `<s>` + **`<mask>`** + `</s>` | Con `<pad>`, IG **no converge** en RoBERTuito (ver [03](03_atribucion_y_spans.md)) |
| Offsets sobre el texto original | El modelo recibe el texto **preprocesado** (pysentimiento), así que las palabras se mapean al original con una alineación de caracteres (`difflib`) | `preprocess_tweet` cambia el texto (emojis, @user, http) |
| Embeddings `paraphrase-multilingual-mpnet-base-v2` | **`intfloat/multilingual-e5-base`** (la alternativa del plan) **con la componente de polaridad proyectada** | Sin la proyección, los clusters se separaban por polaridad y no por tema (ver [04](04_modelo_de_temas.md)) |
| HDBSCAN `min_cluster_size=15` | `min_cluster_size=10` y **`min_samples=3`** | Con los valores del plan, todo colapsaba en 2 temas |
| `reduce_outliers` | Con un **umbral relativo** (percentil 10 de la similitud de los miembros con su tema) | Con e5 las similitudes están comprimidas (> 0,9), así que un umbral fijo reasignaba todo |
| Datos | **Comentarios sintéticos** de pacientes (431) | Todavía no hay comentarios del Hospital y COPOS no se puede descargar |
| Modelo de sentimiento | **Configuración de referencia** de la etapa 1 (`models/final/referencia`, semilla 2) | Detecta más negativos que la del algoritmo genético y no usa *label smoothing*, así que sus probabilidades son más útiles para el umbral de 0,8 |
