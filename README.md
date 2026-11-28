# CX-HU · Clasificación de sentimiento de comentarios con RoBERTuito

Análisis de comentarios de pacientes para el proyecto CX-HU (experiencia del paciente) del
Hospital Universitario UNCuyo, desarrollado también como proyecto final de **Inteligencia
Artificial II** (Lic. en Ciencias de la Computación, FING-UNCuyo). Organizado en etapas:

1. **Sentimiento** (negativo / neutro / positivo): [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-base-uncased)
   con fine-tuning sobre [Cardiff NLP `tweet_sentiment_multilingual`](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual)
   (español) e hiperparámetros elegidos con un algoritmo genético implementado desde cero.
2. **Temas por polaridad**: Integrated Gradients para recortar los spans que explican cada
   opinión, embeddings e5 sin la componente de polaridad y un único BERTopic para todas las
   polaridades; tablas para filtrar comentarios por tema y por polaridad.

Decisiones de diseño, parámetros, resultados y etapas pendientes: [`documents/`](documents/README.md).

## Inicio rápido

```bash
uv sync                                                   # entorno (PyTorch CUDA 12.8)
uv run python scripts/etapa1/download.py                         # modelo + dataset (≈ 440 MB)
uv run pytest tests/                                      # tests del algoritmo genético
uv run python scripts/etapa1/search_ga.py --exp robertuito_ga    # búsqueda (≈ 1 h, reanudable)
uv run python scripts/etapa1/plot_ga.py --exp robertuito_ga      # figuras de la búsqueda
uv run python scripts/etapa1/train_final.py --exp robertuito_ga --save-model   # test (una sola vez)
uv run python scripts/etapa1/guardar_modelo.py --nombre referencia              # modelo para la etapa 2
uv run python scripts/etapa2/pipeline.py                                        # etapa 2 (≈ 3 min)
```

Detalle completo en [`documents/etapa1_sentimiento/07_reproducibilidad.md`](documents/etapa1_sentimiento/07_reproducibilidad.md).

## Estructura

```
configs/robertuito.yaml   espacio de búsqueda, parámetros del GA y semillas
src/cxhu/                 data · metrics · transformer · ga · search_space · utils
scripts/                  download · search_ga · train_final · plot_ga
notebooks/etapa1_01_eda.ipynb    análisis exploratorio
tests/test_ga.py          tests del algoritmo genético
documents/                documentación de diseño (base del informe)
results/                  métricas y figuras (data/ y models/ no se versionan)
```

## Citas

- Pérez, J. M., Furman, D. A., Alonso Alemany, L., & Luque, F. M. (2022). *RoBERTuito: a pre-trained language model for social media text in Spanish.* LREC 2022.
- Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022). *XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond.* LREC 2022.
