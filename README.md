# CX-HU · Clasificación de sentimiento de comentarios con RoBERTuito

Clasificador de sentimiento en español (**negativo / neutro / positivo**) para el proyecto
CX-HU (experiencia del paciente) del Hospital Universitario UNCuyo, desarrollado también como
proyecto final de **Inteligencia Artificial II** (Lic. en Ciencias de la Computación, FING-UNCuyo).

- **Modelo:** [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-base-uncased) (`base-uncased`) con fine-tuning.
- **Datos:** [Cardiff NLP `tweet_sentiment_multilingual`](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual), solo español.
- **Hiperparámetros:** algoritmo genético implementado desde cero (`src/cxhu/ga.py`).

Las decisiones de diseño, parámetros y protocolo experimental están en [`documents/`](documents/README.md).

## Inicio rápido

```bash
uv sync                                                   # entorno (PyTorch CUDA 12.8)
uv run python scripts/download.py                         # modelo + dataset (≈ 440 MB)
uv run pytest tests/                                      # tests del algoritmo genético
uv run python scripts/search_ga.py --exp robertuito_ga    # búsqueda (≈ 1 h, reanudable)
uv run python scripts/plot_ga.py --exp robertuito_ga      # figuras de la búsqueda
uv run python scripts/train_final.py --exp robertuito_ga --save-model   # test (una sola vez)
```

Detalle completo en [`documents/07_reproducibilidad.md`](documents/07_reproducibilidad.md).

## Estructura

```
configs/robertuito.yaml   espacio de búsqueda, parámetros del GA y semillas
src/cxhu/                 data · metrics · transformer · ga · search_space · utils
scripts/                  download · search_ga · train_final · plot_ga
notebooks/01_eda.ipynb    análisis exploratorio
tests/test_ga.py          tests del algoritmo genético
documents/                documentación de diseño (base del informe)
results/                  métricas y figuras (data/ y models/ no se versionan)
```

## Citas

- Pérez, J. M., Furman, D. A., Alonso Alemany, L., & Luque, F. M. (2022). *RoBERTuito: a pre-trained language model for social media text in Spanish.* LREC 2022.
- Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022). *XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond.* LREC 2022.
