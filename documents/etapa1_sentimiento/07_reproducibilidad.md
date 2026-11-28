# 7. Reproducibilidad

## Entorno

| Componente | Versión |
|---|---|
| Sistema | Linux (Ubuntu) |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB (Blackwell) |
| Driver NVIDIA | 595.99, CUDA 13.2 |
| Python | 3.12 |
| Gestor de entorno | `uv` (las dependencias exactas quedan fijadas en `uv.lock`) |
| PyTorch | 2.11.0 con CUDA 12.8 (`cu128`); la serie RTX 50 necesita CUDA ≥ 12.8 |
| Transformers | 5.24 |
| pysentimiento | 0.7.3 |

PyTorch se instala desde el índice oficial de CUDA 12.8, configurado en `pyproject.toml` con `[tool.uv.sources]`.

## Pasos para reproducir

```bash
# 1. Entorno
uv sync

# 2. Datos y modelo base (≈ 440 MB)
uv run python scripts/etapa1/download.py

# 3. Tests del algoritmo genético
uv run pytest tests/

# 4. Análisis exploratorio (genera results/etapa1/eda/)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/etapa1_01_eda.ipynb

# 5. Búsqueda de hiperparámetros (≈ 1 h; reanudable)
uv run python scripts/etapa1/search_ga.py --exp robertuito_ga
uv run python scripts/etapa1/plot_ga.py --exp robertuito_ga

# 6. Entrenamiento final y evaluación en test (una sola vez)
uv run python scripts/etapa1/train_final.py --reference
uv run python scripts/etapa1/train_final.py --exp robertuito_ga --save-model
```

Prueba rápida del pipeline completo (alrededor de 1 minuto):
```bash
uv run python scripts/etapa1/search_ga.py --exp humo --pop 4 --generations 2 --max-epochs 1
```

## Semillas

| Uso | Semilla(s) |
|---|---|
| Algoritmo genético (muestreo, selección, cruce y mutación) | 2026 |
| *Fitness* de cada evaluación | 42, 43 |
| Re-selección de los 3 mejores | 100, 101, 102 |
| Entrenamiento final | 1, 2, 3, 4, 5 |

Cada corrida fija las semillas de Python, NumPy y PyTorch, además de `seed` y `data_seed` del `Trainer`. En GPU puede haber pequeñas diferencias numéricas entre ejecuciones por operaciones no deterministas de cuDNN. Por eso se reportan media y desvío sobre varias semillas.

## Artefactos

| Ruta | Contenido | ¿Se versiona? |
|---|---|---|
| `data/raw/cardiff_es/` | Parquet del *dataset* | No (se descarga con `download.py`) |
| `models/robertuito-base-uncased/` | Modelo base | No (se descarga con `download.py`) |
| `models/final/<exp>/` | Modelo ajustado final | No (se publica aparte, ver abajo) |
| `results/etapa1/eda/` | Resumen y figuras del EDA | Sí |
| `results/etapa1/ga/<exp>/` | Historial, generaciones, estado, `best.json` y figuras | Sí |
| `results/etapa1/final/<exp>.json` | Métricas por semilla y media ± desvío | Sí |

## Publicación de los pesos (sección 1.2 de la cátedra)
Los pesos ajustados (unos 435 MB) no van al repositorio Git. Para la entrega se suben a un repositorio **privado** de Hugging Face (o a Drive) y el enlace se agrega al informe y al README.

> PENDIENTE: enlace a los pesos del modelo final.

## Datos
El *dataset* no se redistribuye. Se obtiene con `scripts/etapa1/download.py` desde Hugging Face (`cardiffnlp/tweet_sentiment_multilingual`, revisión `refs/convert/parquet`, carpeta `spanish/`).
