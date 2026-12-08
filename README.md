# CX-HU · Voz del paciente con Gemma 4

Un único modelo de lenguaje, **Gemma 4 E4B**, clasifica los comentarios de pacientes del Hospital Universitario (UNCuyo) y detecta los aspectos del servicio que los explican:

- **Con un adaptador QLoRA**, da el sentimiento (positivo, negativo o neutro). Los hiperparámetros los elige un algoritmo genético.
- **Sin el adaptador**, el mismo modelo propone los temas (causas raíz). Cada tema nuevo se compara con los existentes y, si se parece mucho a uno, se fusiona con él.

El diseño completo está en el anteproyecto ([documents/anteproyecto_gemma](documents/anteproyecto_gemma)) y los resultados en [gemma4/RESULTS.md](gemma4/RESULTS.md).

## Estructura

```
gemma4/            entrenamiento, búsqueda genética, evaluación e inferencia de Gemma 4
  config.yaml      espacio de búsqueda, parámetros fijos y configuración de referencia
  common.py        carga en 4 bits, prompt, lectura de logits de las 3 etiquetas, métricas
  train_gemma4_sentiment.py   entrena un adaptador (bucle propio, pérdida solo sobre la respuesta)
  search_ga.py     algoritmo genético (motor en src/cxhu/ga.py)
  evaluate_final.py / evaluate_reference.py   modelo final y referencia: 3 semillas, test una vez
  evaluar_anteproyecto.py   bootstrap pareado, fidelidad de IG, evaluación de causas raíz
  infer_gemma4_sentiment.py   sentimiento, IG y causas raíz (taxonomía dinámica)
  prompts/         prompt de causas raíz
src/cxhu/ga.py     algoritmo genético implementado desde cero
app/               app web: panel, comentarios, temas y formulario de opinión (FastAPI)
db/                esquema MySQL/MariaDB en 3FN y script para la instancia local
results/gemma4/    resultados de la búsqueda, del modelo final y de la evaluación
outputs/           adaptadores LoRA (no se versionan)
models/            Gemma 4 E4B (no se versiona)
documents/         anteproyecto
```

## Cómo correrlo

Entorno: [uv](https://docs.astral.sh/uv/), Python 3.12 y una GPU NVIDIA con unos 12 GB libres (se probó en una RTX 5060 Ti de 16 GB).

```bash
uv sync
```

Entrenamiento y evaluación, en orden:

```bash
uv run python gemma4/search_ga.py
```

```bash
uv run python gemma4/evaluate_final.py
```

```bash
uv run python gemma4/evaluate_reference.py
```

```bash
uv run python gemma4/evaluar_anteproyecto.py bootstrap
```

La app web levanta su propia instancia de MariaDB, sin servicio del sistema ni sudo. La primera vez hay que inicializarla como se explica en [db/README.md](db/README.md).

```bash
db/iniciar.sh &
```

```bash
uv run uvicorn app.main:app --port 8770
```

Después se abre http://localhost:8770. Con `CXHU_SIN_MODELO=1` la app arranca sin cargar Gemma, para trabajar solo en la interfaz.

## Pruebas

```bash
uv run pytest tests
```
