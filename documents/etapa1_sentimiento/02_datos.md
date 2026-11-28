# 2. Datos

## Origen
- **Dataset:** `cardiffnlp/tweet_sentiment_multilingual`, solo la configuración **`spanish`**, en Hugging Face.
- **Procedencia:** benchmark XLM-T (Barbieri et al., 2022). La parte en español sale de **InterTASS 2017**, el corpus de la tarea TASS de la SEPLN.
- **Tipo de texto:** tweets en español, mayormente de España.
- **Etiquetas:** `0 = negativo`, `1 = neutro`, `2 = positivo`.

## Descarga
`scripts/etapa1/download.py` baja los archivos con `huggingface_hub.snapshot_download`.
- La rama `main` del repositorio carga los datos con un script de Python. Ese mecanismo está obsoleto desde `datasets` 4, así que se usan los **Parquet que convierte Hugging Face**: revisión `refs/convert/parquet`, ruta `spanish/{train,validation,test}/0000.parquet`.
- Se descarga solo la carpeta `spanish/` (`allow_patterns="spanish/*"`).
- Los archivos quedan en `data/raw/cardiff_es/{train,validation,test}.parquet`, con las columnas `text` y `label`.

## Particiones y distribución de clases
Se usan las **particiones oficiales**, sin modificar. Todos los números salen de `results/etapa1/eda/eda_summary.json`, que genera `notebooks/etapa1_01_eda.ipynb`.

| Partición | Filas | Negativo | Neutro | Positivo | Uso |
|---|---|---|---|---|---|
| train | 1.839 | 613 | 613 | 613 | Entrenamiento |
| validation | 324 | 108 | 108 | 108 | *Fitness* del algoritmo genético, *early stopping* y selección del modelo |
| test | 870 | 290 | 290 | 290 | Evaluación final, **una sola vez** |

**Hallazgo:** las tres particiones están **perfectamente balanceadas**. Por eso:
- La *accuracy* y el F1 macro dan valores parecidos.
- El **piso por clase mayoritaria** es *accuracy* = 0,333 y F1 macro = 0,167.
- **No hace falta ponderar las clases en la pérdida.** Se sacó ese gen del algoritmo genético (ver el registro de decisiones).

## Análisis exploratorio
**Largo de los textos**, medido después del preprocesamiento y con el *tokenizer* de RoBERTuito:

| Partición | Caracteres (media) | Palabras (media) | Tokens (media) | Tokens (p95) | Tokens (máx.) | % > 128 tokens |
|---|---|---|---|---|---|---|
| train | 83,4 | 15,5 | 20,9 | 33 | 54 | 0 % |
| validation | 84,7 | 15,6 | 21,5 | 34 | 59 | 0 % |
| test | 84,5 | 15,8 | 21,4 | 34 | 69 | 0 % |

**Ningún texto supera el límite de 128 tokens del modelo,** así que el truncado no pierde información en este *dataset*. Con los comentarios del Hospital, que pueden ser más largos, hay que volver a medirlo.

**Duplicados y filtración entre particiones:** se compararon los textos normalizados (minúsculas y espacios). No hay duplicados dentro de *train* ni textos repetidos entre *train*, *validation* y *test*.

**Palabras más frecuentes por clase** (*train*, sin palabras vacías):
- **Negativo:** tengo, soy, ahora, tan, ver, quiero, triste, solo, puedo, vida, día, bien.
- **Neutro:** tengo, solo, jaja, quiero, año, mañana, ver, bueno, ahora, hace, día, hacer.
- **Positivo:** gracias, mejor, bueno, feliz, bien, día, ver, buena, jaja, tengo, siempre, quiero.

Hay mucho vocabulario compartido entre clases ("tengo", "ver", "día"), y el neutro se superpone con ambos extremos. Es un primer indicio de que **la clase neutra va a ser la más difícil**.

**Figura:** `results/etapa1/eda/largo_tokens.png`, con el histograma del largo en tokens total y por clase.

## Preprocesamiento
1. **Normalización de URLs (paso propio).** En el *dataset*, las URLs ya vienen anonimizadas como la palabra suelta `http` (sin `://`), y `pysentimiento` no las reconoce. Se reemplaza `http`/`https` suelto por `url`, el mismo token que usa RoBERTuito. Afecta al **2,1 %** de los tweets de *train*.
2. **`pysentimiento.preprocessing.preprocess_tweet(text, lang="es")`.** Es obligatorio para RoBERTuito: reproduce el preprocesamiento de su preentrenamiento. Hace lo siguiente:
   - Menciones (`@user`) → `@usuario`.
   - URLs → `url`.
   - Emojis → su descripción entre la palabra `emoji` (por ejemplo, `emoji cara sonriendo emoji`).
   - Hashtags → `hashtag` más el texto separado en palabras.
   - Normaliza risas y caracteres repetidos.
3. **Tokenización** con el *tokenizer* SentencePiece de RoBERTuito (vocabulario de 30.000), con `truncation=True` y `max_length=128`. El *padding* es dinámico por lote (`DataCollatorWithPadding`). El *tokenizer* pasa el texto a minúsculas porque el modelo es *uncased*.

**Efecto del preprocesamiento en *train*:**

| Elemento | % de tweets |
|---|---|
| Menciones (`@usuario`) | 56,0 % |
| Hashtags | 7,7 % |
| URLs | 2,1 % |
| Emojis | 2,0 % |
| Textos modificados por el preprocesamiento | 64,2 % |

El mismo preprocesamiento se aplica en entrenamiento, validación, prueba e inferencia, en `src/cxhu/data.py`, función `preprocess`.

## Limitaciones de los datos
- **Dominio distinto al del Hospital:** son tweets generales, no opiniones de pacientes.
- **Variedad del español:** es mayormente español de España, mientras que el Hospital está en Mendoza, Argentina.
- **Tamaño:** 1.839 ejemplos de entrenamiento son pocos. Por eso el resultado varía bastante entre semillas.
- **Etiquetas:** los criterios de anotación de InterTASS no necesariamente coinciden con lo que el Hospital consideraría "negativo".
