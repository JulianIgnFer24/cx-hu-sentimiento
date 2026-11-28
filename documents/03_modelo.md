# 3. Modelo

## RoBERTuito
**RoBERTuito** es un modelo de lenguaje para español entrenado con texto de redes sociales. Lo publicaron Pérez, Furman, Alonso Alemany y Luque en LREC 2022 ("RoBERTuito: a pre-trained language model for social media text in Spanish").
- **Nombre:** combina **RoBERTa** (la arquitectura), **"tuit"** (se preentrenó con tweets) y el diminutivo **"-ito"**.
- **Preentrenamiento:** unos **500 millones de tweets en español**, con la receta de RoBERTa: *masked language modeling*, sin la tarea de predicción de la oración siguiente.
- **Variantes:** `cased`, `uncased` y `deacc` (sin mayúsculas ni tildes).
- **Resultados publicados:** en su artículo supera a BETO, BERTIN y RoBERTa-BNE en sentimiento (TASS 2020), emociones, discurso de odio e ironía. Para sentimiento, la variante `uncased` obtiene un F1 macro de 0,707.

**Variante elegida: `pysentimiento/robertuito-base-uncased`.** Es la de mejor promedio en el artículo y es robusta a las mayúsculas inconsistentes del texto informal (encuestas, WhatsApp). El modelo base **no** está ajustado para sentimiento: solo está preentrenado. El ajuste lo hace este proyecto.

## Arquitectura

| Componente | Valor | Origen |
|---|---|---|
| Tipo | RoBERTa *base*, encoder Transformer | `config.json` |
| Capas del encoder | 12 | `num_hidden_layers` |
| Dimensión oculta | 768 | `hidden_size` |
| Cabezas de atención | 12 | `num_attention_heads` |
| Dimensión de la capa *feed-forward* | 3.072 | `intermediate_size` |
| Vocabulario | 30.000 (SentencePiece) | `vocab_size` |
| Posiciones máximas | 130, es decir **128 tokens útiles** | `max_position_embeddings` |
| Parámetros con la cabeza de clasificación | 108,8 M | medido |
| Tamaño en disco | 435 MB (`model.safetensors`) | medido |

## Cabeza de clasificación
Se usa `AutoModelForSequenceClassification` con `num_labels=3`, que en RoBERTa es `RobertaForSequenceClassification`:
1. Toma el vector del primer token `<s>`, el equivalente a `[CLS]` en BERT.
2. Le aplica *dropout*, una capa densa de 768 → 768 con `tanh` y otra vez *dropout*.
3. Termina en una capa lineal de 768 → 3, que da los *logits* de negativo, neutro y positivo.

La cabeza se inicializa al azar; el resto de los pesos viene del preentrenamiento. El *dropout* (oculto y de la cabeza) es un hiperparámetro que busca el algoritmo genético.

**Congelamiento de capas.** El gen `freeze_layers = k` congela los *embeddings* y las `k` capas inferiores del encoder. Con `k = 0` se ajusta todo el modelo. Congelar capas reduce los parámetros que se entrenan y puede bajar el sobreajuste cuando hay pocos datos. El algoritmo genético decide cuántas conviene congelar.

## Diagrama en bloques del sistema

```mermaid
flowchart LR
    A[Comentario / tweet] --> B["Normalización de URLs<br/>(http → url)"]
    B --> C["preprocess_tweet<br/>(pysentimiento)"]
    C --> D["Tokenizer SentencePiece<br/>uncased · máx. 128 tokens"]
    D --> E["RoBERTuito<br/>12 capas encoder"]
    E --> F["Vector del token &lt;s&gt;"]
    F --> G["Cabeza de clasificación<br/>768 → 768 → 3"]
    G --> H["softmax"]
    H --> I{"Negativo · Neutro · Positivo"}

    subgraph Búsqueda de hiperparámetros
      GA["Algoritmo genético"] -- genoma --> FT["Fine-tuning<br/>(train)"]
      FT -- "F1 macro (validation)" --> GA
    end
    FT -.pesos.-> E
```

## Por qué este modelo y no otro
- **Frente a entrenar desde cero (LSTM, Transformer):** con 1.839 ejemplos, un modelo preentrenado parte de un conocimiento del español que un modelo desde cero no puede aprender con tan pocos datos. Esa comparación se hará en la etapa siguiente.
- **Frente a BETO u otros BERT en español:** RoBERTuito está preentrenado con texto informal, el más parecido a los comentarios de una encuesta o de WhatsApp, y es el de mejor resultado publicado en sentimiento en español.
- **Frente a un LLM por API:** RoBERTuito corre en un servidor del Hospital. Los comentarios de pacientes **no salen de la institución** y no se paga por cada consulta. Así se cumple el principio del plan del Hospital de procesar los datos de pacientes en servidores propios.
