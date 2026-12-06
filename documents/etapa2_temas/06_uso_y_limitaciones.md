# Etapa 2 · 6. Uso, reproducibilidad y limitaciones

> **Corrección del 2026-12-01.** El Hospital es **ambulatorio**: no tiene internación con pernocte, sino sala de día para cirugías ambulatorias. Se reescribieron 123 de los 431 comentarios (fuentes: [área quirúrgica](https://hospital.uncuyo.edu.ar/area-quirurgica-e-internacion), [demanda espontánea](https://hospital.uncuyo.edu.ar/demanda-espontanea7481), [servicios](https://hospital.uncuyo.edu.ar/nuestros-servicios)). Se volvió a correr todo con los mismos hiperparámetros y nuevas fusiones y nombres.
> Los conteos y ejemplos de este documento son de la corrida del 2026-11-28; los vigentes están en [05](05_resultados_y_validacion.md).

## Cómo correrlo

```bash
# requisito: modelo de sentimiento de la etapa 1 guardado
uv run python scripts/etapa1/guardar_modelo.py --nombre referencia

# todos los pasos (≈ 3 min en la RTX 5060 Ti; la primera vez descarga e5, ≈ 1,1 GB)
uv run python scripts/etapa2/pipeline.py

# retomar desde un paso (por ejemplo, después de editar configs/nombres_temas.yaml)
uv run python scripts/etapa2/pipeline.py --desde 7
```

Comentarios nuevos, sin reentrenar:

```python
from cxhu.temas.pipeline import etiquetar
from cxhu.temas.tabla import filtrar

largo, ancho = etiquetar(["Esperé 3 horas en la guardia", "La enfermera un amor"])
filtrar(largo, "Tiempos de espera", polaridad="NEG")
```

## Archivos editables

| Archivo | Para qué |
|---|---|
| `configs/temas.yaml` | Todos los umbrales del plan: confianza 0,8, pasos de IG, fracción mínima de 0,25, palabras de contenido 2, modelo de *embeddings*, HDBSCAN, fusiones, percentil de outliers y frecuencia mínima del ranking |
| `configs/palabras_sentimiento.txt` | Lista de palabras de sentimiento puro para marcar spans genéricos |
| `configs/nombres_temas.yaml` | Nombres de los temas (`revisado: false` = pendiente de revisión humana) |

## Tiempos (corrida completa)
- Paso 1 (clasificar): alrededor de 1 s.
- Paso 3 (IG sobre 171 comentarios): alrededor de 18 s.
- Paso 5 (*embeddings*): alrededor de 5 s.
- Paso 6 (BERTopic): alrededor de 17 s.
- Paso 9 (validación con SHAP): alrededor de 34 s.

## Limitaciones
1. **Datos sintéticos:** los temas, porcentajes y métricas de validación describen el pipeline, no a los pacientes.
2. **Pocos datos para BERTopic:** con alrededor de 500 spans, HDBSCAN es inestable. Algunos temas son mezclas ("Internación y comida", "Administración y espacios comunes") y hay un *cluster* de fragmentos sin tema.
3. **Ajuste circular:** los parámetros del Paso 6 se eligieron mirando estos mismos datos. Hay que revisarlos con datos reales.
4. **Los IDs de los temas dependen de la corrida:** las fusiones y los nombres están atados a los ids de esta configuración (UMAP con `random_state` fijo). Si cambia algo antes del Paso 6, hay que revisar `bertopic_topic_info.csv` antes de reutilizar `nombres_temas.yaml`.
5. **Spans solo del motivo:** en los comentarios NEG/POS confiables se pierden las menciones secundarias (las cláusulas con menos del 25 % de la atribución).
6. **El modelo de sentimiento manda:** si clasifica mal la polaridad, el tema queda bien pero contado del lado equivocado. El 24 % de los comentarios quedó como "incierto".
7. **Sesgo posible:** sustantivos de tema ("baños", "espera", "turno") reciben atribución negativa: el modelo puede asociar mencionar un tema con quejarse.
8. **Serialización con pickle:** el modelo BERTopic depende de las versiones exactas de `uv.lock`.

## Próximos pasos sugeridos
- **Revisión humana:** completar los nombres de los temas y la columna `correcto_revision_humana` de la muestra.
- **Más datos:** con comentarios reales (cientos o miles) BERTopic se estabiliza. Hay que repetir el ajuste del Paso 6 sin mirar las métricas de validación.
- **Asignación con taxonomía fija** (siguiente etapa opcional del plan): una vez aprobados los nombres, asignar cada span nuevo por similitud con los centroides de los temas aprobados, para que los temas no cambien entre períodos.
