# Etapa 2 · 4. Embeddings y modelo de temas (Pasos 5 y 6)

> **Corrección del 2026-12-01.** El Hospital es **ambulatorio**: no tiene internación con pernocte, sino sala de día para cirugías ambulatorias. Se reescribieron 123 de los 431 comentarios (fuentes: [área quirúrgica](https://hospital.uncuyo.edu.ar/area-quirurgica-e-internacion), [demanda espontánea](https://hospital.uncuyo.edu.ar/demanda-espontanea7481), [servicios](https://hospital.uncuyo.edu.ar/nuestros-servicios)). Se volvió a correr todo con los mismos hiperparámetros y nuevas fusiones y nombres.

**Corrida vigente:** 19 clusters, unidos en 15 temas con las fusiones `[6, 7]`, `[14, 17]`, `[10, 12]` y `[3, 11]`. Outliers: 159 → 79. Ids y nombres:

- 0: Fragmentos sin tema claro
- 1: Demanda espontánea y espera
- 2: Cirugía ambulatoria e información
- 3: Atención profesional
- 4: Turnos
- 5: Estacionamiento y accesos
- 6: Enfermería
- 7: Estudios y resultados
- 8: Farmacia y medicación
- 9: Instalaciones y comodidad
- 10: Consultorios y administración
- 11: Acceso a especialistas
- 12: Obras sociales y cobertura
- 13: Vacunatorio y prácticas de enfermería
- 14: Limpieza

Las fusiones, conteos y nombres que siguen son de la corrida del 2026-11-28 y explican cómo se eligieron los hiperparámetros.

## Configuración final

| Componente | Valor | Plan original |
|---|---|---|
| Embeddings | `intfloat/multilingual-e5-base`, prefijo `"query: "`, normalizados | `paraphrase-multilingual-mpnet-base-v2` (con e5 como alternativa) |
| Corrección de polaridad | **Se proyectan fuera** las direcciones `media(POS) − media(NEG)` y `media(NEU) − (media(POS) + media(NEG)) / 2` | — (nueva) |
| UMAP | `n_neighbors=15`, `n_components=5`, `metric="cosine"`, `min_dist=0`, `random_state=42` | Igual |
| HDBSCAN | `min_cluster_size=10`, **`min_samples=3`**, `prediction_data=True` | `min_cluster_size=15` |
| c-TF-IDF | `CountVectorizer` con stopwords de NLTK en español, `ngram_range=(1, 2)` y sin tildes | Igual |
| Outliers | `reduce_outliers` con estrategia `embeddings` y **umbral relativo**: el percentil 10 de la similitud de los miembros con su propio tema | `reduce_outliers` |
| Fusiones manuales | `[1, 7, 9]` (espera) y `[14, 16]` (estacionamiento y accesos) | `merge_topics` si un tema queda partido |

Archivos generados:
- **Modelo:** `models/bertopic/modelo.pkl` (*pickle*, sin el modelo de *embeddings*) y `models/bertopic/base_polaridad.npy` (la proyección).
- **Información de los temas:** `results/etapa2/bertopic_topic_info.csv` y `bertopic_topics_per_class.csv` (`topics_per_class` con la polaridad como clase).

## Cómo se llegó a esta configuración
La primera corrida, con los valores del plan, dio **2 temas** (uno de 484 spans y otro de comida). El plan prevé ajustar después de la primera corrida. Se siguió este orden:

**1. `min_samples=3`.** Por defecto, HDBSCAN usa `min_samples = min_cluster_size`. Con pocos datos eso es muy conservador y junta todo. Al bajarlo aparecieron 11 o 12 temas.

**2. Los temas se separaban por polaridad.** Con mpnet salía un *cluster* de "elogios al personal" y otro de "maltrato", en lugar de un tema "Enfermería" con las dos caras. Las frases cargan mucho sentimiento y el *embedding* agrupa por eso. Esto va contra el objetivo del plan (un solo tema, comparable entre polaridades). Se definió una métrica **que no usa etiquetas de referencia**: el **NMI entre *cluster* y polaridad predicha**. Cuanto más bajo, mejor, porque los temas deben ser independientes de la polaridad.

| *Embeddings* | Variante | Temas | Outliers | NMI con la polaridad (↓) | NMI con los temas de referencia (↑) |
|---|---|---|---|---|---|
| mpnet | original | 11 | 10 % | 0,128 | 0,406 |
| mpnet | sin direcciones de polaridad | 11 | 4 % | 0,035 | 0,425 |
| e5 | original | 11 | 28 % | 0,109 | 0,451 |
| **e5** | **sin direcciones de polaridad** | 12 | 28 % | **0,024** | **0,609** |
| e5 | INLP, 5 iteraciones | 13 | 20 % | 0,014 | 0,649 |

(Todas con `min_cluster_size=15` y `min_samples=3`.)

- **Primera alternativa descartada:** borrar del texto las palabras con mayor atribución de IG. Destruye el tema, porque IG también marca sustantivos como "baños", "admisión" o "enfermería" (por ejemplo, "Dónde queda el sector de enfermería" → "Dónde queda el sector de").
- **Se eligió proyectar fuera 2 direcciones** (diferencias de medias de clase). Es tan efectivo como INLP (*Iterative Nullspace Projection*), mucho más simple de explicar y no toca el texto. Las direcciones se calculan con la polaridad **predicha** por el modelo de sentimiento, no con la de referencia, y se guardan para aplicarlas igual a los comentarios nuevos.

**3. Umbral de outliers.** Con e5, la similitud de cada miembro con su tema tiene un percentil 10 de 0,914, y la mediana de los outliers respecto de su mejor tema es 0,916. El umbral fijo de 0,5 reasignaba **todos** los outliers y ensuciaba los temas (por ejemplo, "obra social" terminaba dentro de "comida"). Con el percentil 10, un outlier se reasigna solo si es al menos tan típico como el 10 % menos típico de los miembros del tema.

**4. `min_cluster_size=10`.** Con 15, "obra social" y "admisión" no llegaban a formar tema y quedaban como outliers. Con 10 aparecen **Obras sociales y cobertura** y **Limpieza** como temas propios. La espera queda partida en 3 *clusters* y estacionamiento y accesos en 2, que se fusionaron a mano.

**Resultado:** **14 temas**. De 501 spans, 106 eran outliers y 61 siguen así después de `reduce_outliers`; quedan como "Sin tema".

> **Advertencia de circularidad:** las decisiones 2 a 4 se tomaron sobre el mismo *dataset* sintético con el que después se valida. La variante elegida en el punto 2 fue la mejor por el criterio no supervisado (NMI con la polaridad), pero el NMI con la referencia se miró al mismo tiempo. Con comentarios reales hay que revisar estos parámetros sin mirar las métricas de validación.

## Temas descubiertos y nombres
Los nombres los propuso el asistente a partir de las palabras clave y de ejemplos de cada polaridad, en `configs/nombres_temas.yaml` con `revisado: false`. **Falta la revisión humana.**

| Id | Nombre propuesto | Palabras clave principales | Observación |
|---|---|---|---|
| 0 | Tiempos de espera | guardia, atendieron, horas, espera | Fusión de 3 *clusters* |
| 1 | Atención médica | médico, doctor, médico de guardia | |
| 2 | Turnos | turno, sacar turno, web | |
| 3 | Internación y comida | comida, internación, fría | Mezcla trámites de internación y comida |
| 4 | Enfermería | enfermería, enfermeras, enfermeros | |
| 5 | Estacionamiento y accesos | estacionamiento, entrada, acceso, auto | Fusión de 2 *clusters* |
| 6 | Estudios y resultados | resultados, laboratorio, análisis | |
| 7 | Farmacia y medicación | farmacia, medicación | |
| 8 | Fragmentos sin tema claro | nadie, nunca, después | Frases sueltas con negación; candidato a descartar |
| 9 | Instalaciones y comodidad | habitaciones, edificio, aire acondicionado | |
| 10 | Administración y espacios comunes | hospital, administrativo, terapia intensiva | Tema mixto |
| 11 | Cuidado de familiares | papá, mamá, abuela, noche | Lo agrupa la mención a familiares |
| 12 | Limpieza | baños, habitación sucia, asco | |
| 13 | Obras sociales y cobertura | obra social, cubría, aceptan | |

Los nombres son **neutrales**: "Tiempos de espera" y no "Demoras", porque cada tema reúne elogios y críticas. Lo confirma `topics_per_class`: por ejemplo, *Enfermería* tiene 13 spans NEG, 12 POS y 8 NEU.
