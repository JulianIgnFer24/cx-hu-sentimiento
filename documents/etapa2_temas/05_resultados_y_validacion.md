# Etapa 2 · 5. Resultados y validación (Pasos 7 a 9)

> **Corrección del 2026-12-01.** El Hospital es **ambulatorio**: no tiene internación con pernocte, sino sala de día para cirugías ambulatorias. Se reescribieron 123 de los 431 comentarios (fuentes: [área quirúrgica](https://hospital.uncuyo.edu.ar/area-quirurgica-e-internacion), [demanda espontánea](https://hospital.uncuyo.edu.ar/demanda-espontanea7481), [servicios](https://hospital.uncuyo.edu.ar/nuestros-servicios)). Se volvió a correr todo con los mismos hiperparámetros y nuevas fusiones y nombres.

## Resultados vigentes (2026-12-01)
| Tema | Comentarios | % NEG | % POS | % NEU | Balance | Lectura |
|---|---|---|---|---|---|---|
| Sin tema | 77 | 21 % | 12 % | 19 % | 0,72 | problema |
| Fragmentos sin tema claro | 49 | 19 % | 5 % | 8 % | 0,83 | problema |
| Demanda espontánea y espera | 45 | 9 % | 11 % | 11 % | 0,56 | opinión dividida |
| Cirugía ambulatoria e información | 41 | 10 % | 11 % | 8 % | 0,57 | opinión dividida |
| Atención profesional | 40 | 10 % | 15 % | 4 % | 0,48 | opinión dividida |
| Turnos | 36 | 7 % | 10 % | 9 % | 0,50 | opinión dividida |
| Estacionamiento y accesos | 27 | 6 % | 5 % | 7 % | 0,62 | opinión dividida |
| Enfermería | 27 | 7 % | 10 % | 3 % | 0,50 | opinión dividida |
| Estudios y resultados | 27 | 4 % | 5 % | 9 % | 0,54 | opinión dividida |
| Farmacia y medicación | 23 | 4 % | 4 % | 8 % | 0,64 | opinión dividida |
| Instalaciones y comodidad | 21 | 8 % | 4 % | 2 % | 0,72 | problema |
| Consultorios y administración | 20 | 4 % | 6 % | 4 % | 0,46 | opinión dividida |
| Acceso a especialistas | 16 | 6 % | 1 % | 4 % | 0,90 | problema |
| Obras sociales y cobertura | 14 | 2 % | 3 % | 4 % | 0,57 | opinión dividida |
| Vacunatorio y prácticas de enfermería | 13 | 3 % | 2 % | 4 % | 0,71 | problema |
| Limpieza | 13 | 4 % | 4 % | 1 % | 0,58 | opinión dividida |
| Queja genérica | 11 | 7 % | 0 % | 0 % | 1,00 | problema |
| Elogio genérico | 11 | 0 % | 10 % | 0 % | 0,00 | fortaleza |
| Comentario genérico | 6 | 0 % | 0 % | 4 % | — | sin opiniones |

| Prueba | Antes | Ahora |
|---|---|---|
| Convergencia de IG | 100 % de 171 | 100 % de 175 |
| *Deletion test* NEG: top-3 / azar | 2,83 / 1,54 | 2,75 / 1,43 |
| *Deletion test* POS: top-3 / azar | 3,69 / 1,73 | 3,77 / 1,78 |
| SHAP vs IG, top-3 (NEG / POS) | 53 % / 67 % | 54 % / 64 % |
| Pureza / NMI | 0,65 / 0,60 | 0,60 / 0,55 |
| Comentarios con algún tema correcto | 68 % | 60 % |
| Muestra de 20 (acierto automático) | 70 % | 70 % |
| *Accuracy* de sentimiento | 0,857 | 0,862 |

La asignación de temas **bajó de 68 % a 60 %**. Los hiperparámetros se habían elegido mirando los datos anteriores y acá no se reajustaron: es una señal compatible con la circularidad advertida en [04](04_modelo_de_temas.md), aunque también cambió el conjunto de temas de referencia.

# Historial: corrida del 2026-11-28 (reemplazada)

> Datos **sintéticos**: los porcentajes muestran cómo funciona el pipeline, no la opinión real de los pacientes.

## Métricas por tema (Paso 7)
Archivo completo: `results/etapa2/temas.csv`. Gráfico: `results/etapa2/temas_por_polaridad.png`. Las métricas se calculan sobre **comentarios únicos**; un comentario puede contar en varios temas, así que los porcentajes no suman 100.
- `pct_neg` = comentarios NEG con el tema / total de comentarios NEG (161). Lo mismo para POS (112) y NEU (158).
- `balance` = NEG / (NEG + POS) entre los comentarios del tema. Con ≥ 0,65 el tema se lee como **problema**, con ≤ 0,35 como **fortaleza** y en el medio como **opinión dividida**.

| Tema | Comentarios | % de los NEG | % de los POS | % de los NEU | Balance | Lectura |
|---|---|---|---|---|---|---|
| Tiempos de espera | 93 | 26 % | 17 % | 20 % | 0,69 | problema |
| Atención médica | 62 | 14 % | 18 % | 13 % | 0,52 | opinión dividida |
| Sin tema | 59 | 17 % | 9 % | 14 % | 0,73 | — |
| Turnos | 38 | 7 % | 10 % | 10 % | 0,50 | opinión dividida |
| Internación y comida | 35 | 9 % | 8 % | 7 % | 0,62 | opinión dividida |
| Enfermería | 33 | 8 % | 11 % | 5 % | 0,52 | opinión dividida |
| Estudios y resultados | 24 | 6 % | 4 % | 6 % | 0,64 | opinión dividida |
| Estacionamiento y accesos | 23 | 4 % | 5 % | 7 % | 0,50 | opinión dividida |
| Fragmentos sin tema claro | 22 | 11 % | 3 % | 1 % | 0,85 | — |
| Farmacia y medicación | 22 | 5 % | 4 % | 6 % | 0,67 | problema |
| Instalaciones y comodidad | 20 | 6 % | 6 % | 2 % | 0,59 | opinión dividida |
| Administración y espacios comunes | 19 | 3 % | 5 % | 5 % | 0,45 | opinión dividida |
| Cuidado de familiares | 14 | 4 % | 1 % | 4 % | 0,86 | problema |
| Limpieza | 14 | 5 % | 3 % | 2 % | 0,73 | problema |
| Obras sociales y cobertura | 14 | 2 % | 3 % | 4 % | 0,57 | opinión dividida |
| Elogio genérico | 11 | 0 % | 10 % | 0 % | 0,00 | fortaleza |
| Queja genérica | 10 | 6 % | 0 % | 0 % | 1,00 | problema |
| Comentario genérico | 6 | 0 % | 0 % | 4 % | — | sin opiniones |

## Ranking de palabras (entregable 3)
`results/etapa2/ranking_palabras_neg.csv` y `ranking_palabras_pos.csv`. Las palabras están lematizadas con simplemma, sin stopwords y con frecuencia ≥ 5. El puntaje es atribución media × log(1 + frecuencia).
- **NEG:** mal, atender, espera, médico, enfermero…
- **POS:** excelente, buen, limpio, bien, amable, impecable…

Con 86 y 85 comentarios confiables, el umbral de frecuencia ≥ 5 deja pocas palabras. Con más datos el ranking va a ser más informativo.

## Tablas para filtrar (Paso 8)
- `results/etapa2/comentario_temas.parquet`, formato largo (una fila por par comentario–tema): `id_comentario`, `texto`, `polaridad`, `incierto`, `tema`, `nombre_tema`, `span`, `score`. Son 519 pares.
- `results/etapa2/comentarios.parquet`, formato ancho, con `temas` como lista. También hay una versión en CSV (`comentarios.csv`) para abrir en una planilla.
- **Filtros** con `cxhu.temas.tabla.filtrar`:
  - `filtrar(largo, "Turnos")`
  - `filtrar(largo, "Enfermería", polaridad="NEG")`
  - `filtrar(largo, ["Tiempos de espera", "Atención médica"])`: comentarios que mencionan los dos temas.
- **Comentarios nuevos:** `cxhu.temas.pipeline.etiquetar(textos)` aplica los Pasos 1 a 4, los *embeddings* con la misma proyección y `transform` del modelo guardado, **sin reentrenar**.

## Validación (Paso 9)
El informe completo se genera solo en `results/etapa2/validacion.md`.

| Prueba | Resultado | Lectura |
|---|---|---|
| Convergencia de IG | 100 % de 171 comentarios (mediana de \|delta\|/\|Δf\| = 0,010) | Atribuciones confiables con el *baseline* `<mask>` |
| *Deletion test* NEG (k = 3, 83 comentarios) | Borrar el top-3 baja Δlogit **2,83** contra **1,54** al azar; top-3 > azar en el **72 %** | IG encuentra palabras que de verdad influyen |
| *Deletion test* POS (k = 3, 81 comentarios) | **3,69** contra **1,73**; top-3 > azar en el **86 %** | Igual, y más nítido en los elogios |
| SHAP vs IG, NEG (86) | Coincidencia del top-3: **53 %**; misma palabra top-1: 49 % | Acuerdo moderado entre dos métodos distintos |
| SHAP vs IG, POS (85) | Top-3: **67 %**; top-1: 62 % | Acuerdo bueno |
| Atajos | Ningún marcador (`@usuario`, `url`, emoji) ni número entre las palabras más atribuidas. Sí aparecen sustantivos de tema con atribución negativa ("baños", "espera", "turno", "enfermería") | El modelo asocia algunos temas con quejas: es un **sesgo a vigilar** con datos reales |
| Temas vs referencia | Pureza **0,65** · NMI **0,60** · comentarios con algún tema correcto: **68 %** · muestra de 20: **14/20** de acierto automático | Razonable para una primera iteración. La revisión humana de la muestra está pendiente (`validacion_muestra_temas.csv`) |
| (Extra) Sentimiento en el dominio | *Accuracy* 0,857 · F1 macro 0,852 · *recall* NEG 0,864 sobre 421 comentarios sintéticos | Mejor que con tweets (0,71), pero optimista: los comentarios sintéticos son más claros que los reales |

**Errores típicos en la muestra de 20:**
- "Los turnos para ginecología se agotan en minutos" → *Tiempos de espera* (la frase habla de tiempo, pero el tema es turnos).
- "¿Cuánto sale una consulta particular?" → *Sin tema*.
- "Nadie me revisó bien…" → *Fragmentos sin tema claro*.

## Prueba con comentarios nuevos (`etiquetar`)

| Comentario | Polaridad | Temas asignados | ¿Correcto? |
|---|---|---|---|
| El hospital es excelente, pero estuve esperando 3 horas… | NEU | Administración y espacios comunes (*"El hospital es excelente"*) · Tiempos de espera | Espera sí; el primero debería ser genérico |
| No me gustó la atención | NEG (incierto) | Tiempos de espera | No (debería ser atención o queja genérica) |
| Muy buen servicio, los doctores muy amables! | POS | Atención médica | Sí |
| La enfermera de la noche fue un amor, pero la comida llegó helada | POS (incierto) | Sin tema · Internación y comida | Comida sí; enfermería no se asignó |
| No conseguí turno con cardiología… y el estacionamiento es imposible | NEG | Atención médica | Parcial: falta Turnos, y el estacionamiento no superó el 25 % de la atribución |
| ¿Atienden por OSEP los sábados? | NEU | Sin tema | No (debería ser Obras sociales) |

**Conclusión:** el pipeline completo funciona y está validado en sus partes técnicas (IG converge y es fiel según el *deletion test*). La asignación de temas es **razonable pero todavía imprecisa** con 431 comentarios: 68 % de comentarios con algún tema correcto. Los próximos pasos para mejorarla están en [06](06_uso_y_limitaciones.md).
