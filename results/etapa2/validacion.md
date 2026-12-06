# Validación · Etapa 2 (temas por polaridad)

Generado automáticamente por `scripts/etapa2/pipeline.py --desde 9`. Datos: comentarios **sintéticos** (ver `datasets/sinteticos/`); los números no describen comentarios reales.

## 0. Convergencia de Integrated Gradients
- 175 comentarios explicados (NEG y POS confiables); convergieron **100 %**.
- Pasos usados: {50: 106, 150: 69}. |delta| / |f(x) − f(baseline)|: mediana 0.008, máximo 0.050 (tolerancia 0.05).

## 1. Deletion test

Borrar las k palabras con mayor atribución debería bajar la diferencia de logits objetivo más que borrar k palabras al azar.

| Objetivo | n | k | Caída media (top-k) | Caída media (azar) | % comentarios con caída top-k > azar |
|---|---|---|---|---|---|
| NEG-POS | 86 | 3 | 2.75 | 1.43 | 76 % |
| POS-NEG | 82 | 3 | 3.77 | 1.78 | 91 % |

## 2. Comparación con SHAP

| Objetivo | n | Coincidencia media del top-3 (IG vs SHAP) | % con la misma palabra top-1 |
|---|---|---|---|
| NEG-POS | 89 | 54 % | 52 % |
| POS-NEG | 86 | 64 % | 57 % |

## 3. Revisión de atajos

Palabras con mayor atribución media (frecuencia ≥ 3). La columna `posible_atajo` marca automáticamente marcadores del preprocesamiento, números y signos; el resto requiere lectura humana. Tabla completa: `validacion_atajos.csv`.

| Objetivo | Palabra | Atribución media | Frecuencia | Posible atajo |
|---|---|---|---|---|
| NEG-POS | mala | 2.71 | 5 | — |
| NEG-POS | imposible | 2.00 | 4 | — |
| NEG-POS | mal | 1.47 | 4 | — |
| NEG-POS | nunca | 1.47 | 3 | — |
| NEG-POS | ni | 1.23 | 3 | — |
| NEG-POS | no | 0.86 | 30 | — |
| NEG-POS | nada | 0.80 | 4 | — |
| NEG-POS | todo | 0.71 | 6 | — |
| NEG-POS | enfermera | 0.68 | 3 | — |
| NEG-POS | cara | 0.63 | 3 | — |
| POS-NEG | excelente | 3.10 | 8 | — |
| POS-NEG | limpio | 2.94 | 3 | — |
| POS-NEG | bien | 2.55 | 4 | — |
| POS-NEG | gracias | 2.39 | 3 | — |
| POS-NEG | buena | 2.27 | 7 | — |
| POS-NEG | impecable | 2.12 | 4 | — |
| POS-NEG | siempre | 1.94 | 3 | — |
| POS-NEG | muy | 1.88 | 34 | — |
| POS-NEG | amable | 1.86 | 4 | — |
| POS-NEG | súper | 1.47 | 3 | — |

## 4. Revisión de temas

Comparación con los temas de referencia del dataset sintético (puestos por quien redactó los comentarios). Cada tema descubierto se mapea al tema de referencia mayoritario.

- Pureza: **0.60** · NMI: **0.55** (sobre comentarios de un solo tema).
- Comentarios con al menos un tema correcto: **60 %**.
- Muestra de 20 comentarios al azar, acierto automático: **70 %**. La columna de revisión humana queda para completar en `validacion_muestra_temas.csv`.

| Texto | Temas asignados | Temas de referencia | ¿Coincide? |
|---|---|---|---|
| Sin alcohol en gel en ningún lado, con todo lo que pasó | Limpieza | limpieza | sí |
| Nadie me revisó bien, me mandaron a casa con un ibuprofeno | Fragmentos sin tema claro / Farmacia y medicación | trato_medico | sí |
| ¿Por qué calle se entra a demanda espontánea? | Demanda espontánea y espera | estacionamiento | no |
| Me llegaron los resultados de los análisis por mail, re práctico | Estudios y resultados / Sin tema | estudios | sí |
| ¿Cuánto se demora normalmente la demanda espontánea a la tarde? | Demanda espontánea y espera | espera | sí |
| No hay turnos para dermatología hasta el año que viene, una locura | Acceso a especialistas / Enfermería | turnos | sí |
| cero lugar para estacionar, te volves loco | Estacionamiento y accesos | estacionamiento | sí |
| ¿Me pueden dar información sobre el estado de un paciente por teléfono? | Sin tema | informacion | no |
| Conseguí turno para la semana siguiente, rapidísimo | Turnos | turnos | sí |
| La entrada para bajar pacientes siempre está tapada por autos | Sin tema | estacionamiento | no |
| ¿Cuánto sale una consulta particular? | Consultorios y administración | cobertura | no |
| ¿A qué hora conviene ir a demanda espontánea para esperar menos? | Demanda espontánea y espera | espera | sí |
| Falta de información total sobre el tratamiento de mi mamá | Cirugía ambulatoria e información | informacion | sí |
| El personal de enfermería contestaba de mala gana | Enfermería | enfermeria | sí |
| Esperé menos de media hora en demanda espontánea, todo muy ágil | Demanda espontánea y espera | espera | sí |
| Los turnos para ginecología se agotan en minutos | Acceso a especialistas | turnos | sí |
| La cirugía ambulatoria salió perfecta y a la tarde ya estaba en casa | Cirugía ambulatoria e información | cirugia | no |
| Me suspendieron la cirugía ambulatoria el mismo día y sin explicación | Cirugía ambulatoria e información | cirugia | no |
| Me cancelaron el turno el mismo día y no me avisaron | Turnos | turnos | sí |
| Tengo que ir a enfermería para el control de la herida | Vacunatorio y prácticas de enfermería | enfermeria | sí |

Mapeo tema descubierto → referencia: Acceso a especialistas → turnos; Atención profesional → trato_medico; Cirugía ambulatoria e información → informacion; Comentario genérico → generico; Consultorios y administración → limpieza; Demanda espontánea y espera → espera; Elogio genérico → generico; Enfermería → enfermeria; Estacionamiento y accesos → estacionamiento; Estudios y resultados → estudios; Farmacia y medicación → farmacia; Fragmentos sin tema claro → trato_medico; Instalaciones y comodidad → infraestructura; Limpieza → limpieza; Obras sociales y cobertura → cobertura; Queja genérica → generico; Turnos → turnos; Vacunatorio y prácticas de enfermería → enfermeria

## 5. (Extra) Sentimiento en comentarios de hospital

Modelo de sentimiento de la etapa 1 sobre 421 comentarios sintéticos (sin los mixtos): accuracy **0.862**, F1 macro **0.858**, recall NEG **0.859**.

| real \ predicción | NEG | NEU | POS |
|---|---|---|---|
| NEG | 152 | 24 | 1 |
| NEU | 2 | 104 | 0 |
| POS | 2 | 29 | 107 |

Ojo: los comentarios sintéticos son más claros que los reales; este número es optimista.

## Advertencia

Los resultados reflejan lo que aprendió el modelo, no 'la realidad'. Los posibles atajos se reportan arriba y deben revisarse con datos reales del Hospital.
