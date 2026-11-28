# Validación · Etapa 2 (temas por polaridad)

Generado automáticamente por `scripts/etapa2/pipeline.py --desde 9`. Datos: comentarios **sintéticos** (ver `datasets/sinteticos/`); los números no describen comentarios reales.

## 0. Convergencia de Integrated Gradients
- 171 comentarios explicados (NEG y POS confiables); convergieron **100 %**.
- Pasos usados: {50: 105, 150: 66}. |delta| / |f(x) − f(baseline)|: mediana 0.010, máximo 0.050 (tolerancia 0.05).

## 1. Deletion test

Borrar las k palabras con mayor atribución debería bajar la diferencia de logits objetivo más que borrar k palabras al azar.

| Objetivo | n | k | Caída media (top-k) | Caída media (azar) | % comentarios con caída top-k > azar |
|---|---|---|---|---|---|
| NEG-POS | 83 | 3 | 2.83 | 1.54 | 72 % |
| POS-NEG | 81 | 3 | 3.69 | 1.73 | 86 % |

## 2. Comparación con SHAP

| Objetivo | n | Coincidencia media del top-3 (IG vs SHAP) | % con la misma palabra top-1 |
|---|---|---|---|
| NEG-POS | 86 | 53 % | 49 % |
| POS-NEG | 85 | 67 % | 62 % |

## 3. Revisión de atajos

Palabras con mayor atribución media (frecuencia ≥ 3). La columna `posible_atajo` marca automáticamente marcadores del preprocesamiento, números y signos; el resto requiere lectura humana. Tabla completa: `validacion_atajos.csv`.

| Objetivo | Palabra | Atribución media | Frecuencia | Posible atajo |
|---|---|---|---|---|
| NEG-POS | mala | 2.83 | 5 | — |
| NEG-POS | nunca | 1.47 | 3 | — |
| NEG-POS | mal | 1.47 | 4 | — |
| NEG-POS | imposible | 1.35 | 3 | — |
| NEG-POS | nadie | 1.14 | 3 | — |
| NEG-POS | sin | 1.03 | 5 | — |
| NEG-POS | no | 0.86 | 28 | — |
| NEG-POS | nada | 0.80 | 4 | — |
| NEG-POS | todo | 0.77 | 7 | — |
| NEG-POS | baños | 0.65 | 4 | — |
| POS-NEG | limpio | 3.70 | 3 | — |
| POS-NEG | excelente | 3.35 | 7 | — |
| POS-NEG | bien | 3.01 | 5 | — |
| POS-NEG | gracias | 2.67 | 3 | — |
| POS-NEG | buena | 2.34 | 6 | — |
| POS-NEG | sorprendió | 2.33 | 3 | — |
| POS-NEG | rica | 2.21 | 3 | — |
| POS-NEG | impecable | 2.02 | 4 | — |
| POS-NEG | siempre | 1.94 | 3 | — |
| POS-NEG | muy | 1.93 | 35 | — |

## 4. Revisión de temas

Comparación con los temas de referencia del dataset sintético (puestos por quien redactó los comentarios). Cada tema descubierto se mapea al tema de referencia mayoritario.

- Pureza: **0.65** · NMI: **0.60** (sobre comentarios de un solo tema).
- Comentarios con al menos un tema correcto: **68 %**.
- Muestra de 20 comentarios al azar, acierto automático: **70 %**. La columna de revisión humana queda para completar en `validacion_muestra_temas.csv`.

| Texto | Temas asignados | Temas de referencia | ¿Coincide? |
|---|---|---|---|
| Sin alcohol en gel en ningún lado, con todo lo que pasó | Fragmentos sin tema claro | limpieza | no |
| Nadie me revisó bien, me mandaron a casa con un ibuprofeno | Fragmentos sin tema claro / Farmacia y medicación | trato_medico | no |
| ¿Por qué calle se entra a la guardia? | Tiempos de espera | estacionamiento | no |
| Me llegaron los resultados de los análisis por mail, re práctico | Estudios y resultados / Sin tema | estudios | sí |
| ¿Cuánto se demora normalmente la guardia a la noche? | Tiempos de espera | espera | sí |
| No hay turnos para dermatología hasta el año que viene, una locura | Sin tema | turnos | no |
| cero lugar para estacionar, te volves loco | Estacionamiento y accesos | estacionamiento | sí |
| ¿Me pueden dar información sobre el estado de un paciente por teléfono? | Cuidado de familiares | informacion | sí |
| Conseguí turno para la semana siguiente, rapidísimo | Turnos | turnos | sí |
| La entrada para ambulancias siempre está tapada por autos | Estacionamiento y accesos | estacionamiento | sí |
| ¿Cuánto sale una consulta particular? | Sin tema | cobertura | no |
| ¿A qué hora conviene ir a la guardia para esperar menos? | Tiempos de espera | espera | sí |
| Falta de información total sobre el estado de mi mamá | Cuidado de familiares | informacion | sí |
| El personal de enfermería contestaba de mala gana | Enfermería | enfermeria | sí |
| Esperé menos de media hora en guardia, todo muy ágil | Tiempos de espera | espera | sí |
| Los turnos para ginecología se agotan en minutos | Tiempos de espera | turnos | no |
| Me sorprendió la calidad de la comida | Internación y comida | comida | sí |
| Comida fría y desabrida todos los días | Internación y comida | comida | sí |
| Me cancelaron el turno el mismo día y no me avisaron | Turnos | turnos | sí |
| Tengo que ir a enfermería para el control de la herida | Enfermería | enfermeria | sí |

Mapeo tema descubierto → referencia: Administración y espacios comunes → limpieza; Atención médica → trato_medico; Comentario genérico → generico; Cuidado de familiares → informacion; Elogio genérico → generico; Enfermería → enfermeria; Estacionamiento y accesos → estacionamiento; Estudios y resultados → estudios; Farmacia y medicación → farmacia; Fragmentos sin tema claro → espera; Instalaciones y comodidad → infraestructura; Internación y comida → comida; Limpieza → limpieza; Obras sociales y cobertura → cobertura; Queja genérica → generico; Tiempos de espera → espera; Turnos → turnos

## 5. (Extra) Sentimiento en comentarios de hospital

Modelo de sentimiento de la etapa 1 sobre 421 comentarios sintéticos (sin los mixtos): accuracy **0.857**, F1 macro **0.852**, recall NEG **0.864**.

| real \ predicción | NEG | NEU | POS |
|---|---|---|---|
| NEG | 153 | 22 | 2 |
| NEU | 3 | 103 | 0 |
| POS | 2 | 31 | 105 |

Ojo: los comentarios sintéticos son más claros que los reales; este número es optimista.

## Advertencia

Los resultados reflejan lo que aprendió el modelo, no 'la realidad'. Los posibles atajos se reportan arriba y deben revisarse con datos reales del Hospital.
