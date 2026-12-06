# Etapa 2 · 2. Datos: comentarios sintéticos de pacientes

> **Corrección del 2026-12-01.** El Hospital es **ambulatorio**: no tiene internación con pernocte, sino sala de día para cirugías ambulatorias. Se reescribieron 123 de los 431 comentarios (fuentes: [área quirúrgica](https://hospital.uncuyo.edu.ar/area-quirurgica-e-internacion), [demanda espontánea](https://hospital.uncuyo.edu.ar/demanda-espontanea7481), [servicios](https://hospital.uncuyo.edu.ar/nuestros-servicios)). Se volvió a correr todo con los mismos hiperparámetros y nuevas fusiones y nombres.

## Por qué sintéticos
Todavía no hay comentarios reales del Hospital, y el corpus COPOS (opiniones de pacientes) no se puede descargar: la página del grupo SINAI no tiene enlace de descarga ni licencia, solo correos de contacto. Para **construir y validar el pipeline** se redactaron comentarios ficticios.

**Los resultados de esta etapa describen el comportamiento del pipeline, no la opinión real de los pacientes.** Cuando lleguen los comentarios del Hospital se cambia la entrada en `configs/temas.yaml` (`entrada.comentarios`) sin tocar el código.

## Contenido
- **Archivo:** `datasets/sinteticos/comentarios_hospital.csv`, generado con `construir.py` a partir de `fuente/lote*.tsv`.
- **Columnas:** `id`, `texto`, `origen` (= "sintetico"), `polaridad_ref`, `temas_ref` y `lote`.
- **Redacción:** Claude (asistente de IA), a pedido del autor. Se redactaron en español rioplatense (voseo) e incluyen jerga ("un garrón", "re", "al toque"), errores de escritura, emojis y obras sociales locales (OSEP, PAMI).

| Característica | Valor |
|---|---|
| Comentarios | 431 |
| Polaridad de referencia | 177 negativos · 138 positivos · 106 neutros · 10 mixtos |
| Temas de referencia | 16 temas + "genérico" |
| Comentarios con más de un tema | 44 |
| Genéricos (solo sentimiento: "Excelente", "Un desastre") | 25 |

**Temas de referencia** (menciones):
- Espera (48), trato de los médicos (48), turnos (44), enfermería (38), admisión (35).
- Limpieza (34), información (33), infraestructura (32), cobertura (31), estacionamiento (30).
- Estudios (26), farmacia (23), rehabilitación (8), vacunación (7), odontología (7), cirugía ambulatoria (6).

Se eliminó "comida". Los cuatro últimos temas reemplazan a la internación y tienen pocos ejemplos. El estacionamiento, el wifi y el equipamiento se mantienen sin verificar en la página.

## Para qué sirven las etiquetas de referencia
`polaridad_ref` y `temas_ref` las puso quien redactó los comentarios. **No son una anotación independiente**, pero permiten medir el pipeline (Paso 9) con números en lugar de solo leer ejemplos:
- Pureza y NMI de los temas descubiertos.
- Porcentaje de comentarios con al menos un tema correcto.
- *Accuracy* del modelo de sentimiento en el dominio hospitalario.

## Limitaciones
- Los comentarios sintéticos son **más claros y prototípicos** que los reales: las métricas son optimistas.
- El vocabulario de cada tema es el que imaginó el redactor. Los pacientes reales pueden hablar de otros temas (por ejemplo, seguridad, salud mental o maternidad) o expresarse de otra forma.
- **Riesgo de circularidad:** las decisiones de diseño del Paso 6 se tomaron mirando estos mismos datos (ver [04](04_modelo_de_temas.md)). Con datos reales hay que repetir la revisión.
