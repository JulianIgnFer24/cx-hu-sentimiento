# 8. Ética, licencias y uso de herramientas de IA

## Licencias y citas
- **RoBERTuito:** la ficha del modelo en Hugging Face no declara una licencia en sus metadatos. El modelo es público y sus autores piden citar el artículo. Antes de cualquier uso fuera de lo académico hay que confirmar la licencia con los autores o en el repositorio `pysentimiento/robertuito`.
  > Pérez, J. M., Furman, D. A., Alonso Alemany, L., & Luque, F. M. (2022). RoBERTuito: a pre-trained language model for social media text in Spanish. *Proceedings of LREC 2022*, 7235–7243.
- **Dataset de Cardiff NLP (XLM-T):** la ficha tampoco declara una licencia. La parte en español proviene de InterTASS 2017 (TASS, SEPLN), que se distribuye para investigación.
  > Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022). XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond. *Proceedings of LREC 2022*.
- **pysentimiento:** se usa su preprocesamiento.
  > Pérez, J. M., et al. pysentimiento: A Python toolkit for opinion mining and social NLP tasks.

> PENDIENTE: confirmar las licencias exactas antes de la entrega y antes de cualquier uso en el Hospital.

## Datos personales
- **Tweets:** el *dataset* ya viene anonimizado (las menciones aparecen como `@user` y las URLs como `http`). El preprocesamiento además las reemplaza por los tokens genéricos `@usuario` y `url`. **Los datos no se redistribuyen:** se descargan con un script.
- **Comentarios del Hospital (etapa siguiente):** requieren autorización escrita del Hospital y **anonimización previa** (nombres, DNI, teléfonos y nombres de profesionales). Se guardan fuera del repositorio y se procesan en equipos del Hospital o en la PC de trabajo, nunca en servicios externos. El repositorio que ve la cátedra es privado y solo tiene código y resultados agregados.

## Riesgos y uso responsable
- **El modelo asiste, no decide:** cada alerta la revisa una persona del área. Así lo establece el plan del Hospital: "La IA asiste; una persona revisa y decide".
- **Errores con costo asimétrico:** un negativo clasificado como neutro o positivo es una queja que no llega a nadie. Por eso se reporta el *recall* de la clase negativa, y en producción se puede bajar el umbral de "negativo" para priorizarlo.
- **Sesgos:** el modelo aprendió de tweets, mayormente de España. Puede interpretar mal expresiones locales de Mendoza, ironía o formas de escribir de algunos grupos de pacientes, como personas mayores. Antes de usarlo en el Hospital hay que medirlo con comentarios reales.
- **Transparencia:** los pacientes deben saber que sus comentarios se clasifican de forma automática, y para qué.
- **Privacidad:** se eligió un modelo que corre en servidores propios en lugar de un LLM por API, para que los comentarios no salgan del Hospital.

## Limitaciones
- Hay un cambio de dominio entre los tweets de entrenamiento y los comentarios de pacientes. Su efecto todavía no se midió (queda para la etapa siguiente).
- El *dataset* de entrenamiento es chico (1.839 ejemplos), así que el resultado varía entre semillas.
- El sentimiento global no indica **de qué** se queja el paciente. Para derivar alertas por área hace falta el análisis por aspecto (trabajo futuro).
- El conjunto de validación es chico (324 ejemplos). Para reducir el riesgo de sobreajustar la búsqueda a esos datos se usan la re-selección con semillas nuevas y la evaluación única en *test*.

## Declaración de uso de herramientas de IA generativa
Durante el proyecto se usó **Claude (Anthropic)**, a través de Claude Code, como asistente para:
- Explorar alternativas de diseño (elección del modelo y del *dataset*, métricas, diseño del algoritmo genético).
- Escribir y depurar código: la descarga de datos, el pipeline de *fine-tuning*, el algoritmo genético y sus tests, y el EDA.
- Redactar el primer borrador de esta documentación.

El autor revisó, ejecutó y validó todo el código y los resultados, y es responsable del contenido. Los números reportados salen de ejecuciones reales, guardadas en `results/`.

> PENDIENTE: ajustar esta declaración al formato que pida la cátedra.
