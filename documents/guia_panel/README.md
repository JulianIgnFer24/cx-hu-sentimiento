# Guía del panel «Voz del paciente»

Qué muestra cada componente de la pantalla **Panel** y de dónde sale cada número.

Las capturas son del 9 de diciembre de 2026, con el filtro «30 días» y «Todos los canales». En ese momento había 16 comentarios en la base. Los números que se citan abajo son los de las capturas.

![Pantalla completa](img/00_pantalla_completa.png)

## Antes de empezar: los dos modelos

Cada comentario que entra pasa por el **analizador** ([app/analizador.py](../../app/analizador.py)), que usa **Gemma 4 E4B** de dos maneras:

| Qué decide | Cómo | Dónde se guarda |
|---|---|---|
| **Sentimiento general** del comentario (negativo, neutro o positivo) | Gemma 4 **con el adaptador QLoRA** que entrenamos (`outputs/gemma4-e4b-sentiment/seed43`). Se leen las probabilidades de las palabras *Negative*, *Neutral* y *Positive* en la primera posición de la respuesta, se normalizan con *softmax* y gana la más alta. | `analisis.sentimiento_id` y las 3 probabilidades en `analisis_probabilidad` |
| **Si habla del hospital**, **qué temas menciona** y **la polaridad de cada mención** | El mismo Gemma 4 **sin el adaptador**, con un *prompt* que le pasa las causas ya conocidas. La respuesta se valida en código: la evidencia tiene que ser literal y la decisión, coherente. Si el tema es nuevo, se compara con los existentes por similitud (e5) y se fusiona si se parece mucho (≥ 0,92). | `analisis.aplica`, `mencion` (tema, polaridad y evidencia) y `tema` |

Hay que distinguir dos cosas que no son lo mismo:

- **Sentimiento del comentario:** es uno solo por comentario y lo da el modelo ajustado.
- **Polaridad de una mención:** es una por cada tema que menciona el comentario y la da el modelo sin ajustar.

Por ejemplo, «El Doctor Fernández fue muy atento… pero la mujer de la recepción me trató mal» es **neutro** en general, pero tiene una mención **positiva** de *Atención personal* (el médico) y otra **negativa** del mismo tema (la recepción).

Todas las cifras del panel salen de un solo pedido, `GET /api/resumen` ([app/main.py](../../app/main.py), función `resumen`), más `GET /api/comentarios` para la lista del final. El dibujo lo hace [app/static/app.js](../../app/static/app.js), función `vistaPanel`.

---

## 1. Menú lateral

![Menú lateral](img/01_menu_lateral.png)

Es la navegación entre las pantallas:

- **Panel:** este resumen.
- **Comentarios:** la lista completa, con filtros por sentimiento, tema, estado y texto.
- **Temas:** la taxonomía de causas que se fue armando.
- **Dejar una opinión:** el formulario interno.
- **Link público:** genera el link para que otras personas envíen comentarios.

«Plegar menú» lo deja solo con íconos. Esa preferencia se guarda en el navegador.

## 2. Estado del modelo

![Estado del modelo](img/02_estado_modelo.png)

Cada 5 segundos la página consulta `GET /api/estado` y muestra en qué está el analizador:

- **Cargando modelo…:** está subiendo Gemma 4 y el adaptador a la GPU, al arrancar el panel.
- **Modelo listo:** puede analizar.
- **Modelo con error:** no pudo cargar. Si pasás el mouse por encima, se ve el motivo.

Si hay comentarios esperando, se agrega « · N en cola». Al pasar el mouse con el modelo listo, aparece qué adaptador está usando.

## 3. Filtros

![Filtros](img/03_filtros.png)

Todo lo que está debajo responde a estos dos filtros:

- **Período (7, 30 o 90 días, o «Todo»):** toma los comentarios **recibidos** desde hace N días hasta hoy, incluido hoy. Se filtra por `comentario.recibido_en`, no por la fecha del análisis.
- **Canal:** «Formulario web» o «WhatsApp». Hoy todos los comentarios entran por el formulario web.

## 4. Cifras principales

![Cifras principales](img/04_cifras.png)

| Cifra | Qué es | Cómo se calcula | En la captura |
|---|---|---|---|
| **Comentarios recibidos** | Todos los comentarios que entraron en el período, en cualquier estado | `COUNT(*)` sobre `comentario` | **16** |
| «N no hablan del hospital» | Los que el modelo marcó como **No aplica** (chistes, películas, preguntas ajenas). El enlace lleva a verlos | Comentarios con `aplica = FALSE` | **3** |
| **Positivos** | Porcentaje de comentarios con sentimiento general positivo | positivos ÷ analizados que hablan del hospital, redondeado | 4 ÷ 13 = **31 %** |
| **Negativos** | Lo mismo, para los negativos | negativos ÷ analizados que hablan del hospital | 4 ÷ 13 = **31 %** |
| **Para revisar / en espera** | Los que todavía necesitan algo: **en espera** si el modelo no los terminó de analizar, **para revisar** si la respuesta de temas no pasó la validación | `estado IN ('pendiente','procesando')` + `estado = 'revision'` | **1** para revisar |

El denominador de los porcentajes es **13**, no 16: los 3 que no aplican se excluyen. Así un chiste sobre una película no infla los positivos.

Un comentario «para revisar» **sí** cuenta en el sentimiento, porque el sentimiento se calculó bien y lo que falló fue la parte de temas. En las capturas es el caso del comentario 6.

## 5. Qué critican y qué elogian los pacientes

![Críticas y elogios por tema](img/05_criticas_elogios.png)

Es el gráfico principal: un **gráfico de barras divergente** por tema.

- **Qué cuenta:** **menciones**, no comentarios. Cada fila es un tema. La barra roja hacia la izquierda son las menciones negativas (críticas) y la azul hacia la derecha, las positivas (elogios). Si hay menciones neutras, aparecen como número en la columna «Neutras».
- **Cómo se calcula:** se juntan `mencion` y `tema` de los comentarios del período. Por tema, se cuentan las menciones totales y cuántas hay de cada polaridad. Se muestran los 10 temas con más menciones y, a igualdad, primero el que tiene más críticas.
- **Escala:** el largo de cada barra es proporcional al máximo entre todas las críticas y todos los elogios del gráfico. Por eso las barras de distintos temas se pueden comparar.
- **Por qué la suma no da 13:** un comentario puede mencionar varios temas, o el mismo tema dos veces con distinta polaridad. *Atención personal* tiene 1 crítica y 9 elogios, y el comentario del Dr. Fernández aporta uno de cada lado.
- **Al pasar el mouse** sobre una fila se ve la definición del tema y el detalle por polaridad. **Al hacer clic** en el nombre, se abre la lista de comentarios de ese tema.

Los nombres de los temas (*Atencion personal*, *Limpieza establecimiento*…) los propone el modelo la primera vez que aparece la causa. A partir de ahí se reutilizan o se fusionan con los nuevos que se parezcan.

## 6. Sentimiento general

![Sentimiento general](img/06_sentimiento_general.png)

Es el gráfico de **anillo** con el sentimiento general de los comentarios analizados que hablan del hospital.

- **Centro:** cuántos comentarios entran en el cálculo (**13** analizados).
- **Leyenda:** porcentaje y cantidad de cada clase. Negativos 31 % (4), neutros 38 % (5) y positivos 31 % (4).
- **Cómo se calcula:** se cuentan los comentarios que tienen análisis y no fueron marcados como «No aplica», agrupados por el sentimiento del modelo ajustado. Cada porcentaje es la cantidad ÷ 13, redondeado al entero. Por el redondeo, la suma puede no dar exactamente 100.
- El texto de arriba avisa cuántos comentarios se dejaron afuera por no aplicar.

## 7. Por canal

![Por canal](img/07_por_canal.png)

Es una barra apilada por canal con la proporción de negativos, neutros y positivos. El número de la derecha es el total de comentarios analizados que hablan del hospital en ese canal: **13**, no 16, por la misma regla que el anillo.

Solo aparecen los canales que tienen al menos un comentario analizado. WhatsApp está en la base, pero todavía no recibió comentarios, así que no figura.

## 8. Comentarios por día

![Comentarios por día](img/08_comentarios_por_dia.png)

Son barras apiladas: cuántos comentarios **llegaron** cada día, separados por sentimiento general (rojo abajo, gris al medio, azul arriba).

- **Cómo se calcula:** los mismos comentarios que el anillo, agrupados por la fecha de `recibido_en`.
- **Eje vertical:** se ajusta solo para tener 4 divisiones parejas por encima del día con más comentarios. En la captura, el 6 de diciembre tiene 9, así que el eje llega a 12.
- **Al pasar el mouse** por una columna se ve el total del día y el desglose.
- **Ojo:** los días sin comentarios **no se dibujan** (no aparece el 8 de diciembre). El eje horizontal no es un calendario continuo, solo muestra los días que tuvieron actividad.

## 9. Últimos comentarios

![Últimos comentarios](img/09_ultimos_comentarios.png)

Son los 5 comentarios más recientes del período, del más nuevo al más viejo, **incluidos** los que no aplican. Sale de `GET /api/comentarios?por_pagina=5`.

En cada fila:

- **Franja izquierda:** el color del sentimiento general. Si es punteada y gris, el comentario **no aplica**.
- **Etiquetas:**
  - «No aplica», si corresponde.
  - El sentimiento general: un cuadrado de color con el nombre.
  - El estado, solo si no está analizado (en espera, analizando, para revisar o error).
  - Un chip por cada tema mencionado. El **punto** del chip es la polaridad de esa mención: rojo crítica, gris neutra, azul elogio.
- **Derecha:** fecha y hora de llegada, y el canal.
- **Al hacer clic** se abre el detalle con:
  - el texto, con la evidencia de cada tema resaltada;
  - las 3 probabilidades del modelo ajustado;
  - el tiempo de análisis;
  - el cálculo de **Integrated Gradients** (qué palabras empujaron el sentimiento);
  - para los que quedaron en revisión, lo que falló en la validación, la respuesta original del modelo y el botón «Reanalizar».

«Ver todos» lleva a la pantalla **Comentarios**.

---

# Pestaña «Comentarios»

![Pestaña Comentarios](img/10_comentarios_pantalla.png)

Es la lista completa de comentarios, del más nuevo al más viejo, de a 20 por página. Sale de `GET /api/comentarios` ([app/main.py](../../app/main.py), función `comentarios`).

## 10. Filtros de la lista

![Filtros de comentarios](img/11_comentarios_filtros.png)

Se pueden combinar entre sí:

- **Todos, Negativos, Neutros, Positivos:** filtran por el **sentimiento general** del comentario, el que da el modelo ajustado.
- **Tema:** muestra los comentarios que tienen **al menos una mención** de ese tema. Entre paréntesis va cuántas menciones tiene el tema en total.
- **Estado:** analizados, en espera, analizando, para revisar o con error.
- **Sobre el hospital o no:** separa los que hablan del hospital de los marcados como **No aplica**.
- **Buscar en el texto:** busca palabras dentro del comentario. Se aplica al apretar Enter.

Abajo de todo dice cuántos comentarios cumplen los filtros (en la captura, **16**) y hay botones para pasar de página.

## 11. Una fila de la lista

![Fila del comentario del Dr. Fernández](img/12_fila_comentario.png)

Cada fila tiene, de izquierda a derecha:

1. **Franja de color:** el sentimiento general del comentario (rojo, gris o azul). Si es gris y punteada, el comentario **no aplica**.
2. **El texto** del comentario.
3. **Etiqueta de sentimiento** (cuadradito + nombre, acá **Neutro**): la clasificación del **modelo ajustado** para el comentario entero. Es una sola por comentario.
4. **Chips de temas** (con un punto adelante): **una por cada mención** que encontró el modelo de temas. El nombre es el tema y **el color del punto es la polaridad de esa mención**: rojo es crítica, gris neutra y azul elogio.
5. **A la derecha:** fecha, hora de llegada y canal.

### Por qué aparece «Atencion personal» dos veces en el comentario del Dr. Fernández

El comentario es: *«El Doctor Fernandez fue muy atento, me atendio super bien, pero la mujer de la recepcion me trato mal»*.

El modelo de temas encontró **dos menciones distintas** y las dos caen en el mismo tema:

| Mención | Evidencia (texto literal) | Tema | Polaridad | Chip |
|---|---|---|---|---|
| 1 | «El Doctor Fernandez fue muy atento, me atendio super bien» | Atención personal | Positiva | punto **azul** |
| 2 | «la mujer de la recepcion me trato mal» | Atención personal | Negativa | punto **rojo** |

No es un error ni un duplicado: es **el mismo aspecto evaluado dos veces con valoración opuesta**, una vez sobre el médico y otra sobre la recepción. El tema *Atención personal* está definido como «la calidad y el trato brindado por el personal», así que abarca a los dos.

La etiqueta **Neutro** es otra cosa: es el sentimiento del comentario entero según el modelo ajustado. Le asignó 68,6 % neutro, 31,3 % negativo y 0,2 % positivo. Ese modelo se entrenó con tres clases y, cuando un texto tiene un elogio y una crítica juntos, lo clasifica como neutro. Por eso conviven un «Neutro» general con una crítica y un elogio por tema.

Las dos menciones se cuentan por separado en todos lados. En la pestaña **Temas** y en el gráfico de críticas y elogios del panel, este comentario suma **1 crítica y 1 elogio** a *Atención personal*.

En la lista, la fila no dice qué chip corresponde a qué parte del texto. Eso se ve en el detalle.

## 12. Detalle de un comentario

Al hacer clic en una fila se abre el detalle. Tiene dos columnas.

### Temas que menciona

![Detalle: temas que menciona](img/13_detalle_temas.png)

- **Arriba:** el sentimiento general, el canal y la fecha.
- **El texto completo**, con cada **evidencia subrayada** del color de su polaridad. Acá se ve claro qué parte del texto es cada mención: la frase del médico en azul y la de la recepción en rojo.
- **Una tarjeta por mención**, con:
  - el tema y la polaridad de esa mención;
  - la evidencia entre comillas, que es la frase literal que el modelo citó como prueba. El sistema verifica que esté textual en el comentario y, si no está, rechaza la respuesta;
  - la definición del tema;
  - **el origen**: «Tema existente» si el modelo eligió uno que ya estaba, «Tema nuevo» si lo creó, o «Fusionado con un tema parecido» si propuso uno nuevo pero era casi igual a uno existente (similitud ≥ 0,92) y se unió a ese;
  - **la confianza** (alta, media o baja), que la declara el propio modelo de temas.
- Si el comentario quedó **para revisar**, en lugar de las tarjetas aparece:
  - qué falló en la validación;
  - la respuesta original del modelo;
  - el botón **Reanalizar**.

### Sentimiento general y palabras que pesaron

![Detalle: sentimiento general](img/14_detalle_sentimiento.png)

- **Barras de probabilidad:** las probabilidades que da el **modelo ajustado** a cada clase. Salen del *softmax* sobre las palabras *Negative*, *Neutral* y *Positive*. Gana la más alta; acá, neutro con 68,6 %.
- **Analizado:** cuándo se terminó el análisis.
- **Tiempo de análisis:** cuánto tardó, sentimiento y temas juntos. La mayor parte es la generación de temas; acá fueron 25,2 s.
- **Qué palabras pesaron:** el botón **Calcular** corre *Integrated Gradients* en el momento. Muestra cuánto empuja cada palabra hacia el sentimiento elegido: el fondo de color es a favor y el subrayado punteado, en contra. Es una estimación, no se guarda y tarda unos segundos.

---

# Pestaña «Temas»

## 13. Temas detectados

![Pestaña Temas](img/15_temas.png)

Es la **taxonomía de causas**: la lista de temas que el sistema fue armando solo, a medida que llegaban comentarios. Sale de `GET /api/temas` y de la vista `v_tema_resumen` de la base.

- **Arranca vacía.** Cuando el modelo de temas encuentra un aspecto que no encaja en ninguno existente, propone uno nuevo con:
  - **un nombre neutro**: nombra el aspecto, no la valoración. Por eso es «Limpieza establecimiento» y no «Suciedad»; las palabras valorativas están prohibidas en código;
  - **una definición**.
- **Antes de agregarlo**, se compara su nombre y su definición con los temas existentes usando *embeddings* (e5). Si la similitud es **≥ 0,92**, no se crea: se fusiona con el parecido y el nombre propuesto queda como **alias**, que aparece debajo como «También: …». Hoy no hay alias.
- **Columnas:**
  - **Tema:** el nombre visible y, debajo, el código interno (`atencion_personal`). Al hacer clic se abren los comentarios de ese tema.
  - **Definición:** la que escribió el modelo al crearlo. Se le pasa al modelo en cada análisis nuevo, para que decida si el tema aplica.
  - **Menciones:** cuántas menciones tiene el tema en total, sin filtro de fechas. Cuenta menciones, no comentarios: *Atención personal* tiene **10**, aunque el comentario del Dr. Fernández aporta 2.
  - **Críticas · neutras · elogios:** la misma cuenta separada por polaridad de la mención. La barra es la proporción de cada una y el texto, los números (1 · 0 · 9).
- **Orden:** de más a menos menciones.

Esta tabla no se filtra por período, a diferencia del panel. Muestra el acumulado de todo el tiempo.
