/* Voz del paciente · front sin dependencias (rutas por hash, gráficos SVG propios). */
'use strict';

const $ = (s, el = document) => el.querySelector(s);
const vista = $('#vista');
const SENT = {
  NEG: { nombre: 'Negativo', plural: 'Negativos', color: 'var(--neg)' },
  NEU: { nombre: 'Neutro', plural: 'Neutros', color: 'var(--neu)' },
  POS: { nombre: 'Positivo', plural: 'Positivos', color: 'var(--pos)' },
};
const ORDEN = ['NEG', 'NEU', 'POS'];
const estado = { periodo: '30', canal: '', canales: [], modelo: null };
let temporizador = null;
let turno = 0;   // cada navegación incrementa el turno; una respuesta vieja no pinta encima de la vista nueva

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = new Intl.NumberFormat('es-AR');
const pct = (a, b) => (b ? Math.round((a / b) * 100) : 0);
const fecha = (iso, conHora = true) => {
  const d = new Date(iso);
  return d.toLocaleDateString('es-AR', { day: 'numeric', month: 'short' }) + (conHora ? ' · ' + d.toLocaleTimeString('es-AR', { hour: '2-digit', minute: '2-digit' }) : '');
};
const dia = (iso) => new Date(iso + 'T12:00:00').toLocaleDateString('es-AR', { day: 'numeric', month: 'short' });

async function api(ruta, opciones) {
  const r = await fetch('/api' + ruta, opciones);
  if (!r.ok) {
    let msg = `Error ${r.status}`;
    try { const j = await r.json(); msg = typeof j.detail === 'string' ? j.detail : msg; } catch (e) { /* sin cuerpo */ }
    throw new Error(msg);
  }
  return r.json();
}

function rangoFechas() {
  if (estado.periodo === 'todo') return {};
  const hasta = new Date();
  const desde = new Date(); desde.setDate(hasta.getDate() - Number(estado.periodo) + 1);
  const iso = (d) => d.toISOString().slice(0, 10);
  return { desde: iso(desde), hasta: iso(hasta) };
}
function qs(obj) {
  const p = new URLSearchParams();
  Object.entries(obj).forEach(([k, v]) => { if (v !== '' && v != null) p.set(k, v); });
  const s = p.toString();
  return s ? '?' + s : '';
}

/* ------------------------------------------------------------------ tema claro/oscuro y menú */
function temaActual() {
  const t = document.documentElement.dataset.theme;
  if (t) return t;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}
function pintarBotonTema() {
  $('#btn-tema').setAttribute('aria-label', temaActual() === 'dark' ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro');
}
$('#btn-tema').addEventListener('click', () => {
  const nuevo = temaActual() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = nuevo;
  try { localStorage.setItem('cxhu-tema', nuevo); } catch (e) { /* almacenamiento bloqueado */ }
  pintarBotonTema();
});
pintarBotonTema();

$('#btn-plegar').addEventListener('click', () => {
  const compacto = document.documentElement.classList.toggle('menu-compacto');
  $('#btn-plegar').setAttribute('aria-label', compacto ? 'Desplegar menú' : 'Plegar menú');
  $('#btn-plegar span').textContent = compacto ? 'Desplegar menú' : 'Plegar menú';
  try { localStorage.setItem('cxhu-menu', compacto ? 'compacto' : 'amplio'); } catch (e) { /* idem */ }
});
const cerrarMenuMovil = () => { document.documentElement.classList.remove('menu-abierto'); $('#velo').hidden = true; };
$('#btn-menu').addEventListener('click', () => { document.documentElement.classList.add('menu-abierto'); $('#velo').hidden = false; });
$('#velo').addEventListener('click', cerrarMenuMovil);

/* ------------------------------------------------------------------ tooltip */
const tip = $('#tooltip');
document.addEventListener('mousemove', (e) => {
  const el = e.target.closest('[data-tip]');
  if (!el) { tip.hidden = true; return; }
  tip.innerHTML = el.dataset.tip;
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY - h - 10;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y < 8) y = e.clientY + 16;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
});

/* ------------------------------------------------------------------ estado del modelo */
async function refrescarModelo() {
  const el = $('#modelo-estado');
  try {
    const m = await api('/estado');
    estado.modelo = m;
    const txt = { listo: 'Modelo listo', cargando: 'Cargando modelo…', apagado: 'Modelo apagado', error: 'Modelo con error' }[m.estado] || m.estado;
    el.dataset.estado = m.estado;
    el.querySelector('.txt').textContent = txt + (m.en_cola ? ` · ${m.en_cola} en cola` : '');
    el.title = m.error || `Adaptador: ${m.adaptador}`;
  } catch (e) {
    el.dataset.estado = 'error'; el.querySelector('.txt').textContent = 'Sin conexión';
  }
}
refrescarModelo(); setInterval(refrescarModelo, 5000);

/* ------------------------------------------------------------------ piezas comunes */
const etqSent = (s) => s ? `<span class="etq-sent"><i style="background:${SENT[s].color}"></i>${SENT[s].nombre}</span>` : '';
const ESTADOS = { pendiente: 'En espera', procesando: 'Analizando', revision: 'Para revisar', error: 'Error' };
const etqEstado = (e) => ESTADOS[e] ? `<span class="etq-estado" data-e="${e}">${ESTADOS[e]}</span>` : '';
// Dentro de una fila (que ya es un enlace) el chip no puede ser otro enlace: HTML no permite <a> anidados.
// "No aplica": el modelo decidió que el comentario no habla del hospital. Su sentimiento se guarda pero no cuenta.
const etqNoAplica = (c) => c.aplica === false ? `<span class="etq-na" title="El comentario no habla del hospital">No aplica</span>` : '';
const chipTema = (t) => `<span class="chip" data-p="${t.polaridad}" title="${esc(SENT[t.polaridad].nombre)}"><i style="background:${SENT[t.polaridad].color}"></i>${esc(t.nombre)}</span>`;

function itemComentario(c) {
  return `<a class="item" data-s="${c.aplica === false ? 'NA' : c.sentimiento || ''}" href="#/comentario/${c.id}">
    <span class="item-franja" aria-hidden="true"></span>
    <div><p class="item-texto">${esc(c.texto)}</p>
      <div class="item-meta">${etqNoAplica(c)}${etqSent(c.sentimiento)}${etqEstado(c.estado)}${c.temas.map(chipTema).join('')}</div></div>
    <span class="item-fecha num">${fecha(c.recibido_en)}<br>${esc(c.canal_nombre)}</span></a>`;
}

function filtrosPanel(alCambiar) {
  const periodos = [['7', '7 días'], ['30', '30 días'], ['90', '90 días'], ['todo', 'Todo']];
  const html = `<div class="filtros" role="group" aria-label="Filtros">
    <div class="segmentado" role="group" aria-label="Período">${periodos.map(([v, t]) =>
      `<button type="button" data-periodo="${v}" aria-pressed="${estado.periodo === v}">${t}</button>`).join('')}</div>
    <select id="f-canal" aria-label="Canal"><option value="">Todos los canales</option>${estado.canales.map((c) =>
      `<option value="${c.codigo}" ${estado.canal === c.codigo ? 'selected' : ''}>${esc(c.nombre)}</option>`).join('')}</select></div>`;
  setTimeout(() => {
    vista.querySelectorAll('[data-periodo]').forEach((b) => b.addEventListener('click', () => { estado.periodo = b.dataset.periodo; alCambiar(); }));
    $('#f-canal')?.addEventListener('change', (e) => { estado.canal = e.target.value; alCambiar(); });
  });
  return html;
}

/* ------------------------------------------------------------------ gráficos */
function torta(dist) {
  const total = ORDEN.reduce((a, k) => a + (dist[k] || 0), 0);
  const R = 80, r = 52, cx = 90, cy = 90;
  let ang = -Math.PI / 2, arcos = '';
  ORDEN.forEach((k) => {
    const v = dist[k] || 0;
    if (!v) return;
    const a2 = ang + (v / total) * Math.PI * 2;
    const p = (rad, a) => [cx + rad * Math.cos(a), cy + rad * Math.sin(a)];
    const grande = a2 - ang > Math.PI ? 1 : 0;
    const d = v === total
      ? `M${cx} ${cy - R}A${R} ${R} 0 1 1 ${cx - .01} ${cy - R}L${cx - .01} ${cy - r}A${r} ${r} 0 1 0 ${cx} ${cy - r}Z`
      : `M${p(R, ang)}A${R} ${R} 0 ${grande} 1 ${p(R, a2)}L${p(r, a2)}A${r} ${r} 0 ${grande} 0 ${p(r, ang)}Z`;
    arcos += `<path d="${d}" fill="${SENT[k].color}" stroke="var(--superficie)" stroke-width="2"
      data-tip="<b>${SENT[k].plural}</b><br>${fmt.format(v)} comentarios · ${pct(v, total)} %"/>`;
    ang = a2;
  });
  return `<div class="torta-envase">
    <svg viewBox="0 0 180 180" role="img" aria-label="Distribución de sentimiento">${arcos}
      <text x="90" y="88" text-anchor="middle" style="font:700 26px Montserrat;fill:var(--tinta)">${fmt.format(total)}</text>
      <text x="90" y="108" text-anchor="middle" style="font:500 11.5px Montserrat;fill:var(--tinta-3)">analizados</text></svg>
    <div class="torta-leyenda">${ORDEN.map((k) => `<div><i style="background:${SENT[k].color}"></i><span>${SENT[k].plural}</span>
      <span class="num"><b>${pct(dist[k] || 0, total)} %</b><small>${fmt.format(dist[k] || 0)}</small></span></div>`).join('')}</div></div>`;
}

function divergente(temas) {
  if (!temas.length) return `<div class="vacio"><p>Todavía no hay temas detectados en este período.</p><a class="btn" href="#/opinar">Dejar una opinión</a></div>`;
  const max = Math.max(1, ...temas.map((t) => Math.max(t.negativas, t.positivas)));
  const filas = temas.map((t) => {
    const tipTxt = `<b>${esc(t.nombre)}</b><br>${esc(t.definicion)}<br><br>${t.negativas} negativas · ${t.neutras} neutras · ${t.positivas} positivas`;
    return `<div class="div-fila" data-tip="${esc(tipTxt)}">
      <a class="div-tema" href="#/comentarios?tema=${encodeURIComponent(t.codigo)}">${esc(t.nombre)}</a>
      <div class="div-barras">
        <div class="div-lado izq">${t.negativas ? `<span class="cuenta num">${t.negativas}</span>` : ''}<div class="div-barra" style="width:${(t.negativas / max) * 100}%"></div></div>
        <div class="div-lado der"><div class="div-barra" style="width:${(t.positivas / max) * 100}%"></div>${t.positivas ? `<span class="cuenta num">${t.positivas}</span>` : ''}</div>
      </div>
      <span class="div-neu num" title="Menciones neutras">${t.neutras ? `${t.neutras} neu.` : ''}</span></div>`;
  }).join('');
  return `<div class="divergente" role="table" aria-label="Menciones por tema">
    <span class="cab">Tema</span><span class="cab cab-ejes"><span>← Críticas</span><span>Elogios →</span></span><span class="cab">Neutras</span>${filas}</div>`;
}

function serieDiaria(serie) {
  if (!serie.length) return '<div class="vacio"><p>Sin comentarios analizados en este período.</p></div>';
  const dias = [...new Set(serie.map((s) => s.dia))].sort();
  const val = (d, k) => serie.find((s) => s.dia === d && s.codigo === k)?.n || 0;
  const tot = dias.map((d) => ORDEN.reduce((a, k) => a + val(d, k), 0));
  const W = 640, H = 220, ml = 30, mb = 26, mt = 8, iw = W - ml - 8, ih = H - mb - mt;
  const max = Math.max(1, ...tot);
  const paso = Math.max(1, Math.ceil(max / 4));
  const tope = paso * 4;
  const bw = Math.min(28, (iw / dias.length) * 0.62);
  const x = (i) => ml + (iw / dias.length) * (i + 0.5);
  let g = '';
  for (let v = 0; v <= tope; v += paso) {
    const y = mt + ih - (v / tope) * ih;
    g += `<line class="grilla-linea" x1="${ml}" x2="${W - 8}" y1="${y}" y2="${y}"/><text x="${ml - 6}" y="${y + 4}" text-anchor="end">${v}</text>`;
  }
  const cadaN = Math.ceil(dias.length / 8);
  dias.forEach((d, i) => {
    let y0 = mt + ih;
    const filas = ORDEN.map((k) => `${SENT[k].plural}: ${val(d, k)}`).join('<br>');
    ORDEN.forEach((k, j) => {
      const v = val(d, k);
      if (!v) return;
      const h = (v / tope) * ih;
      const ultimo = ORDEN.slice(j + 1).every((kk) => !val(d, kk));
      const yTop = y0 - h;
      const rx = ultimo ? 4 : 0;
      g += ultimo
        ? `<path d="M${x(i) - bw / 2} ${y0}V${yTop + rx}q0 -${rx} ${rx} -${rx}h${bw - 2 * rx}q${rx} 0 ${rx} ${rx}V${y0}Z" fill="${SENT[k].color}"/>`
        : `<rect x="${x(i) - bw / 2}" y="${yTop}" width="${bw}" height="${Math.max(0, h - 2)}" fill="${SENT[k].color}"/>`;
      y0 = yTop;
    });
    g += `<rect x="${x(i) - iw / dias.length / 2}" y="${mt}" width="${iw / dias.length}" height="${ih}" fill="transparent" data-tip="<b>${dia(d)}</b> · ${tot[i]} comentarios<br>${filas}"/>`;
    if (i % cadaN === 0) g += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${dia(d)}</text>`;
  });
  g += `<line class="eje" x1="${ml}" x2="${W - 8}" y1="${mt + ih}" y2="${mt + ih}"/>`;
  return `<div class="grafico"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Comentarios por día y sentimiento">${g}</svg></div>`;
}

function barrasCanal(porCanal) {
  const canales = [...new Map(porCanal.map((r) => [r.canal, r.nombre])).entries()];
  if (!canales.length) return '<div class="vacio"><p>Sin datos por canal todavía.</p></div>';
  return canales.map(([cod, nombre]) => {
    const v = (k) => porCanal.find((r) => r.canal === cod && r.codigo === k)?.n || 0;
    const tot = ORDEN.reduce((a, k) => a + v(k), 0);
    const seg = ORDEN.filter((k) => v(k)).map((k) => `<div style="width:${(v(k) / tot) * 100}%;background:${SENT[k].color}"
      data-tip="<b>${esc(nombre)}</b><br>${SENT[k].plural}: ${v(k)} (${pct(v(k), tot)} %)"></div>`).join('');
    return `<div style="margin:6px 0 14px"><div style="display:flex;justify-content:space-between;font-size:13.5px;margin-bottom:6px">
      <b style="font-weight:600">${esc(nombre)}</b><span class="num" style="color:var(--tinta-2)">${fmt.format(tot)}</span></div>
      <div class="mini" style="width:100%;height:14px">${seg}</div></div>`;
  }).join('');
}

/* ------------------------------------------------------------------ vistas */
async function vistaPanel() {
  const pintar = async () => {
    const mio = turno;
    const r = await api('/resumen' + qs({ ...rangoFechas(), canal: estado.canal, top: 10 }));
    const d = r.distribucion, analizados = ORDEN.reduce((a, k) => a + (d[k] || 0), 0);
    const recientes = await api('/comentarios' + qs({ ...rangoFechas(), canal: estado.canal, por_pagina: 5 }));
    if (mio !== turno) return;
    vista.innerHTML = `${filtrosPanel(pintar)}
      <section class="cifras" aria-label="Resumen">
        <div class="cifra"><div class="valor num">${fmt.format(r.totales.total)}</div><div class="etiqueta">Comentarios recibidos</div>${r.totales.no_aplica ? `<a class="enlace cifra-nota" href="#/comentarios?aplica=false">${r.totales.no_aplica} no ${r.totales.no_aplica === 1 ? 'habla' : 'hablan'} del hospital</a>` : ''}</div>
        <div class="cifra"><div class="valor num">${pct(d.POS || 0, analizados)} %</div><div class="etiqueta"><span class="marca-color" style="background:var(--pos)"></span>Positivos</div></div>
        <div class="cifra"><div class="valor num">${pct(d.NEG || 0, analizados)} %</div><div class="etiqueta"><span class="marca-color" style="background:var(--neg)"></span>Negativos</div></div>
        <div class="cifra"><div class="valor num">${fmt.format(r.totales.revision + r.totales.pendientes)}</div><div class="etiqueta">${r.totales.pendientes ? `${r.totales.pendientes} en espera · ` : ''}${r.totales.revision} para revisar</div></div>
      </section>
      <div class="grilla">
        <section class="bloque bloque-heroe">
          <div class="bloque-cab"><div><h2>Qué critican y qué elogian los pacientes</h2>
            <p class="bajada">Menciones por tema en el período. Un mismo comentario puede criticar un tema y elogiar otro.</p></div>
            <div class="leyenda"><span><i style="background:var(--neg)"></i>Críticas</span><span><i style="background:var(--pos)"></i>Elogios</span></div></div>
          ${divergente(r.temas)}
        </section>
        <section class="bloque"><h2>Sentimiento general</h2><p class="bajada">Sobre los comentarios analizados que hablan del hospital${r.totales.no_aplica ? ` (no cuenta ${r.totales.no_aplica === 1 ? 'el que no aplica' : `los ${r.totales.no_aplica} que no aplican`})` : ''}.</p>${analizados ? torta(d) : '<div class="vacio"><p>Sin comentarios analizados.</p></div>'}</section>
        <section class="bloque"><h2>Por canal</h2><p class="bajada">De dónde llegan las opiniones.</p>${barrasCanal(r.por_canal)}</section>
        <section class="bloque ancho-total"><div class="bloque-cab"><div><h2>Comentarios por día</h2><p class="bajada">Apilados por sentimiento.</p></div>
          <div class="leyenda">${ORDEN.map((k) => `<span><i style="background:${SENT[k].color}"></i>${SENT[k].plural}</span>`).join('')}</div></div>${serieDiaria(r.serie)}</section>
        <section class="bloque ancho-total"><div class="bloque-cab"><h2>Últimos comentarios</h2><a class="enlace" href="#/comentarios">Ver todos</a></div>
          <div class="lista" style="margin-top:8px">${recientes.items.length ? recientes.items.map(itemComentario).join('') : '<div class="vacio"><p>Todavía no llegó ningún comentario.</p><a class="btn" href="#/opinar">Dejar una opinión</a></div>'}</div></section>
      </div>`;
  };
  await pintar();
}

async function vistaComentarios(params) {
  const mio = turno;
  const f = { sentimiento: params.get('sentimiento') || '', tema: params.get('tema') || '', estado: params.get('estado') || '', aplica: params.get('aplica') || '', q: params.get('q') || '', pagina: Number(params.get('pagina') || 1) };
  const [temas, r] = await Promise.all([api('/temas'), api('/comentarios' + qs({ ...f, canal: estado.canal, por_pagina: 20 }))]);
  const ir = (cambios) => { location.hash = '#/comentarios' + qs({ ...f, pagina: 1, ...cambios }); };
  const paginas = Math.max(1, Math.ceil(r.total / r.por_pagina));
  if (mio !== turno) return;
  vista.innerHTML = `<div class="filtros">
      <div class="segmentado" role="group" aria-label="Sentimiento">
        <button type="button" data-s="" aria-pressed="${!f.sentimiento}">Todos</button>
        ${ORDEN.map((k) => `<button type="button" data-s="${k}" aria-pressed="${f.sentimiento === k}">${SENT[k].plural}</button>`).join('')}</div>
      <select id="f-tema" aria-label="Tema"><option value="">Todos los temas</option>${temas.map((t) => `<option value="${t.codigo}" ${f.tema === t.codigo ? 'selected' : ''}>${esc(t.nombre)} (${t.menciones})</option>`).join('')}</select>
      <select id="f-estado" aria-label="Estado"><option value="">Cualquier estado</option>${Object.entries({ analizado: 'Analizados', ...ESTADOS }).map(([k, v]) => `<option value="${k}" ${f.estado === k ? 'selected' : ''}>${v}</option>`).join('')}</select>
      <select id="f-aplica" aria-label="Relevancia"><option value="">Sobre el hospital o no</option><option value="true" ${f.aplica === 'true' ? 'selected' : ''}>Sobre el hospital</option><option value="false" ${f.aplica === 'false' ? 'selected' : ''}>No aplica</option></select>
      <input type="search" id="f-q" placeholder="Buscar en el texto" value="${esc(f.q)}" aria-label="Buscar en el texto">
    </div>
    <section class="bloque">
      <div class="lista">${r.items.length ? r.items.map(itemComentario).join('') : '<div class="vacio"><p>Ningún comentario coincide con estos filtros.</p></div>'}</div>
      <div class="paginacion"><span class="num">${fmt.format(r.total)} comentarios · página ${r.pagina} de ${paginas}</span>
        <div><button class="btn btn-secundario" id="p-ant" ${r.pagina <= 1 ? 'disabled' : ''}>Anterior</button>
        <button class="btn btn-secundario" id="p-sig" ${r.pagina >= paginas ? 'disabled' : ''}>Siguiente</button></div></div>
    </section>`;
  vista.querySelectorAll('[data-s]').forEach((b) => b.addEventListener('click', () => ir({ sentimiento: b.dataset.s })));
  $('#f-tema').addEventListener('change', (e) => ir({ tema: e.target.value }));
  $('#f-estado').addEventListener('change', (e) => ir({ estado: e.target.value }));
  $('#f-aplica').addEventListener('change', (e) => ir({ aplica: e.target.value }));
  $('#f-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') ir({ q: e.target.value.trim() }); });
  $('#p-ant')?.addEventListener('click', () => ir({ pagina: r.pagina - 1 }));
  $('#p-sig')?.addEventListener('click', () => ir({ pagina: r.pagina + 1 }));
}

function resaltar(texto, menciones) {
  // Ubica cada evidencia (literal) en el texto y la subraya con el color de su polaridad.
  const rangos = [];
  menciones.forEach((m) => {
    const i = texto.indexOf(m.evidencia);
    if (i >= 0 && !rangos.some((r) => i < r.f && i + m.evidencia.length > r.i)) rangos.push({ i, f: i + m.evidencia.length, m });
  });
  rangos.sort((a, b) => a.i - b.i);
  let out = '', pos = 0;
  rangos.forEach(({ i, f, m }) => {
    out += esc(texto.slice(pos, i)) + `<mark data-p="${m.polaridad}" data-tip="<b>${esc(m.nombre)}</b> · ${SENT[m.polaridad].nombre}">${esc(texto.slice(i, f))}</mark>`;
    pos = f;
  });
  return out + esc(texto.slice(pos));
}

function cuerpoAnalisis(c) {
  if (c.aplica === false) {
    return `<p class="aviso-na"><b>No aplica.</b> El modelo considera que este comentario no habla del hospital, así que no busca temas y su sentimiento no cuenta en el panel.${c.motivo_no_aplica ? `<br><span>${esc(c.motivo_no_aplica)}</span>` : ''}</p>`;
  }
  const ORIGEN = { existente: 'Tema existente', nueva: 'Tema nuevo', fusionada: 'Fusionado con un tema parecido' };
  const menciones = c.menciones.length ? c.menciones.map((m) => `<div class="mencion">
      <span class="mencion-franja" style="background:${SENT[m.polaridad].color}"></span>
      <div><h3>${esc(m.nombre)} ${etqSent(m.polaridad)}</h3>
        <p><q>${esc(m.evidencia)}</q></p>
        <p>${esc(m.definicion)}</p>
        <p style="font-size:12.5px">${ORIGEN[m.origen] || m.origen}${m.confianza ? ` · confianza ${m.confianza}` : ''}</p></div></div>`).join('')
    : `<p class="aviso">${c.estado === 'revision' ? 'La respuesta del modelo no pasó las validaciones, así que no se asignaron temas. Queda para revisar a mano.' : 'El comentario no menciona un aspecto concreto del servicio.'}</p>`;
  return menciones + (c.observaciones.length ? `<p class="aviso" style="margin-top:14px">Lo que encontró la validación:</p><ul class="obs">${c.observaciones.map((o) => `<li>${esc(o)}</li>`).join('')}</ul>` : '')
    + (c.respuesta_modelo ? `<details class="crudo"><summary>Ver la respuesta del modelo</summary><pre>${esc(c.respuesta_modelo)}</pre></details>` : '')
    + (['revision', 'error'].includes(c.estado) ? `<div style="margin-top:14px"><button class="btn btn-secundario" id="btn-reanalizar">Reanalizar</button></div>` : '');
}

async function vistaComentario(id) {
  const mio = turno;
  const c = await api('/comentarios/' + id);
  const analizado = !!c.sentimiento;
  if (mio !== turno) return;
  vista.innerHTML = `<a class="enlace volver" href="#/comentarios"><svg><use href="#i-volver"/></svg>Volver a comentarios</a>
    <div class="detalle">
      <section class="bloque">
        <div class="item-meta">${etqNoAplica(c)}${etqSent(c.sentimiento)}${etqEstado(c.estado)}<span>${esc(c.canal_nombre)} · ${fecha(c.recibido_en)}</span></div>
        <p class="cita">${resaltar(c.texto, c.menciones)}</p>
        <h2>Temas que menciona</h2>
        <div class="menciones">${analizado ? cuerpoAnalisis(c) : '<div class="progreso"><span class="giro"></span>El modelo todavía está analizando este comentario.</div>'}</div>
      </section>
      <aside class="bloque">
        <h2>Sentimiento general</h2>
        <p class="bajada">Probabilidad que asigna el modelo ajustado a cada clase.</p>
        ${ORDEN.map((k) => `<div class="prob"><span>${SENT[k].nombre}</span><div class="prob-pista"><div style="width:${((c.probabilidades[k] || 0) * 100).toFixed(1)}%;background:${SENT[k].color}"></div></div><span class="num" style="text-align:right">${((c.probabilidades[k] || 0) * 100).toFixed(1)} %</span></div>`).join('')}
        ${c.analizado_en ? `<div class="dato" style="margin-top:14px"><span>Analizado</span><b class="num">${fecha(c.analizado_en)}</b></div>
          <div class="dato"><span>Tiempo de análisis</span><b class="num">${(c.duracion_ms / 1000).toFixed(1)} s</b></div>` : ''}
        <h2 style="margin-top:22px">Qué palabras pesaron</h2>
        <p class="bajada">Integrated Gradients: cuánto empuja cada palabra hacia el sentimiento elegido. Es una estimación.</p>
        <div id="ig"><button class="btn btn-secundario" id="btn-ig" ${analizado ? '' : 'disabled'}>Calcular</button></div>
      </aside>
    </div>`;
  $('#btn-ig')?.addEventListener('click', () => explicar(id));
  $('#btn-reanalizar')?.addEventListener('click', async (ev) => {
    ev.target.disabled = true;
    try {
      await api(`/comentarios/${id}/reanalizar`, { method: 'POST' });
      vistaComentario(id);
    } catch (e) {
      ev.target.disabled = false;
      ev.target.insertAdjacentHTML('afterend', `<p class="aviso">No se pudo: ${esc(e.message)}.</p>`);
    }
  });
  if (!analizado) temporizador = setTimeout(() => { if (location.hash === '#/comentario/' + id) vistaComentario(id); }, 3000);
}

async function explicar(id) {
  const caja = $('#ig');
  caja.innerHTML = '<div class="progreso"><span class="giro"></span>Calculando, tarda unos segundos…</div>';
  try {
    const r = await api(`/comentarios/${id}/explicacion`, { method: 'POST' });
    const max = Math.max(...r.atribuciones.map(Math.abs), 1e-6);
    const color = SENT[r.target].color;
    const palabras = r.tokens.map((t, i) => {
      const a = r.atribuciones[i], fuerza = Math.abs(a) / max;
      const txt = esc(t.replace(/▁/g, ' '));
      const estilo = a >= 0 ? `background:color-mix(in srgb, ${color} ${Math.round(fuerza * 55)}%, transparent)`
        : `text-decoration:underline dashed var(--tinta-3);text-underline-offset:4px;opacity:${0.55 + 0.45 * (1 - fuerza)}`;
      return `<span style="${estilo}" data-tip="${a >= 0 ? 'A favor de' : 'En contra de'} ${SENT[r.target].nombre.toLowerCase()}: ${a.toFixed(2)}">${txt}</span>`;
    }).join('');
    caja.innerHTML = `<div class="ig">${palabras}</div>
      <p class="aviso">Fondo de color: empuja hacia «${SENT[r.target].nombre}». Subrayado punteado: empuja en contra.
      Error de convergencia ${r.delta_convergencia.toFixed(2)}: cuanto más alto, menos exacta la estimación.</p>`;
  } catch (e) {
    caja.innerHTML = `<p class="aviso">No se pudo calcular: ${esc(e.message)}.</p><button class="btn btn-secundario" id="btn-ig">Reintentar</button>`;
    $('#btn-ig').addEventListener('click', () => explicar(id));
  }
}

function vistaOpinar() {
  vista.innerHTML = `<div class="opinar">
    <section class="bloque opinar-form">
      <h2>Contanos cómo fue tu experiencia en el Hospital</h2>
      <p class="bajada">Tu opinión nos ayuda a saber qué mejorar y qué sostener. No pongas tu nombre, DNI ni datos de salud.</p>
      <form id="form-opinion">
        <label for="opinion">Tu opinión</label>
        <textarea id="opinion" name="texto" maxlength="2000" required placeholder="Por ejemplo: la atención en guardia fue rápida, pero la sala de espera estaba muy llena."></textarea>
        <div class="opinar-pie"><span class="contador num" id="contador">0 / 2000</span><button class="btn" type="submit" id="btn-enviar">Enviar opinión</button></div>
      </form>
      <div id="resultado" aria-live="polite"></div>
    </section>
    <aside class="bloque">
      <h2>Qué pasa con tu opinión</h2>
      <p class="bajada">El análisis lo hace un modelo de lenguaje que corre en el Hospital; el texto no sale a servicios externos.</p>
      <ol class="pasos">
        <li><span class="n">1</span><span><b>Se guarda</b>El comentario queda registrado con la fecha y el canal.</span></li>
        <li><span class="n">2</span><span><b>Se clasifica el sentimiento</b>Positivo, negativo o neutro.</span></li>
        <li><span class="n">3</span><span><b>Se detectan los temas</b>Cada aspecto que mencionás, con su propia valoración. Si es un tema nuevo, se suma a la lista.</span></li>
        <li><span class="n">4</span><span><b>Aparece en el panel</b>Junto con el resto de las opiniones del período.</span></li>
      </ol>
      <div class="canal-proximo"><svg><use href="#i-whatsapp"/></svg><span>Pronto también se van a poder recibir opiniones por WhatsApp.</span></div>
    </aside></div>`;
  const ta = $('#opinion');
  ta.addEventListener('input', () => { $('#contador').textContent = `${ta.value.length} / 2000`; });
  $('#form-opinion').addEventListener('submit', async (e) => {
    e.preventDefault();
    const texto = ta.value.trim();
    if (texto.length < 3) { ta.focus(); return; }
    const btn = $('#btn-enviar'); btn.disabled = true;
    const res = $('#resultado');
    try {
      const { id } = await api('/comentarios', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ texto, canal: 'web' }) });
      ta.value = ''; $('#contador').textContent = '0 / 2000';
      res.innerHTML = '<div class="progreso" style="margin-top:18px"><span class="giro"></span>Recibimos tu opinión. El modelo la está analizando…</div>';
      esperarAnalisis(id, res, btn);
    } catch (err) {
      res.innerHTML = `<p class="aviso">No se pudo enviar: ${esc(err.message)}. Revisá la conexión y probá de nuevo.</p>`;
      btn.disabled = false;
    }
  });
}

async function esperarAnalisis(id, caja, btn) {
  const c = await api('/comentarios/' + id).catch(() => null);
  if (!c || ['pendiente', 'procesando'].includes(c.estado)) {
    if (location.hash === '#/opinar') temporizador = setTimeout(() => esperarAnalisis(id, caja, btn), 2500);
    if (c && estado.modelo?.estado !== 'listo') caja.querySelector('.progreso').lastChild.textContent = ' Recibimos tu opinión. Queda en espera hasta que el modelo termine de cargar.';
    return;
  }
  btn.disabled = false;
  caja.innerHTML = `<div style="margin-top:22px;padding-top:18px;border-top:1px solid var(--linea-suave)">
    <div class="item-meta">${etqNoAplica(c)}${etqSent(c.sentimiento)}${etqEstado(c.estado)}</div>
    <p class="cita" style="font-size:18px">${resaltar(c.texto, c.menciones)}</p>
    <div class="menciones">${cuerpoAnalisis(c)}</div>
    <p style="margin-top:12px"><a class="enlace" href="#/comentario/${id}">Ver el detalle</a></p></div>`;
}

async function vistaEnlace() {
  const mio = turno;
  vista.innerHTML = `<section class="bloque enlace">
      <h2>Link para recibir opiniones desde afuera</h2>
      <p class="bajada">Genera un link que abre solo el formulario para escribir y enviar un comentario. Quien lo abra no ve el panel ni ningún dato.
        Los comentarios llegan por el canal «Formulario web» y se analizan como los demás.</p>
      <div id="enlace-cuerpo"><div class="progreso"><span class="giro"></span>Consultando…</div></div>
      <p class="enlace-nota">El link funciona mientras esta computadora y el panel estén encendidos, y cambia cada vez que se genera.
        Pasa por un túnel de Cloudflare: sirve para demos, no para datos reales de pacientes.</p>
    </section>`;
  const cuerpo = $('#enlace-cuerpo');
  const pintar = (e) => {
    if (mio !== turno) return;
    if (e.estado === 'activo') {
      cuerpo.innerHTML = `<div class="enlace-url"><input id="enlace-url" readonly value="${esc(e.url)}" aria-label="Link público">
          <button class="btn" id="btn-copiar" type="button">Copiar</button></div>
        <p class="enlace-nota" style="margin-top:8px">Si recién lo generaste y no abre, esperá un minuto: Cloudflare tarda un poco en publicarlo.</p>
        <div class="enlace-acciones"><a class="btn btn-secundario" href="${esc(e.url)}" target="_blank" rel="noopener">Abrir</a>
          <button class="btn btn-secundario" id="btn-detener" type="button">Desactivar link</button></div>`;
      $('#btn-copiar').onclick = async () => {
        const inp = $('#enlace-url'); inp.select();
        try { await navigator.clipboard.writeText(inp.value); } catch (err) { document.execCommand('copy'); }
        $('#btn-copiar').textContent = '¡Copiado!'; setTimeout(() => { const b = $('#btn-copiar'); if (b) b.textContent = 'Copiar'; }, 1800);
      };
      $('#btn-detener').onclick = accion('DELETE');
    } else if (e.estado === 'iniciando') {
      cuerpo.innerHTML = '<div class="progreso"><span class="giro"></span>Generando el link (unos segundos)…</div>';
      temporizador = setTimeout(() => api('/enlace').then(pintar).catch(fallo), 1500);
    } else {
      cuerpo.innerHTML = `${e.estado === 'error' ? `<p class="aviso">${esc(e.error)}</p>` : ''}
        <button class="btn" id="btn-generar" type="button">Generar link</button>`;
      $('#btn-generar').onclick = accion('POST');
    }
  };
  const fallo = (err) => { if (mio === turno) cuerpo.innerHTML = `<p class="aviso">No se pudo: ${esc(err.message)}.</p>`; };
  const accion = (metodo) => async (ev) => {
    ev.target.disabled = true;
    try { pintar(await api('/enlace', { method: metodo })); } catch (err) { fallo(err); }
  };
  pintar(await api('/enlace'));
}

async function vistaTemas() {
  const mio = turno;
  const ts = await api('/temas');
  if (!ts.length) {
    if (mio !== turno) return;
    vista.innerHTML = '<section class="bloque"><div class="vacio"><p>La lista de temas arranca vacía y crece con cada tema nuevo que detecta el modelo.</p><a class="btn" href="#/opinar">Dejar una opinión</a></div></section>';
    return;
  }
  if (mio !== turno) return;
  vista.innerHTML = `<section class="bloque">
    <h2>Temas detectados</h2>
    <p class="bajada">Los temas son neutros: nombran el aspecto del servicio, no la valoración. Cuando el modelo propone uno muy parecido a uno existente, se fusionan y el nombre propuesto queda como alias.</p>
    <div class="tabla-envase"><table class="tabla">
      <thead><tr><th>Tema</th><th>Definición</th><th style="text-align:right">Menciones</th><th>Críticas · neutras · elogios</th></tr></thead>
      <tbody>${ts.map((t) => `<tr>
        <td><a class="enlace" href="#/comentarios?tema=${encodeURIComponent(t.codigo)}">${esc(t.nombre)}</a><br><code>${esc(t.codigo)}</code>
          ${t.alias.length ? `<div class="alias">También: ${t.alias.map((a) => esc(a.alias)).join(', ')}</div>` : ''}</td>
        <td class="def">${esc(t.definicion)}</td>
        <td class="n num">${t.menciones}</td>
        <td><div class="mini" data-tip="${t.negativas} críticas · ${t.neutras} neutras · ${t.positivas} elogios">${t.menciones ? ORDEN.map((k, i) => {
          const v = [t.negativas, t.neutras, t.positivas][i];
          return v ? `<div style="width:${(v / t.menciones) * 100}%;background:${SENT[k].color}"></div>` : '';
        }).join('') : ''}</div>
        <div class="alias num">${t.negativas} · ${t.neutras} · ${t.positivas}</div></td></tr>`).join('')}</tbody></table></div></section>`;
}

/* ------------------------------------------------------------------ rutas */
const RUTAS = {
  panel: ['Panel', vistaPanel], comentarios: ['Comentarios', vistaComentarios], comentario: ['Comentario', null],
  temas: ['Temas', vistaTemas], opinar: ['Dejar una opinión', vistaOpinar], enlace: ['Link público', vistaEnlace],
};
async function enrutar() {
  clearTimeout(temporizador);
  const mio = ++turno;
  cerrarMenuMovil();
  const [ruta, query = ''] = (location.hash.slice(2) || 'panel').split('?');
  const [nombre, id] = ruta.split('/');
  const r = RUTAS[nombre] ? nombre : 'panel';
  $('#titulo').textContent = RUTAS[r][0];
  document.title = `${RUTAS[r][0]} · Voz del paciente`;
  document.querySelectorAll('.lateral nav a').forEach((a) => {
    const activo = a.dataset.ruta === r || (r === 'comentario' && a.dataset.ruta === 'comentarios');
    if (activo) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  try {
    if (r === 'comentario') await vistaComentario(id);
    else await RUTAS[r][1](new URLSearchParams(query));
  } catch (e) {
    if (mio !== turno) return;
    vista.innerHTML = `<section class="bloque"><div class="vacio"><p>No se pudo cargar esta sección: ${esc(e.message)}.</p>
      <button class="btn btn-secundario" onclick="location.reload()">Reintentar</button></div></section>`;
  }
}
window.addEventListener('hashchange', enrutar);
api('/canales').then((c) => { estado.canales = c; }).catch(() => {}).finally(enrutar);
