'use strict';
const $ = id => document.getElementById(id);
const NOMBRE = {NEG: 'Negativo', NEU: 'Neutro', POS: 'Positivo'}, CLASES = ['NEG', 'NEU', 'POS'];
const ESPECIALES = ['Sin tema', 'Fragmentos sin tema claro', 'Queja genérica', 'Elogio genérico', 'Comentario genérico'];
const pct = x => (x * 100).toLocaleString('es-AR', {maximumFractionDigits: 0}) + ' %';
const pct1 = x => (x * 100).toLocaleString('es-AR', {minimumFractionDigits: 1, maximumFractionDigits: 1}) + ' %';
const norm = s => s.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '');
function el(tag, props = {}, ...hijos) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? e[k] = v : e.setAttribute(k, v);
  e.append(...hijos.filter(h => h != null)); return e;
}
const punto = c => el('span', {className: 'punto ' + c});
async function pedir(url, opts) {
  let r; try { r = await fetch(url, opts); } catch { throw new Error('No hay conexión con la app. ¿Sigue abierta la terminal?'); }
  const d = await r.json(); if (!r.ok) throw new Error(d.error); return d;
}
const analizar = texto => pedir('/api/analizar', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({texto})});

/* ---------- globo de ayuda ---------- */
function globo(e, texto) {
  const ver = ev => { const t = $('tip'); t.textContent = texto(); t.hidden = false; const r = e.getBoundingClientRect();
    const x = ev.clientX || r.left, y = ev.clientX ? ev.clientY : r.bottom;
    t.style.left = Math.max(4, Math.min(x + 12, innerWidth - t.offsetWidth - 8)) + 'px';
    t.style.top = Math.max(4, Math.min(y + 14, innerHeight - t.offsetHeight - 8)) + 'px'; };
  e.addEventListener('mousemove', ver); e.addEventListener('focus', ver);
  for (const n of ['mouseleave', 'blur']) e.addEventListener(n, () => $('tip').hidden = true);
  return e;
}

/* ---------- pestañas ---------- */
function pestaña(n) {
  for (const p of ['modelo', 'tablero']) { $(p).hidden = p !== n; $('t-' + p).setAttribute('aria-selected', p === n); }
  history.replaceState(null, '', '#' + n);
}
for (const p of ['modelo', 'tablero']) $('t-' + p).onclick = () => pestaña(p);

/* ---------- probar el modelo ---------- */
function palabras(r, metodo) {
  const segs = r.explicacion.segmentos[metodo], max = Math.max(1e-9, ...segs.map(s => Math.abs(s.a ?? 0)));
  return segs.map(s => {
    if (s.a == null) return s.t;
    const f = Math.abs(s.a) / max, sp = el('span', {}, s.t);
    if (f >= .1) { sp.tabIndex = 0; sp.className = s.a > 0 ? 'favor' : 'contra'; sp.style.background = `rgba(var(--${s.a > 0 ? 'fav' : 'con'}-rgb),${(.08 + .42 * f).toFixed(2)})`; }
    return globo(sp, () => `${s.a > 0 ? 'A favor' : 'En contra'} de ${NOMBRE[r.pred].toLowerCase()}: ${s.a.toLocaleString('es-AR', {maximumFractionDigits: 2, signDisplay: 'always'})}`);
  });
}
function explicacion(r) {
  const x = r.explicacion, texto = el('p', {className: 'texto-ig'}), nota = el('p', {className: 'tenue'}), botones = [];
  const elegir = m => { texto.replaceChildren(...palabras(r, m)); for (const b of botones) b.setAttribute('aria-pressed', b.value === m);
    nota.textContent = m === 'ig' ? `Integrated Gradients, ${x.pasos} pasos, error de ${x.error < 10 ? pct1(x.error) : 'más de 1.000 %'}. Muestra en qué se apoyó el modelo, no prueba que tenga razón.`
      : 'Cada palabra vale lo que cambia la predicción al borrarla. No muestra el efecto de borrar varias juntas.'; };
  for (const [m, t] of [['ig', 'Integrated Gradients'], ['borrado', 'Borrado']]) botones.push(el('button', {type: 'button', value: m, onclick: () => elegir(m)}, t));
  const aviso = !x.convergio ? 'Integrated Gradients no convergió en este comentario: esa explicación no es confiable.'
    : x.contradicen ? 'Los dos métodos se contradicen sobre la palabra más importante: no tomes esta explicación como justificación.' : '';
  elegir('ig');
  return el('div', {}, el('h3', {}, `¿Por qué ${NOMBRE[r.pred].toLowerCase()} y no ${NOMBRE[x.contra].toLowerCase()}?`), el('div', {className: 'grupo', role: 'group', ariaLabel: 'Método'}, ...botones), texto,
    el('div', {className: 'clave tenue'}, el('span', {}, el('i', {className: 'favor'}, 'palabra'), ' a favor'), el('span', {}, el('i', {className: 'contra'}, 'palabra'), ' en contra'), el('span', {}, 'Más intenso = más peso')),
    aviso ? el('p', {className: 'aviso'}, aviso) : null, nota);
}
function mostrar(r) {
  const probs = CLASES.map(c => { const b = el('div', {className: 'barra ' + c}); b.style.width = r.p[c] * 100 + '%';
    return el('div', {className: 'prob'}, el('span', {}, NOMBRE[c]), el('div', {className: 'pista'}, b), el('b', {}, pct1(r.p[c]))); });
  const temas = el('dl', {}, ...r.temas.map(t => el('div', {}, el('dt', {}, t.nombre), el('dd', {}, '“' + t.fragmento + '”'))));
  $('resultado').replaceChildren(
    el('div', {}, el('p', {className: 'veredicto'}, punto(r.pred), NOMBRE[r.pred]),
      r.incierto ? el('p', {className: 'tenue'}, `Confianza baja: menor que ${pct(r.umbral)}. Conviene que lo revise una persona.`) : null,
      ...probs, r.truncado ? el('p', {className: 'tenue'}, 'El comentario supera los 128 tokens: el modelo leyó solo el comienzo.') : null),
    explicacion(r), el('div', {}, el('h3', {}, 'Temas'), temas),
    el('p', {className: 'tenue'}, `Analizado en ${r.ms} ms en esta computadora. El comentario no se guarda.`));
}
let listo = false, ocupado = false;
const boton = () => $('analizar').disabled = !listo || ocupado || !$('texto').value.trim();
$('texto').oninput = boton;
$('texto').onkeydown = e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) $('form').requestSubmit(); };
$('form').onsubmit = async e => {
  e.preventDefault(); boton(); if ($('analizar').disabled) return;
  ocupado = true; boton(); $('error').textContent = ''; $('resultado').classList.add('cargando');
  try { mostrar(await analizar($('texto').value)); } catch (x) { $('error').textContent = x.message; $('resultado').replaceChildren(); }
  ocupado = false; boton(); $('resultado').classList.remove('cargando');
};
for (const t of ['Estuve tres horas en demanda espontánea y nadie me explicó nada', 'La kinesióloga es excelente, me ayudó muchísimo', 'La enfermera fue un amor, pero el baño estaba sucio', '¿Hay que sacar turno para el vacunatorio?'])
  $('ejemplos').append(el('button', {type: 'button', onclick: () => { $('texto').value = t; boton(); $('form').requestSubmit(); }}, t));
async function estado() {
  try { const s = await pedir('/api/estado'); listo = s.listo;
    $('estado').textContent = s.listo ? 'Modelo listo' : s.error ? 'No se pudo cargar el modelo: ' + s.error : 'Cargando el modelo…';
    if (!s.listo && !s.error) setTimeout(estado, 1000);
  } catch (x) { $('estado').textContent = x.message; setTimeout(estado, 3000); }
  boton();
}

/* ---------- tablero ---------- */
let datos = [], limite = 25; const f = {texto: '', tipos: new Set(), conf: '', temas: new Set(), modo: 'o'};
const tiene = (c, t) => c.temas.some(x => x.nombre === t);
function pasa(c, sin) {
  return (sin === 'tipos' || !f.tipos.size || f.tipos.has(c.pred)) && (!f.conf || c.incierto === (f.conf === 'baja'))
    && (!f.texto || norm(c.texto).includes(norm(f.texto)))
    && (sin === 'temas' || !f.temas.size || (f.modo === 'y' ? [...f.temas].every(t => tiene(c, t)) : [...f.temas].some(t => tiene(c, t))));
}
const visibles = () => datos.filter(c => pasa(c));
const alternar = (s, v) => { s.has(v) ? s.delete(v) : s.add(v); limite = 25; dibujar(); };
function resaltar(c) {
  const out = [], marcas = [];
  for (const t of c.temas) if (f.temas.has(t.nombre)) for (const s of t.fragmento.split(' | ')) { const i = c.texto.indexOf(s); if (i >= 0) marcas.push([i, i + s.length]); }
  let p = 0; for (const [a, b] of marcas.sort((x, y) => x[0] - y[0])) { if (a < p) continue; out.push(c.texto.slice(p, a), el('mark', {}, c.texto.slice(a, b))); p = b; }
  return [...out, c.texto.slice(p)];
}
function filaComentario(c) {
  const li = el('li', {}, el('div', {}, ...resaltar(c)));
  const b = el('button', {ariaExpanded: 'false', onclick: async () => {
    const abierto = li.querySelector('.detalle'); if (abierto) { abierto.remove(); b.textContent = 'Ver explicación'; b.setAttribute('aria-expanded', false); return; }
    b.disabled = true; let cont; try { const r = await analizar(c.texto); cont = explicacion(r); } catch (x) { cont = el('p', {className: 'error'}, x.message); }
    b.disabled = false; cont.className = 'detalle'; li.append(cont); b.textContent = 'Ocultar explicación'; b.setAttribute('aria-expanded', true);
  }}, 'Ver explicación');
  li.append(el('div', {className: 'meta'}, el('span', {}, punto(c.pred), ' ' + NOMBRE[c.pred] + ' ' + pct(c.p)), c.incierto ? el('span', {}, 'Confianza baja') : null,
    ...c.temas.map(t => el('span', {className: 'tag'}, t.nombre)), b));
  return li;
}
function dibujar() {
  $('tip').hidden = true;
  const v = visibles(), foco = document.activeElement?.dataset?.clave;
  $('f-tipo').replaceChildren(...CLASES.map(k => { const b = el('button', {onclick: () => alternar(f.tipos, k)}, punto(k), `${NOMBRE[k]} (${datos.filter(c => c.pred === k && pasa(c, 'tipos')).length})`);
    b.setAttribute('aria-pressed', f.tipos.has(k)); b.dataset.clave = k; return b; }));
  const kpi = (n, t, c) => el('div', {className: 'kpi'}, el('b', {}, n), el('span', {}, c ? punto(c) : null, t)), n = k => v.filter(c => c.pred === k).length, parte = x => v.length ? pct(x / v.length) : '–';
  $('kpis').replaceChildren(kpi(String(v.length), v.length === datos.length ? 'comentarios' : `de ${datos.length} comentarios`), ...CLASES.map(k => kpi(parte(n(k)), `${NOMBRE[k]}s (${n(k)})`, k)), kpi(parte(v.filter(c => c.incierto).length), 'con confianza baja'));
  const base = datos.filter(c => pasa(c, 'temas')), nombres = [...new Set(datos.flatMap(c => c.temas.map(t => t.nombre)))];
  const filas = nombres.map(t => { const cs = base.filter(c => tiene(c, t)); return {t, n: cs.length, k: Object.fromEntries(CLASES.map(k => [k, cs.filter(c => c.pred === k).length]))}; })
    .sort((a, b) => ESPECIALES.includes(a.t) - ESPECIALES.includes(b.t) || b.n - a.n || a.t.localeCompare(b.t));
  const max = Math.max(1, ...filas.map(x => x.n));
  $('temas').replaceChildren(...filas.map(x => {
    const segs = el('span', {className: 'segs'}, ...CLASES.filter(k => x.k[k]).map(k => { const s = el('span', {className: 'seg ' + k}); s.style.flex = x.k[k]; return s; })); segs.style.width = x.n / max * 100 + '%';
    const b = el('button', {className: 'tema' + (x.n ? '' : ' cero'), onclick: () => alternar(f.temas, x.t)}, el('span', {}, x.t), el('span', {}, segs), el('span', {className: 'n'}, String(x.n)));
    b.setAttribute('aria-pressed', f.temas.has(x.t)); b.dataset.clave = 't:' + x.t;
    const res = CLASES.map(k => `${NOMBRE[k]}: ${x.k[k]}`).join(' · '); b.setAttribute('aria-label', `${x.t}, ${x.n} comentarios. ${res}`);
    return globo(b, () => res);
  }));
  $('l-modo').hidden = f.temas.size < 2;
  $('activos').replaceChildren(...[...f.temas].map(t => el('button', {ariaLabel: 'Quitar ' + t, onclick: () => alternar(f.temas, t)}, t + ' ×')));
  $('limpiar').disabled = !(f.texto || f.tipos.size || f.conf || f.temas.size);
  $('n-lista').textContent = v.length === 1 ? '1 comentario' : `${v.length} comentarios`; $('csv').disabled = !v.length;
  $('lista').replaceChildren(...(v.length ? v.slice(0, limite).map(filaComentario) : [el('li', {className: 'tenue'}, 'Ningún comentario cumple estos filtros. Quitá alguno para ver más.')]));
  $('mas').hidden = v.length <= limite;
  if (foco) [...document.querySelectorAll('[data-clave]')].find(e => e.dataset.clave === foco)?.focus({preventScroll: true});
}
$('buscar').oninput = e => { f.texto = e.target.value.trim(); limite = 25; dibujar(); };
$('f-conf').onchange = e => { f.conf = e.target.value; limite = 25; dibujar(); };
$('f-modo').onchange = e => { f.modo = e.target.value; limite = 25; dibujar(); };
$('limpiar').onclick = () => { f.tipos.clear(); f.temas.clear(); f.texto = f.conf = ''; f.modo = 'o'; $('buscar').value = $('f-conf').value = ''; $('f-modo').value = 'o'; limite = 25; dibujar(); };
$('mas').onclick = () => { limite += 25; dibujar(); };
$('csv').onclick = () => {
  const q = s => { s = String(s); if (/^[=+\-@\t]/.test(s)) s = "'" + s; return '"' + s.replaceAll('"', '""') + '"'; };
  const l = [['id', 'texto', 'tipo', 'confianza', 'confianza_baja', 'temas'], ...visibles().map(c => [c.id, c.texto, NOMBRE[c.pred], c.p.toFixed(3), c.incierto ? 'sí' : 'no', c.temas.map(t => t.nombre).join(' | ')])];
  const a = el('a', {href: URL.createObjectURL(new Blob(['﻿' + l.map(r => r.map(q).join(',')).join('\r\n')], {type: 'text/csv'})), download: 'comentarios_filtrados.csv'});
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
async function cargar() {
  try { const d = await pedir('/api/comentarios'); datos = d.comentarios; $('aviso').hidden = !d.sintetico; dibujar(); }
  catch (x) { $('lista').replaceChildren(el('li', {className: 'error'}, 'No se pudieron cargar los comentarios: ' + x.message)); }
}
pestaña(location.hash === '#tablero' ? 'tablero' : 'modelo'); estado(); cargar();
