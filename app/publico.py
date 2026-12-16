"""Formulario público: solo permite ENVIAR un comentario. No muestra ni devuelve ningún dato.

Corre como un proceso aparte del panel, para que el panel quede solo en esta computadora:

    uv run uvicorn app.publico:app --host 127.0.0.1 --port 8771   # formulario  -> se expone con un túnel
    uv run uvicorn app.main:app --port 8770                       # panel       -> solo localhost

Los comentarios se guardan como pendientes; el analizador del panel los toma en unos segundos.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import db

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

LIMITE, VENTANA = 5, 60.0          # como mucho 5 envíos por minuto por persona
envios: dict[str, deque] = defaultdict(deque)


class Opinion(BaseModel):
    texto: str = Field(min_length=3, max_length=2000)
    web: str = ""                  # campo trampa: invisible para personas, los bots lo llenan


def ip(req: Request) -> str:
    return (req.headers.get("cf-connecting-ip") or req.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (req.client.host if req.client else "?"))


@app.middleware("http")
async def cabeceras(request, call_next):
    r = await call_next(request)
    r.headers["X-Robots-Tag"] = "noindex"
    r.headers["Cache-Control"] = "no-store"
    return r


@app.post("/enviar", status_code=202)
def enviar(o: Opinion, req: Request):
    if o.web:                      # bot: se le responde igual que a una persona y no se guarda nada
        return {"ok": True}
    t, q = time.monotonic(), envios[ip(req)]
    while q and t - q[0] > VENTANA:
        q.popleft()
    if len(q) >= LIMITE:
        raise HTTPException(429, "Demasiados envíos seguidos. Probá en un minuto.")
    q.append(t)
    texto = " ".join(o.texto.split())
    if len(texto) < 3:
        raise HTTPException(422, "El comentario está vacío.")
    db.insertar_comentario(texto, "web")
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def pagina():
    return PAGINA


PAGINA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Dejá tu opinión · Hospital Universitario</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  /* Mismos tokens que el panel (app/static/app.css) */
  :root{--navy:#003764;--fondo:#eef2f6;--superficie:#fff;--superficie-2:#f6f8fb;--tinta:#12263a;--tinta-2:#4b5d70;
        --tinta-3:#6b7b8c;--linea:#d8e0e8;--linea-suave:#e8edf2;--verde:#487463;--verde-hover:#3b6152;--foco:#2f6fc0;
        --neg:#d0473b;--sombra:0 1px 2px rgba(0,38,77,.06),0 4px 16px rgba(0,38,77,.05);--radio:6px;--radio-gr:10px;color-scheme:light}
  @media (prefers-color-scheme:dark){:root{--navy:#0a2a4a;--fondo:#0b1622;--superficie:#13202d;--superficie-2:#182736;
        --tinta:#e6edf4;--tinta-2:#a6b6c6;--tinta-3:#8295a8;--linea:#25374b;--linea-suave:#1c2d3e;--verde:#6fa48d;
        --verde-hover:#84b8a1;--foco:#7fb0f5;--neg:#ee6a5d;--sombra:0 1px 2px rgba(0,0,0,.3);color-scheme:dark}
    .btn{color:#0b1622}}
  *{box-sizing:border-box}
  html,body{margin:0;min-height:100%}
  body{font-family:Montserrat,system-ui,sans-serif;font-size:15px;line-height:1.5;color:var(--tinta);background:var(--fondo);
       -webkit-font-smoothing:antialiased;display:flex;flex-direction:column;min-height:100vh}
  button,textarea,input{font:inherit;color:inherit}
  :focus-visible{outline:2px solid var(--foco);outline-offset:2px;border-radius:4px}
  .barra{background:var(--navy);color:#fff}
  .marca{display:flex;align-items:center;gap:12px;max-width:640px;margin:0 auto;padding:18px 20px}
  .marca-sello{width:38px;height:38px;flex:none;border-radius:50%;display:grid;place-items:center;border:2px solid #fff;
               font-weight:700;font-size:13px;letter-spacing:.02em}
  .marca-texto{display:flex;flex-direction:column;line-height:1.2}
  .marca-texto strong{font-size:15px;font-weight:700}
  .marca-texto small{font-size:12px;color:rgba(255,255,255,.78)}
  main{width:100%;max-width:640px;margin:32px auto;padding:0 20px;flex:1}
  .bloque{background:var(--superficie);border:1px solid var(--linea-suave);border-radius:var(--radio-gr);
          padding:28px 28px 26px;box-shadow:var(--sombra)}
  h1{font-size:26px;font-weight:700;letter-spacing:-.02em;margin:0 0 6px;line-height:1.2}
  .bajada{color:var(--tinta-2);font-size:15px;margin:0 0 20px}
  label{display:block;font-weight:600;font-size:13.5px;margin-bottom:8px}
  textarea{width:100%;min-height:190px;resize:vertical;padding:16px 18px;font-size:16px;line-height:1.6;
           border:1px solid var(--linea);border-radius:var(--radio-gr);background:var(--superficie-2)}
  textarea:focus{outline:2px solid var(--foco);outline-offset:0;background:var(--superficie)}
  .pie{display:flex;justify-content:space-between;align-items:center;margin-top:14px;gap:12px;flex-wrap:wrap}
  .contador{font-size:12.5px;color:var(--tinta-3);font-variant-numeric:tabular-nums}
  .btn{display:inline-flex;align-items:center;gap:8px;height:42px;padding:0 20px;border-radius:var(--radio);
       border:1px solid transparent;background:var(--verde);color:#fff;font-weight:600;cursor:pointer}
  .btn:hover{background:var(--verde-hover)}
  .btn:disabled{opacity:.55;cursor:progress}
  .trampa{position:absolute;left:-9999px}
  #msg{margin-top:12px;font-size:13.5px;min-height:1.4em;color:var(--tinta-2)}
  #msg.err{color:var(--neg);font-weight:600}
  #gracias{text-align:center;padding:12px 0 6px}
  .tilde{width:56px;height:56px;border-radius:50%;background:var(--verde);display:grid;place-items:center;margin:0 auto 16px}
  .tilde svg{width:28px;height:28px;fill:none;stroke:#fff;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round}
  #gracias h1{margin-bottom:4px}
  #gracias .bajada{margin-bottom:22px}
  .nota{font-size:12.5px;color:var(--tinta-3);text-align:center;margin:16px 0 0}
  @media (max-width:520px){.bloque{padding:22px 18px}h1{font-size:22px}main{margin:20px auto}}
</style></head>
<body>
<header class="barra"><div class="marca">
  <span class="marca-sello" aria-hidden="true">HU</span>
  <span class="marca-texto"><strong>Voz del paciente</strong><small>Hospital Universitario</small></span>
</div></header>
<main>
  <section class="bloque">
    <div id="formulario">
      <h1>Contanos cómo fue tu experiencia en el Hospital</h1>
      <p class="bajada">Tu opinión nos ayuda a saber qué mejorar y qué sostener. Es anónima: no pongas tu nombre, DNI ni datos de salud.</p>
      <form id="f">
        <label for="t">Tu opinión</label>
        <textarea id="t" maxlength="2000" required placeholder="Por ejemplo: la atención en guardia fue rápida, pero la sala de espera estaba muy llena."></textarea>
        <input class="trampa" id="w" name="web" tabindex="-1" autocomplete="off" aria-hidden="true">
        <div class="pie"><span class="contador" id="c">0 / 2000</span><button class="btn" id="b">Enviar opinión</button></div>
        <div id="msg" role="status"></div>
      </form>
    </div>
    <div id="gracias" hidden>
      <div class="tilde" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg></div>
      <h1>¡Gracias!</h1>
      <p class="bajada">Recibimos tu comentario.</p>
      <button type="button" class="btn" id="otro">Enviar otro comentario</button>
    </div>
  </section>
</main>
<script>
const $=(id)=>document.getElementById(id);
const g=$('gracias'),fo=$('formulario'),f=$('f'),t=$('t'),b=$('b'),m=$('msg');
t.addEventListener('input',()=>{$('c').textContent=t.value.length+' / 2000'});
f.addEventListener('submit',async e=>{
  e.preventDefault(); if(t.value.trim().length<3){m.className='err';m.textContent='Escribí un poco más.';t.focus();return}
  b.disabled=true; m.className=''; m.textContent='Enviando…';
  try{
    const r=await fetch('enviar',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({texto:t.value,web:$('w').value})});
    if(r.ok){t.value='';$('c').textContent='0 / 2000';m.textContent='';fo.hidden=true;g.hidden=false;$('otro').focus()}
    else{const j=await r.json().catch(()=>({}));m.className='err';m.textContent=(typeof j.detail==='string'?j.detail:'No se pudo enviar. Probá de nuevo.')}
  }catch(_){m.className='err';m.textContent='No se pudo enviar. Revisá la conexión.'}
  b.disabled=false;
});
$('otro').addEventListener('click',()=>{g.hidden=true;fo.hidden=false;t.focus()});
</script></body></html>"""
