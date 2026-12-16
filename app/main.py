"""CX-HU · app web: panel de comentarios clasificados y formulario de opiniones.

    db/iniciar.sh                                   # MariaDB local (puerto 3307)
    uv run uvicorn app.main:app --port 8770         # http://localhost:8770

CXHU_SIN_MODELO=1 levanta la API sin cargar Gemma (los comentarios quedan pendientes).
"""
from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db
from .analizador import Analizador
from .enlace import Enlace

STATIC = Path(__file__).resolve().parent / "static"
analizador = Analizador()
enlace = Enlace()


@asynccontextmanager
async def ciclo(_app):
    if os.getenv("CXHU_SIN_MODELO") != "1":
        analizador.iniciar()
    yield
    enlace.detener()


app = FastAPI(title="CX-HU", lifespan=ciclo)


@app.middleware("http")
async def sin_cache(request, call_next):
    """El front es chico y cambia seguido: que el navegador siempre revalide (ETag) en vez de usar una copia vieja."""
    r = await call_next(request)
    if not request.url.path.startswith("/api"):
        r.headers["Cache-Control"] = "no-cache"
    return r


# ------------------------------------------------------------------------------------- utilidades

def filtro(desde: date | None, hasta: date | None, canal: str | None, alias: str = "c") -> tuple[str, list]:
    cond, args = [], []
    if desde:
        cond.append(f"{alias}.recibido_en >= %s"); args.append(desde)
    if hasta:
        cond.append(f"{alias}.recibido_en < %s"); args.append(hasta + timedelta(days=1))
    if canal:
        cond.append("ca.codigo = %s"); args.append(canal)
    return (" AND " + " AND ".join(cond)) if cond else "", args


BASE = """FROM comentario c
          JOIN canal ca ON ca.id = c.canal_id
          LEFT JOIN v_analisis_vigente a ON a.comentario_id = c.id
          LEFT JOIN sentimiento s ON s.id = a.sentimiento_id"""


# ------------------------------------------------------------------------------------- API

def solo_local(req: Request) -> None:
    """El link público solo se maneja desde el panel abierto en esta computadora."""
    origen = req.headers.get("origin", "")
    if (req.client and req.client.host not in ("127.0.0.1", "::1")) or (
            origen and not re.match(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", origen)):
        raise HTTPException(403, "Solo desde el panel en esta computadora.")


@app.get("/api/enlace")
def enlace_estado():
    return enlace.info()


@app.post("/api/enlace")
def enlace_generar(req: Request):
    solo_local(req)
    return enlace.iniciar()


@app.delete("/api/enlace")
def enlace_detener(req: Request):
    solo_local(req)
    return enlace.detener()


@app.get("/api/estado")
def estado():
    return analizador.info()


@app.get("/api/canales")
def canales():
    return db.filas("SELECT codigo, nombre FROM canal ORDER BY id")


@app.get("/api/resumen")
def resumen(desde: date | None = None, hasta: date | None = None, canal: str | None = None, top: int = 10):
    w, args = filtro(desde, hasta, canal)
    totales = db.fila(f"""SELECT COUNT(*) total,
                                 COALESCE(SUM(c.estado = 'analizado'), 0) analizados,
                                 COALESCE(SUM(c.estado = 'revision'), 0) revision,
                                 COALESCE(SUM(c.estado IN ('pendiente','procesando')), 0) pendientes,
                                 COALESCE(SUM(c.estado = 'error'), 0) errores,
                                 COALESCE(SUM(a.aplica IS FALSE), 0) no_aplica
                          {BASE} WHERE 1 {w}""", args)
    dist = db.filas(f"""SELECT s.codigo, COUNT(*) n {BASE} WHERE a.id IS NOT NULL AND a.aplica IS NOT FALSE {w} GROUP BY s.codigo""", args)
    serie = db.filas(f"""SELECT DATE(c.recibido_en) dia, s.codigo, COUNT(*) n {BASE}
                         WHERE a.id IS NOT NULL AND a.aplica IS NOT FALSE {w} GROUP BY dia, s.codigo ORDER BY dia""", args)
    temas = db.filas(f"""SELECT t.codigo, t.nombre, t.definicion, COUNT(*) menciones,
                                SUM(sm.codigo = 'NEG') negativas, SUM(sm.codigo = 'NEU') neutras,
                                SUM(sm.codigo = 'POS') positivas
                         {BASE}
                         JOIN mencion me ON me.analisis_id = a.id
                         JOIN tema t ON t.id = me.tema_id
                         JOIN sentimiento sm ON sm.id = me.sentimiento_id
                         WHERE 1 {w}
                         GROUP BY t.id, t.codigo, t.nombre, t.definicion
                         ORDER BY menciones DESC, negativas DESC LIMIT %s""", args + [top])
    por_canal = db.filas(f"""SELECT ca.codigo canal, ca.nombre, s.codigo, COUNT(*) n {BASE}
                             WHERE a.id IS NOT NULL AND a.aplica IS NOT FALSE {w} GROUP BY ca.codigo, ca.nombre, s.codigo""", args)
    for t in temas:
        for k in ("menciones", "negativas", "neutras", "positivas"):
            t[k] = int(t[k] or 0)
    return {"totales": {k: int(v or 0) for k, v in totales.items()},
            "distribucion": {r["codigo"]: r["n"] for r in dist},
            "serie": [{"dia": r["dia"].isoformat(), "codigo": r["codigo"], "n": r["n"]} for r in serie],
            "temas": temas, "por_canal": por_canal}


@app.get("/api/comentarios")
def comentarios(desde: date | None = None, hasta: date | None = None, canal: str | None = None,
                sentimiento: str | None = None, tema: str | None = None, estado: str | None = None,
                aplica: bool | None = None, q: str | None = None, pagina: int = Query(1, ge=1), por_pagina: int = Query(20, ge=1, le=100)):
    w, args = filtro(desde, hasta, canal)
    if sentimiento:
        w += " AND s.codigo = %s"; args.append(sentimiento)
    if estado:
        w += " AND c.estado = %s"; args.append(estado)
    if aplica is not None:
        w += " AND a.aplica = %s"; args.append(aplica)
    if q:
        w += " AND c.texto LIKE %s"; args.append(f"%{q}%")
    if tema:
        w += """ AND EXISTS (SELECT 1 FROM mencion me JOIN tema t ON t.id = me.tema_id
                             WHERE me.analisis_id = a.id AND t.codigo = %s)"""; args.append(tema)
    total = db.fila(f"SELECT COUNT(*) n {BASE} WHERE 1 {w}", args)["n"]
    items = db.filas(f"""SELECT c.id, c.texto, c.recibido_en, c.estado, ca.codigo canal, ca.nombre canal_nombre,
                                s.codigo sentimiento, a.aplica
                         {BASE} WHERE 1 {w} ORDER BY c.recibido_en DESC, c.id DESC LIMIT %s OFFSET %s""",
                     args + [por_pagina, (pagina - 1) * por_pagina])
    ids = [i["id"] for i in items]
    temas = db.filas(f"""SELECT a.comentario_id, t.codigo, t.nombre, sm.codigo polaridad
                         FROM v_analisis_vigente a JOIN mencion me ON me.analisis_id = a.id
                         JOIN tema t ON t.id = me.tema_id JOIN sentimiento sm ON sm.id = me.sentimiento_id
                         WHERE a.comentario_id IN ({",".join(["%s"] * len(ids)) or "NULL"})""", ids) if ids else []
    for i in items:
        i["recibido_en"] = i["recibido_en"].isoformat()
        i["aplica"] = None if i["aplica"] is None else bool(i["aplica"])
        i["temas"] = [{"codigo": t["codigo"], "nombre": t["nombre"], "polaridad": t["polaridad"]}
                      for t in temas if t["comentario_id"] == i["id"]]
    return {"total": total, "pagina": pagina, "por_pagina": por_pagina, "items": items}


@app.get("/api/comentarios/{cid}")
def comentario(cid: int):
    c = db.fila(f"""SELECT c.id, c.texto, c.recibido_en, c.estado, ca.codigo canal, ca.nombre canal_nombre,
                           s.codigo sentimiento, a.id analisis_id, a.analizado_en, a.duracion_ms, a.intentos,
                           a.aplica, a.motivo_no_aplica, a.respuesta_modelo
                    {BASE} WHERE c.id = %s""", (cid,))
    if not c:
        raise HTTPException(404, "No existe ese comentario")
    c["recibido_en"] = c["recibido_en"].isoformat()
    c["aplica"] = None if c["aplica"] is None else bool(c["aplica"])
    c["analizado_en"] = c["analizado_en"].isoformat() if c["analizado_en"] else None
    c["probabilidades"], c["menciones"], c["observaciones"] = {}, [], []
    if c["analisis_id"]:
        aid = c["analisis_id"]
        c["probabilidades"] = {r["codigo"]: float(r["probabilidad"]) for r in db.filas(
            """SELECT s.codigo, p.probabilidad FROM analisis_probabilidad p
               JOIN sentimiento s ON s.id = p.sentimiento_id WHERE p.analisis_id = %s""", (aid,))}
        c["menciones"] = db.filas("""SELECT t.codigo, t.nombre, t.definicion, s.codigo polaridad, me.evidencia,
                                            me.confianza, me.origen
                                     FROM mencion me JOIN tema t ON t.id = me.tema_id
                                     JOIN sentimiento s ON s.id = me.sentimiento_id
                                     WHERE me.analisis_id = %s ORDER BY me.id""", (aid,))
        c["observaciones"] = [r["detalle"] for r in db.filas(
            "SELECT detalle FROM analisis_observacion WHERE analisis_id = %s ORDER BY id", (aid,))]
    return c


class NuevoComentario(BaseModel):
    texto: str = Field(min_length=3, max_length=2000)
    canal: str = "web"


@app.post("/api/comentarios", status_code=202)
def crear(n: NuevoComentario):
    texto = " ".join(n.texto.split())
    try:
        cid = db.insertar_comentario(texto, n.canal)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    analizador.encolar(cid)
    return {"id": cid, "estado": "pendiente"}


@app.post("/api/comentarios/{cid}/reanalizar", status_code=202)
def reanalizar(cid: int, req: Request):
    solo_local(req)
    c = db.fila("SELECT estado FROM comentario WHERE id = %s", (cid,))
    if not c:
        raise HTTPException(404, "No existe ese comentario")
    if c["estado"] in ("pendiente", "procesando"):
        raise HTTPException(409, "El comentario ya se está analizando")
    db.marcar_estado(cid, "pendiente")
    analizador.encolar(cid)
    return {"id": cid, "estado": "pendiente"}


@app.post("/api/comentarios/{cid}/explicacion")
def explicacion(cid: int):
    c = db.fila("SELECT texto FROM comentario WHERE id = %s", (cid,))
    if not c:
        raise HTTPException(404, "No existe ese comentario")
    try:
        return analizador.explicar(c["texto"])
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/api/temas")
def temas():
    ts = db.filas("SELECT * FROM v_tema_resumen ORDER BY menciones DESC, nombre")
    alias = db.filas("SELECT tema_id, alias, similitud FROM tema_alias ORDER BY id")
    for t in ts:
        t["creado_en"] = t["creado_en"].isoformat()
        for k in ("menciones", "negativas", "neutras", "positivas"):
            t[k] = int(t[k] or 0)
        t["alias"] = [{"alias": a["alias"], "similitud": float(a["similitud"])} for a in alias if a["tema_id"] == t["id"]]
    return ts


# ------------------------------------------------------------------------------------- front

app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
