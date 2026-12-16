"""Acceso a la base MySQL/MariaDB (esquema en db/esquema.sql). Consultas SQL explícitas, sin ORM."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import pymysql
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


@contextmanager
def conexion():
    con = pymysql.connect(host=os.getenv("CXHU_DB_HOST", "127.0.0.1"), port=int(os.getenv("CXHU_DB_PORT", "3307")),
                          user=os.getenv("CXHU_DB_USER", "cxhu_app"), password=os.getenv("CXHU_DB_PASSWORD", ""),
                          database=os.getenv("CXHU_DB_NAME", "cxhu"), charset="utf8mb4",
                          cursorclass=pymysql.cursors.DictCursor, autocommit=False)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def filas(sql: str, args=()) -> list[dict]:
    with conexion() as con, con.cursor() as cur:
        cur.execute(sql, args)
        return list(cur.fetchall())


def fila(sql: str, args=()) -> dict | None:
    r = filas(sql, args)
    return r[0] if r else None


# --------------------------------------------------------------------------------------- escritura

def insertar_comentario(texto: str, canal: str) -> int:
    with conexion() as con, con.cursor() as cur:
        cur.execute("SELECT id FROM canal WHERE codigo = %s", (canal,))
        c = cur.fetchone()
        if not c:
            raise ValueError(f"canal desconocido: {canal}")
        cur.execute("INSERT INTO comentario (canal_id, texto) VALUES (%s, %s)", (c["id"], texto))
        return cur.lastrowid


def marcar_estado(comentario_id: int, estado: str) -> None:
    with conexion() as con, con.cursor() as cur:
        cur.execute("UPDATE comentario SET estado = %s WHERE id = %s", (estado, comentario_id))


def pendientes() -> list[int]:
    return [r["id"] for r in filas("SELECT id FROM comentario WHERE estado IN ('pendiente','procesando') ORDER BY id")]


def registrar_modelo(nombre: str, adaptador: str) -> int:
    """Deja este modelo como el único activo y devuelve su id."""
    with conexion() as con, con.cursor() as cur:
        cur.execute("INSERT INTO modelo (nombre, adaptador) VALUES (%s, %s) ON DUPLICATE KEY UPDATE id = LAST_INSERT_ID(id)",
                    (nombre, adaptador))
        mid = cur.lastrowid
        cur.execute("UPDATE modelo SET activo = (id = %s)", (mid,))
        return mid


def temas_para_taxonomia() -> list[dict]:
    """La taxonomía en el formato que usa TaxonomiaCausas: frecuencia y ejemplos salen de las menciones."""
    temas = filas("SELECT id, codigo, nombre, definicion, menciones FROM v_tema_resumen ORDER BY id")
    alias = filas("SELECT tema_id, alias FROM tema_alias")
    ejemplos = filas("""SELECT tema_id, evidencia FROM (
                          SELECT tema_id, evidencia, ROW_NUMBER() OVER (PARTITION BY tema_id ORDER BY id DESC) AS n
                          FROM mencion) x WHERE n <= 5""")
    out = []
    for t in temas:
        out.append({"id": t["codigo"], "nombre": t["nombre"], "definicion": t["definicion"],
                    "frecuencia": int(t["menciones"]),
                    "ejemplos": [e["evidencia"] for e in ejemplos if e["tema_id"] == t["id"]],
                    "alias": [a["alias"] for a in alias if a["tema_id"] == t["id"]]})
    return out


def guardar_analisis(comentario_id: int, modelo_id: int, res: dict, taxonomia: list[dict], duracion_ms: int) -> str:
    """Guarda el resultado de `analizar` en una transacción. Devuelve el estado final del comentario."""
    sent = {"NEG": 0, "NEU": 1, "POS": 2}
    por_codigo = {c["id"]: c for c in taxonomia}
    estado = "revision" if res["revision"] else "analizado"
    with conexion() as con, con.cursor() as cur:
        cur.execute("DELETE FROM analisis WHERE comentario_id = %s AND modelo_id = %s", (comentario_id, modelo_id))
        cur.execute("""INSERT INTO analisis (comentario_id, modelo_id, sentimiento_id, intentos, duracion_ms,
                                             aplica, motivo_no_aplica, respuesta_modelo)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    (comentario_id, modelo_id, sent[res["sentimiento"]["label"]], res.get("intentos", 1), duracion_ms,
                     res.get("es_sobre_el_hospital"), (res.get("motivo_no_aplica") or None) and res["motivo_no_aplica"][:300],
                     res.get("respuesta_modelo")))
        aid = cur.lastrowid
        cur.executemany("INSERT INTO analisis_probabilidad (analisis_id, sentimiento_id, probabilidad) VALUES (%s, %s, %s)",
                        [(aid, sent[k], round(v, 5)) for k, v in res["sentimiento"]["probs"].items()])
        if res["revision"]:
            cur.executemany("INSERT INTO analisis_observacion (analisis_id, detalle) VALUES (%s, %s)",
                            [(aid, d[:500]) for d in res["revision"]])
        for m in res["menciones"]:
            cur.execute("SELECT id FROM tema WHERE codigo = %s", (m["causa"],))
            t = cur.fetchone()
            if not t:  # causa nueva: se agrega a la taxonomía
                c = por_codigo[m["causa"]]
                cur.execute("INSERT INTO tema (codigo, nombre, definicion) VALUES (%s, %s, %s)",
                            (c["id"], c["nombre"], c["definicion"][:500]))
                tid = cur.lastrowid
            else:
                tid = t["id"]
            if m["origen"] == "fusionada" and m.get("nombre_propuesto"):
                cur.execute("""INSERT IGNORE INTO tema_alias (tema_id, alias, similitud) VALUES (%s, %s, %s)""",
                            (tid, m["nombre_propuesto"], round(m["similitud"] or 0, 4)))
            cur.execute("""INSERT INTO mencion (analisis_id, tema_id, sentimiento_id, evidencia, confianza, origen)
                           VALUES (%s, %s, %s, %s, %s, %s)""",
                        (aid, tid, sent[m["polaridad"]], m["evidencia"][:1000],
                         m.get("confianza") if m.get("confianza") in ("alta", "media", "baja") else None, m["origen"]))
        cur.execute("UPDATE comentario SET estado = %s WHERE id = %s", (estado, comentario_id))
    return estado
