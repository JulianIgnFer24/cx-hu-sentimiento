"""Prueba rápida de la decisión «es sobre el hospital» (No aplica) en la etapa de causas, con llama.cpp.
Comentarios del hospital (deberían aplicar), tweets de Cardiff (casi todos no deberían) y casos borde."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gemma4"), str(ROOT)]
import common as C  # noqa: E402
from causas_llamacpp import GeneradorLlamaCpp  # noqa: E402
from comparar_motores_causas import SinSentimiento  # noqa: E402
from infer_gemma4_sentiment import TaxonomiaCausas, analizar  # noqa: E402

from app import db  # noqa: E402

casos = [("hospital", r["texto"]) for r in db.filas("SELECT texto FROM comentario ORDER BY id")]
casos += [("cardiff", t) for t in C.load_split("test").sample(15, random_state=5).text]
casos += [("borde", t) for t in ["hola", "prueba", "Turno para el martes a las 10 en traumatología",
                                  "¿A qué hora abre la farmacia del hospital?", "Gracias por todo",
                                  "Compro dólares, escribime al privado", "El médico de mi obra social no atiende los viernes",
                                  "Mi hijo estuvo internado en neo y lo cuidaron muy bien"]]
gen, tax = GeneradorLlamaCpp(), TaxonomiaCausas(ROOT / "results" / "gemma4" / "_no_se_guarda.json")
tax.causas = db.temas_para_taxonomia()
filas = []
for grupo, t in casos:
    r = analizar(SinSentimiento(), tax, t, generar=gen)
    filas.append({"grupo": grupo, "texto": t, "es_sobre_el_hospital": r["es_sobre_el_hospital"],
                  "motivo": r["motivo_no_aplica"], "menciones": [m["causa"] for m in r["menciones"]], "revision": r["revision"]})
    print(f"{grupo:8s} {str(r['es_sobre_el_hospital']):5s} | {t[:70]:70s} | {filas[-1]['menciones'] or (r['motivo_no_aplica'] or '')[:60]}", flush=True)
C.save_json(filas, ROOT / "results" / "gemma4" / "evaluacion" / "prueba_no_aplica.json")
