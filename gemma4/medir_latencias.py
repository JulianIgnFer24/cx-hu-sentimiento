"""Latencias del pipeline completo de un comentario, por etapa, en la GPU local.

Etapas (las mismas que corre la app por cada comentario):
  sentimiento   Gemma + adaptador, una pasada, logits de 3 tokens (lote 1)
  candidatas    e5 en CPU: causas existentes más parecidas al comentario
  generacion    Gemma sin adaptador genera el JSON de causas (la etapa cara)
  resto         parseo, validación en código y fusión e5 de causas nuevas
  ig            Integrated Gradients bajo demanda (no corre por cada comentario)

También mide el rendimiento del sentimiento en lote (para re-analizar en bloque) y la VRAM pico.
La taxonomía arranca con los temas de la base (copia en memoria: la base no se modifica).

    uv run python gemma4/medir_latencias.py --n 20
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gemma4"))
sys.path.insert(0, str(ROOT))
import common as C  # noqa: E402
from infer_gemma4_sentiment import Gemma4Sentiment, TaxonomiaCausas, analizar  # noqa: E402

OUT = ROOT / "results" / "gemma4" / "latencias"
ADAPTADOR = ROOT / "outputs" / "gemma4-e4b-sentiment" / "seed43"


def resumen(xs: list[float]) -> dict:
    xs = sorted(xs)
    p = lambda q: xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]
    return {"n": len(xs), "media": round(st.mean(xs), 1), "p50": round(p(.5), 1), "p95": round(p(.95), 1),
            "min": round(xs[0], 1), "max": round(xs[-1], 1)}


def sync() -> None:
    torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="comentarios de test de Cardiff además de los de la base")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from app import db
    textos = [r["texto"] for r in db.filas("SELECT texto FROM comentario ORDER BY id")]
    textos += C.load_split("test").sample(a.n, random_state=3).text.tolist()

    t0 = time.perf_counter()
    clf = Gemma4Sentiment(ADAPTADOR)
    tax = TaxonomiaCausas(OUT / "_no_se_guarda.json")
    tax.causas = db.temas_para_taxonomia()
    sync()
    carga_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()

    # instrumentar las etapas sin tocar la lógica de `analizar`
    tiempos: dict[str, list[float]] = {"sentimiento": [], "candidatas": [], "generacion": [], "tokens_generados": []}

    def medir(nombre, f):
        def g(*args, **kw):
            sync(); t = time.perf_counter()
            r = f(*args, **kw)
            sync(); tiempos[nombre].append((time.perf_counter() - t) * 1000)
            if nombre == "generacion":
                tiempos["tokens_generados"].append(len(clf.tok.encode(r, add_special_tokens=False)))
            return r
        return g

    clf.predict = medir("sentimiento", clf.predict)
    tax.candidatas = medir("candidatas", tax.candidatas)
    clf.generar_sin_adaptador = medir("generacion", clf.generar_sin_adaptador)

    analizar(clf, tax, "Calentamiento: la atención fue buena.")  # primera llamada (compila kernels)
    for v in tiempos.values():
        v.clear()

    total, filas = [], []
    for i, texto in enumerate(textos):
        n_gen = len(tiempos["generacion"])
        sync(); t = time.perf_counter()
        r = analizar(clf, tax, texto)
        sync(); ms = (time.perf_counter() - t) * 1000
        total.append(ms)
        gen = sum(tiempos["generacion"][n_gen:])
        filas.append({"texto": texto[:80], "total_ms": round(ms), "intentos": r["intentos"], "generacion_ms": round(gen),
                      "tokens": sum(tiempos["tokens_generados"][n_gen:]), "menciones": len(r["menciones"]),
                      "valido": not r["revision"]})
        print(f"[{i + 1}/{len(textos)}] {ms / 1000:5.1f} s · {r['intentos']} intento(s) · {filas[-1]['tokens']} tokens", flush=True)

    # resto = total − etapas medidas (parseo, validación, fusión e5 de causas nuevas)
    resto = [f["total_ms"] - f["generacion_ms"] - s - c for f, s, c in
             zip(filas, tiempos["sentimiento"], tiempos["candidatas"])]
    tok_s = [f["tokens"] / (f["generacion_ms"] / 1000) for f in filas if f["generacion_ms"]]

    # IG (como en la app: lote interno 2) y sentimiento en lote
    ig = []
    for texto in textos[:10]:
        sync(); t = time.perf_counter()
        clf.integrated_gradients(texto, internal_batch_size=2)
        sync(); ig.append((time.perf_counter() - t) * 1000)
    test = C.load_split("test").text.tolist()
    sync(); t = time.perf_counter()
    C.class_logits(clf.model, clf.tok, test, batch_size=32)
    sync(); lote_s = time.perf_counter() - t

    res = {
        "comentarios": len(textos), "carga_modelo_s": round(carga_s, 1),
        "por_comentario_ms": {
            "sentimiento": resumen(tiempos["sentimiento"]),
            "candidatas_e5_cpu": resumen(tiempos["candidatas"]),
            "generacion_causas": resumen([f["generacion_ms"] for f in filas]),
            "validacion_y_fusion": resumen(resto),
            "total": resumen(total),
        },
        "generacion": {"tokens_por_comentario": resumen([f["tokens"] for f in filas]),
                       "tokens_por_segundo": resumen(tok_s),
                       "comentarios_con_reintento": sum(f["intentos"] > 1 for f in filas)},
        "ig_bajo_demanda_ms": resumen(ig),
        "sentimiento_en_lote": {"comentarios": len(test), "segundos": round(lote_s, 1),
                                "comentarios_por_segundo": round(len(test) / lote_s, 1)},
        "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    C.save_json(res, OUT / "pipeline.json")
    C.save_json(filas, OUT / "pipeline_por_comentario.json")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
