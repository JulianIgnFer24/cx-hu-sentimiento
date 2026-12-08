"""Etapa de causas raíz con llama.cpp sobre los mismos comentarios que midió medir_latencias.py con
transformers (los de la base y luego la muestra de test de Cardiff, en el mismo orden).

Usa `analizar` sin cambios (mismo prompt, candidatas e5, validación y fusión); solo cambia el motor de
generación. El sentimiento no se calcula acá (el adaptador LoRA corre en transformers y es ~0,1 s).

    third_party/llama.cpp/build/bin/llama-server -m models/gguf/gemma-4-e4b-it-Q4_K_M.gguf -ngl 99 -c 8192 --port 8081
    uv run python gemma4/comparar_motores_causas.py --n 19
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gemma4"), str(ROOT)]
import common as C  # noqa: E402
from causas_llamacpp import GeneradorLlamaCpp  # noqa: E402
from infer_gemma4_sentiment import TaxonomiaCausas, analizar  # noqa: E402

OUT = ROOT / "results" / "gemma4" / "latencias"


class SinSentimiento:
    """`analizar` pide el sentimiento primero; acá no se mide, se devuelve un valor fijo."""
    def predict(self, textos):
        return [{"label": "NEU", "probs": {"NEG": 0.0, "NEU": 1.0, "POS": 0.0}} for _ in textos]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=19)
    a = ap.parse_args()
    from app import db

    textos = [r["texto"] for r in db.filas("SELECT texto FROM comentario ORDER BY id")]
    textos += C.load_split("test").sample(20, random_state=3).text.tolist()
    textos = textos[: a.n]

    gen = GeneradorLlamaCpp()
    assert gen.disponible(), f"llama-server no responde en {gen.url}"
    tax = TaxonomiaCausas(OUT / "_no_se_guarda.json")
    tax.causas = db.temas_para_taxonomia()
    analizar(SinSentimiento(), tax, "Calentamiento: la atención fue buena.", generar=gen)

    filas = []
    llamadas: list[dict] = []
    def generar(system, user):
        r = gen(system, user)
        llamadas.append(dict(gen.ultima))
        return r

    for i, texto in enumerate(textos):
        k = len(llamadas)
        t0 = time.perf_counter()
        r = analizar(SinSentimiento(), tax, texto, generar=generar)
        s = time.perf_counter() - t0
        tok = sum(c["tokens"] or 0 for c in llamadas[k:])
        filas.append({"i": i + 1, "s": round(s, 2), "int": r["intentos"], "tok": tok, "valido": not r["revision"],
                      "menciones": [(m["causa"], m["polaridad"]) for m in r["menciones"]], "texto": texto[:70]})
        print(f"[{i + 1}/{len(textos)}] {s:5.1f} s · {r['intentos']} intento(s) · {tok} tokens · "
              f"{'ok' if not r['revision'] else 'revisión'} · {filas[-1]['menciones']}", flush=True)

    tps = [c["tokens_por_s"] for c in llamadas if c.get("tokens_por_s")]
    seg = [f["s"] for f in filas]
    res = {"motor": "llama.cpp (CUDA, sm_120) · GGUF Q4_K_M convertido desde models/gemma-4-e4b-it", "n": len(filas),
           "segundos_por_comentario": {"media": round(st.mean(seg), 1), "mediana": round(st.median(seg), 1),
                                       "min": min(seg), "max": max(seg)},
           "tokens_por_segundo_generacion": round(st.mean(tps), 1),
           "tokens_por_segundo_aprox": round(sum(f["tok"] for f in filas) / sum(seg), 1),
           "comentarios_con_reintento": sum(f["int"] > 1 for f in filas),
           "validos": sum(f["valido"] for f in filas), "por_comentario": filas}
    C.save_json(res, OUT / "llamacpp_causas.json")
    print(json.dumps({k: v for k, v in res.items() if k != "por_comentario"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
