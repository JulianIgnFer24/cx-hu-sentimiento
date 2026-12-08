"""Evaluación de la sección «Evaluación» del anteproyecto que falta después de evaluate_final.py y
evaluate_reference.py. Tres partes, cada una se puede correr sola:

  bootstrap  IC 95 % por bootstrap pareado (test) de: ajustado − sin ajuste y ajustado − referencia.
  ig         Fidelidad de Integrated Gradients por borrado (top-k palabras vs. k al azar) y error de
             convergencia, sobre una muestra de test. Usa la GPU.
  causas     Causas raíz sobre tweets de test + comentarios sintéticos de hospital (Claude Haiku): «No aplica»,
             conteos automáticos, fusiones, coherencia IG–causas y planilla para la revisión manual. Usa la GPU.

    uv run python gemma4/evaluar_anteproyecto.py bootstrap
    uv run python gemma4/evaluar_anteproyecto.py ig --n 100
    uv run python gemma4/evaluar_anteproyecto.py causas --n 60
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

FINAL = C.ROOT / "results" / "gemma4" / "final"
OUT = C.ROOT / "results" / "gemma4" / "evaluacion"
ADAPTADOR = C.ROOT / "outputs" / "gemma4-e4b-sentiment" / "seed43"   # mejor validación
SEEDS = [42, 43, 44]


# ------------------------------------------------------------------------------------ bootstrap
def bootstrap(n_boot: int = 10_000, semilla: int = 2026) -> dict:
    y = C.load_split("test").label.values
    pred = lambda f: np.load(FINAL / f).argmax(1)
    modelos = {
        "ajustado": [pred(f"logits_test_seed{s}.npy") for s in SEEDS],
        "referencia": [pred(f"logits_test_referencia_seed{s}.npy") for s in SEEDS],
        "sin_ajuste": [pred("logits_test_base.npy")],
    }
    f1 = lambda p, idx: f1_score(y[idx], p[idx], average="macro")
    # métrica de un modelo = F1 macro medio entre sus semillas, sobre el mismo remuestreo de comentarios
    media = lambda preds, idx: float(np.mean([f1(p, idx) for p in preds]))
    todo = np.arange(len(y))
    puntual = {k: media(v, todo) for k, v in modelos.items()}
    rng = np.random.default_rng(semilla)
    pares = [("ajustado", "sin_ajuste"), ("ajustado", "referencia"), ("referencia", "sin_ajuste")]
    difs = {f"{a}-{b}": [] for a, b in pares}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        m = {k: media(v, idx) for k, v in modelos.items()}
        for a, b in pares:
            difs[f"{a}-{b}"].append(m[a] - m[b])
    res = {"f1_macro_test": puntual, "n_boot": n_boot, "diferencias": {}}
    for k, d in difs.items():
        a, b = k.split("-")
        lo, hi = np.percentile(d, [2.5, 97.5])
        res["diferencias"][k] = {"diferencia": puntual[a] - puntual[b], "ic95": [float(lo), float(hi)],
                                 "excluye_cero": bool(lo > 0 or hi < 0)}
    C.save_json(res, OUT / "bootstrap.json")
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------ IG
def palabras(tokens: list[str], atrib: list[float]) -> list[tuple[str, float, list[int]]]:
    """Agrupa subtokens en palabras (el '▁' de SentencePiece marca el inicio de palabra)."""
    out: list[list] = []
    for i, (t, a) in enumerate(zip(tokens, atrib)):
        if t.startswith("▁") or not out:
            out.append([t.lstrip("▁"), a, [i]])
        else:
            out[-1][0] += t; out[-1][1] += a; out[-1][2].append(i)
    return [(w, a, ix) for w, a, ix in out if w.strip()]


def prob_clase(clf, textos: list[str], k: int) -> np.ndarray:
    L = C.class_logits(clf.model, clf.tok, [t if t.strip() else "." for t in textos], batch_size=32)
    return torch.softmax(torch.tensor(L), -1).numpy()[:, k]


def fidelidad_ig(n: int, semilla: int = 7, k_frac: float = 0.2, azar_reps: int = 5) -> dict:
    from infer_gemma4_sentiment import Gemma4Sentiment

    test = C.load_split("test").sample(n, random_state=semilla)
    clf = Gemma4Sentiment(ADAPTADOR)
    rng = random.Random(semilla)
    filas = []
    for texto in test.text:
        r = clf.integrated_gradients(texto, internal_batch_size=2)
        ws = palabras(r["tokens"], r["atribuciones"])
        if len(ws) < 3:
            continue
        k = max(1, round(len(ws) * k_frac))
        tgt = C.LABEL_WORDS.index({"NEG": "Negative", "NEU": "Neutral", "POS": "Positive"}[r["target"]])
        orden = sorted(range(len(ws)), key=lambda i: -ws[i][1])
        sin = lambda quitar: " ".join(w for i, (w, _, _) in enumerate(ws) if i not in quitar)
        variantes = [texto, sin(set(orden[:k]))] + [sin(set(rng.sample(range(len(ws)), k))) for _ in range(azar_reps)]
        p = prob_clase(clf, variantes, tgt)
        filas.append({"texto": texto, "pred": r["pred"], "palabras": len(ws), "k": k,
                      "p_original": float(p[0]), "caida_top": float(p[0] - p[1]),
                      "caida_azar": float(np.mean(p[0] - p[2:])), "delta_convergencia": r["delta_convergencia"],
                      "top": [ws[i][0] for i in orden[:k]]})
    df = pd.DataFrame(filas)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ig_fidelidad.csv", index=False)
    dif = df.caida_top - df.caida_azar
    rng_np = np.random.default_rng(semilla)
    boots = [dif.values[rng_np.integers(0, len(dif), len(dif))].mean() for _ in range(5000)]
    res = {"n": len(df), "k_frac": k_frac, "caida_media_top": float(df.caida_top.mean()),
           "caida_media_azar": float(df.caida_azar.mean()), "diferencia_media": float(dif.mean()),
           "ic95_diferencia": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "pct_comentarios_top_mayor_que_azar": float((dif > 0).mean()),
           "delta_convergencia": {"mediana": float(df.delta_convergencia.median()),
                                  "p90": float(df.delta_convergencia.quantile(.9)), "max": float(df.delta_convergencia.max())}}
    C.save_json(res, OUT / "ig_fidelidad.json")
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------ causas
SINTETICOS = OUT / "comentarios_sinteticos_haiku.jsonl"


def causas(n: int, semilla: int = 11, umbral: float = 0.92) -> dict:
    """Dos grupos, con la misma taxonomía (arranca vacía y crece):
      cardiff    n tweets de test: casi todos deberían salir «No aplica»;
      hospital   comentarios sintéticos de hospital escritos por Claude Haiku 4.5, con el sentimiento y
                 los aspectos que el generador quiso expresar (referencia débil, no etiqueta humana).
    La generación de causas usa llama.cpp si el servidor está levantado (como la app)."""
    from causas_llamacpp import GeneradorLlamaCpp
    from infer_gemma4_sentiment import Gemma4Sentiment, TaxonomiaCausas, analizar

    OUT.mkdir(parents=True, exist_ok=True)
    tax_path = OUT / "taxonomia_muestra.json"
    tax_path.unlink(missing_ok=True)
    casos = [{"grupo": "cardiff", "texto": t} for t in C.load_split("test").sample(n, random_state=semilla).text]
    casos += [{"grupo": "hospital", **json.loads(l)} for l in SINTETICOS.read_text().splitlines() if l.strip()]
    rng = random.Random(semilla)
    rng.shuffle(casos)   # mezclados: la taxonomía no ve primero un grupo y después el otro
    clf = Gemma4Sentiment(ADAPTADOR)
    llama = GeneradorLlamaCpp()
    generar = llama if llama.disponible() else None
    tax = TaxonomiaCausas(tax_path, umbral=umbral)
    filas, planilla = [], []
    for c in casos:
        r = analizar(clf, tax, c["texto"], generar=generar)
        coh = None
        misma = [m["evidencia"].lower() for m in r["menciones"] if m["polaridad"] == r["sentimiento"]["label"]]
        if r["menciones"]:
            # coherencia: ¿alguna de las 3 palabras de más peso (IG) cae dentro de la evidencia de una
            # mención con la misma polaridad que el sentimiento general?
            ig = clf.integrated_gradients(c["texto"], internal_batch_size=2)
            ws = palabras(ig["tokens"], ig["atribuciones"])
            top = [w.lower().strip(".,;:!¡?¿\"'()") for w, _, _ in sorted(ws, key=lambda x: -x[1])[:3]]
            coh = any(w and any(w in ev for ev in misma) for w in top)
        filas.append({**c, "res": r, "coherencia": coh})
        planilla.append({
            "grupo": c["grupo"], "comentario": c["texto"], "sentimiento": r["sentimiento"]["label"],
            "sentimiento_esperado": c.get("sentimiento_esperado", ""),
            "aspectos_esperados": " | ".join(f"{a['aspecto']} ({a['polaridad']})" for a in c.get("aspectos_esperados", [])),
            "aplica": r["es_sobre_el_hospital"], "motivo_no_aplica": r["motivo_no_aplica"] or "",
            "menciones": " | ".join(f"{m['causa']} ({m['polaridad']}, {m['origen']}): «{m['evidencia']}»" for m in r["menciones"]),
            "paso_validacion": not r["revision"], "observaciones": " | ".join(r["revision"]),
            # columnas de la revisión manual
            "causas_correctas (si/no/parcial)": "", "falta_alguna (si/no)": "", "polaridades_correctas (si/no)": "",
            "nombres_nuevos_neutros (si/no/na)": "", "nota": ""})
        print(f"[{len(filas)}/{len(casos)}] {c['grupo']:8s} aplica={r['es_sobre_el_hospital']} "
              f"{[m['causa'] for m in r['menciones']]}", flush=True)
    tax.guardar()
    destino = OUT / "causas_revision_manual.csv"
    if destino.exists() and (pd.read_csv(destino, dtype=str, keep_default_na=False)["causas_correctas (si/no/parcial)"] != "").any():
        destino = OUT / "causas_revision_manual.nueva.csv"   # no pisar una planilla ya revisada
        print("La planilla existente tiene revisiones; la nueva va a", destino)
    pd.DataFrame(planilla).to_csv(destino, index=False)
    menc = [(f["grupo"], m) for f in filas for m in f["res"]["menciones"]]
    pd.DataFrame([{"grupo": g, "tema": m["causa"], "nombre_propuesto": m.get("nombre_propuesto"),
                   "similitud": m["similitud"], "evidencia": m["evidencia"]}
                  for g, m in menc if m["origen"] == "fusionada"]).to_csv(OUT / "causas_fusiones.csv", index=False)
    lit = all(" ".join(m["evidencia"].split()) in " ".join(f["texto"].split()) for f in filas for m in f["res"]["menciones"])

    def resumen(grupo: str) -> dict:
        fs = [f for f in filas if f["grupo"] == grupo]
        ok = [f for f in fs if not f["res"]["revision"]]
        ms = [m for f in fs for m in f["res"]["menciones"]]
        coh = [f["coherencia"] for f in fs if f["coherencia"] is not None]
        d = {"n": len(fs), "pasan_validacion": len(ok), "en_revision": len(fs) - len(ok),
             "reintentos_usados": sum(f["res"]["intentos"] > 1 for f in fs),
             "sobre_el_hospital": sum(f["res"]["es_sobre_el_hospital"] is True for f in fs),
             "no_aplica": sum(f["res"]["es_sobre_el_hospital"] is False for f in fs),
             "comentarios_con_menciones": sum(bool(f["res"]["menciones"]) for f in fs),
             "menciones": len(ms), "origen": {o: sum(m["origen"] == o for m in ms) for o in ("existente", "nueva", "fusionada")},
             "coherencia_ig_causas": {"n": len(coh), "pct": float(np.mean(coh)) if coh else None}}
        if grupo == "hospital":
            y = [f["sentimiento_esperado"] for f in fs]
            p = [f["res"]["sentimiento"]["label"] for f in fs]
            d["sentimiento_vs_generador"] = {"accuracy": float(np.mean([a == b for a, b in zip(y, p)])),
                                             "f1_macro": float(f1_score(y, p, average="macro")),
                                             "matriz (filas esperado NEG/NEU/POS)": pd.crosstab(pd.Series(y, name="esp"), pd.Series(p, name="pred")).reindex(index=["NEG", "NEU", "POS"], columns=["NEG", "NEU", "POS"], fill_value=0).values.tolist()}
            d["aspectos"] = {"esperados": sum(len(f["aspectos_esperados"]) for f in fs),
                             "detectados_en_validos": sum(len(f["res"]["menciones"]) for f in ok),
                             "esperados_en_validos": sum(len(f["aspectos_esperados"]) for f in ok),
                             "multi_aspecto_esperados": sum(len(f["aspectos_esperados"]) > 1 for f in fs),
                             "multi_aspecto_detectados": sum(len(f["res"]["menciones"]) > 1 for f in fs),
                             "multi_polaridad_detectados": sum(len({m["polaridad"] for m in f["res"]["menciones"]}) > 1 for f in fs)}
        return d

    res = {"umbral": umbral, "motor": "llama.cpp" if generar else "transformers",
           "cardiff": resumen("cardiff"), "hospital_sintetico": resumen("hospital"),
           "temas_finales": len(tax.causas), "temas": sorted(c["id"] for c in tax.causas),
           "fusiones": sum(m["origen"] == "fusionada" for _, m in menc),
           "evidencia_siempre_literal": lit}
    C.save_json(res, OUT / "causas.json")
    C.save_json([{k: v for k, v in f.items()} for f in filas], OUT / "causas_resultados.json")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def resumen_revision() -> dict:
    """Cuenta las respuestas de la revisión manual (planilla causas_revision_manual.csv). No toca la planilla."""
    df = pd.read_csv(OUT / "causas_revision_manual.csv", dtype=str, keep_default_na=False)
    rev = df[df["causas_correctas (si/no/parcial)"] != ""]
    h = rev[rev.grupo == "hospital"]
    cuenta = lambda col, d=h: {k: int(v) for k, v in d[col].value_counts().items()}
    res = {"revisados": len(rev), "hospital": len(h),
           "causas_correctas_hospital": cuenta("causas_correctas (si/no/parcial)"),
           "falta_alguna_hospital": cuenta("falta_alguna (si/no)"),
           "polaridades_correctas_hospital": cuenta("polaridades_correctas (si/no)"),
           "menciones_hospital": int(sum(m.count("»") for m in h["menciones"])),
           "nombres_nuevos": cuenta("nombres_nuevos_neutros (si/no/na)", rev),
           "cardiff_falsos_positivos": int((rev.grupo == "cardiff").sum())}
    C.save_json(res, OUT / "revision_manual_resumen.json")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parte", choices=["bootstrap", "ig", "causas", "revision"])
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.parte == "bootstrap":
        bootstrap()
    elif a.parte == "ig":
        fidelidad_ig(a.n or 100)
    elif a.parte == "revision":
        resumen_revision()
    else:
        causas(a.n or 60)


if __name__ == "__main__":
    main()
