"""Compara en test: base vs. LoRA (3 semillas). Bootstrap pareado por ejemplo (10.000)."""
import json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from cxhu.utils import ROOT
O = ROOT / "results/etapa3_llm"; TIPOS = ["negativo", "neutro", "positivo"]
R = {n: json.load(open(O / f"{n}.json")) for n in ["base", "lora_s1", "lora_s2", "lora_s3"]}
P = {n: json.load(open(O / f"pred_test_{n}.json")) for n in R}
TEMAS = list(R["base"]["test"]["temas"]["f1"])
def m(n, k):
    t = R[n]["test"]
    return {"tipo_cardiff": t["tipo_cardiff"]["f1_macro"], "tipo_sint": t["tipo_sinteticos"]["f1_macro"], "temas_micro": t["temas"]["f1_micro"], "temas_macro": t["temas"]["f1_macro"]}[k]
K = ["tipo_cardiff", "tipo_sint", "temas_micro", "temas_macro"]; L = ["lora_s1", "lora_s2", "lora_s3"]
rows = []
for k in K:
    b = m("base", k); v = [m(n, k) for n in L]; rows.append(dict(metrica=k, base=b, lora_media=np.mean(v), lora_desvio=np.std(v, ddof=1), lora_semillas=v, dif=np.mean(v) - b))
print(pd.DataFrame(rows).round(3).to_string())
print("épocas elegidas", {n: R[n]["mejor_epoca"] for n in L}, "pico GB", {n: round(R[n]["pico_gb"], 1) for n in L}, "seg", {n: round(R[n]["segundos"]) for n in L})
for n in L: print(n, [(e["epoca"], round(e["loss"], 3), round(e["val"]["tipo_cardiff"]["f1_macro"], 3), round(e["val"]["temas"]["f1_micro"], 3)) for e in R[n]["epocas"]])
# bootstrap pareado: base vs semilla media (promedio de las 3 métricas por remuestreo)
rng = np.random.default_rng(0); B = 10000
def sel(n, dom, tarea): return [r for r in P[n] if r["dom"] == dom and r["tarea"] == tarea]
def boot_tipo(dom):
    y = np.array([TIPOS.index(r["y"]) for r in sel("base", dom, "tipo")])
    pr = {n: np.array([TIPOS.index(r["p"]) if r["p"] else 3 for r in sel(n, dom, "tipo")]) for n in R}
    D = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        f = lambda n: f1_score(y[i], pr[n][i], labels=[0, 1, 2], average="macro", zero_division=0)
        D.append(np.mean([f(n) for n in L]) - f("base"))
    return np.percentile(D, [2.5, 97.5])
def boot_temas():
    q = {n: sel(n, "sinteticos", "temas") for n in R}
    Y = np.array([[t in r["y"] for t in TEMAS] for r in q["base"]], int); Z = {n: np.array([[t in (r["p"] or []) for t in TEMAS] for r in q[n]], int) for n in R}
    D = []
    for _ in range(B):
        i = rng.integers(0, len(Y), len(Y)); f = lambda n: f1_score(Y[i], Z[n][i], average="micro", zero_division=0)
        D.append(np.mean([f(n) for n in L]) - f("base"))
    return np.percentile(D, [2.5, 97.5])
print("IC95 dif tipo_cardiff", boot_tipo("cardiff").round(3), "tipo_sint", boot_tipo("sinteticos").round(3), "temas_micro", boot_temas().round(3))
for n in R:
    t = R[n]["test"]; print(n, "cardiff F1 por clase", {k: round(v, 3) for k, v in t["tipo_cardiff"]["f1"].items()}, "invalidos", t["tipo_cardiff"]["invalidos"], t["tipo_sinteticos"]["invalidos"], t["temas"]["invalidos"], "temas/com", round(t["temas"]["por_comentario"], 2), "ref", round(t["temas"]["por_comentario_ref"], 2), "exacto", round(t["temas"]["exacto"], 3))
# cambios por comentario (mayoría de las 3 semillas) en sintéticos
def voto(n_list, i, tarea):
    from collections import Counter
    v = [json.dumps(P[n][i]["p"]) for n in n_list]; return json.loads(Counter(v).most_common(1)[0][0])
for tarea in ["tipo", "temas"]:
    mej, emp = [], []
    for i, r in enumerate(P["base"]):
        if r["dom"] != "sinteticos" or r["tarea"] != tarea: continue
        b = r["p"] == r["y"]; l = voto(L, i, tarea) == r["y"]
        if l and not b: mej.append((r["x"], r["y"], r["p"], voto(L, i, tarea)))
        if b and not l: emp.append((r["x"], r["y"], r["p"], voto(L, i, tarea)))
    print(f"\n{tarea}: mejoran {len(mej)}, empeoran {len(emp)}")
    for x in mej[:8]: print(" +", x)
    for x in emp[:8]: print(" -", x)
pc = {t: (round(R["base"]["test"]["temas"]["f1"][t], 2), round(np.mean([R[n]["test"]["temas"]["f1"][t] for n in L]), 2), R["base"]["test"]["temas"]["soporte"][t]) for t in TEMAS}
print("\nF1 por tema (base, lora, soporte):", pc)
# Cardiff: cambio McNemar-like count
y = [r["y"] for r in sel("base", "cardiff", "tipo")]; b = [r["p"] for r in sel("base", "cardiff", "tipo")]
lv = [voto(L, i, "tipo") for i, r in enumerate(P["base"]) if r["dom"] == "cardiff"]
print("cardiff: solo base acierta", sum(bb == yy != ll for yy, bb, ll in zip(y, b, lv)), "solo lora acierta", sum(ll == yy != bb for yy, bb, ll in zip(y, b, lv)))
