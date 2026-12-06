"""Recalcula temas con lectura tolerante (sin tildes, nombre válido más parecido, p. ej. admission -> admision)."""
import json, difflib, unicodedata, numpy as np
from sklearn.metrics import f1_score
from cxhu.utils import ROOT
O = ROOT / "results/etapa3_llm"; L = ["lora_s1", "lora_s2", "lora_s3"]
TEMAS = list(json.load(open(O / "base.json"))["test"]["temas"]["f1"])
norm = lambda s: unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode().replace(" ", "_")
def leer(c):
    v = json.loads(c[c.index("{"): c.rindex("}") + 1])["temas"]; out = set()
    for t in v:
        m = difflib.get_close_matches(norm(t), TEMAS, n=1, cutoff=0.8)
        if m: out.add(m[0])
    return out
res = {}
for n in ["base"] + L:
    q = [r for r in json.load(open(O / f"pred_test_{n}.json")) if r["tarea"] == "temas"]
    Y = np.array([[t in r["y"] for t in TEMAS] for r in q], int); Z = np.array([[t in leer(r["crudo"]) for t in TEMAS] for r in q], int)
    res[n] = (Y, Z); print(n, "micro %.3f macro %.3f exacto %.3f admision F1 %.2f" % (f1_score(Y, Z, average="micro"), f1_score(Y, Z, average="macro", zero_division=0), (Y == Z).all(1).mean(), f1_score(Y[:, TEMAS.index("admision")], Z[:, TEMAS.index("admision")])))
Y = res["base"][0]; rng = np.random.default_rng(0); D = []
for _ in range(10000):
    i = rng.integers(0, len(Y), len(Y)); f = lambda n: f1_score(Y[i], res[n][1][i], average="micro", zero_division=0)
    D.append(np.mean([f(n) for n in L]) - f("base"))
print("dif micro media %.3f IC95" % np.mean(D), np.percentile(D, [2.5, 97.5]).round(3))
