"""Separa los 431 sintéticos en train/val/test (55/15/30 %) UNA vez, antes de medir nada.
Los textos parecidos (similitud > 0,5) quedan en la misma parte; se elige, entre 3.000
asignaciones al azar, la que mejor reparte temas y polaridades (no mira modelos)."""
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from cxhu.utils import ROOT

OUT = ROOT / "results/etapa3_llm/particion_sinteticos.csv"
assert not OUT.exists(), "La partición ya existe: no se rehace."
df = pd.read_csv(ROOT / "datasets/sinteticos/comentarios_hospital.csv")
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode").fit_transform(df.texto)
_, g = connected_components((X @ X.T) > 0.5, directed=False)
Y = np.hstack([df.temas_ref.str.get_dummies("|").values, pd.get_dummies(df.polaridad_ref).values]).astype(float)
frac = np.array([.55, .15, .30]); rng = np.random.default_rng(42); best = (np.inf, None)
G = np.unique(g); gsize = np.bincount(g)
for _ in range(3000):
    u = rng.permutation(G); c = np.cumsum(gsize[u]) / len(df)
    part = np.empty(len(G), int); part[u] = np.searchsorted(np.cumsum(frac)[:2], c)
    p = part[g]
    obs = np.stack([Y[p == k].sum(0) for k in range(3)]); exp = frac[:, None] * Y.sum(0)
    e = (np.abs(obs - exp) / np.sqrt(exp)).mean()
    if e < best[0]: best = (e, p)
df["parte"] = np.array(["train", "val", "test"])[best[1]]; df["grupo"] = g
df[["id", "parte", "grupo"]].to_csv(OUT, index=False)
print(len(G), "grupos", df.parte.value_counts().to_dict())
print(pd.crosstab(df.polaridad_ref, df.parte))
print(df.assign(t=df.temas_ref.str.split("|")).explode("t").pipe(lambda d: pd.crosstab(d.t, d.parte)))
