"""Figuras del informe final, leídas de results/gemma4 (nada se escribe a mano).

    python3 documents/informe_final/figuras.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

COMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

AQUI = Path(__file__).parent
ROOT = AQUI.parents[1]
R = ROOT / "results" / "gemma4"
FIG = AQUI / "figuras"
FIG.mkdir(exist_ok=True)

for f in ("Sans-Regular", "Sans-Bold"):
    font_manager.fontManager.addfont(f"/usr/share/fonts/truetype/liberation/Liberation{f}.ttf")
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#A6A6A6", "axes.linewidth": .6,
                     "xtick.color": "#595959", "ytick.color": "#595959", "axes.labelcolor": "#333333",
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": "#1F487C",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
AZUL, CELESTE, GRIS, TINTA = "#1F487C", "#0070C0", "#A6A6A6", "#595959"
SENT = {"NEG": "#d0473b", "NEU": "#8c96a1", "POS": "#2f6fc0"}
CL = ["NEG", "NEU", "POS"]
y_test = None


def etiquetas_test():
    # exportado de data/raw/cardiff_es/test.parquet (el python del sistema no tiene pandas)
    return np.load(R / "final" / "y_test.npy")


def genetico():
    hist = [json.loads(l) for l in open(R / "ga" / "history.jsonl")]
    gens = [json.loads(l) for l in open(R / "ga" / "generations.jsonl")]
    ref = json.load(open(R / "ga" / "referencia.json"))["fitness"]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    rng = np.random.default_rng(0)
    x = [h["generation"] + rng.uniform(-.12, .12) for h in hist]
    ax.scatter(x, [h["fitness"] for h in hist], s=14, color=GRIS, edgecolor="white", linewidth=.4,
               label="Individuo evaluado (nuevo)", zorder=2)
    g = [d["generation"] for d in gens]
    ax.plot(g, [d["best"] for d in gens], color=AZUL, lw=1.8, marker="o", ms=4, label="Mejor de la población", zorder=3)
    ax.plot(g, [d["mean"] for d in gens], color=CELESTE, lw=1.4, ls="--", label="Media de la población", zorder=3)
    ax.axhline(ref, color=SENT["NEG"], lw=1, ls=":", zorder=1)
    ax.text(4.25, ref, "referencia\n(sin genético)", color=SENT["NEG"], va="center", fontsize=7.5)
    ax.set_xticks(g, [f"Gen. {i}" for i in g])
    ax.set_xlim(-.4, 4.9)
    ax.set_ylabel("F1 macro en validación\n(media de 2 semillas)")
    ax.yaxis.set_major_formatter(COMA)
    ax.grid(axis="y", color="#E5E5E5", lw=.5)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=3, bbox_to_anchor=(1, -.33))
    fig.savefig(FIG / "genetico.png")
    plt.close(fig)


def matrices():
    y = etiquetas_test()
    F = R / "final"
    def matriz(archivos):
        M = np.zeros((3, 3))
        for a in archivos:
            p = np.load(F / a).argmax(1)
            for t, q in zip(y, p):
                M[t, q] += 1
        return M / len(archivos)
    modelos = [("Gemma 4 sin ajuste", ["logits_test_base.npy"]),
               ("Referencia (sin genético)", [f"logits_test_referencia_seed{s}.npy" for s in (42, 43, 44)]),
               ("Ajustado (genético)", [f"logits_test_seed{s}.npy" for s in (42, 43, 44)])]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for ax, (titulo, arch) in zip(axs, modelos):
        M = matriz(arch)
        P = M / M.sum(1, keepdims=True)
        ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{P[i, j] * 100:.0f} %", ha="center", va="center", fontsize=8,
                        color="white" if P[i, j] > .55 else "#222222")
        ax.set_xticks(range(3), CL); ax.set_yticks(range(3), CL)
        ax.set_title(titulo, fontsize=8.5)
        ax.set_xlabel("Predicción")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel("Clase real")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "matrices.png")
    plt.close(fig)


def f1_por_clase():
    def f1_score(y, p, average=None):
        return np.array([2 * ((y == k) & (p == k)).sum() / ((y == k).sum() + (p == k).sum()) for k in range(3)])
    y = etiquetas_test()
    F = R / "final"
    def f1s(arch):
        return np.mean([f1_score(y, np.load(F / a).argmax(1), average=None) for a in arch], 0)
    modelos = [("Sin ajuste", ["logits_test_base.npy"], "#C9D3DF"),
               ("Referencia", [f"logits_test_referencia_seed{s}.npy" for s in (42, 43, 44)], CELESTE),
               ("Ajustado (genético)", [f"logits_test_seed{s}.npy" for s in (42, 43, 44)], AZUL)]
    fig, ax = plt.subplots(figsize=(6.2, 2.2))
    w = .26
    for k, (n, arch, c) in enumerate(modelos):
        v = f1s(arch)
        b = ax.bar(np.arange(3) + (k - 1) * w, v, w - .03, color=c, label=n)
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, val + .01, f"{val:.2f}".replace(".", ","), ha="center", fontsize=7, color=TINTA)
    ax.set_xticks(range(3), ["Negativo", "Neutro", "Positivo"])
    ax.set_ylim(.4, .88); ax.set_ylabel("F1 en test")
    ax.yaxis.set_major_formatter(COMA)
    ax.grid(axis="y", color="#E5E5E5", lw=.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18))
    fig.savefig(FIG / "f1_por_clase.png")
    plt.close(fig)


def curvas():
    """Validación por época de las 3 semillas: ajustado vs. referencia (muestra el sobreajuste de la referencia)."""
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    fin = json.load(open(R / "final" / "resultados.json"))["corridas"]
    for c in fin:
        ax.plot([h["epoca"] for h in c["historial"]], [h["val_f1_macro"] for h in c["historial"]], color=AZUL, lw=1.2, marker="o", ms=3)
    for s in (42, 43, 44):
        p = R / "final" / f"referencia_seed{s}.json"
        if p.exists():
            c = json.load(open(p))
            ax.plot([h["epoca"] for h in c["historial"]], [h["val_f1_macro"] for h in c["historial"]], color=CELESTE, lw=1.2, ls="--", marker="s", ms=3)
    ax.plot([], [], color=AZUL, marker="o", ms=3, label="Ajustado (genético)")
    ax.plot([], [], color=CELESTE, ls="--", marker="s", ms=3, label="Referencia")
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("Época"); ax.set_ylabel("F1 macro en validación")
    ax.grid(axis="y", color="#E5E5E5", lw=.5)
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "curvas.png")
    plt.close(fig)


def corridas_busqueda():
    """Lee ga/run.log: cada entrenamiento (semilla) de la búsqueda con su loss y F1 de validación por época."""
    import re
    ep = re.compile(r"época (\d) · loss ([\d.]+) · val F1 ([\d.]+)")
    buf, out = [], []
    for l in open(R / "ga" / "run.log"):
        m = ep.search(l)
        if m:
            e, loss, f1 = int(m[1]), float(m[2]), float(m[3])
            if e == 1:
                buf.append([])
            buf[-1].append((e, loss, f1))
            continue
        tipo = ("referencia" if "Referencia: fitness" in l else "busqueda" if " eval " in l
                else "finalista" if "Finalista" in l else None)
        if tipo:
            g = int(re.search(r"gen (\d)", l)[1]) if tipo == "busqueda" else None
            out += [{"tipo": tipo, "gen": g, "epocas": b} for b in buf]
            buf = []
    return out


def curvas_final():
    """Entrenamiento final: loss, F1 y accuracy de validación por época, 3 semillas por configuración."""
    fin = json.load(open(R / "final" / "resultados.json"))["corridas"]
    ref = [json.load(open(R / "final" / f"referencia_seed{s}.json")) for s in (42, 43, 44)]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.15))
    metr = [("loss", "Pérdida de entrenamiento"), ("val_f1_macro", "F1 macro en validación"), ("val_accuracy", "Accuracy en validación")]
    for ax, (k, tit) in zip(axs, metr):
        for corr, c, ls, mk, n in ((fin, AZUL, "-", "o", "Genético"), (ref, CELESTE, "--", "s", "Referencia")):
            M = np.array([[h[k] for h in r["historial"]] for r in corr])
            for fila in M:
                ax.plot([1, 2, 3], fila, color=c, lw=.7, ls=ls, alpha=.45)
            ax.plot([1, 2, 3], M.mean(0), color=c, lw=2, ls=ls, marker=mk, ms=4, label=f"{n} (media de 3 semillas)")
            for r in corr:   # época elegida por validación
                e = r["mejor_epoca"]
                if k != "loss":
                    ax.plot(e, r["historial"][e - 1][k], marker="*", ms=7, color=c, mec="white", mew=.4, zorder=4)
        ax.set_title(tit, fontsize=8.5)
        ax.set_xticks([1, 2, 3]); ax.set_xlabel("Época")
        ax.yaxis.set_major_formatter(COMA)
        ax.grid(axis="y", color="#E5E5E5", lw=.5)
    axs[1].plot([], [], marker="*", ls="", color=TINTA, ms=7, label="Época elegida")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.1))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "curvas_final.png")
    plt.close(fig)


def curvas_busqueda():
    """Búsqueda genética: (a) F1 de cada entrenamiento en orden y el mejor hasta el momento;
    (b) pérdida contra F1 de validación por época, en todos los entrenamientos."""
    cs = corridas_busqueda()
    bus = [c for c in cs if c["tipo"] == "busqueda"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(1, len(bus) + 1)
    e1 = [c["epocas"][0][2] for c in bus]; e2 = [c["epocas"][1][2] for c in bus]
    mejor = np.maximum(e1, e2)
    a.vlines(x, e1, e2, color="#D0D7E1", lw=.8, zorder=1)
    a.scatter(x, e1, s=9, color=GRIS, label="Época 1", zorder=2)
    a.scatter(x, e2, s=9, color=CELESTE, label="Época 2", zorder=2)
    fit = [json.loads(l)["fitness"] for l in open(R / "ga" / "history.jsonl")]   # media de 2 semillas, en orden
    a.step(np.arange(2, 2 * len(fit) + 1, 2), np.maximum.accumulate(fit), where="post", color=AZUL, lw=1.6,
           label="Mejor fitness hasta el momento", zorder=3)
    gens = [c["gen"] for c in bus]
    for g in range(1, 5):
        i = gens.index(g) + .5
        a.axvline(i, color="#E5E5E5", lw=.6, zorder=0)
    for g in range(5):
        xs = [i + 1 for i, gg in enumerate(gens) if gg == g]
        a.text(np.mean(xs), .652, f"Gen. {g}", ha="center", fontsize=7, color=TINTA)
    a.set_ylim(.645, .75)
    a.set_xlabel("Entrenamiento, en el orden en que se corrió")
    a.set_ylabel("F1 macro en validación")
    a.yaxis.set_major_formatter(COMA)
    a.legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(.5, -.3))
    a.set_title("(a) Cada entrenamiento de la búsqueda", fontsize=8.5)
    todos = [e for c in cs for e in c["epocas"]]
    for ep, col in ((1, GRIS), (2, CELESTE)):
        pts = [(l, f) for e, l, f in todos if e == ep]
        b.scatter(*zip(*pts), s=9, color=col, label=f"Época {ep}", alpha=.85)
    b.set_xlabel("Pérdida de entrenamiento"); b.set_ylabel("F1 macro en validación")
    b.xaxis.set_major_formatter(COMA); b.yaxis.set_major_formatter(COMA)
    b.grid(color="#EFEFEF", lw=.5)
    b.legend(frameon=False, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(.5, -.3))
    b.set_title("(b) Menor pérdida no implica mejor F1", fontsize=8.5)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG / "curvas_busqueda.png")
    plt.close(fig)
    m = sum(f2 > f1 for f1, f2 in zip(e1, e2))
    print(f"busqueda: {len(bus)} entrenamientos, época 2 mejor que 1 en {m}; total corridas {len(cs)}")
    print("loss ep1 media", np.mean([c['epocas'][0][1] for c in bus]), "ep2", np.mean([c['epocas'][1][1] for c in bus]))
    print("F1 ep1 media", np.mean(e1), "ep2", np.mean(e2))


def curvas_perdida():
    """Pérdida de entrenamiento y de validación a lo largo del entrenamiento final (3 semillas)."""
    d = json.load(open(R / "curvas_perdida" / "curvas_perdida.json"))
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    tr, va = [], []
    for c in d["corridas"]:
        P = c["puntos"]
        tr.append([p["train"] for p in P[1:]]); va.append([p["val"] for p in P])
    x = [p["epoca"] for p in d["corridas"][0]["puntos"]]
    ax.plot(x[1:], np.mean(tr, 0), color="#C0392B", lw=1.8, label="Entrenamiento")
    vm = np.mean(va, 0)
    ax.plot(x, vm, color=AZUL, lw=1.8, label="Validación")
    k = int(np.argmin(vm))
    ax.plot(x[k], vm[k], "o", color=AZUL, ms=6, mec="white", mew=.8, zorder=4)
    ax.annotate(f"mínimo de validación\n(época {x[k]:.1f})".replace(".", ","), (x[k], vm[k]), xytext=(0, -26),
                textcoords="offset points", ha="center", fontsize=7, color=AZUL)
    for e in (1, 2):
        ax.axvline(e, color="#E5E5E5", lw=.6, zorder=0)
    ax.set_xlim(0, 3.02); ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Época"); ax.set_ylabel("Pérdida (entropía cruzada)")
    ax.yaxis.set_major_formatter(COMA)
    ax.grid(axis="y", color="#E5E5E5", lw=.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.savefig(FIG / "curvas_perdida.png")
    plt.close(fig)
    print("val media por punto:", np.round(vm, 3).tolist())
    print("train media:", np.round(np.mean(tr, 0), 3).tolist())
    print("x:", x)


def menciones_hospital():
    d = json.load(open(R / "evaluacion" / "causas_resultados.json"))
    return [(f["res"]["sentimiento"]["label"], m) for f in d if f["grupo"] == "hospital" for m in f["res"]["menciones"]]


def temas_polaridad():
    """Menciones por tema y polaridad en los 60 comentarios de hospital."""
    from collections import Counter, defaultdict
    T = defaultdict(Counter)
    for _, m in menciones_hospital():
        T[m["causa"]][m["polaridad"]] += 1
    temas = sorted(T, key=lambda t: (sum(T[t].values()), T[t]["NEG"]))   # de abajo hacia arriba
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    izq = np.zeros(len(temas))
    for c, nombre in zip(CL, ("Negativa", "Neutra", "Positiva")):
        v = np.array([T[t][c] for t in temas])
        ax.barh(range(len(temas)), v, left=izq, height=.68, color=SENT[c], edgecolor="white", linewidth=1, label=nombre)
        izq += v
    for i, t in enumerate(temas):
        ax.text(izq[i] + .15, i, str(int(izq[i])), va="center", fontsize=7.5, color="#333333")
    ax.set_yticks(range(len(temas)), [t.replace("_", " ") for t in temas], fontsize=7.5)
    ax.set_xlabel("Menciones")
    ax.set_xlim(0, izq.max() + 1)
    ax.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax.grid(axis="x", color="#E5E5E5", lw=.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", title="Polaridad", title_fontsize=7.5)
    fig.savefig(FIG / "temas_polaridad.png")
    plt.close(fig)
    print("temas:", {t: dict(T[t]) for t in reversed(temas)})


def sentimiento_vs_menciones():
    """Sentimiento general del comentario (clasificador) contra la polaridad de cada mención."""
    M = np.zeros((3, 3), int)
    for s, m in menciones_hospital():
        M[CL.index(s), CL.index(m["polaridad"])] += 1
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max() * 1.15)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > M.max() * .6 else "#222222")
    ax.set_xticks(range(3), CL); ax.set_yticks(range(3), CL)
    ax.set_xlabel("Polaridad de la mención")
    ax.set_ylabel("Sentimiento del comentario")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(FIG / "sentimiento_vs_menciones.png")
    plt.close(fig)
    print("sentimiento x mención:", M.tolist())


if __name__ == "__main__":
    genetico()
    matrices()
    f1_por_clase()
    curvas_perdida()
    temas_polaridad()
    sentimiento_vs_menciones()
    print("figuras en", FIG)
