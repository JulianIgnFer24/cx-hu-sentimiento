"""Figuras de la búsqueda genética: evolución del fitness por generación, diversidad y
fitness de cada evaluación.

Uso:
    uv run python scripts/etapa1/plot_ga.py --exp robertuito_ga
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from cxhu.utils import ROOT  # noqa: E402


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="robertuito_ga")
    args = ap.parse_args()
    d = ROOT / "results" / "etapa1" / "ga" / args.exp
    gens = read_jsonl(d / "generations.jsonl")
    hist = read_jsonl(d / "history.jsonl")
    figs = d / "figs"
    figs.mkdir(exist_ok=True)

    g = [r["generation"] for r in gens]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(g, [r["best"] for r in gens], "o-", label="mejor")
    ax.plot(g, [r["mean"] for r in gens], "s--", label="media")
    ax.plot(g, [r["worst"] for r in gens], "v:", label="peor")
    ax.set(xlabel="Generación", ylabel="F1 macro (validation)", title="Evolución del fitness")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "fitness_por_generacion.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(g, [r["diversity"] for r in gens], "o-", color="tab:purple")
    ax.set(xlabel="Generación", ylabel="Diversidad (desvío medio normalizado)", title="Diversidad de la población")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "diversidad.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    fits = [r["fitness"] for r in hist]
    best_so_far = [max(fits[: i + 1]) for i in range(len(fits))]
    ax.scatter(range(1, len(fits) + 1), fits, s=14, alpha=0.6, label="evaluación")
    ax.plot(range(1, len(fits) + 1), best_so_far, color="tab:red", label="mejor hasta el momento")
    ax.set(xlabel="Evaluación", ylabel="F1 macro (validation)", title="Fitness de cada evaluación")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "fitness_por_evaluacion.png", dpi=150)
    print(f"Figuras en {figs.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
