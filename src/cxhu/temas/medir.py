"""Paso 7 · Medir los temas de los dos lados (sobre comentarios únicos).

pct_neg = comentarios NEG con el tema / total de comentarios NEG (ídem pct_pos, pct_neu).
balance = NEG / (NEG + POS) entre los comentarios del tema: 1 = solo críticas, 0 = solo elogios.
Un comentario puede contar en varios temas: los % no suman 100.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import cfg  # noqa: E402


def topic_table(largo: pd.DataFrame, clasificados: pd.DataFrame, keywords: dict[str, str]) -> pd.DataFrame:
    c = cfg()
    totals = clasificados["polaridad"].value_counts()
    pares = largo.drop_duplicates(["id_comentario", "tema"])
    rows = []
    for (tema, nombre), g in pares.groupby(["tema", "nombre_tema"]):
        n = g["polaridad"].value_counts()
        neg, pos, neu = int(n.get("NEG", 0)), int(n.get("POS", 0)), int(n.get("NEU", 0))
        balance = neg / (neg + pos) if neg + pos else float("nan")
        lectura = ("sin opiniones" if neg + pos == 0 else "problema" if balance >= c["balance_problema"]
                   else "fortaleza" if balance <= c["balance_fortaleza"] else "opinión dividida")
        row = {"tema": tema, "nombre": nombre, "palabras_clave": keywords.get(tema, ""),
               "n_comentarios": len(g), "n_comentarios_pos": pos, "n_comentarios_neg": neg,
               "n_comentarios_neu": neu,
               "pct_pos": pos / totals.get("POS", 1), "pct_neg": neg / totals.get("NEG", 1),
               "pct_neu": neu / totals.get("NEU", 1), "balance": balance, "lectura": lectura}
        sp = largo[largo["tema"] == tema]
        for pol in ("POS", "NEG", "NEU"):
            ex = sp[sp["polaridad"] == pol]["span"].head(c["ejemplos_por_polaridad"]).tolist()
            row[f"ejemplos_{pol.lower()}"] = " || ".join(ex)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_comentarios", ascending=False).reset_index(drop=True)


def bar_chart(temas: pd.DataFrame, out_file) -> None:
    t = temas.sort_values("n_comentarios")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.5))
    y = range(len(t))
    h = 0.27
    ax.barh([i + h for i in y], 100 * t["pct_neg"], h, label="Negativos", color="#C0392B")
    ax.barh(list(y), 100 * t["pct_neu"], h, label="Neutros", color="#95A5A6")
    ax.barh([i - h for i in y], 100 * t["pct_pos"], h, label="Positivos", color="#27AE60")
    ax.set_yticks(list(y), t["nombre"])
    ax.set_xlabel("% de los comentarios de cada polaridad que mencionan el tema")
    ax.set_title("Temas por polaridad (un comentario puede tener varios temas)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
