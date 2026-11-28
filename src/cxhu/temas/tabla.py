"""Paso 8 · Tablas comentario–tema (largo y ancho) para filtrar por tema y polaridad.

También resuelve los temas especiales:
  - spans genéricos -> "Elogio genérico" / "Queja genérica" / "Comentario genérico", solo si el
    comentario no tiene ningún span con tema (si lo tiene, el genérico no agrega información);
  - outliers que siguen en −1 tras reduce_outliers -> "Sin tema".
"""
from __future__ import annotations

import pandas as pd
import yaml

from ..utils import ROOT
from .config import cfg

GENERICO = {"POS": "Elogio genérico", "NEG": "Queja genérica", "NEU": "Comentario genérico"}
SIN_TEMA = "Sin tema"


def topic_names() -> dict[int, str]:
    data = yaml.safe_load((ROOT / cfg()["nombres_temas"]).read_text(encoding="utf-8")) or {}
    return {int(k): v["nombre"] for k, v in (data.get("temas") or {}).items()}


def label_spans(spans: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    """Agrega a cada span su `tema` (id como texto) y `nombre_tema`."""
    sp = spans.copy()
    has_topic = sp.groupby("id_comentario")["generico"].transform(lambda g: (~g).any())
    sp = sp[~(sp["generico"] & has_topic)].copy()  # genéricos de comentarios que ya tienen tema
    tema, nombre = [], []
    for _, r in sp.iterrows():
        if r["generico"]:
            tema.append(f"G_{r['polaridad']}")
            nombre.append(GENERICO[r["polaridad"]])
        elif pd.isna(r["tema"]) or int(r["tema"]) == -1:
            tema.append("-1")
            nombre.append(SIN_TEMA)
        else:
            t = int(r["tema"])
            tema.append(str(t))
            nombre.append(names.get(t, f"Tema {t}"))
    sp["tema"], sp["nombre_tema"] = tema, nombre
    return sp


def build(clasificados: pd.DataFrame, spans_labeled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (largo: una fila por par comentario–tema, ancho: una fila por comentario)."""
    base = clasificados.set_index("id")[["texto", "polaridad", "incierto"]]
    agg = (spans_labeled.groupby(["id_comentario", "tema", "nombre_tema"], sort=False)
           .agg(span=("span", " | ".join), score=("score", "max")).reset_index())
    largo = agg.join(base, on="id_comentario")[
        ["id_comentario", "texto", "polaridad", "incierto", "tema", "nombre_tema", "span", "score"]]
    temas = largo.groupby("id_comentario")["nombre_tema"].apply(list)
    ancho = base.reset_index().rename(columns={"index": "id"})
    ancho["temas"] = ancho["id"].map(temas).apply(lambda x: x if isinstance(x, list) else [SIN_TEMA])
    return largo, ancho[["id", "texto", "polaridad", "incierto", "temas"]]


def filtrar(largo: pd.DataFrame, temas: list[str] | str | None = None, polaridad: str | None = None,
            todos: bool = True) -> pd.DataFrame:
    """Filtros de uso diario sobre la tabla larga.
    filtrar(largo, "Turnos") · filtrar(largo, "Enfermería", polaridad="NEG")
    filtrar(largo, ["Tiempos de espera", "Atención médica"])  # comentarios con AMBOS temas
    """
    df = largo
    if polaridad:
        df = df[df["polaridad"] == polaridad]
    if temas:
        temas = [temas] if isinstance(temas, str) else temas
        por_com = df.groupby("id_comentario")["nombre_tema"].apply(set)
        ok = por_com[por_com.apply(lambda s: set(temas) <= s if todos else bool(set(temas) & s))].index
        df = df[df["id_comentario"].isin(ok) & df["nombre_tema"].isin(temas)]
    return df
