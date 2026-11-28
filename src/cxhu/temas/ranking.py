"""Entregable 3 · Ranking de palabras con más atribución (NEG y POS confiables).

Palabras lematizadas (simplemma), sin stopwords ni tokens de marcador (@usuario, url, emoji),
con frecuencia >= frecuencia_minima. score = atribución media × log(1 + frecuencia).
"""
from __future__ import annotations

import math
import re

import pandas as pd
import simplemma

from .config import cfg, stopwords, strip_accents

_ALPHA = re.compile(r"^[a-záéíóúñü]+$")


def lemma(word: str) -> str | None:
    w = re.sub(r"[^\wáéíóúñü@]", "", word.lower())
    if not _ALPHA.match(w):
        return None
    lem = strip_accents(simplemma.lemmatize(w, lang="es").lower())
    return None if lem in stopwords() or strip_accents(w) in stopwords() else lem


def build(atribuciones: pd.DataFrame, target: str) -> pd.DataFrame:
    a = atribuciones[atribuciones["target"] == target].copy()
    a["lema"] = a["palabra"].map(lemma)
    a = a.dropna(subset=["lema"])
    g = a.groupby("lema")["atribucion"].agg(atribucion_media="mean", frecuencia="count").reset_index()
    g = g[g["frecuencia"] >= cfg()["ranking"]["frecuencia_minima"]]
    g["score"] = g["atribucion_media"] * g["frecuencia"].map(lambda f: math.log1p(f))
    return g.sort_values("score", ascending=False).rename(columns={"lema": "palabra"}).reset_index(drop=True)
