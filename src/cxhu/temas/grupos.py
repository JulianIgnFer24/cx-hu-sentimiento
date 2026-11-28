"""Paso 2 · Separar en grupos de tratamiento (ningún comentario se descarta)."""
from __future__ import annotations

import pandas as pd

from .config import cfg


def assign(df: pd.DataFrame) -> pd.DataFrame:
    th = cfg()["umbral_confianza"]
    df = df.copy()
    neg_conf = (df["pred"] == "NEG") & (df["p_neg"] >= th)
    pos_conf = (df["pred"] == "POS") & (df["p_pos"] >= th)
    df["grupo"] = "incierto"
    df.loc[neg_conf, "grupo"] = "NEG_confiable"
    df.loc[pos_conf, "grupo"] = "POS_confiable"
    df.loc[df["pred"] == "NEU", "grupo"] = "NEU"
    df["polaridad"] = df["pred"]
    df["incierto"] = df["grupo"] == "incierto"
    return df


def summary(df: pd.DataFrame) -> dict:
    return {"total": len(df), "por_grupo": df["grupo"].value_counts().to_dict(),
            "por_prediccion": df["pred"].value_counts().to_dict(),
            "umbral_confianza": cfg()["umbral_confianza"]}
