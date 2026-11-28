"""Paso 5 · Embeddings de los spans no genéricos.

Además del embedding (normalizado), se quita la componente de POLARIDAD: las frases cargan
mucho sentimiento y, sin esta corrección, los clusters se separaban por elogio/crítica en
lugar de por tema (ver documents/etapa2_temas/05_temas.md). Se proyecta cada embedding sobre
el complemento ortogonal del subespacio generado por
    d1 = media(POS) − media(NEG)        d2 = media(NEU) − (media(POS) + media(NEG)) / 2
calculado sobre los spans de entrenamiento con la polaridad PREDICHA por el modelo de
sentimiento (no la de referencia). Las direcciones se guardan junto al modelo de temas y se
aplican igual a los comentarios nuevos.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from .config import cfg, path


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(cfg()["embeddings"]["modelo"],
                               device="cuda" if torch.cuda.is_available() else "cpu")


def encode(spans: list[str]) -> np.ndarray:
    c = cfg()["embeddings"]
    texts = [c.get("prefijo", "") + s for s in spans]
    return encoder().encode(texts, batch_size=c["batch_size"], normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)


def polarity_basis(emb: np.ndarray, polaridad: np.ndarray) -> np.ndarray:
    """Base ortonormal (d x 2) del subespacio de polaridad."""
    mu = {c: emb[polaridad == c].mean(0) for c in ("NEG", "NEU", "POS")}
    d1 = mu["POS"] - mu["NEG"]
    d2 = mu["NEU"] - (mu["POS"] + mu["NEG"]) / 2
    q, _ = np.linalg.qr(np.stack([d1, d2], axis=1))
    return q


def remove_polarity(emb: np.ndarray, basis: np.ndarray) -> np.ndarray:
    out = emb - (emb @ basis) @ basis.T
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def basis_file():
    return path("bertopic") / "base_polaridad.npy"
