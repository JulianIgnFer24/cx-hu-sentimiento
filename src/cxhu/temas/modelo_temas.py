"""Paso 6 · Un solo modelo de temas (BERTopic) para todas las polaridades.

La polaridad del span NO entra al clustering: se guarda como atributo y se usa después
(topics_per_class), así "Atención" es el mismo tema en un elogio y en una crítica.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import cfg, path, stopwords
from .embeddings import encoder

SIN_TEMA = -1


def build():
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    c = cfg()["bertopic"]
    return BERTopic(
        embedding_model=encoder(),
        umap_model=UMAP(**c["umap"]),
        hdbscan_model=HDBSCAN(min_cluster_size=c["hdbscan"]["min_cluster_size"],
                              min_samples=c["hdbscan"]["min_samples"], metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words=sorted(stopwords()), ngram_range=tuple(c["ngram_range"]),
                                         strip_accents="unicode"),
        calculate_probabilities=False,
        verbose=False,
    )


def outlier_threshold(topics: list[int], embeddings: np.ndarray) -> float:
    """Percentil (config) de la similitud coseno de cada miembro con el centroide de su tema."""
    t = np.asarray(topics)
    sims = []
    for k in set(t) - {SIN_TEMA}:
        c = embeddings[t == k].mean(0)
        sims.append(embeddings[t == k] @ (c / np.linalg.norm(c)))
    return float(np.percentile(np.concatenate(sims), cfg()["bertopic"]["outliers"]["percentil_umbral"]))


def reduce_outliers(model, docs: list[str], topics: list[int], embeddings: np.ndarray,
                    threshold: float) -> list[int]:
    """Reasigna los outliers (−1) al tema más similar si la similitud supera el umbral."""
    if SIN_TEMA not in topics:
        return topics
    return list(model.reduce_outliers(docs, topics, strategy=cfg()["bertopic"]["outliers"]["estrategia"],
                                      embeddings=embeddings, threshold=threshold))


def fit(spans: pd.DataFrame, embeddings: np.ndarray):
    """Entrena con los spans no genéricos. Devuelve (modelo, temas_iniciales, temas_finales)."""
    docs = spans["span"].tolist()
    model = build()
    topics, _ = model.fit_transform(docs, embeddings)
    model.umbral_outliers_ = outlier_threshold(list(topics), embeddings)  # se guarda con el modelo
    final = reduce_outliers(model, docs, list(topics), embeddings, model.umbral_outliers_)
    if final != list(topics):
        model.update_topics(docs, topics=final, vectorizer_model=model.vectorizer_model)
    if cfg()["bertopic"].get("fusiones"):
        model.merge_topics(docs, cfg()["bertopic"]["fusiones"])
        final = list(model.topics_)
    return model, list(topics), list(final)


def save(model) -> None:
    out = path("bertopic") / "modelo.pkl"
    model.save(out, serialization="pickle", save_embedding_model=False)


def load():
    from bertopic import BERTopic

    return BERTopic.load(path("bertopic") / "modelo.pkl", embedding_model=encoder())


def assign(model, docs: list[str], embeddings: np.ndarray) -> list[int]:
    """Temas para spans nuevos (sin reentrenar) + mismo tratamiento de outliers."""
    topics, _ = model.transform(docs, embeddings)
    return reduce_outliers(model, docs, list(topics), embeddings, model.umbral_outliers_)
