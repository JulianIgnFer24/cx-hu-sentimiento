"""`etiquetar(textos)`: aplica todo el pipeline a comentarios NUEVOS, sin reentrenar.

clasificar (BERT) -> grupos -> IG (NEG/POS confiables) -> spans -> embeddings (con la misma
proyección de polaridad) -> topic_model.transform (modelo guardado) -> tablas.

Ejemplo:
    from cxhu.temas.pipeline import etiquetar
    largo, ancho = etiquetar(["Esperé 3 horas en la guardia", "La enfermera un amor"])
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import atribucion, clasificar, embeddings, grupos, modelo_temas, spans, tabla
from .config import cfg


@lru_cache(maxsize=1)
def _topic_model():
    return modelo_temas.load()


def etiquetar(textos: list[str], ids: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = ids or [f"n{i:05d}" for i in range(len(textos))]
    df = pd.DataFrame({"id": ids, "texto": textos})
    cl = grupos.assign(clasificar.run(df))
    attrs, _ = atribucion.run(cl)
    sp = spans.run(cl, attrs)
    sp["tema"] = pd.NA
    ng = sp[~sp["generico"]]
    if len(ng):
        emb = embeddings.encode(ng["span"].tolist())
        if cfg()["embeddings"]["quitar_polaridad"]:
            emb = embeddings.remove_polarity(emb, np.load(embeddings.basis_file()))
        sp.loc[ng.index, "tema"] = modelo_temas.assign(_topic_model(), ng["span"].tolist(), emb)
    labeled = tabla.label_spans(sp, tabla.topic_names())
    return tabla.build(cl, labeled)
