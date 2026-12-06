"""Lógica de la app: análisis de un comentario y datos del tablero (sin nada de HTTP)."""
from __future__ import annotations

import threading
import time

import pandas as pd
import torch

from cxhu.temas import atribucion, clasificar, pipeline
from cxhu.temas.config import cfg
from cxhu.utils import ROOT

MAX_CARACTERES = 1000
_candado = threading.Lock()  # la GPU atiende un análisis por vez


def segmentos(texto: str, palabras: list[dict]) -> list[dict]:
    """Parte el texto original en trozos con (o sin) atribución. Las palabras que caen sobre el
    mismo trozo (p. ej., un emoji que el preprocesamiento expande) se suman."""
    rangos: list[list] = []
    for w in sorted(palabras, key=lambda w: (w["ini_orig"], w["fin_orig"])):
        s, e, a = w["ini_orig"], w["fin_orig"], w["atribucion"]
        if rangos and (s < rangos[-1][1] or s == e):
            rangos[-1][1] = max(rangos[-1][1], e)
            rangos[-1][2] += a
        else:
            rangos.append([s, e, a])
    out, pos = [], 0
    for s, e, a in rangos:
        if s > pos:
            out.append({"t": texto[pos:s], "a": None})
        out.append({"t": texto[s:e], "a": a})
        pos = e
    if pos < len(texto):
        out.append({"t": texto[pos:], "a": None})
    return out


@torch.no_grad()
def caidas_por_borrado(texto_pre: str, palabras: list[dict], pred: str, contra: str) -> list[float]:
    """Cuánto baja logit(pred) − logit(contra) al borrar cada palabra, de a una."""
    tok, model, labels = clasificar.load_sentiment_model()
    textos = [texto_pre] + [texto_pre[:w["ini_pre"]] + texto_pre[w["fin_pre"]:] for w in palabras]
    f = []
    for i in range(0, len(textos), 64):
        enc = tok(textos[i:i + 64], truncation=True, max_length=128, padding=True, return_tensors="pt").to(model.device)
        lo = model(**enc).logits.float()
        f += (lo[:, labels[pred]] - lo[:, labels[contra]]).tolist()
    return [f[0] - x for x in f[1:]]


def se_contradicen(ig: list[float], borrado: list[float]) -> bool:
    """La palabra más importante según un método no está a favor según el otro."""
    if len(ig) < 2:
        return False
    i, j = max(range(len(ig)), key=ig.__getitem__), max(range(len(ig)), key=borrado.__getitem__)
    return borrado[i] <= 0 or ig[j] <= 0


def explicar(texto: str, texto_pre: str, pred: str, p: dict[str, float]) -> dict:
    """IG de la clase predicha contra la opuesta; para NEU, contra la segunda más probable."""
    contra = {"NEG": "POS", "POS": "NEG"}.get(pred) or max(("NEG", "POS"), key=p.get)
    c, ex = cfg()["ig"], atribucion.explainer()
    for pasos in [c["n_steps"], *c["n_steps_reintentos"]]:
        enc, attr, delta, fx, fb = ex.explain(texto_pre, f"{pred}-{contra}", pasos)
        error = abs(delta) / max(abs(fx - fb), 1e-6)
        if error <= c["tolerancia_delta"]:
            break
    palabras = atribucion.words_from_tokens(enc, attr, texto_pre, texto)
    caidas = caidas_por_borrado(texto_pre, palabras, pred, contra)
    borrado = [{**w, "atribucion": c} for w, c in zip(palabras, caidas)]
    return {"contra": contra, "contradicen": se_contradicen([w["atribucion"] for w in palabras], caidas), "pasos": pasos, "error": error, "convergio": error <= c["tolerancia_delta"],
            "segmentos": {"ig": segmentos(texto, palabras), "borrado": segmentos(texto, borrado)}}


def analizar(texto: str) -> dict:
    t0 = time.perf_counter()
    with _candado:
        r = clasificar.classify([texto]).iloc[0]
        p = {k: float(r[f"p_{k.lower()}"]) for k in ("NEG", "NEU", "POS")}
        expl = explicar(texto, r["texto_pre"], r["pred"], p)
        largo, _ = pipeline.etiquetar([texto])
    temas = [{"nombre": f.nombre_tema, "fragmento": f.span} for f in largo.itertuples()]
    tok = clasificar.load_sentiment_model()[0]
    return {"texto": texto, "pred": r["pred"], "p": p, "incierto": p[r["pred"]] < cfg()["umbral_confianza"],
            "umbral": cfg()["umbral_confianza"], "explicacion": expl, "temas": temas or [{"nombre": "Sin tema", "fragmento": texto}],
            "truncado": len(tok(r["texto_pre"])["input_ids"]) > 128, "ms": round((time.perf_counter() - t0) * 1000)}


def comentarios() -> dict:
    """Los comentarios ya procesados por el pipeline (results/etapa2)."""
    res = ROOT / cfg()["rutas"]["resultados"]
    largo = pd.read_parquet(res / "comentario_temas.parquet")
    ancho = pd.read_parquet(res / "comentarios.parquet")
    cl = pd.read_parquet(ROOT / cfg()["rutas"]["datos"] / "clasificados.parquet").set_index("id")
    temas = {k: [{"nombre": f.nombre_tema, "fragmento": f.span} for f in g.itertuples()]
             for k, g in largo.groupby("id_comentario")}
    filas = []
    for f in ancho.itertuples():
        c = cl.loc[f.id]
        if c["texto"] != f.texto:  # intermedios y entregables de corridas distintas
            raise RuntimeError("data/etapa2 y results/etapa2 no coinciden: volver a correr scripts/etapa2/pipeline.py")
        filas.append({"id": f.id, "texto": f.texto, "pred": f.polaridad, "p": (p := float(c[f"p_{f.polaridad.lower()}"])),
                      "incierto": p < cfg()["umbral_confianza"],
                      "temas": temas.get(f.id, [{"nombre": "Sin tema", "fragmento": f.texto}])})
    return {"comentarios": filas, "sintetico": "sinteticos" in cfg()["entrada"]["comentarios"]}
