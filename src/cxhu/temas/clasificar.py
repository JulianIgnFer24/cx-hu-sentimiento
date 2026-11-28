"""Paso 1 · Clasificar los comentarios y guardar probabilidades y logits."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..data import preprocess
from ..utils import ROOT
from .config import CODES, cfg


@lru_cache(maxsize=1)
def load_sentiment_model():
    """Carga el modelo y verifica tokenizer fast, etiquetas y arquitectura (RoBERTa)."""
    path = ROOT / cfg()["entrada"]["modelo_sentimiento"]
    tok = AutoTokenizer.from_pretrained(path)
    assert tok.is_fast, "Se necesita un tokenizer fast (word_ids y offset_mapping)"
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    assert hasattr(model, "roberta"), "Arquitectura esperada: RoBERTa (model.roberta)"
    labels = {CODES[l]: int(i) for i, l in model.config.id2label.items()}  # {"NEG": 0, "NEU": 1, "POS": 2}
    assert set(labels) == {"NEG", "NEU", "POS"}, model.config.id2label
    return tok, model, labels


@torch.no_grad()
def classify(texts: list[str], batch_size: int = 64) -> pd.DataFrame:
    tok, model, labels = load_sentiment_model()
    pre = [preprocess(t) for t in texts]
    logits = []
    for i in range(0, len(pre), batch_size):
        enc = tok(pre[i:i + batch_size], truncation=True, max_length=128, padding=True,
                  return_tensors="pt").to(model.device)
        logits.append(model(**enc).logits.float().cpu())
    logits = torch.cat(logits)
    probs = torch.softmax(logits, dim=-1)
    out = pd.DataFrame({"texto_pre": pre})
    inv = {v: k for k, v in labels.items()}
    out["pred"] = [inv[int(i)] for i in probs.argmax(-1)]
    for code, idx in labels.items():
        out[f"p_{code.lower()}"] = probs[:, idx].numpy()
    for code, idx in labels.items():
        out[f"logit_{code.lower()}"] = logits[:, idx].numpy()
    return out


def run(df: pd.DataFrame) -> pd.DataFrame:
    """df con columnas id, texto -> + texto_pre, pred, p_*, logit_*."""
    res = classify(df["texto"].tolist())
    return pd.concat([df[["id", "texto"]].reset_index(drop=True), res], axis=1)
