"""Carga del dataset Cardiff NLP (español), preprocesamiento con pysentimiento y tokenización."""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
import torch
from pysentimiento.preprocessing import preprocess_tweet
from transformers import AutoTokenizer

from .utils import ROOT

LABELS = ["negativo", "neutro", "positivo"]  # índice = etiqueta del dataset
DATA_DIR = ROOT / "data" / "raw" / "cardiff_es"
MODEL_DIR = ROOT / "models" / "robertuito-base-uncased"


_BARE_URL = re.compile(r"\bhttps?\b(?!:)")


def preprocess(text: str) -> str:
    """Preprocesamiento obligatorio de RoBERTuito (usuarios, URLs, emojis, hashtags, risas).

    Paso previo propio: en el dataset las URLs ya vienen anonimizadas como la palabra
    suelta "http" (sin "://"), que pysentimiento no reconoce. Se reemplaza por "url",
    el mismo token que produce preprocess_tweet y que RoBERTuito vio en su preentrenamiento.
    """
    return preprocess_tweet(_BARE_URL.sub("url", text), lang="es")


def load_split(split: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / f"{split}.parquet")
    df["text_pre"] = df["text"].map(preprocess)
    return df


@lru_cache(maxsize=1)
def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_DIR)


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict, labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = self.labels[i]
        return item


@lru_cache(maxsize=4)
def get_encoded(split: str, max_length: int = 128) -> EncodedDataset:
    """Tokeniza una sola vez por split; el padding es dinámico en el collator."""
    df = load_split(split)
    enc = get_tokenizer()(df["text_pre"].tolist(), truncation=True, max_length=max_length)
    return EncodedDataset(dict(enc), df["label"].tolist())
