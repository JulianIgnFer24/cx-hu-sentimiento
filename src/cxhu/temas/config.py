"""Configuración, rutas y utilidades compartidas de la etapa 2."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

from ..utils import ROOT

CODES = {"negativo": "NEG", "neutro": "NEU", "positivo": "POS"}  # id2label del modelo -> código


@lru_cache(maxsize=1)
def cfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "temas.yaml").read_text(encoding="utf-8"))


def path(key: str) -> Path:
    p = ROOT / cfg()["rutas"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


@lru_cache(maxsize=1)
def stopwords() -> frozenset[str]:
    """Stopwords en español de NLTK (sin tildes) + palabras propias del dominio digital."""
    import nltk

    nltk_dir = ROOT / "data" / "nltk_data"
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    try:
        words = nltk.corpus.stopwords.words("spanish")
    except LookupError:
        nltk.download("stopwords", download_dir=str(nltk_dir), quiet=True)
        words = nltk.corpus.stopwords.words("spanish")
    extra = {"q", "x", "xq", "pq", "re", "super", "bastante", "tan", "toda", "todo", "todos", "usuario",
             "url", "hashtag", "emoji", "si", "asi", "ahi", "aca", "alla", "ser", "hace", "hacer", "ver"}
    return frozenset(strip_accents(w) for w in words) | extra


@lru_cache(maxsize=1)
def sentiment_words() -> frozenset[str]:
    f = ROOT / cfg()["spans"]["palabras_sentimiento"]
    lines = [l.strip() for l in f.read_text(encoding="utf-8").splitlines()]
    return frozenset(strip_accents(l.lower()) for l in lines if l and not l.startswith("#"))


WORD_RE = re.compile(r"[a-záéíóúñü0-9]+(?:/[0-9]+)?%?", re.IGNORECASE)


def content_words(text: str) -> list[str]:
    """Palabras de contenido: minúsculas, sin tildes, sin stopwords."""
    sw = stopwords()
    words = (strip_accents(w.lower()) for w in WORD_RE.findall(text))
    return [w for w in words if w not in sw]
