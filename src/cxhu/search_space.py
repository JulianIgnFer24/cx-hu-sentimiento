"""Espacio de búsqueda (genoma) de RoBERTuito, leído de configs/robertuito.yaml."""
from __future__ import annotations

from .ga import GAConfig, SearchSpace
from .utils import load_config


def robertuito_space(cfg: dict | None = None) -> SearchSpace:
    cfg = cfg or load_config()
    return SearchSpace.from_config(cfg["search_space"])


def ga_config(cfg: dict | None = None) -> GAConfig:
    cfg = cfg or load_config()
    return GAConfig(**cfg["ga"])
