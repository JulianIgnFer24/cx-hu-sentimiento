"""Descarga RoBERTuito (base, uncased) y el dataset de sentimiento de Cardiff NLP (solo español).

Uso:
    uv run python scripts/etapa1/download.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "pysentimiento/robertuito-base-uncased"
DATASET_REPO = "cardiffnlp/tweet_sentiment_multilingual"
# La rama main usa un script de carga (obsoleto en `datasets` >= 4); los Parquet
# convertidos por Hugging Face están en refs/convert/parquet.
DATASET_REVISION = "refs/convert/parquet"
LABELS = {0: "negativo", 1: "neutro", 2: "positivo"}


def download_model() -> Path:
    dest = ROOT / "models" / "robertuito-base-uncased"
    snapshot_download(
        MODEL_REPO,
        local_dir=dest,
        allow_patterns=["*.json", "model.safetensors", "tokenizer*"],
    )
    return dest


def download_dataset() -> Path:
    cache = ROOT / "data" / "_hf_snapshot"
    snapshot_download(
        DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        allow_patterns=["spanish/*"],
        local_dir=cache,
    )
    dest = ROOT / "data" / "raw" / "cardiff_es"
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        shutil.copy(cache / "spanish" / split / "0000.parquet", dest / f"{split}.parquet")
    shutil.rmtree(cache)
    return dest


def main() -> None:
    model_dir = download_model()
    size_mb = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()) / 1e6
    print(f"Modelo: {model_dir.relative_to(ROOT)} ({size_mb:.0f} MB)")

    data_dir = download_dataset()
    print(f"Dataset: {data_dir.relative_to(ROOT)}")
    for split in ("train", "validation", "test"):
        df = pd.read_parquet(data_dir / f"{split}.parquet")
        counts = df["label"].map(LABELS).value_counts().reindex(LABELS.values()).to_dict()
        print(f"  {split:<10} {len(df):>5} filas  {counts}")


if __name__ == "__main__":
    main()
