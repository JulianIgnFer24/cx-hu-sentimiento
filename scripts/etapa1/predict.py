"""Clasifica textos con un modelo ajustado (aplica el mismo preprocesamiento del entrenamiento).

Uso:
    uv run python scripts/etapa1/predict.py --model models/final/robertuito_ga "texto 1" "texto 2"
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cxhu.data import LABELS, preprocess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="carpeta del modelo ajustado")
    ap.add_argument("texts", nargs="+")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    enc = tok([preprocess(t) for t in args.texts], truncation=True, max_length=128,
              padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu()
    for text, p in zip(args.texts, probs):
        pred = LABELS[int(p.argmax())]
        detail = "  ".join(f"{l} {v:.0%}" for l, v in zip(LABELS, p.tolist()))
        print(f"{pred.upper():<9} | {detail} | {text}")


if __name__ == "__main__":
    main()
