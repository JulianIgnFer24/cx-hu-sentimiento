"""Métricas de evaluación. Principal: F1 macro."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

NEG = 0


def compute(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_negativo": float(recall_score(y_true, y_pred, labels=[NEG], average="macro")),
        "f1_por_clase": [float(x) for x in f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])],
        "matriz_confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }
