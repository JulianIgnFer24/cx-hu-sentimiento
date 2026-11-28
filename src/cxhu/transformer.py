"""Fine-tuning de RoBERTuito para clasificación de sentimiento en 3 clases.

La función central es `train_and_eval(hparams, seed)`: recibe un diccionario de
hiperparámetros (un genoma del algoritmo genético), entrena y devuelve las métricas
sobre validation de la mejor época. El algoritmo genético la usa como función de fitness.
"""
from __future__ import annotations

import copy
import tempfile
import time

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers import logging as hf_logging
from transformers.trainer_callback import PrinterCallback

from . import metrics
from .data import LABELS, MODEL_DIR, get_encoded, get_tokenizer
from .utils import free_gpu, set_seed

hf_logging.set_verbosity_error()

# Parámetros fijos (no los busca el algoritmo genético). Ver documents/etapa1_sentimiento/04_entrenamiento.md
FIXED = {
    "max_length": 128,          # límite del modelo: max_position_embeddings = 130
    "eval_batch_size": 64,
    "lr_scheduler_type": "linear",
    "optim": "adamw_torch_fused",
    "max_grad_norm": 1.0,
    "bf16": True,               # precisión mixta (la RTX 5060 Ti soporta bfloat16)
    "early_stopping_patience": 2,
}


class BestEpochCallback(TrainerCallback):
    """Guarda en memoria los pesos de la mejor época (por F1 macro en validation) y
    corta el entrenamiento tras `patience` épocas sin mejora. Evita escribir
    checkpoints de 435 MB a disco en cada evaluación del algoritmo genético."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best_f1 = -1.0
        self.best_epoch = 0
        self.best_state: dict | None = None
        self.bad_epochs = 0
        self.history: list[dict] = []

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        f1 = metrics["eval_f1_macro"]
        epoch = round(state.epoch or 0)
        self.history.append({"epoch": epoch, "f1_macro": f1, "loss": metrics.get("eval_loss")})
        if f1 > self.best_f1:
            self.best_f1, self.best_epoch, self.bad_epochs = f1, epoch, 0
            self.best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                control.should_training_stop = True


def build_model(hparams: dict):
    config = AutoConfig.from_pretrained(
        MODEL_DIR,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
        hidden_dropout_prob=hparams["dropout"],
        classifier_dropout=hparams["dropout"],
    )
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, config=config)
    k = int(hparams["freeze_layers"])
    if k > 0:  # congela embeddings y las k capas inferiores del encoder
        for p in model.roberta.embeddings.parameters():
            p.requires_grad = False
        for layer in model.roberta.encoder.layer[:k]:
            for p in layer.parameters():
                p.requires_grad = False
    return model


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    m = metrics.compute(labels, np.argmax(logits, axis=-1))
    return {"f1_macro": m["f1_macro"], "accuracy": m["accuracy"]}


def train_and_eval(
    hparams: dict,
    seed: int = 42,
    max_epochs: int | None = None,
    eval_splits: tuple[str, ...] = ("validation",),
    save_dir: str | None = None,
) -> dict:
    """Entrena con `hparams` y devuelve métricas de la mejor época sobre `eval_splits`.

    hparams: learning_rate, batch_size, num_epochs, warmup_ratio, weight_decay,
             dropout, label_smoothing, freeze_layers.
    max_epochs: tope opcional de épocas (para pruebas rápidas).
    """
    t0 = time.time()
    set_seed(seed)
    epochs = int(hparams["num_epochs"]) if max_epochs is None else min(int(hparams["num_epochs"]), max_epochs)
    train_ds = get_encoded("train", FIXED["max_length"])
    val_ds = get_encoded("validation", FIXED["max_length"])
    model = build_model(hparams)
    callback = BestEpochCallback(FIXED["early_stopping_patience"])

    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(
            output_dir=tmp,
            learning_rate=float(hparams["learning_rate"]),
            per_device_train_batch_size=int(hparams["batch_size"]),
            per_device_eval_batch_size=FIXED["eval_batch_size"],
            num_train_epochs=epochs,
            warmup_steps=float(hparams["warmup_ratio"]),  # float en [0,1) = proporción de pasos
            weight_decay=float(hparams["weight_decay"]),
            label_smoothing_factor=float(hparams["label_smoothing"]),
            lr_scheduler_type=FIXED["lr_scheduler_type"],
            optim=FIXED["optim"],
            max_grad_norm=FIXED["max_grad_norm"],
            bf16=FIXED["bf16"],
            eval_strategy="epoch",
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            disable_tqdm=True,
            seed=seed,
            data_seed=seed,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorWithPadding(get_tokenizer()),
            compute_metrics=_compute_metrics,
            callbacks=[callback],
        )
        trainer.remove_callback(PrinterCallback)  # silencia los logs por época
        trainer.train()
        model.load_state_dict(callback.best_state)

        results = {}
        for split in eval_splits:
            pred = trainer.predict(get_encoded(split, FIXED["max_length"]))
            results[split] = metrics.compute(pred.label_ids, np.argmax(pred.predictions, axis=-1))

        if save_dir:
            model.save_pretrained(save_dir)
            get_tokenizer().save_pretrained(save_dir)

    out = {
        "seed": seed,
        "best_epoch": callback.best_epoch,
        "epochs_run": len(callback.history),
        "history": callback.history,
        "metrics": results,
        "seconds": round(time.time() - t0, 1),
    }
    del trainer, model, callback
    free_gpu()
    return out


def fitness(hparams: dict, seed: int = 42, max_epochs: int | None = None) -> tuple[float, dict]:
    """Función de fitness del algoritmo genético: F1 macro en validation."""
    out = train_and_eval(hparams, seed=seed, max_epochs=max_epochs)
    return out["metrics"]["validation"]["f1_macro"], out
