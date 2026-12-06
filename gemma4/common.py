"""Piezas comunes de Gemma 4 E4B para sentimiento (opción B: generativo con etiqueta de un token).

- Se carga SOLO el modelo de lenguaje (Gemma4ForCausalLM) en 4 bits NF4. El checkpoint es
  multimodal: sus claves dicen `model.language_model.*`, así que se renombran a `model.*`
  y las torres de visión y audio quedan sin cargar.
- La respuesta del modelo es una etiqueta de un solo token (Negative / Neutral / Positive)
  seguida de `<turn|>`. Para clasificar no se genera: un solo forward y se leen los logits
  del siguiente token restringidos a los 3 ids de etiqueta (orden 0=NEG, 1=NEU, 2=POS,
  el mismo que Cardiff y que el modelo BERT del repo).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma4ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "gemma-4-e4b-it"
DATA_DIR = ROOT / "data" / "raw" / "cardiff_es"

ID2LABEL = {0: "NEG", 1: "NEU", 2: "POS"}
LABEL_WORDS = ["Negative", "Neutral", "Positive"]  # un token cada una (verificado en label_ids)
SYSTEM = "Clasificá el sentimiento del texto. Respondé solo con una palabra: Positive, Negative o Neutral."
END_OF_TURN = "<turn|>"
MAX_LENGTH = 128  # tweets: p99 = 41 tokens, máx. 55; con la instrucción quedan < 100


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = "right"
    return tok


def label_ids(tok) -> list[int]:
    ids = [tok.encode(w, add_special_tokens=False) for w in LABEL_WORDS]
    assert all(len(i) == 1 for i in ids), f"Alguna etiqueta no es un solo token: {ids}"
    ids = [i[0] for i in ids]
    assert len(set(ids)) == 3, ids
    return ids


def load_base_model():
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = Gemma4ForCausalLM.from_pretrained(
        MODEL_DIR, quantization_config=quant, dtype=torch.bfloat16, device_map="cuda",
        key_mapping={r"^model\.language_model\.": "model."},
    )
    model.config.use_cache = False
    return model


def prompt_text(tok, text: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_split(split: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / f"{split}.parquet")


def encode_prompts(tok, texts: list[str]) -> list[list[int]]:
    out = tok([prompt_text(tok, t) for t in texts], add_special_tokens=False,
              truncation=True, max_length=MAX_LENGTH - 2)["input_ids"]
    return out


def pad_batch(seqs: list[list[int]], pad_id: int, device="cuda"):
    """Padding a la derecha; devuelve ids, máscara y la posición del último token real."""
    w = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), w), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
    last = att.sum(1) - 1
    return ids.to(device), att.to(device), last.to(device)


def lm_of(model):
    """El Gemma4ForCausalLM debajo del envoltorio de PEFT (los LoRA quedan inyectados en él)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def logits_at(model, input_ids, attention_mask, positions, vocab_ids=None):
    """Logits (con softcapping) en `positions` [B, k] del lote; opcionalmente solo de `vocab_ids`."""
    lm = lm_of(model)
    h = lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    h = h.gather(1, positions.unsqueeze(-1).expand(-1, -1, h.size(-1)))
    w = lm.lm_head.weight if vocab_ids is None else lm.lm_head.weight[vocab_ids]
    logits = (h @ w.T).float()
    cap = lm.config.final_logit_softcapping
    return torch.tanh(logits / cap) * cap if cap else logits


@torch.no_grad()
def class_logits(model, tok, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """[N, 3] logits de Negative/Neutral/Positive en la primera posición de la respuesta."""
    model.eval()
    lid = torch.tensor(label_ids(tok), device="cuda")
    enc = encode_prompts(tok, texts)
    order = np.argsort([len(e) for e in enc])
    out = np.zeros((len(texts), 3), dtype=np.float32)
    for k in range(0, len(texts), batch_size):
        ix = order[k: k + batch_size]
        ids, att, last = pad_batch([enc[i] for i in ix], tok.pad_token_id)
        out[ix] = logits_at(model, ids, att, last.unsqueeze(1), lid)[:, 0].cpu().numpy()
    return out


def metrics(y_true, logits) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(logits).argmax(1)
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_por_clase": dict(zip(ID2LABEL.values(), f1_score(y_true, y_pred, average=None, labels=[0, 1, 2]).tolist())),
        "matriz_confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
