"""Paso 3 · Atribución por palabra con Integrated Gradients (solo NEG y POS confiables).

Se explica una DIFERENCIA DE LOGITS (no probabilidades, porque el softmax satura):
  - comentarios NEG: logit(NEG) − logit(POS)
  - comentarios POS: logit(POS) − logit(NEG)
En ambos casos, atribución positiva = "es parte del motivo".

Adaptaciones a RoBERTuito (RoBERTa con SentencePiece):
  - capa: model.roberta.embeddings.word_embeddings
  - baseline: <s> … </s> en su lugar y el resto <mask> (configurable en ig.baseline_token).
    DESVÍO DEL PLAN: el plan pide <pad>, pero en RoBERTuito el vector de <pad> nunca se
    entrenó (padding_idx) y el camino pad→texto cruza una zona donde el gradiente se dispara
    (integrando de hasta ~26.000): IG no converge ni con 300 pasos (delta de hasta 160× la
    diferencia de logits). Con <mask> (el token de "información ausente" del preentrenamiento)
    el delta cae a ~0 con 300 pasos en todos los casos probados. Ver
    documents/etapa2_temas/03_atribucion.md.
  - subwords: se unen con word_ids() del tokenizer fast (marcador "▁", no "##" ni "Ġ")
  - position_ids explícitos: RoBERTa los deriva de los input_ids (los <pad> reciben la
    posición de padding); se fijan a los de la entrada real para que la entrada y el
    baseline usen las mismas posiciones.
  - el modelo recibe el texto preprocesado (pysentimiento); las palabras se mapean al
    texto original con `align` para recortar los spans sobre el texto original.
"""
from __future__ import annotations

import difflib

import numpy as np
import pandas as pd
import torch
from captum.attr import LayerIntegratedGradients

from .clasificar import load_sentiment_model
from .config import cfg


# --------------------------------------------------------------------------- alineación
def align(pre: str, orig: str) -> tuple[np.ndarray, np.ndarray]:
    """Mapa de caracteres del texto preprocesado al original (difflib).
    Devuelve (inicio, fin): para el carácter i de `pre`, el rango [inicio[i], fin[i]) en `orig`.
    Lo que el preprocesamiento reemplazó (emojis, @user, http) se mapea al bloque original."""
    start = np.zeros(len(pre), dtype=int)
    end = np.zeros(len(pre), dtype=int)
    sm = difflib.SequenceMatcher(None, pre, orig, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            start[i1:i2] = np.arange(j1, j2)
            end[i1:i2] = np.arange(j1, j2) + 1
        else:  # replace / delete (texto agregado por el preprocesamiento)
            start[i1:i2] = j1
            end[i1:i2] = j2 if op == "replace" else j1
    return start, end


# --------------------------------------------------------------------------- IG
class _Explainer:
    def __init__(self):
        self.tok, self.model, self.labels = load_sentiment_model()
        self.model.float()
        layer = self.model.roberta.embeddings.word_embeddings
        self.lig = LayerIntegratedGradients(self._forward, layer)

    def _forward(self, input_ids, attention_mask, position_ids, a: int, b: int):
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask,
                            position_ids=position_ids).logits
        return logits[:, a] - logits[:, b]

    def explain(self, text_pre: str, target: str, n_steps: int):
        tok, model = self.tok, self.model
        enc = tok(text_pre, truncation=True, max_length=128, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device=model.device)
        mask = torch.ones_like(ids)
        pad = model.config.pad_token_id
        pos = torch.arange(pad + 1, pad + 1 + ids.shape[1], device=model.device).unsqueeze(0)
        special = torch.tensor([[t in (tok.cls_token_id, tok.sep_token_id) for t in enc["input_ids"]]],
                               device=model.device)
        base_id = tok.convert_tokens_to_ids(getattr(tok, f"{cfg()['ig']['baseline_token']}_token"))
        baseline = torch.where(special, ids, torch.full_like(ids, base_id))
        a, b = (self.labels["NEG"], self.labels["POS"]) if target == "NEG-POS" else (self.labels["POS"], self.labels["NEG"])
        attr, delta = self.lig.attribute(
            ids, baselines=baseline, additional_forward_args=(mask, pos, a, b), n_steps=n_steps,
            internal_batch_size=cfg()["ig"]["internal_batch_size"], return_convergence_delta=True)
        with torch.no_grad():
            fx = self._forward(ids, mask, pos, a, b).item()
            fb = self._forward(baseline, mask, pos, a, b).item()
        token_attr = attr.sum(dim=-1).squeeze(0).detach().cpu().numpy()  # suma sobre la dimensión del embedding
        return enc, token_attr, float(delta.item()), fx, fb


_EXPLAINER: _Explainer | None = None


def explainer() -> _Explainer:
    global _EXPLAINER
    if _EXPLAINER is None:
        _EXPLAINER = _Explainer()
    return _EXPLAINER


def words_from_tokens(enc, token_attr: np.ndarray, text_pre: str, texto: str) -> list[dict]:
    """Une subwords en palabras (sumando atribuciones) y mapea cada palabra al texto original."""
    start_map, end_map = align(text_pre, texto)
    words: dict[int, dict] = {}
    for t, wid in enumerate(enc.word_ids()):
        if wid is None:  # <s>, </s>
            continue
        s, e = enc["offset_mapping"][t]
        w = words.setdefault(wid, {"s": s, "e": e, "attr": 0.0})
        w["s"], w["e"] = min(w["s"], s), max(w["e"], e)
        w["attr"] += float(token_attr[t])
    out = []
    for pos, (wid, w) in enumerate(sorted(words.items())):
        s, e = w["s"], w["e"]
        while s < e and text_pre[s].isspace():  # el offset de "▁palabra" incluye el espacio
            s += 1
        if s >= e:
            continue
        out.append({"posicion": pos, "palabra": text_pre[s:e], "atribucion": w["attr"],
                    "ini_pre": s, "fin_pre": e,
                    "ini_orig": int(start_map[s]), "fin_orig": int(end_map[e - 1])})
    return out


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IG para los comentarios NEG_confiable y POS_confiable.
    Devuelve (atribuciones por palabra, convergencia por comentario)."""
    c = cfg()["ig"]
    ex = explainer()
    rows, conv = [], []
    sub = df[df["grupo"].isin(["NEG_confiable", "POS_confiable"])]
    for _, r in sub.iterrows():
        target = "NEG-POS" if r["grupo"] == "NEG_confiable" else "POS-NEG"
        for n_steps in [c["n_steps"], *c["n_steps_reintentos"]]:
            enc, token_attr, delta, fx, fb = ex.explain(r["texto_pre"], target, n_steps)
            ratio = abs(delta) / max(abs(fx - fb), 1e-6)
            if ratio <= c["tolerancia_delta"]:
                break
        conv.append({"id": r["id"], "target": target, "n_steps": n_steps, "f_x": fx, "f_baseline": fb,
                     "delta": delta, "ratio_delta": ratio, "convergio": ratio <= c["tolerancia_delta"]})
        for w in words_from_tokens(enc, token_attr, r["texto_pre"], r["texto"]):
            rows.append({"id": r["id"], **w, "target": target})
    return pd.DataFrame(rows), pd.DataFrame(conv)
