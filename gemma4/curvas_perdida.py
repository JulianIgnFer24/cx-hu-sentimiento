"""Curvas de pérdida de entrenamiento y de validación (diagnóstico de sobreajuste).

Reentrena la configuración elegida por el genético con las semillas finales, con el mismo protocolo que
evaluate_final.py (3 épocas), y cada `--cada` pasos de optimización mide:
  - pérdida de entrenamiento: media de los micro-lotes desde la medición anterior (modo train, con dropout);
  - pérdida de validación: la misma entropía cruzada (etiqueta + `<turn|>`) sobre los 324 tweets, en modo eval.
No guarda adaptadores ni toca results/gemma4/final.

    uv run python gemma4/curvas_perdida.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from train_gemma4_sentiment import CFG, lora_config, seed_all  # noqa: E402

OUT = C.ROOT / "results" / "gemma4" / "curvas_perdida"


def ejemplos(tok, df):
    lid, eot = C.label_ids(tok), tok.convert_tokens_to_ids(C.END_OF_TURN)
    return [(p, [lid[y], eot]) for p, y in zip(C.encode_prompts(tok, df.text.tolist()), df.label.tolist())]


def perdida_lote(model, tok, b):
    ids, att, _ = C.pad_batch([p + y for p, y in b], tok.pad_token_id)
    pos = torch.tensor([[len(p) - 1, len(p)] for p, _ in b], device="cuda")
    tgt = torch.tensor([y for _, y in b], device="cuda")
    logits = C.logits_at(model, ids, att, pos)
    return F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="sum") / 2   # suma por ejemplo


@torch.no_grad()
def perdida_val(model, tok, ex, micro):
    model.eval()
    tot = sum(perdida_lote(model, tok, ex[k: k + micro]).item() for k in range(0, len(ex), micro))
    model.train()
    return tot / len(ex)


def entrenar(base, tok, hp, seed, epochs, ex_tr, ex_val, cada, log):
    seed_all(seed)
    model = get_peft_model(base, lora_config(hp))
    lm = C.lm_of(model)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.enable_input_require_grads()
    ex = list(ex_tr)
    micro = int(CFG["fijos"]["micro_batch"])
    accum = max(1, int(hp["batch_efectivo"]) // micro)
    spe = math.ceil(len(ex) / (micro * accum))
    total = spe * epochs
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(params, lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]))
    sch = get_cosine_schedule_with_warmup(opt, int(float(hp["warmup_ratio"]) * total), total)
    rng = random.Random(seed)

    puntos = [{"paso": 0, "epoca": 0.0, "train": None, "val": perdida_val(model, tok, ex_val, micro)}]
    log(f"  seed {seed} · paso 0 · val {puntos[0]['val']:.4f}")
    step, acum, n_acum, t0 = 0, 0.0, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(ex)
        for k in range(0, len(ex), micro * accum):
            chunk = ex[k: k + micro * accum]
            for j in range(0, len(chunk), micro):
                b = chunk[j: j + micro]
                s = perdida_lote(model, tok, b)
                (s / len(chunk)).backward()
                acum += s.item(); n_acum += len(b)
            torch.nn.utils.clip_grad_norm_(params, float(CFG["fijos"]["grad_clip"]))
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            fin_epoca = k + micro * accum >= len(ex)
            if step % cada == 0 or fin_epoca:
                p = {"paso": step, "epoca": round(step / spe, 3), "train": acum / n_acum,
                     "val": perdida_val(model, tok, ex_val, micro)}
                puntos.append(p); acum, n_acum = 0.0, 0
                log(f"  seed {seed} · paso {step:>3} (época {p['epoca']:.2f}) · train {p['train']:.4f} · "
                    f"val {p['val']:.4f} · {time.time() - t0:.0f}s")
    lm.gradient_checkpointing_disable()
    model.unload()
    del model, opt, sch
    torch.cuda.empty_cache()
    return {"seed": seed, "pasos_por_epoca": spe, "puntos": puntos, "segundos": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cada", type=int, default=3, help="pasos de optimización entre mediciones")
    ap.add_argument("--epochs", type=int, default=int(CFG["fijos"]["epocas_final"]))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(CFG["fijos"]["seeds_final"]))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    hp = json.loads((C.ROOT / "results" / "gemma4" / "ga" / "best.json").read_text())["genome"]
    tok, base = C.load_tokenizer(), C.load_base_model()
    ex_tr = ejemplos(tok, C.load_split("train"))
    ex_val = ejemplos(tok, C.load_split("validation"))
    res = {"hp": hp, "cada": args.cada, "corridas": []}
    for s in args.seeds:
        res["corridas"].append(entrenar(base, tok, hp, s, args.epochs, ex_tr, ex_val, args.cada,
                                        lambda m: print(m, flush=True)))
        C.save_json(res, OUT / "curvas_perdida.json")
    print("guardado en", OUT / "curvas_perdida.json")


if __name__ == "__main__":
    main()
