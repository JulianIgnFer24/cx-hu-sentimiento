"""Fine-tuning de Gemma 4 E4B (QLoRA) para sentimiento NEG / NEU / POS.

La pérdida va solo sobre la respuesta: la etiqueta (un token) y `<turn|>`.
La época final se elige por F1 macro en validación; el test no se usa acá.

Uso:
    uv run python gemma4/train_gemma4_sentiment.py --smoke                  # 200 ejemplos, 20 pasos
    uv run python gemma4/train_gemma4_sentiment.py --hp referencia --epochs 3 --seed 42 --out outputs/gemma4-e4b-sentiment
    uv run python gemma4/train_gemma4_sentiment.py --hp-json results/gemma4/ga/best.json --epochs 3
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
import yaml
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text(encoding="utf-8"))
MODULOS = {
    "atencion": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
}
MODULOS["ambos"] = MODULOS["atencion"] + MODULOS["mlp"]


def lora_config(hp: dict) -> LoraConfig:
    names = "|".join(MODULOS[hp["modulos"]])
    return LoraConfig(
        r=int(hp["r"]), lora_alpha=float(hp["alpha_ratio"]) * int(hp["r"]), lora_dropout=float(hp["lora_dropout"]),
        # solo las capas del modelo de lenguaje (visión y audio ni siquiera están cargadas)
        target_modules=rf"model\.layers\.\d+\.(self_attn|mlp)\.({names})", task_type="CAUSAL_LM", bias="none",
    )


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def train_eval(base, tok, hp: dict, seed: int, epochs: int, train_df, val_df,
               out_dir: Path | None = None, max_steps: int | None = None, log=print) -> dict:
    """Entrena un adaptador LoRA nuevo sobre `base`, evalúa en validación cada época y lo quita al final.
    Devuelve métricas; si `out_dir`, guarda el adaptador de la mejor época."""
    seed_all(seed)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model = get_peft_model(base, lora_config(hp))
    lm = C.lm_of(model)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.enable_input_require_grads()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lid = C.label_ids(tok)
    eot = tok.convert_tokens_to_ids(C.END_OF_TURN)
    prompts = C.encode_prompts(tok, train_df.text.tolist())
    ex = [(p, [lid[y], eot]) for p, y in zip(prompts, train_df.label.tolist())]

    micro = int(CFG["fijos"]["micro_batch"])
    accum = max(1, int(hp["batch_efectivo"]) // micro)
    steps_per_epoch = math.ceil(len(ex) / (micro * accum))
    total = steps_per_epoch * epochs if max_steps is None else max_steps
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(params, lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]))
    sch = get_cosine_schedule_with_warmup(opt, int(float(hp["warmup_ratio"]) * total), total)
    rng = random.Random(seed)

    hist, best, step = [], {"f1_macro": -1.0}, 0
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(ex)
        losses = []
        for k in range(0, len(ex), micro * accum):
            chunk = ex[k: k + micro * accum]
            n_chunk = len(chunk)
            for j in range(0, n_chunk, micro):
                b = chunk[j: j + micro]
                ids, att, _ = C.pad_batch([p + y for p, y in b], tok.pad_token_id)
                # la etiqueta se predice desde el último token del prompt y `<turn|>` desde la etiqueta
                pos = torch.tensor([[len(p) - 1, len(p)] for p, _ in b], device="cuda")
                tgt = torch.tensor([y for _, y in b], device="cuda")
                logits = C.logits_at(model, ids, att, pos)            # [B, 2, V]
                loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="sum") / (2 * n_chunk)
                loss.backward()
                losses.append(loss.item() * 2 * n_chunk / (2 * len(b)))
            torch.nn.utils.clip_grad_norm_(params, float(CFG["fijos"]["grad_clip"]))
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if max_steps is not None and (step <= 3 or step % 5 == 0):
                log(f"    paso {step:>3} · loss {np.mean(losses[-accum:]):.4f}")
            if max_steps is not None and step >= max_steps:
                break
        val = C.metrics(val_df.label, C.class_logits(model, tok, val_df.text.tolist()))
        rec = {"epoca": ep, "loss": float(np.mean(losses)), "val_f1_macro": val["f1_macro"],
               "val_accuracy": val["accuracy"], "segundos": round(time.time() - t0, 1)}
        hist.append(rec)
        log(f"    época {ep} · loss {rec['loss']:.4f} · val F1 {val['f1_macro']:.4f} · {rec['segundos']:.0f}s")
        if val["f1_macro"] > best["f1_macro"]:
            best = {**val, "epoca": ep}
            if out_dir:
                model.save_pretrained(out_dir)
        if max_steps is not None and step >= max_steps:
            break

    res = {"hp": hp, "seed": seed, "historial": hist, "mejor_epoca": best["epoca"], "val": best,
           "parametros_entrenables": n_train, "pico_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "segundos": round(time.time() - t0, 1)}
    lm.gradient_checkpointing_disable()
    model.unload()                      # quita los LoRA: `base` queda como antes para el siguiente individuo
    del model, opt, sch
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hp", default="referencia", help="nombre de un bloque de config.yaml")
    ap.add_argument("--hp-json", help="JSON con el genoma (p. ej. best.json del genético)")
    ap.add_argument("--epochs", type=int, default=int(CFG["fijos"]["epocas_final"]))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", help="carpeta del adaptador (se guarda la mejor época)")
    ap.add_argument("--smoke", action="store_true", help="200 ejemplos y 20 pasos")
    args = ap.parse_args()

    hp = json.loads(Path(args.hp_json).read_text())["genome"] if args.hp_json else CFG[args.hp]
    tok = C.load_tokenizer()
    base = C.load_base_model()
    train, val = C.load_split("train"), C.load_split("validation")
    if args.smoke:
        train = train.groupby("label", group_keys=False).sample(67, random_state=42).head(200)
        hp = {**hp, "batch_efectivo": CFG["fijos"]["micro_batch"]}
        res = train_eval(base, tok, hp, args.seed, epochs=2, train_df=train, val_df=val, max_steps=20)
    else:
        out = Path(args.out) if args.out else None
        res = train_eval(base, tok, hp, args.seed, args.epochs, train, val, out_dir=out)
        if out:
            tok.save_pretrained(out)
            C.save_json({str(k): v for k, v in C.ID2LABEL.items()} | {"tokens": C.LABEL_WORDS}, out / "label_map.json")
            C.save_json(res, out / "train_result.json")
    print(json.dumps({k: v for k, v in res.items() if k != "val"} | {"val_f1": res["val"]["f1_macro"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
