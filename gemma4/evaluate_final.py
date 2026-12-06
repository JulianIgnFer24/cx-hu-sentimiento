"""Modelo final: la configuración elegida por el genético, 3 semillas, hasta 3 épocas (la mejor
época se elige en validación). Recién acá se usa el test, una vez por modelo.

También mide, con el mismo protocolo: Gemma sin fine-tuning, latencia por ejemplo, VRAM pico,
y guarda los 50 errores más confiados de la semilla con mejor validación.

    uv run python gemma4/evaluate_final.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from train_gemma4_sentiment import CFG, train_eval  # noqa: E402

OUT = C.ROOT / "results" / "gemma4" / "final"
ADAPTERS = C.ROOT / "outputs" / "gemma4-e4b-sentiment"


def latencia(model, tok, texts, reps=3) -> float:
    """ms por ejemplo, de a uno (lote 1), tras un calentamiento."""
    C.class_logits(model, tok, texts[:4], batch_size=1)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(reps):
        C.class_logits(model, tok, texts, batch_size=1)
    torch.cuda.synchronize()
    return (time.time() - t0) / (reps * len(texts)) * 1000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((C.ROOT / "results" / "gemma4" / "ga" / "best.json").read_text())
    hp = best["genome"]
    tok, base = C.load_tokenizer(), C.load_base_model()
    train, val, test = C.load_split("train"), C.load_split("validation"), C.load_split("test")
    res = {"hp": hp, "corridas": []}

    torch.cuda.reset_peak_memory_stats()
    L = C.class_logits(base, tok, test.text.tolist())
    res["sin_fine_tuning"] = {"val": C.metrics(val.label, C.class_logits(base, tok, val.text.tolist())),
                              "test": C.metrics(test.label, L),
                              "latencia_ms": latencia(base, tok, test.text.tolist()[:100]),
                              "pico_vram_inferencia_gb": torch.cuda.max_memory_allocated() / 1e9}

    for seed in CFG["fijos"]["seeds_final"]:
        d = ADAPTERS / f"seed{seed}"
        r = train_eval(base, tok, hp, seed, int(CFG["fijos"]["epocas_final"]), train, val, out_dir=d)
        tok.save_pretrained(d)
        C.save_json({str(k): v for k, v in C.ID2LABEL.items()} | {"tokens": C.LABEL_WORDS}, d / "label_map.json")
        torch.cuda.reset_peak_memory_stats()
        m = PeftModel.from_pretrained(base, str(d)).eval()
        Lt = C.class_logits(m, tok, test.text.tolist())
        r["test"] = C.metrics(test.label, Lt)
        r["latencia_ms"] = latencia(m, tok, test.text.tolist()[:100])
        r["pico_vram_inferencia_gb"] = torch.cuda.max_memory_allocated() / 1e9
        np.save(OUT / f"logits_test_seed{seed}.npy", Lt)
        m.unload()
        res["corridas"].append(r)
        print(f"seed {seed}: val {r['val']['f1_macro']:.4f} (época {r['mejor_epoca']}) · test {r['test']['f1_macro']:.4f}", flush=True)

    f = lambda k, s: [r[s][k] for r in res["corridas"]]
    res["resumen"] = {s: {k: {"media": statistics.mean(f(k, s)), "desvio": statistics.stdev(f(k, s))}
                          for k in ("f1_macro", "accuracy")} for s in ("val", "test")}

    # 50 errores más confiados (semilla con mejor validación)
    mejor = max(res["corridas"], key=lambda r: r["val"]["f1_macro"])
    Lt = np.load(OUT / f"logits_test_seed{mejor['seed']}.npy")
    P = torch.softmax(torch.tensor(Lt), -1).numpy()
    pred = P.argmax(1)
    err = pd.DataFrame({"texto": test.text, "real": test.label.map(C.ID2LABEL), "prediccion": [C.ID2LABEL[p] for p in pred],
                        "confianza": P.max(1), **{f"p_{v}": P[:, k] for k, v in C.ID2LABEL.items()}})
    err[pred != test.label.values].sort_values("confianza", ascending=False).head(50).to_csv(OUT / "errores_mas_confiados.csv", index=False)
    C.save_json(res, OUT / "resultados.json")
    print(json.dumps(res["resumen"], indent=1))


if __name__ == "__main__":
    main()
