"""Comparación del anteproyecto: la configuración de referencia (sin genético) con el mismo
protocolo que el modelo final (3 semillas, hasta 3 épocas, mejor época en validación, test una vez).
También guarda los logits de test de Gemma sin ajuste, para el bootstrap pareado.

    uv run python gemma4/evaluate_reference.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from train_gemma4_sentiment import CFG, train_eval  # noqa: E402

OUT = C.ROOT / "results" / "gemma4" / "final"
ADAPTERS = C.ROOT / "outputs" / "gemma4-e4b-sentiment-referencia"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hp = dict(CFG["referencia"])
    tok, base = C.load_tokenizer(), C.load_base_model()
    train, val, test = C.load_split("train"), C.load_split("validation"), C.load_split("test")

    if not (OUT / "logits_test_base.npy").exists():
        np.save(OUT / "logits_test_base.npy", C.class_logits(base, tok, test.text.tolist()))
    res = {"hp": hp, "corridas": []}
    for seed in CFG["fijos"]["seeds_final"]:
        d = ADAPTERS / f"seed{seed}"
        hecho = OUT / f"referencia_seed{seed}.json"
        if hecho.exists():  # reanudable: la semilla ya se entrenó y midió
            res["corridas"].append(json.loads(hecho.read_text()))
            continue
        r = train_eval(base, tok, hp, seed, int(CFG["fijos"]["epocas_final"]), train, val, out_dir=d)
        m = PeftModel.from_pretrained(base, str(d)).eval()
        Lt = C.class_logits(m, tok, test.text.tolist())
        r["test"] = C.metrics(test.label, Lt)
        np.save(OUT / f"logits_test_referencia_seed{seed}.npy", Lt)
        m.unload()
        C.save_json(r, hecho)
        res["corridas"].append(r)
        print(f"referencia seed {seed}: val {r['val']['f1_macro']:.4f} (época {r['mejor_epoca']}) · test {r['test']['f1_macro']:.4f}", flush=True)
    C.save_json(res, OUT / "referencia.json")


if __name__ == "__main__":
    main()
