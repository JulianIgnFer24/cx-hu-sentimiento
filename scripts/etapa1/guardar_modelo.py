"""Entrena y guarda un modelo de sentimiento SIN evaluar en test (solo validation).

Sirve para materializar la configuración elegida después de train_final.py, usando la
semilla que fue mejor en validation (registrada en results/etapa1/final/<nombre>.json).

Uso:
    uv run python scripts/etapa1/guardar_modelo.py --nombre referencia
"""
from __future__ import annotations

import argparse
import json

from cxhu.transformer import train_and_eval
from cxhu.utils import ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="referencia", help="resultado en results/etapa1/final/<nombre>.json")
    args = ap.parse_args()
    final = json.loads((ROOT / "results" / "etapa1" / "final" / f"{args.nombre}.json").read_text())
    seed = final["best_seed_by_validation"]
    save_dir = ROOT / "models" / "final" / args.nombre
    out = train_and_eval(final["hparams"], seed=seed, eval_splits=("validation",), save_dir=str(save_dir))
    print(f"Semilla {seed} · F1 validation {out['metrics']['validation']['f1_macro']:.4f} · "
          f"guardado en {save_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
