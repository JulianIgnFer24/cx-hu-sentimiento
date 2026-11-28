"""Entrenamiento final: la configuración elegida × `final_seeds`, evaluada en validation y test.

El test se evalúa UNA sola vez por configuración: si el archivo de resultados ya existe,
el script se niega a correr salvo que se pase --force (y eso queda registrado).

Uso:
    uv run python scripts/etapa1/train_final.py --exp robertuito_ga        # usa results/etapa1/ga/<exp>/best.json
    uv run python scripts/etapa1/train_final.py --reference                # hiperparámetros de referencia
    uv run python scripts/etapa1/train_final.py --exp robertuito_ga --save-model
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime

from cxhu.transformer import train_and_eval
from cxhu.utils import ROOT, load_config

KEYS = ["f1_macro", "accuracy", "recall_negativo"]


def summarize(runs: list[dict], split: str) -> dict:
    out = {}
    for k in KEYS:
        xs = [r["metrics"][split][k] for r in runs]
        out[k] = {"mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--exp", help="experimento del GA (lee results/etapa1/ga/<exp>/best.json)")
    g.add_argument("--reference", action="store_true", help="usar reference_hparams de la config")
    ap.add_argument("--save-model", action="store_true", help="guardar el modelo de la mejor semilla en models/final/")
    ap.add_argument("--force", action="store_true", help="permitir re-evaluar en test (queda registrado)")
    args = ap.parse_args()

    cfg = load_config()
    if args.reference:
        name, hparams = "referencia", cfg["reference_hparams"]
    else:
        name = args.exp
        hparams = json.loads((ROOT / "results" / "etapa1" / "ga" / args.exp / "best.json").read_text())["selected"]

    out_file = ROOT / "results" / "etapa1" / "final" / f"{name}.json"
    if out_file.exists() and not args.force:
        sys.exit(f"{out_file.relative_to(ROOT)} ya existe: el test ya se evaluó con esta configuración. "
                 "Usá --force solo si es imprescindible.")

    runs = []
    for seed in cfg["final_seeds"]:
        r = train_and_eval(hparams, seed=seed, eval_splits=("validation", "test"))
        runs.append(r)
        print(f"semilla {seed}: val F1 {r['metrics']['validation']['f1_macro']:.4f} · "
              f"test F1 {r['metrics']['test']['f1_macro']:.4f} ({r['seconds']} s)")

    best_run = max(runs, key=lambda r: r["metrics"]["validation"]["f1_macro"])  # elegida por validation
    if args.save_model:
        save_dir = ROOT / "models" / "final" / name
        train_and_eval(hparams, seed=best_run["seed"], eval_splits=(), save_dir=str(save_dir))
        print(f"Modelo guardado en {save_dir.relative_to(ROOT)}")

    result = {
        "name": name, "hparams": hparams, "seeds": cfg["final_seeds"],
        "validation": summarize(runs, "validation"), "test": summarize(runs, "test"),
        "runs": runs, "best_seed_by_validation": best_run["seed"],
        "date": datetime.now().isoformat(timespec="seconds"), "forced": args.force,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    t = result["test"]
    print(f"\nTEST ({len(runs)} semillas): F1 macro {t['f1_macro']['mean']:.4f} ± {t['f1_macro']['std']:.4f} · "
          f"accuracy {t['accuracy']['mean']:.4f} · recall negativo {t['recall_negativo']['mean']:.4f}")


if __name__ == "__main__":
    main()
