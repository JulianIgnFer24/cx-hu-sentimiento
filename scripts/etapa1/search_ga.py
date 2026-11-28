"""Búsqueda de hiperparámetros de RoBERTuito con el algoritmo genético.

Fitness = F1 macro en validation, promedio de `fitness_seeds`. El test NO se usa acá.
Al terminar, los `top_k` mejores genomas se re-evalúan con otras semillas y se elige
el de mejor media (control del sobreajuste a validation). Resultado: best.json.

Uso:
    uv run python scripts/etapa1/search_ga.py                       # búsqueda completa (config)
    uv run python scripts/etapa1/search_ga.py --exp humo --pop 4 --generations 2 --max-epochs 1
    (si se corta, volver a correr el mismo comando: reanuda desde results/etapa1/ga/<exp>/)
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import replace

from cxhu.ga import GeneticAlgorithm
from cxhu.search_space import ga_config, robertuito_space
from cxhu.transformer import train_and_eval
from cxhu.utils import ROOT, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="robertuito_ga")
    ap.add_argument("--pop", type=int, help="tamaño de población (por defecto, el de la config)")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--max-epochs", type=int, help="tope de épocas (solo para pruebas rápidas)")
    ap.add_argument("--no-reselect", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    space = robertuito_space(cfg)
    gcfg = ga_config(cfg)
    if args.pop:
        gcfg = replace(gcfg, population_size=args.pop, elitism=min(gcfg.elitism, args.pop - 1))
    if args.generations is not None:
        gcfg = replace(gcfg, generations=args.generations)
    seeds = cfg["fitness_seeds"]
    out_dir = ROOT / "results" / "etapa1" / "ga" / args.exp

    def fitness(genome):
        runs = [train_and_eval(genome, seed=s, max_epochs=args.max_epochs) for s in seeds]
        f1s = [r["metrics"]["validation"]["f1_macro"] for r in runs]
        info = {
            "f1_por_semilla": f1s,
            "best_epoch_por_semilla": [r["best_epoch"] for r in runs],
            "segundos": sum(r["seconds"] for r in runs),
        }
        return statistics.mean(f1s), info

    t0 = time.time()
    print(f"Experimento '{args.exp}' · población {gcfg.population_size} · generaciones {gcfg.generations} "
          f"· semillas de fitness {seeds}")
    ga = GeneticAlgorithm(space, fitness, gcfg, out_dir=out_dir)
    best = ga.run()
    print(f"\nMejor de la búsqueda: fitness {best['fitness']:.4f} (generación {best['generation']})")

    result = {"search_best": best, "ga_config": gcfg.__dict__, "fitness_seeds": seeds,
              "max_epochs_cap": args.max_epochs}
    if not args.no_reselect:
        rs = cfg["reselection"]
        print(f"\nRe-selección: top {rs['top_k']} con semillas {rs['seeds']}")
        candidates = []
        for genome, search_fit in ga.top_unique(rs["top_k"]):
            f1s = [train_and_eval(genome, seed=s, max_epochs=args.max_epochs)["metrics"]["validation"]["f1_macro"]
                   for s in rs["seeds"]]
            cand = {"genome": genome, "search_fitness": search_fit,
                    "reselection_f1": f1s, "reselection_mean": statistics.mean(f1s),
                    "reselection_std": statistics.stdev(f1s) if len(f1s) > 1 else 0.0}
            candidates.append(cand)
            print(f"  búsqueda {search_fit:.4f} → re-selección {cand['reselection_mean']:.4f} "
                  f"± {cand['reselection_std']:.4f}")
        candidates.sort(key=lambda c: c["reselection_mean"], reverse=True)
        result["reselection"] = candidates
        result["selected"] = candidates[0]["genome"]
    else:
        result["selected"] = best["genome"]

    result["minutes_total"] = round((time.time() - t0) / 60, 1)
    (out_dir / "best.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nConfiguración elegida: {result['selected']}")
    print(f"Tiempo total: {result['minutes_total']} min · guardado en {(out_dir / 'best.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
