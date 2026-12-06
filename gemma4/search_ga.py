"""Búsqueda de hiperparámetros de LoRA con el algoritmo genético (motor: src/cxhu/ga.py).

Fitness = F1 macro en validación (Cardiff), media de `seeds_busqueda`, mejor época de
`epocas_busqueda`. El modelo base se carga una sola vez; cada individuo agrega un LoRA
nuevo, entrena, se evalúa y se quita. El test NO se usa.

Orden: (1) configuración de referencia del documento, como control; (2) genético;
(3) los 3 mejores se re-evalúan con otras semillas y se elige el de mejor media.
Si se corta, volver a correr el mismo comando: reanuda.

    uv run python gemma4/search_ga.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from train_gemma4_sentiment import CFG, train_eval  # noqa: E402

from cxhu.ga import GAConfig, GeneticAlgorithm, SearchSpace  # noqa: E402

OUT = C.ROOT / "results" / "gemma4" / "ga"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fx = CFG["fijos"]
    tok = C.load_tokenizer()
    base = C.load_base_model()
    train, val = C.load_split("train"), C.load_split("validation")

    def run(genome, seeds):
        rs = [train_eval(base, tok, genome, s, int(fx["epocas_busqueda"]), train, val, log=log) for s in seeds]
        f1 = [r["val"]["f1_macro"] for r in rs]
        info = {"f1_por_semilla": f1, "mejor_epoca": [r["mejor_epoca"] for r in rs],
                "pico_vram_gb": max(r["pico_vram_gb"] for r in rs), "segundos": sum(r["segundos"] for r in rs)}
        return statistics.mean(f1), info

    # (1) referencia
    ref_file = OUT / "referencia.json"
    if not ref_file.exists():
        log("Referencia (configuración del documento)")
        fit, info = run(CFG["referencia"], fx["seeds_busqueda"])
        C.save_json({"genome": CFG["referencia"], "fitness": fit, "info": info}, ref_file)
        log(f"Referencia: fitness {fit:.4f}")

    # (2) genético
    space = SearchSpace.from_config(CFG["search_space"])
    ga = GeneticAlgorithm(space, lambda g: run(g, fx["seeds_busqueda"]), GAConfig(**CFG["ga"]), out_dir=OUT, log=log)
    best = ga.run()
    log(f"Mejor del genético: {best['fitness']:.4f} (generación {best['generation']})")

    # (3) re-selección de los 3 mejores con otras semillas
    finalistas = []
    for genome, fit in ga.top_unique(3):
        f2, info2 = run(genome, fx["seeds_reseleccion"])
        todas = ga.cache[space.key(genome)][1]["f1_por_semilla"] + info2["f1_por_semilla"]
        finalistas.append({"genome": genome, "fitness_busqueda": fit, "f1_4_semillas": todas,
                           "media": statistics.mean(todas), "desvio": statistics.stdev(todas)})
        log(f"Finalista: media 4 semillas {statistics.mean(todas):.4f} (búsqueda {fit:.4f})")
    elegido = max(finalistas, key=lambda f: f["media"])
    C.save_json({"genome": elegido["genome"], "elegido": elegido, "finalistas": finalistas,
                 "referencia": json.loads(ref_file.read_text()), "evaluaciones": len(ga.cache)}, OUT / "best.json")
    log(f"Elegido: {elegido['genome']} · media {elegido['media']:.4f}")


if __name__ == "__main__":
    main()
