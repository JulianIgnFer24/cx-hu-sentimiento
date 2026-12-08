"""Tests del algoritmo genético (no requieren GPU ni el modelo)."""
import math
import random

from cxhu.ga import GAConfig, GeneticAlgorithm, SearchSpace, crossover, mutate
from pathlib import Path

import yaml

SPACE = SearchSpace.from_config({
    "lr": {"kind": "float", "low": 1e-5, "high": 1e-3, "log": True},
    "x": {"kind": "float", "low": 0.0, "high": 1.0},
    "n": {"kind": "int", "low": 1, "high": 10},
    "c": {"kind": "cat", "choices": ["a", "b", "c"]},
})


def _in_range(genome, space):
    for g in space.genes:
        v = genome[g.name]
        if g.kind == "cat":
            assert v in g.choices
        else:
            assert g.low <= v <= g.high, (g.name, v)
            if g.kind == "int":
                assert isinstance(v, int)


def test_operators_respect_ranges():
    rng = random.Random(0)
    for _ in range(2000):
        a, b = SPACE.sample(rng), SPACE.sample(rng)
        _in_range(a, SPACE)
        child = crossover(a, b, SPACE, 0.5, rng)
        _in_range(child, SPACE)
        _in_range(mutate(child, SPACE, 1.0, 0.5, rng), SPACE)


def test_gemma4_space_ranges():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "gemma4" / "config.yaml").read_text())
    space = SearchSpace.from_config(cfg["search_space"])
    rng = random.Random(1)
    for _ in range(500):
        g = mutate(space.sample(rng), space, 0.5, 0.2, rng)
        _in_range(g, space)


def test_ga_finds_optimum_of_synthetic_function(tmp_path):
    # Óptimo conocido: lr=1e-4, x=0.3, n=7, c="b" -> fitness 0
    def fitness(g):
        f = -(math.log10(g["lr"]) + 4) ** 2 - 10 * (g["x"] - 0.3) ** 2 - 0.1 * (g["n"] - 7) ** 2
        f -= 0 if g["c"] == "b" else 0.5
        return f, {}

    ga = GeneticAlgorithm(SPACE, fitness, GAConfig(population_size=20, generations=30, patience=30, seed=0),
                          out_dir=tmp_path, log=lambda *_: None)
    best = ga.run()
    g = best["genome"]
    assert best["fitness"] > -0.05
    assert g["c"] == "b" and abs(g["n"] - 7) <= 1 and abs(g["x"] - 0.3) < 0.07
    assert abs(math.log10(g["lr"]) + 4) < 0.2
    assert (tmp_path / "history.jsonl").exists() and (tmp_path / "generations.jsonl").exists()


def test_ga_resume_uses_cache(tmp_path):
    calls = {"n": 0}

    def fitness(g):
        calls["n"] += 1
        return -abs(g["x"] - 0.5), {}

    cfg = GAConfig(population_size=6, generations=3, patience=10, seed=1)
    GeneticAlgorithm(SPACE, fitness, cfg, out_dir=tmp_path, log=lambda *_: None).run()
    first = calls["n"]
    # Una segunda corrida sobre el mismo directorio no debe re-evaluar nada
    GeneticAlgorithm(SPACE, fitness, cfg, out_dir=tmp_path, log=lambda *_: None).run()
    assert calls["n"] == first
