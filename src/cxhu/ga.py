"""Algoritmo genético para búsqueda de hiperparámetros, implementado desde cero.

Componentes:
- Gene / SearchSpace: definición del genoma (tipo, rango, escala log) y operaciones
  de muestreo, recorte y representación normalizada.
- GeneticAlgorithm: población, selección por torneo, elitismo, cruce (BLX-α para
  genes numéricos continuos, uniforme para el resto), mutación (gaussiana para
  numéricos, re-muestreo para categóricos), criterio de parada por paciencia,
  caché de evaluaciones, historial en JSONL y reanudación.

El algoritmo es genérico: maximiza cualquier `fitness_fn(genome) -> (float, dict)`.
Ver documents/etapa1_sentimiento/05_algoritmo_genetico.md.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

Genome = dict[str, Any]
FitnessFn = Callable[[Genome], tuple[float, dict]]


# --------------------------------------------------------------------------- genoma
@dataclass
class Gene:
    name: str
    kind: str                      # "float" | "int" | "cat"
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list | None = None

    # Espacio "interno": log10 para genes logarítmicos; así el cruce y la mutación
    # tratan igual un cambio de 1e-5 a 2e-5 que uno de 5e-5 a 1e-4.
    def to_internal(self, v: float) -> float:
        return math.log10(v) if self.log else float(v)

    def from_internal(self, x: float):
        v = 10 ** x if self.log else x
        return int(round(v)) if self.kind == "int" else float(v)

    @property
    def lo(self) -> float:
        return self.to_internal(self.low)

    @property
    def hi(self) -> float:
        return self.to_internal(self.high)

    def sample(self, rng: random.Random):
        if self.kind == "cat":
            return rng.choice(self.choices)
        if self.kind == "int":
            return rng.randint(int(self.low), int(self.high))
        return self.from_internal(rng.uniform(self.lo, self.hi))

    def clip(self, v):
        if self.kind == "cat":
            return v
        v = min(max(v, self.low), self.high)
        return int(round(v)) if self.kind == "int" else float(v)

    def normalized(self, v) -> float:
        """Posición del valor en [0, 1] dentro del rango (para medir diversidad)."""
        if self.kind == "cat":
            return self.choices.index(v) / max(len(self.choices) - 1, 1)
        return (self.to_internal(v) - self.lo) / (self.hi - self.lo)


@dataclass
class SearchSpace:
    genes: list[Gene]

    @classmethod
    def from_config(cls, spec: dict) -> "SearchSpace":
        return cls([Gene(name=k, **v) for k, v in spec.items()])

    def sample(self, rng: random.Random) -> Genome:
        return {g.name: g.sample(rng) for g in self.genes}

    def clip(self, genome: Genome) -> Genome:
        return {g.name: g.clip(genome[g.name]) for g in self.genes}

    def key(self, genome: Genome) -> str:
        """Clave para la caché: floats redondeados a 4 cifras significativas."""
        out = {}
        for g in self.genes:
            v = genome[g.name]
            out[g.name] = float(f"{v:.4g}") if g.kind == "float" else v
        return json.dumps(out, sort_keys=True)

    def diversity(self, population: list[Genome]) -> float:
        """Desvío estándar medio de los genes normalizados a [0, 1] (0 = población clonada)."""
        if len(population) < 2:
            return 0.0
        stds = []
        for g in self.genes:
            xs = [g.normalized(ind[g.name]) for ind in population]
            m = sum(xs) / len(xs)
            stds.append(math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)))
        return sum(stds) / len(stds)


# --------------------------------------------------------------------------- operadores
def tournament(pop: list[tuple[Genome, float]], k: int, rng: random.Random) -> Genome:
    """Selección por torneo: se eligen k individuos al azar y gana el de mayor fitness."""
    return max(rng.sample(pop, k), key=lambda t: t[1])[0]


def crossover(a: Genome, b: Genome, space: SearchSpace, alpha: float, rng: random.Random) -> Genome:
    """BLX-α para genes float (en espacio interno); uniforme para int y categóricos."""
    child = {}
    for g in space.genes:
        va, vb = a[g.name], b[g.name]
        if g.kind == "float":
            xa, xb = g.to_internal(va), g.to_internal(vb)
            lo, hi = min(xa, xb), max(xa, xb)
            d = hi - lo
            x = rng.uniform(lo - alpha * d, hi + alpha * d)
            child[g.name] = g.from_internal(min(max(x, g.lo), g.hi))
        else:
            child[g.name] = va if rng.random() < 0.5 else vb
    return child


def mutate(genome: Genome, space: SearchSpace, prob: float, sigma: float, rng: random.Random) -> Genome:
    """Cada gen muta con probabilidad `prob`.
    Numéricos: ruido gaussiano con desvío = sigma * rango (en espacio interno); los
    enteros se mueven al menos un paso. Categóricos: re-muestreo entre las otras opciones."""
    out = dict(genome)
    for g in space.genes:
        if rng.random() >= prob:
            continue
        if g.kind == "cat":
            others = [c for c in g.choices if c != out[g.name]] or g.choices
            out[g.name] = rng.choice(others)
            continue
        x = g.to_internal(out[g.name]) + rng.gauss(0.0, sigma * (g.hi - g.lo))
        x = min(max(x, g.lo), g.hi)
        new = g.from_internal(x)
        if g.kind == "int" and new == out[g.name]:
            step = rng.choice([-1, 1])
            new = g.clip(new + step) if g.low <= new + step <= g.high else g.clip(new - step)
        out[g.name] = new
    return space.clip(out)


# --------------------------------------------------------------------------- algoritmo
@dataclass
class GAConfig:
    population_size: int = 12
    generations: int = 8
    tournament_k: int = 3
    elitism: int = 2
    crossover_prob: float = 0.8
    blx_alpha: float = 0.5
    mutation_prob: float = 0.2
    mutation_sigma: float = 0.1
    patience: int = 3
    seed: int = 2026


@dataclass
class GeneticAlgorithm:
    space: SearchSpace
    fitness_fn: FitnessFn
    cfg: GAConfig = field(default_factory=GAConfig)
    out_dir: Path | None = None
    log: Callable[[str], None] = print

    def __post_init__(self):
        self.rng = random.Random(self.cfg.seed)
        self.cache: dict[str, tuple[float, dict, Genome]] = {}
        self.n_evaluations = 0  # evaluaciones reales (sin contar la caché)
        if self.out_dir:
            self.out_dir = Path(self.out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- persistencia
    def _append(self, name: str, record: dict) -> None:
        if self.out_dir:
            with open(self.out_dir / name, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save_state(self, gen: int, scored, best, no_improve: int) -> None:
        if not self.out_dir:
            return
        state = {
            "generation_done": gen,
            "population": [[g, f] for g, f in scored],
            "best": best,
            "no_improve": no_improve,
            "rng_state": _rng_to_json(self.rng.getstate()),
        }
        (self.out_dir / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")

    def _load(self):
        """Reanudación: reconstruye la caché desde history.jsonl y el estado desde state.json."""
        if not self.out_dir:
            return None
        hist = self.out_dir / "history.jsonl"
        if hist.exists():
            for line in hist.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[self.space.key(r["genome"])] = (r["fitness"], r["info"], r["genome"])
        state_file = self.out_dir / "state.json"
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.rng.setstate(_rng_from_json(state["rng_state"]))
            return state
        return None

    # ---- evaluación
    def evaluate(self, genome: Genome, gen: int) -> float:
        key = self.space.key(genome)
        if key in self.cache:
            return self.cache[key][0]
        t0 = time.time()
        fit, info = self.fitness_fn(genome)
        self.n_evaluations += 1
        self.cache[key] = (fit, info, genome)
        self._append("history.jsonl", {
            "generation": gen, "genome": genome, "fitness": fit,
            "info": info, "seconds": round(time.time() - t0, 1),
        })
        self.log(f"  gen {gen} · eval {self.n_evaluations:>3} · fitness {fit:.4f} · {_fmt(genome)}")
        return fit

    # ---- bucle principal
    def run(self) -> dict:
        state = self._load()
        if state:
            start = state["generation_done"] + 1
            scored = [(g, f) for g, f in state["population"]]
            best, no_improve = state["best"], state["no_improve"]
            self.log(f"Reanudando desde la generación {start} (caché: {len(self.cache)} evaluaciones)")
        else:
            start, no_improve = 1, 0
            population = [self.space.sample(self.rng) for _ in range(self.cfg.population_size)]
            scored = [(g, self.evaluate(g, 0)) for g in population]
            best = max(scored, key=lambda t: t[1])
            best = {"genome": best[0], "fitness": best[1], "generation": 0}
            self._log_generation(0, scored)
            self._save_state(0, scored, best, 0)

        for gen in range(start, self.cfg.generations + 1):
            if no_improve >= self.cfg.patience:
                self.log(f"Parada temprana: {no_improve} generaciones sin mejora")
                break
            scored.sort(key=lambda t: t[1], reverse=True)
            # Elitismo: los mejores pasan sin cambios (no se re-evalúan: están en caché)
            children = [g for g, _ in scored[: self.cfg.elitism]]
            while len(children) < self.cfg.population_size:
                p1 = tournament(scored, self.cfg.tournament_k, self.rng)
                p2 = tournament(scored, self.cfg.tournament_k, self.rng)
                if self.rng.random() < self.cfg.crossover_prob:
                    child = crossover(p1, p2, self.space, self.cfg.blx_alpha, self.rng)
                else:
                    child = dict(p1)
                child = mutate(child, self.space, self.cfg.mutation_prob, self.cfg.mutation_sigma, self.rng)
                children.append(child)
            scored = [(g, self.evaluate(g, gen)) for g in children]
            gen_best = max(scored, key=lambda t: t[1])
            if gen_best[1] > best["fitness"]:
                best = {"genome": gen_best[0], "fitness": gen_best[1], "generation": gen}
                no_improve = 0
            else:
                no_improve += 1
            self._log_generation(gen, scored)
            self._save_state(gen, scored, best, no_improve)

        best["n_evaluations_total"] = len(self.cache)
        return best

    def _log_generation(self, gen: int, scored) -> None:
        fits = [f for _, f in scored]
        rec = {
            "generation": gen,
            "best": max(fits), "mean": sum(fits) / len(fits), "worst": min(fits),
            "diversity": self.space.diversity([g for g, _ in scored]),
            "unique_evaluations": len(self.cache),
        }
        self._append("generations.jsonl", rec)
        self.log(f"Generación {gen}: mejor {rec['best']:.4f} · media {rec['mean']:.4f} · "
                 f"peor {rec['worst']:.4f} · diversidad {rec['diversity']:.3f}")

    def top_unique(self, k: int) -> list[tuple[Genome, float]]:
        """Los k mejores genomas distintos evaluados en toda la búsqueda."""
        ranked = sorted(self.cache.values(), key=lambda v: v[0], reverse=True)[:k]
        return [(genome, fit) for fit, _, genome in ranked]


def _fmt(genome: Genome) -> str:
    return " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in genome.items())


def _rng_to_json(state):
    version, internal, gauss = state
    return [version, list(internal), gauss]


def _rng_from_json(data):
    version, internal, gauss = data
    return (version, tuple(internal), gauss)
