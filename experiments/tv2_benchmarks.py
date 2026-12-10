"""Run the TV2 fixed-generation EHO V0 benchmarks."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from algorithms.eho.config import EHOConfig
from algorithms.eho.operators import update_population
from algorithms.eho.population import initialize_population

DIMENSION = 2
GENERATIONS = 100
SEEDS = (11, 23, 37)


class Measurement(NamedTuple):
    generation: int
    fitness_evaluations: int
    population_best: float
    best_so_far: float


def sphere(z: NDArray[np.float64]) -> float:
    x = -5.12 + 10.24 * z
    return float(np.sum(x**2))


def rastrigin(z: NDArray[np.float64]) -> float:
    x = -5.12 + 10.24 * z
    return float(10 * x.size + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def run_benchmark(
    objective: Callable[[NDArray[np.float64]], float],
    config: EHOConfig,
    dimension: int,
    generations: int,
) -> list[Measurement]:
    if config.n_kel != 0:
        raise ValueError("The V0 benchmark requires n_kel=0")
    if generations < 0:
        raise ValueError("generations must be non-negative")

    population, rng = initialize_population(config, dimension)
    history = []
    evaluations = 0
    best_so_far = float("inf")

    for generation in range(generations + 1):
        scores = np.array([objective(z) for z in population.reshape(-1, dimension)])
        evaluations += scores.size
        population_best = float(scores.min())
        best_so_far = min(best_so_far, population_best)
        history.append(Measurement(generation, evaluations, population_best, best_so_far))

        if generation < generations:
            fitness = scores.reshape(population.shape[:2])
            population = update_population(population, fitness, config, rng)

    return history


def save_plot(name: str, runs: dict[int, list[Measurement]], output: Path) -> None:
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for seed, history in runs.items():
        axes.step(
            [row.generation for row in history],
            [row.best_so_far for row in history],
            where="post",
            label=f"Seed {seed}",
        )
    axes.set_yscale("symlog", linthresh=1e-5)
    axes.set(
        title=f"{name} convergence (EHO V0, D={DIMENSION})",
        xlabel="Generation",
        ylabel="Best fitness observed so far",
    )
    axes.grid(axis="y", alpha=0.25)
    axes.legend()
    figure.savefig(output, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/results/tv2")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    defaults = EHOConfig()
    csv_path = args.output_dir / "convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ("function", "seed", "dimension", "alpha", "beta", "n_clans",
             "elephants_per_clan", "n_separated", "n_kel", *Measurement._fields)
        )
        for name, objective in (("Sphere", sphere), ("Rastrigin", rastrigin)):
            runs = {}
            for seed in SEEDS:
                config = replace(defaults, seed=seed)
                history = run_benchmark(objective, config, DIMENSION, GENERATIONS)
                runs[seed] = history
                settings = (
                    name, seed, DIMENSION, config.alpha, config.beta, config.n_clans,
                    config.elephants_per_clan, config.n_separated, config.n_kel,
                )
                writer.writerows((*settings, *row) for row in history)
                initial, final = history[0], history[-1]
                print(
                    f"{name:9} seed={seed:2}: initial={initial.best_so_far:.9g}, "
                    f"final best={final.best_so_far:.9g}, "
                    f"evaluations={final.fitness_evaluations}"
                )
            save_plot(name, runs, args.output_dir / f"{name.lower()}.png")


if __name__ == "__main__":
    main()
