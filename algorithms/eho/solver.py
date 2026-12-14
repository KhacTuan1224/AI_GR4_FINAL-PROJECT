"""Main loop of the standard EHO (Algorithm 11) with history, stopping rules and a GUI callback."""

from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from algorithms.eho.config import EHOConfig
from algorithms.eho.operators import keep_elites, update_population
from algorithms.eho.population import initialize_population

Objective = Callable[[NDArray[np.float64]], float]


@dataclass(frozen=True)
class GenerationRecord:
    generation: int
    evaluations: int
    best: float             # best fitness achieved so far (b(gen) in Listing 12.1)
    population_best: float
    mean: float             # mean fitness of the population (m(gen) in Listing 12.1)
    diversity: float        # mean distance of the elephants to the population centre


@dataclass
class EHOResult:
    best_position: NDArray[np.float64]
    best_fitness: float
    stop_reason: str
    runtime: float
    history: list[GenerationRecord] = field(default_factory=list)

    @property
    def generations(self) -> int:
        return self.history[-1].generation

    @property
    def evaluations(self) -> int:
        return self.history[-1].evaluations


def solve(
    objective: Objective,
    dimension: int,
    config: EHOConfig,
    callback: Callable[[GenerationRecord], bool | None] | None = None,
    step: Callable | None = None,
    initial: NDArray[np.float64] | None = None,
    generation_cost: int | None = None,
) -> EHOResult:
    """Minimize objective over [lower, upper]^dimension.

    callback(record) runs after every generation; returning True stops the run.
    step(population, fitness, rng, leaders) -> (population, fitness, evaluations) replaces the
    book's generation (used by the variants); initial replaces the random start positions;
    generation_cost is the number of evaluations one generation needs (default: population size).
    """
    start = perf_counter()
    population, rng = initialize_population(config, dimension)
    if initial is not None:
        if np.shape(initial) != population.shape:
            raise ValueError("initial must have shape (n_clans, elephants_per_clan, dimension)")
        population = np.array(initial, dtype=float)
    step = step or partial(book_step, objective, config)
    cost = generation_cost or config.population_size

    fitness = evaluate(objective, population)
    evaluations = fitness.size
    clan_best, clan_best_fitness = clan_leaders(population, fitness)
    best_position, best_fitness = global_best(clan_best, clan_best_fitness)
    history = [record(0, evaluations, best_fitness, population, fitness)]
    stagnant = 0

    while not (reason := stop_reason(config, history[-1], stagnant, perf_counter() - start, cost)):
        population, fitness, used = step(population, fitness, rng, clan_best)
        evaluations += used

        clan_best, clan_best_fitness = clan_leaders(population, fitness, clan_best, clan_best_fitness)
        candidate, candidate_fitness = global_best(clan_best, clan_best_fitness)
        stagnant = 0 if candidate_fitness < best_fitness else stagnant + 1
        if candidate_fitness < best_fitness:
            best_position, best_fitness = candidate, candidate_fitness

        history.append(record(history[-1].generation + 1, evaluations, best_fitness, population, fitness))
        if callback is not None and callback(history[-1]):
            reason = "callback"
            break

    return EHOResult(best_position.copy(), best_fitness, reason, perf_counter() - start, history)


def book_step(objective, config, population, fitness, rng, leaders):
    """One generation of Algorithm 11 (lines 15-34), plus nKEL elitism when n_kel > 0."""
    new = update_population(population, fitness, config, rng, leaders)
    new_fitness = evaluate(objective, new)
    population, fitness = keep_elites(population, fitness, new, new_fitness, config.n_kel)
    return population, fitness, new_fitness.size


def evaluate(objective: Objective, population: NDArray[np.float64]) -> NDArray[np.float64]:
    flat = population.reshape(-1, population.shape[-1])
    return np.array([objective(z) for z in flat], dtype=float).reshape(population.shape[:2])


def clan_leaders(population, fitness, previous=None, previous_fitness=None):
    """p_best of each clan: keep the old one unless the clan found a better elephant (lines 30-33)."""
    index = np.argmin(fitness, axis=1)
    rows = np.arange(len(index))
    positions, scores = population[rows, index].copy(), fitness[rows, index].copy()
    if previous is not None:
        keep = previous_fitness <= scores
        positions[keep], scores[keep] = previous[keep], previous_fitness[keep]
    return positions, scores


def global_best(clan_best, clan_best_fitness):
    best = int(np.argmin(clan_best_fitness))
    return clan_best[best].copy(), float(clan_best_fitness[best])


def record(generation, evaluations, best, population, fitness) -> GenerationRecord:
    flat = population.reshape(-1, population.shape[-1])
    diversity = float(np.linalg.norm(flat - flat.mean(axis=0), axis=1).mean())
    return GenerationRecord(generation, evaluations, best, float(fitness.min()),
                            float(fitness.mean()), diversity)


def stop_reason(config: EHOConfig, last: GenerationRecord, stagnant: int, elapsed: float, cost: int) -> str:
    if last.generation >= config.max_generations:
        return "max_generations"
    if config.max_evaluations is not None and last.evaluations + cost > config.max_evaluations:
        return "max_evaluations"
    if config.stagnation_generations is not None and stagnant >= config.stagnation_generations:
        return "stagnation"
    if config.time_limit is not None and elapsed >= config.time_limit:
        return "time_limit"
    return ""
