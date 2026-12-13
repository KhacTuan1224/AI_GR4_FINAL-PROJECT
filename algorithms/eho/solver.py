"""Minimize a scalar objective with EHO on the unit hypercube."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from statistics import mean
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from algorithms.eho.config import EHOConfig
from algorithms.eho.encoding import Encoding
from algorithms.eho.operators import update_population
from algorithms.eho.population import initialize_population
from algorithms.eho.variants import (
    VARIANTS,
    generation_evaluations,
    initialize_variant,
    step_variant,
)


@dataclass(frozen=True, slots=True)
class Progress:
    """Statistics after selection, including the initial population at step 0."""

    generation: int
    evaluations: int
    population_best: float
    best_so_far: float
    mean: float
    diversity: float
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class EHOResult:
    best_z: NDArray[np.float64]
    best_score: float
    history: tuple[Progress, ...]
    stop_reason: str
    elapsed_s: float
    variant: str
    warm_start_used: bool

    @property
    def generations(self) -> int:
        return self.history[-1].generation

    @property
    def evaluations(self) -> int:
        return self.history[-1].evaluations


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _mean_score(scores: NDArray[np.float64]) -> float:
    # A sum can overflow even when every score and their average are finite.
    with np.errstate(over="ignore", invalid="ignore"):
        average = float(scores.mean())
    if isfinite(average):
        return average
    return mean(map(float, scores.flat))


def solve(
    objective: Callable[[NDArray[np.float64]], float],
    config: EHOConfig,
    *,
    dimension: int | None = None,
    codec: Encoding | None = None,
    variant: str | None = None,
    assignment: Sequence[Mapping[tuple[int, ...], float]] | None = None,
    max_generations: int | None = 100,
    max_evaluations: int | None = None,
    patience: int | None = None,
    time_limit_s: float | None = None,
    callback: Callable[[Progress], None] | None = None,
) -> EHOResult:
    """Run V0 by default, or V1 when n_kel is positive.

    Supply dimension for numerical objectives or codec for traffic assignment.
    For TV3's make_fitness, pass lambda z: score(z).total as the objective.
    V4 accepts one path-to-flow mapping per OD for an optional A* warm start.

    Each complete generation (including 0) emits one immutable progress record.
    Diversity is the mean of the per-coordinate population standard deviations
    (ddof=0). Only strict improvements reset patience. The time limit is soft:
    initialization and a step in progress always finish. Stop priority is
    max_generations, max_evaluations, patience, then time_limit_s.
    """
    if variant is None:
        variant = "V1" if config.n_kel else "V0"
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"Unknown EHO variant {variant!r}")
    if (variant == "V0") != (config.n_kel == 0):
        raise ValueError("V0 requires n_kel=0 and V1-V4 require n_kel>0")
    if variant == "V4" and codec is None:
        raise ValueError("V4 requires a codec")
    if assignment is not None and variant != "V4":
        raise ValueError("Only V4 accepts an A* assignment")

    if dimension is not None:
        dimension = _integer("dimension", dimension, 1)
    if codec is not None:
        if codec.dimension == 0:
            raise ValueError("No candidate paths: codec.dimension is zero")
        if dimension is not None and dimension != codec.dimension:
            raise ValueError("dimension must match codec.dimension")
        dimension = codec.dimension
    if dimension is None:
        raise ValueError("Provide dimension or codec")

    if max_generations is not None:
        max_generations = _integer("max_generations", max_generations, 0)
    if max_evaluations is not None:
        max_evaluations = _integer("max_evaluations", max_evaluations, config.population_size)
    if patience is not None:
        patience = _integer("patience", patience, 1)
    if time_limit_s is not None and (
        isinstance(time_limit_s, bool)
        or not isinstance(time_limit_s, Real)
        or not isfinite(time_limit_s)
        or time_limit_s < 0
    ):
        raise ValueError("time_limit_s must be finite and non-negative")
    if max_generations is None and max_evaluations is None and time_limit_s is None:
        raise ValueError("Set a generation, evaluation or time limit")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable")

    def evaluate(z: NDArray[np.float64]) -> float:
        value = objective(z)
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError("objective must return a finite real scalar")
        return float(value)

    start = perf_counter()
    if codec is None:
        population, rng = initialize_population(config, dimension)
        warm_start_used = False
    else:
        population, rng, warm_start_used = initialize_variant(
            codec, config, variant, initialize_population, assignment
        )

    scores = np.array([[evaluate(z) for z in clan] for clan in population])
    evaluations = config.population_size
    best_score = float("inf")
    last_improvement = 0
    history = []

    while True:
        generation = len(history)
        positions = population.reshape(config.population_size, dimension)
        winner = int(scores.argmin())
        population_best = float(scores.flat[winner])
        if population_best < best_score:
            best_z = positions[winner].copy()
            best_score = population_best
            last_improvement = generation

        progress = Progress(
            generation=generation,
            evaluations=evaluations,
            population_best=population_best,
            best_so_far=best_score,
            mean=_mean_score(scores),
            diversity=float(positions.std(axis=0).mean()),
            elapsed_s=perf_counter() - start,
        )
        history.append(progress)
        if callback is not None:
            callback(progress)

        elapsed = perf_counter() - start
        if max_generations is not None and generation >= max_generations:
            reason = "max_generations"
            break
        step_cost = generation_evaluations(config, variant)
        if max_evaluations is not None and evaluations + step_cost > max_evaluations:
            reason = "max_evaluations"
            break
        if patience is not None and generation - last_improvement >= patience:
            reason = "patience"
            break
        if time_limit_s is not None and elapsed >= time_limit_s:
            reason = "time_limit_s"
            break

        step = step_variant(population, scores, config, rng, variant, evaluate, update_population)
        population, scores = step.population, step.scores
        evaluations += step.evaluations

    return EHOResult(
        best_z=best_z,
        best_score=best_score,
        history=tuple(history),
        stop_reason=reason,
        elapsed_s=elapsed,
        variant=variant,
        warm_start_used=warm_start_used,
    )
