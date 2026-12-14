"""TV3 variants on top of the book's EHO. V1 = V0 + nKEL elitism; V2-V4 each add one change to V1.

V2: opposition, the departing elephant's opposite point competes with its Eq. 12.4 replacement.
V3: directed matriarch, center + beta * (best - center) instead of Eq. 12.2.
V4: one elephant starts from the A* assignment.
"""
from math import fsum, isclose
from typing import NamedTuple

import numpy as np

from algorithms.eho.operators import keep_elites, update_population
from algorithms.eho.population import initialize_population
from algorithms.eho.solver import solve

VARIANTS = frozenset(("V0", "V1", "V2", "V3", "V4"))


class Generation(NamedTuple):
    population: np.ndarray
    scores: np.ndarray
    evaluations: int


def matriarch(center, best, beta, variant, lower=0.0, upper=1.0):
    if not 0 <= beta <= 1:
        raise ValueError("beta outside [0,1]")
    if variant == "V3":
        return np.clip(center + beta * (best - center), lower, upper)
    return np.clip(beta * center, lower, upper)


def opposite(position, lower=0.0, upper=1.0):
    return lower + upper - position


def separation_candidates(outgoing, rng, variant, lower=0.0, upper=1.0):
    """Eq. 12.4 replacement, plus the opposite of the departing elephant for V2."""
    fresh = np.clip(lower + (upper - lower + 1) * rng.random(outgoing.shape), lower, upper)
    return (fresh, opposite(outgoing, lower, upper)) if variant == "V2" else (fresh,)


def astar_seed(codec, assignment):
    """Map per-OD A* path-flow dictionaries to one elephant, or return None.

    Input order matches codec.ods. Any positive flow outside the candidate
    set, partial service or an unrepresented OD precludes an exact warm start.
    """
    if len(assignment) != len(codec.ods):
        raise ValueError("One assignment dictionary per OD required")
    flows = []
    for od, used in zip(codec.ods, assignment):
        if any(not np.isfinite(v) or v < 0 for v in used.values()):
            raise ValueError("Invalid A* allocation")
        if any(v > 0 and path not in od.paths for path, v in used.items()):
            return None
        if not isclose(fsum(used.values()), od.demand, abs_tol=1e-9):
            return None
        flows.extend(used.get(path, 0.0) for path in od.paths)
    return codec.encode(flows)


def initialize_variant(codec, config, variant, initialize_population, assignment=None):
    """Use TV2 initialization. Return its population, RNG and the warm-start flag."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant}")
    population, rng = initialize_population(config, codec.dimension)
    warm = astar_seed(codec, assignment) if variant == "V4" and assignment is not None else None
    if warm is not None:
        population[0, 0] = warm
    return population, rng, warm is not None


def generation_evaluations(config, variant):
    """Number of objective calls needed to finish one full generation."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant}")
    extra = config.n_clans * config.n_separated if variant == "V2" else 0
    return int(config.population_size + extra)


def step_variant(population, scores, config, rng, variant, objective, update_population, leaders=None):
    """Apply TV2's operators plus the selected variant and return scored survivors.

    objective returns a scalar to minimize. scores are the already measured fitness
    values for the current 3D population; leaders are the clans' p_best (Eq. 12.1).
    """
    evaluations = generation_evaluations(config, variant)
    updated = update_population(population, scores, config, rng, leaders)
    if variant == "V3":
        for i, leader in enumerate(np.argmin(scores, axis=1)):
            clan = population[i]
            updated[i, leader] = matriarch(clan.mean(axis=0), clan[leader], config.beta, variant,
                                           config.lower, config.upper)

    new_scores = np.array([objective(z) for clan in updated for z in clan], dtype=float)
    new_scores = new_scores.reshape(scores.shape)

    if variant == "V2":
        ranked = np.argsort(scores, axis=1, kind="stable")
        for i, ranking in enumerate(ranked):
            for j in ranking[-int(config.n_separated):]:
                candidate = opposite(population[i, j], config.lower, config.upper)
                value = objective(candidate)
                if value < new_scores[i, j]:
                    updated[i, j], new_scores[i, j] = candidate, value

    if variant != "V0":
        updated, new_scores = keep_elites(population, scores, updated, new_scores, int(config.n_kel))
    return Generation(updated, new_scores, evaluations)


def run_variant(objective, codec, config, variant, assignment=None, callback=None):
    """Run one variant through TV2's solver (history, stopping rules, p_best memory).

    Returns (EHOResult, warm_started).
    """
    population, _, warm = initialize_variant(codec, config, variant, initialize_population, assignment)

    def step(current, fitness, rng, leaders):
        g = step_variant(current, fitness, config, rng, variant, objective, update_population, leaders)
        return g.population, g.scores, g.evaluations

    result = solve(objective, codec.dimension, config, callback, step=step, initial=population,
                   generation_cost=generation_evaluations(config, variant))
    return result, warm
