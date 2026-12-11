"""TV3 hooks for TV2's population solver. V2–V4 each add one change to V1."""
from math import fsum, isclose
from typing import NamedTuple

import numpy as np

VARIANTS = frozenset(("V0", "V1", "V2", "V3", "V4"))


class Generation(NamedTuple):
    population: np.ndarray
    scores: np.ndarray
    evaluations: int


def matriarch(center, best, beta, variant):
    if not 0 <= beta <= 1:
        raise ValueError("beta outside [0,1]")
    if variant == "V3":
        return np.clip(center + beta * (best - center), 0, 1)
    return np.clip(beta * center, 0, 1)


def separation_candidates(outgoing, rng, variant):
    """V2 compares the opposite of the departing elephant with a fresh draw."""
    fresh = rng.random(outgoing.shape)
    return (fresh, 1.0 - outgoing) if variant == "V2" else (fresh,)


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


def step_variant(population, scores, config, rng, variant, objective, update_population):
    """Apply TV2's operators plus the selected variant and return scored survivors.

    objective returns a scalar to minimize. scores are the already measured
    fitness values for the current 3D population. The caller checks its remaining
    budget with generation_evaluations before starting this full step.
    """
    evaluations = generation_evaluations(config, variant)
    updated = update_population(population, scores, config, rng)
    if variant == "V3":
        leaders = np.argmin(scores, axis=1)
        for i, leader in enumerate(leaders):
            clan = population[i]
            updated[i, leader] = matriarch(clan.mean(axis=0), clan[leader], config.beta, variant)

    new_scores = np.array([objective(z) for clan in updated for z in clan], dtype=float)
    new_scores = new_scores.reshape(scores.shape)

    if variant == "V2":
        ranked = np.argsort(scores, axis=1, kind="stable")
        for i, ranking in enumerate(ranked):
            for j in ranking[-int(config.n_separated):]:
                # TV2 already generated and scored the random replacement.
                candidate = 1.0 - population[i, j]
                value = objective(candidate)
                if value < new_scores[i, j]:
                    updated[i, j], new_scores[i, j] = candidate, value

    if variant != "V0" and config.n_kel:
        old_flat = population.reshape(config.population_size, -1)
        new_flat = updated.reshape(config.population_size, -1)
        previous = scores.ravel()
        current = new_scores.ravel()
        elites = np.argsort(previous, kind="stable")[:int(config.n_kel)]
        worst = np.argsort(-current, kind="stable")[:int(config.n_kel)]
        for old, new in zip(elites, worst, strict=True):
            if previous[old] < current[new]:
                new_flat[new], current[new] = old_flat[old], previous[old]

    return Generation(updated, new_scores, evaluations)
