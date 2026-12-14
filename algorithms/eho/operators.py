"""Clan updating (Eq. 12.1-12.3), separating (Eq. 12.4) and optional nKEL elitism."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from algorithms.eho.config import EHOConfig


def update_population(
    population: ArrayLike,
    fitness: ArrayLike,
    config: EHOConfig,
    rng: np.random.Generator,
    leaders: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Apply the three operators using the pre-update positions and fitness.

    fitness[clan, elephant] is a scalar to minimize. leaders[clan] is p_best of
    Eq. 12.1, the best position the clan has achieved so far; without it the
    current matriarch is used (identical at generation 0). Ties are ranked in
    index order, so the first tied best is the matriarch and the tail of the
    ranking supplies the elephants to separate. The input arrays are left intact.
    """
    positions = np.asarray(population, dtype=float)
    scores = np.asarray(fitness, dtype=float)
    clan_shape = (config.n_clans, config.elephants_per_clan)
    low, high = config.lower, config.upper

    if positions.ndim != 3 or positions.shape[:2] != clan_shape or positions.shape[2] < 1:
        raise ValueError("population must have shape (n_clans, elephants_per_clan, D), D > 0")
    if not np.all((low <= positions) & (positions <= high)):
        raise ValueError("population coordinates must be in [lower, upper]")
    if scores.shape != clan_shape or np.any(np.isnan(scores)):
        raise ValueError("fitness must have shape (n_clans, elephants_per_clan) and no NaN")
    best = positions[np.arange(config.n_clans), np.argmin(scores, axis=1)] if leaders is None \
        else np.asarray(leaders, dtype=float)
    if best.shape != (config.n_clans, positions.shape[2]):
        raise ValueError("leaders must have shape (n_clans, D)")

    updated = np.empty_like(positions)
    for clan, new_clan, clan_scores, p_best in zip(positions, updated, scores, best, strict=True):
        ranking = np.argsort(clan_scores, kind="stable")
        matriarch = ranking[0]
        ordinary = np.arange(config.elephants_per_clan) != matriarch
        elephants = clan[ordinary]

        r = rng.random(elephants.shape)
        new_clan[ordinary] = elephants + config.alpha * (p_best - elephants) * r
        new_clan[matriarch] = config.beta * clan.mean(axis=0)

        separated = ranking[-int(config.n_separated):]
        draws = rng.random((int(config.n_separated), clan.shape[1]))
        new_clan[separated] = low + (high - low + 1) * draws

    return np.clip(updated, low, high, out=updated)


def keep_elites(
    old: NDArray[np.float64],
    old_fitness: NDArray[np.float64],
    new: NDArray[np.float64],
    new_fitness: NDArray[np.float64],
    n_kel: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """nKEL elitism: the n_kel best old elephants replace the n_kel worst new ones if better."""
    population, fitness = new.copy(), new_fitness.copy()
    if n_kel == 0:
        return population, fitness
    flat_old, flat_new = old.reshape(-1, old.shape[-1]), population.reshape(-1, old.shape[-1])
    old_scores, new_scores = old_fitness.ravel(), fitness.reshape(-1)
    elites = np.argsort(old_scores, kind="stable")[:n_kel]
    worst = np.argsort(-new_scores, kind="stable")[:n_kel]
    for elite, slot in zip(elites, worst, strict=True):
        if old_scores[elite] < new_scores[slot]:
            flat_new[slot], new_scores[slot] = flat_old[elite], old_scores[elite]
    return population, fitness
