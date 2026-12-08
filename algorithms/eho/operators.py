"""Clan updating, matriarch updating, and separation on [0, 1]."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from algorithms.eho.config import EHOConfig


def update_population(
    population: ArrayLike,
    fitness: ArrayLike,
    config: EHOConfig,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Apply the three operators using the pre-update positions and fitness.

    fitness[clan, elephant] is a scalar to minimize. Ties are ranked in index
    order, so the first tied best is the matriarch and the tail of the ranking
    supplies the elephants to separate. The input arrays are left intact.
    """
    positions = np.asarray(population, dtype=float)
    scores = np.asarray(fitness, dtype=float)
    clan_shape = (config.n_clans, config.elephants_per_clan)

    if positions.ndim != 3 or positions.shape[:2] != clan_shape or positions.shape[2] < 1:
        raise ValueError("population must have shape (n_clans, elephants_per_clan, D), D > 0")
    if not np.all((0 <= positions) & (positions <= 1)):
        raise ValueError("population coordinates must be in [0, 1]")
    if scores.shape != clan_shape or np.any(np.isnan(scores)):
        raise ValueError("fitness must have shape (n_clans, elephants_per_clan) and no NaN")

    updated = np.empty_like(positions)
    for clan, new_clan, clan_scores in zip(positions, updated, scores, strict=True):
        ranking = np.argsort(clan_scores, kind="stable")
        matriarch = ranking[0]
        ordinary = np.arange(config.elephants_per_clan) != matriarch
        elephants = clan[ordinary]

        weights = rng.random(elephants.shape)
        new_clan[ordinary] = elephants + config.alpha * (clan[matriarch] - elephants) * weights
        new_clan[matriarch] = config.beta * clan.mean(axis=0)

        separated = ranking[-int(config.n_separated):]
        # On [0, 1], LB + (UB - LB) * r reduces to r.
        new_clan[separated] = rng.random((config.n_separated, clan.shape[1]))

    return np.clip(updated, 0.0, 1.0, out=updated)
