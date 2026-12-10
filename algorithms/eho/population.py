"""Seeded initialization of the EHO population."""

from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from algorithms.eho.config import EHOConfig


def initialize_population(
    config: EHOConfig, dimension: int
) -> tuple[NDArray[np.float64], np.random.Generator]:
    """Return positions and the run's RNG for use by subsequent operators.

    Positions have shape (n_clans, elephants_per_clan, dimension).
    positions[clan, elephant] gives one z vector. In a flattened population,
    clan and elephant indices are the quotient and remainder of division by
    elephants_per_clan, respectively.
    """
    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, Integral)
        or dimension < 1
    ):
        raise ValueError("dimension must be a positive integer")

    rng = np.random.default_rng(config.seed)
    population = rng.random((config.n_clans, config.elephants_per_clan, dimension))
    return population, rng
