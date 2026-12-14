"""Parameters of the standard EHO (Algorithm 11, Swarm Intelligence Algorithms: A Tutorial, ch. 12)."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real


def _is_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class EHOConfig:
    """lower/upper are [p_min, p_max]; max_generations is Gmax.

    n_kel = 0 runs the book's algorithm; n_kel > 0 adds the elitism of Wang et al. (2015).
    max_evaluations, stagnation_generations and time_limit are optional stopping rules (None = off).
    """

    alpha: float = 0.5
    beta: float = 0.1
    n_clans: int = 5
    elephants_per_clan: int = 10
    n_separated: int = 1
    n_kel: int = 0
    seed: int | None = 11
    lower: float = 0.0
    upper: float = 1.0
    max_generations: int = 50
    max_evaluations: int | None = None
    stagnation_generations: int | None = None
    time_limit: float | None = None

    def __post_init__(self) -> None:
        for name in ("alpha", "beta"):
            value = getattr(self, name)
            if not _is_real(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")

        for name in ("n_clans", "elephants_per_clan", "n_separated", "n_kel", "max_generations"):
            if not _is_int(getattr(self, name)):
                raise ValueError(f"{name} must be an integer")

        if self.n_clans < 1:
            raise ValueError("n_clans must be positive")
        if self.elephants_per_clan < 2:
            raise ValueError("elephants_per_clan must be at least 2")
        if not 1 <= self.n_separated < self.elephants_per_clan:
            raise ValueError("n_separated must leave at least one elephant in each clan")
        if not 0 <= self.n_kel < self.population_size:
            raise ValueError("n_kel must leave room for at least one new elephant")
        if self.seed is not None and (not _is_int(self.seed) or self.seed < 0):
            raise ValueError("seed must be None or a non-negative integer")

        if not (_is_real(self.lower) and _is_real(self.upper) and self.lower < self.upper):
            raise ValueError("lower and upper must be finite with lower < upper")
        if self.max_generations < 0:
            raise ValueError("max_generations must be non-negative")
        if self.max_evaluations is not None and (
            not _is_int(self.max_evaluations) or self.max_evaluations < self.population_size
        ):
            raise ValueError("max_evaluations must cover at least the initial population")
        if self.stagnation_generations is not None and (
            not _is_int(self.stagnation_generations) or self.stagnation_generations < 1
        ):
            raise ValueError("stagnation_generations must be a positive integer")
        if self.time_limit is not None and (not _is_real(self.time_limit) or self.time_limit <= 0):
            raise ValueError("time_limit must be a positive number of seconds")

    @property
    def population_size(self) -> int:
        return int(self.n_clans) * int(self.elephants_per_clan)
