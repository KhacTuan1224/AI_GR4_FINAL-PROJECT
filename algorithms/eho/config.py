"""Parameters for Elephant Herding Optimization on the unit hypercube."""

from dataclasses import dataclass
from numbers import Integral, Real


@dataclass(frozen=True)
class EHOConfig:
    """The default configuration uses the V0 benchmark parameters."""

    alpha: float = 0.5
    beta: float = 0.1
    n_clans: int = 5
    elephants_per_clan: int = 10
    n_separated: int = 1
    n_kel: int = 0
    seed: int | None = 11

    def __post_init__(self) -> None:
        for name in ("alpha", "beta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")

        for name in ("n_clans", "elephants_per_clan", "n_separated", "n_kel"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
            # Use Python integers for population and evaluation budget arithmetic.
            object.__setattr__(self, name, int(value))

        if self.n_clans < 1:
            raise ValueError("n_clans must be positive")
        if self.elephants_per_clan < 2:
            raise ValueError("elephants_per_clan must be at least 2")
        if not 1 <= self.n_separated < self.elephants_per_clan:
            raise ValueError("n_separated must leave at least one elephant in each clan")
        if not 0 <= self.n_kel < self.population_size:
            raise ValueError("n_kel must leave room for at least one new elephant")

        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, Integral)
            or self.seed < 0
        ):
            raise ValueError("seed must be None or a non-negative integer")

    @property
    def population_size(self) -> int:
        return self.n_clans * self.elephants_per_clan
