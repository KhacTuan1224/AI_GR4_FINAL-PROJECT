"""TV2 solver tests. Traffic cases exercise the TV3 contract with controlled costs."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

import numpy as np
import pytest

from algorithms.eho import solver
from algorithms.eho.config import EHOConfig
from algorithms.eho.encoding import Encoding, OD, make_fitness
from algorithms.eho.solver import solve
from experiments.tv2_benchmarks import rastrigin, run_benchmark, sphere


SMALL = EHOConfig(n_clans=2, elephants_per_clan=3, seed=11)


@pytest.fixture
def codec():
    paths = ((1, 2), (1, 3, 2))
    return Encoding([(1, 2), (1, 3), (3, 2)], [OD(1, 2, 12, paths)])


@pytest.mark.parametrize("objective", [sphere, rastrigin])
@pytest.mark.parametrize("seed", [11, 23, 37])
def test_v0_matches_all_benchmark_generations(objective, seed):
    config = EHOConfig(seed=seed)
    expected = run_benchmark(objective, config, dimension=2, generations=100)
    result = solve(objective, config, dimension=2)

    assert result.variant == "V0"
    assert result.generations == 100
    assert result.evaluations == 5050
    assert len(result.history) == 101
    for progress, reference in zip(result.history, expected, strict=True):
        assert progress.generation == reference.generation
        assert progress.evaluations == reference.fitness_evaluations
        assert progress.population_best == pytest.approx(reference.population_best, abs=1e-12)
        assert progress.best_so_far == pytest.approx(reference.best_so_far, abs=1e-12)
    assert objective(result.best_z) == pytest.approx(result.best_score)


def test_v0_keeps_independent_best_and_computes_statistics(monkeypatch):
    initial = np.array([[[0.0, 0.25], [1.0, 0.75]]])
    rng = np.random.default_rng(11)
    monkeypatch.setattr(solver, "initialize_population", lambda config, dimension: (initial, rng))
    config = EHOConfig(n_clans=1, elephants_per_clan=2)
    objective = Mock(side_effect=[1, 3, 5, 4])
    result = solve(objective, config, dimension=2, max_generations=1)

    first, last = result.history
    assert first.mean == 2
    assert first.diversity == pytest.approx((0.5 + 0.25) / 2)
    assert last.mean == 4.5
    assert last.population_best == 4
    assert last.best_so_far == result.best_score == 1
    initial.fill(1)
    np.testing.assert_array_equal(result.best_z, [0.0, 0.25])
    assert objective.call_count == 4


def test_v1_reinserts_multiple_elites_once_with_ties(monkeypatch):
    config = EHOConfig(n_clans=1, elephants_per_clan=4, n_kel=2)
    # Elite scores 1 and 2 compete with 4 and 2. The latter tie keeps the new point.
    values = iter([1, 2, 3, 4, 4, 2, 1.5, 1.5])
    candidates = []

    def objective(z):
        candidates.append(z.copy())
        return next(values)

    step = Mock(wraps=solver.step_variant)
    monkeypatch.setattr(solver, "step_variant", step)
    result = solve(objective, config, dimension=2, max_generations=1)

    assert result.variant == "V1"
    step.assert_called_once()
    assert result.evaluations == len(candidates) == 8
    assert result.history[-1].mean == 1.5
    assert result.history[-1].population_best == 1
    survivors = np.array([candidates[0], *candidates[5:]])
    assert result.history[-1].diversity == pytest.approx(survivors.std(axis=0).mean())


@pytest.mark.parametrize(
    "variant,budget,used,steps",
    [
        ("V0", 6, 6, 0),
        ("V1", 13, 12, 1),
        ("V2", 13, 6, 0),
        ("V2", 14, 14, 1),
        ("V3", 12, 12, 1),
        ("V4", 12, 12, 1),
    ],
)
def test_full_step_budget_and_callbacks(codec, variant, budget, used, steps):
    config = replace(SMALL, n_kel=0 if variant == "V0" else 1)
    objective = Mock(side_effect=sphere)
    events = []
    result = solve(
        objective, config, codec=codec, variant=variant,
        max_generations=None, max_evaluations=budget, callback=events.append,
    )
    assert result.evaluations == objective.call_count == used
    assert result.generations == steps
    assert result.stop_reason == "max_evaluations"
    assert tuple(events) == result.history
    assert [row.generation for row in events] == list(range(steps + 1))
    assert events[0].evaluations == 6
    assert events[-1].evaluations == used
    with pytest.raises(FrozenInstanceError):
        events[-1].generation = 7


@pytest.mark.parametrize("count_type", [np.int8, np.uint8])
def test_v2_budget_with_narrow_numpy_counts(count_type):
    config = EHOConfig(
        n_clans=count_type(12),
        elephants_per_clan=count_type(13),
        n_separated=count_type(11),
        n_kel=count_type(1),
    )
    # Initialization costs 156 calls. One full V2 step costs 156 + 132.
    objective = Mock(return_value=0.0)
    result = solve(
        objective, config, variant="V2", dimension=2, max_evaluations=444, max_generations=2
    )
    assert result.stop_reason == "max_evaluations"
    assert result.generations == 1
    assert objective.call_count == result.evaluations == 444


@pytest.mark.parametrize("value", [1e308, -1e308])
def test_mean_stays_finite_for_large_finite_scores(value):
    result = solve(lambda z: value, SMALL, dimension=1, max_generations=1)
    for row in result.history:
        assert row.mean == pytest.approx(value)


@pytest.mark.parametrize(
    "limits,reason,steps",
    [
        ({"max_generations": 0, "max_evaluations": 6, "time_limit_s": 0}, "max_generations", 0),
        ({"max_evaluations": 12, "patience": 1}, "max_evaluations", 1),
        ({"patience": 1, "time_limit_s": 10}, "patience", 1),
        ({"time_limit_s": 0}, "time_limit_s", 0),
        ({"time_limit_s": 10}, "time_limit_s", 1),
    ],
)
def test_stop_priority_and_soft_deadline(monkeypatch, limits, reason, steps):
    clock = 0

    def objective(z):
        nonlocal clock
        clock += 1
        return 1.0

    monkeypatch.setattr(solver, "perf_counter", lambda: clock)
    result = solve(objective, SMALL, dimension=1, **limits)
    assert result.stop_reason == reason
    assert result.generations == steps
    assert result.elapsed_s == clock == 6 * (steps + 1)
    assert [row.elapsed_s for row in result.history] == [6 * (i + 1) for i in range(steps + 1)]


def test_patience_resets_only_for_strict_improvements():
    objective = Mock(side_effect=np.repeat([5, 5, 4, 6, 4], SMALL.population_size))
    result = solve(objective, SMALL, dimension=1, patience=2)
    assert result.stop_reason == "patience"
    assert result.generations == 4
    assert [row.best_so_far for row in result.history] == [5, 5, 4, 4, 4]


def test_v3_matches_directed_matriarch_and_repeats(codec):
    config = replace(SMALL, n_kel=1, beta=0.5)
    observed = []

    def objective(z):
        observed.append(z.copy())
        return z.sum()

    result = solve(objective, config, variant="V3", codec=codec, max_generations=1)
    old, updated = np.array(observed).reshape(2, 2, 3, 2)
    for clan, new_clan in zip(old, updated, strict=True):
        leader = clan.sum(axis=1).argmin()
        np.testing.assert_allclose(new_clan[leader], (clan.mean(axis=0) + clan[leader]) / 2)

    repeated = solve(objective, config, variant="V3", codec=codec, max_generations=1)
    np.testing.assert_array_equal(result.best_z, repeated.best_z)
    assert [replace(row, elapsed_s=0) for row in result.history] == [
        replace(row, elapsed_s=0) for row in repeated.history
    ]


@pytest.mark.parametrize("direct,used", [(9, True), (8, False)])
def test_v4_warm_start_and_fallback(codec, direct, used):
    config = replace(SMALL, n_kel=1)
    assignment = [{(1, 2): direct, (1, 3, 2): 3}]
    objective = Mock(return_value=1.0)
    result = solve(
        objective, config, codec=codec, variant="V4", assignment=assignment, max_generations=1
    )
    assert result.warm_start_used is used
    expected = [0.75, 0.25] if used else np.random.default_rng(config.seed).random(2)
    np.testing.assert_allclose(result.best_z, expected)
    for call in objective.call_args_list:
        assert codec.decode(call.args[0]).path_flows.sum() == pytest.approx(12)


def test_traffic_total_includes_both_penalties_once():
    codec = Encoding([(1, 2)], [OD(1, 2, 12, ((1, 2),)), OD(2, 1, 5, ())])
    travel_time = Mock(return_value=36.0)
    score = make_fitness(codec, travel_time, [8], hard_limits=[10], lambda_u=7, lambda_v=11)
    result = solve(lambda z: score(z).total, SMALL, codec=codec, max_generations=2)
    assert result.best_score == 36 + 7 * 5 + 11 * 2
    assert travel_time.call_count == result.evaluations == 18
    assert codec.decode(result.best_z).unmet == 5


@pytest.mark.parametrize(
    "options",
    [
        {"dimension": None},
        {"dimension": 0},
        {"dimension": True},
        {"dimension": 1.5},
        {"max_evaluations": 5},
        {"max_evaluations": True},
        {"max_generations": -1},
        {"max_generations": None},
        {"patience": 0},
        {"patience": 1.5},
        {"time_limit_s": float("nan")},
        {"time_limit_s": -1},
        {"time_limit_s": float("inf")},
        {"time_limit_s": True},
        {"variant": "V5"},
        {"variant": "V1"},
        {"assignment": []},
    ],
)
def test_invalid_settings_rejected_before_evaluation(options):
    objective = Mock()
    with pytest.raises(ValueError):
        solve(objective, SMALL, **({"dimension": 1} | options))
    objective.assert_not_called()


def test_incompatible_codec_and_variant_settings(codec):
    objective = Mock()
    config = replace(SMALL, n_kel=1)
    disconnected = Encoding([(1, 2)], [OD(2, 1, 5, ())])
    with pytest.raises(ValueError, match="No candidate paths"):
        solve(objective, config, codec=disconnected)
    with pytest.raises(ValueError, match="dimension"):
        solve(objective, config, codec=codec, dimension=1)
    with pytest.raises(ValueError, match="n_kel"):
        solve(objective, config, codec=codec, variant="V0")
    with pytest.raises(ValueError, match="codec"):
        solve(objective, config, dimension=2, variant="V4")
    objective.assert_not_called()


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), (1, 2), np.array([1])])
def test_non_scalar_or_invalid_scores(value):
    with pytest.raises(ValueError, match="finite real scalar"):
        solve(lambda z: value, SMALL, dimension=1)


def test_objective_and_callback_errors_propagate():
    with pytest.raises(RuntimeError, match="cost"):
        solve(Mock(side_effect=RuntimeError("cost")), SMALL, dimension=2)
    with pytest.raises(RuntimeError, match="progress"):
        solve(sphere, SMALL, dimension=2, callback=Mock(side_effect=RuntimeError("progress")))
