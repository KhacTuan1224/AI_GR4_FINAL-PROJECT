"""B07: EHO core vs. Algorithm 11 and Eq. 12.1-12.4 of the course book."""

import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from algorithms.eho.config import EHOConfig
from algorithms.eho.operators import keep_elites, update_population
from algorithms.eho.population import initialize_population
from algorithms.eho.solver import clan_leaders, solve
from experiments.tv2_benchmarks import sphere


def mock_rng(*draws):
    rng = Mock()
    rng.random.side_effect = [np.array(d, dtype=float) for d in draws]
    return rng


class TestConfig(unittest.TestCase):
    def test_rejects_invalid_bounds_and_stopping_rules(self):
        invalid = (
            {"lower": 1.0, "upper": 1.0},
            {"upper": float("inf")},
            {"max_generations": -1},
            {"max_generations": 2.0},
            {"max_evaluations": 49},
            {"stagnation_generations": 0},
            {"time_limit": 0},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EHOConfig(**kwargs)

    def test_population_respects_bounds(self):
        config = EHOConfig(lower=-5.0, upper=5.0, seed=3)
        population, _ = initialize_population(config, 6)
        self.assertTrue(np.all((-5 <= population) & (population <= 5)))
        self.assertLess(population.min(), -4)
        self.assertGreater(population.max(), 4)


class TestOperators(unittest.TestCase):
    config = EHOConfig(alpha=0.5, beta=0.5, n_clans=1, elephants_per_clan=3, n_separated=1)
    clan = np.array([[[0.2, 0.6], [0.4, 0.4], [0.9, 0.8]]])
    scores = np.array([[1.0, 2.0, 3.0]])

    def test_clan_update_follows_leader_achieved_so_far(self):
        leaders = np.array([[0.0, 1.0]])
        rng = mock_rng([[0.5, 0.5], [1.0, 1.0]], [[0.25, 0.25]])
        new = update_population(self.clan, self.scores, self.config, rng, leaders)
        # Eq. 12.1 for elephant 1: 0.4 + 0.5 * (leader - 0.4) * 0.5
        np.testing.assert_allclose(new[0, 1], [0.3, 0.55])

    def test_matriarch_moves_to_beta_times_centre(self):
        rng = mock_rng([[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0]])
        new = update_population(self.clan, self.scores, self.config, rng)
        # Eq. 12.2-12.3: 0.5 * mean of the old clan
        np.testing.assert_allclose(new[0, 0], 0.5 * self.clan[0].mean(axis=0))

    def test_worst_elephant_uses_eq_12_4_then_clips(self):
        config = replace(self.config, lower=-5.0, upper=5.0)
        rng = mock_rng([[0.0, 0.0], [0.0, 0.0]], [[0.1, 0.99]])
        new = update_population(self.clan, self.scores, config, rng)
        # -5 + (5 - (-5) + 1) * r: 0.1 -> -3.9, 0.99 -> 5.89 clipped to 5
        np.testing.assert_allclose(new[0, 2], [-3.9, 5.0])

    def test_rejects_wrong_leader_shape(self):
        with self.assertRaises(ValueError):
            update_population(self.clan, self.scores, self.config, mock_rng(), np.zeros((2, 2)))

    def test_keep_elites(self):
        old, old_fit = np.array([[[0.1], [0.2]]]), np.array([[1.0, 5.0]])
        new, new_fit = np.array([[[0.3], [0.4]]]), np.array([[2.0, 9.0]])
        population, fitness = keep_elites(old, old_fit, new, new_fit, 1)
        np.testing.assert_array_equal(population, [[[0.3], [0.1]]])
        np.testing.assert_array_equal(fitness, [[2.0, 1.0]])
        same, _ = keep_elites(old, old_fit, new, new_fit, 0)
        np.testing.assert_array_equal(same, new)
        np.testing.assert_array_equal(new, [[[0.3], [0.4]]])


class TestSolver(unittest.TestCase):
    def test_history_counts_and_best_never_worsens(self):
        config = EHOConfig(n_clans=2, elephants_per_clan=5, max_generations=30, seed=5)
        result = solve(sphere, 3, config)
        self.assertEqual(result.stop_reason, "max_generations")
        self.assertEqual(result.generations, 30)
        self.assertEqual([r.evaluations for r in result.history], [10 * (g + 1) for g in range(31)])
        best = [r.best for r in result.history]
        self.assertTrue(all(a >= b for a, b in zip(best, best[1:])))
        self.assertEqual(best[-1], min(r.population_best for r in result.history))
        self.assertEqual(result.best_fitness, sphere(result.best_position))

    def test_seed_makes_runs_repeatable(self):
        config = EHOConfig(max_generations=10, seed=7)
        first, second = solve(sphere, 2, config), solve(sphere, 2, config)
        other = solve(sphere, 2, replace(config, seed=8))
        self.assertEqual(first.history, second.history)
        self.assertNotEqual(first.history, other.history)

    def test_stopping_rules(self):
        base = EHOConfig(max_generations=1000)
        cases = {
            "max_evaluations": replace(base, max_evaluations=120),
            "stagnation": replace(base, stagnation_generations=3),
            "time_limit": replace(base, time_limit=1e-9),
        }
        flat = lambda z: 1.0
        for reason, config in cases.items():
            with self.subTest(reason=reason):
                result = solve(flat, 2, config)
                self.assertEqual(result.stop_reason, reason)
        self.assertEqual(solve(flat, 2, cases["max_evaluations"]).evaluations, 100)
        self.assertEqual(solve(flat, 2, cases["stagnation"]).generations, 3)

    def test_callback_can_stop_the_run(self):
        seen = []
        result = solve(sphere, 2, EHOConfig(), lambda r: seen.append(r.generation) or r.generation == 4)
        self.assertEqual((result.stop_reason, result.generations, seen), ("callback", 4, [1, 2, 3, 4]))

    def test_clan_leader_kept_until_improved(self):
        previous, previous_fit = np.array([[0.1], [0.2]]), np.array([1.0, 5.0])
        population = np.array([[[0.7], [0.8]], [[0.3], [0.4]]])
        fitness = np.array([[3.0, 4.0], [2.0, 6.0]])
        positions, scores = clan_leaders(population, fitness, previous, previous_fit)
        np.testing.assert_array_equal(positions, [[0.1], [0.3]])
        np.testing.assert_array_equal(scores, [1.0, 2.0])

    def test_elitism_keeps_population_best_monotone(self):
        result = solve(sphere, 4, EHOConfig(n_kel=2, max_generations=40, seed=1))
        values = [r.population_best for r in result.history]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_converges_on_sphere(self):
        result = solve(sphere, 2, EHOConfig(max_generations=100, seed=11))
        self.assertLess(result.best_fitness, result.history[0].best / 10)
        self.assertLess(result.best_fitness, 0.05)


if __name__ == "__main__":
    unittest.main()
