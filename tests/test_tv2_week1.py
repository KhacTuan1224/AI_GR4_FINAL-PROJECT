"""Acceptance checks for TV2 tasks B01-B04."""

import unittest
from unittest.mock import Mock

import numpy as np

from algorithms.eho.config import EHOConfig
from algorithms.eho.operators import update_population
from algorithms.eho.population import initialize_population
from experiments.tv2_benchmarks import rastrigin, run_benchmark, sphere


class TestEHOWeek1(unittest.TestCase):
    def test_config_rejects_invalid_values(self):
        invalid = (
            {"alpha": float("nan")},
            {"alpha": True},
            {"beta": float("inf")},
            {"beta": -0.01},
            {"n_clans": 0},
            {"n_clans": 2.5},
            {"elephants_per_clan": 1},
            {"n_separated": 0},
            {"n_separated": 3, "elephants_per_clan": 3},
            {"n_kel": 6, "n_clans": 2, "elephants_per_clan": 3},
            {"seed": -1},
            {"seed": False},
            {"seed": 7.0},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EHOConfig(**kwargs)

    def test_population_layout_and_seeded_stream(self):
        config = EHOConfig(n_clans=2, elephants_per_clan=3, seed=23)
        first, first_rng = initialize_population(config, 4)
        second, second_rng = initialize_population(config, 4)
        other_config = EHOConfig(seed=37, n_clans=2, elephants_per_clan=3)
        other, _ = initialize_population(other_config, 4)
        self.assertEqual(first.shape, (2, 3, 4))
        self.assertEqual(config.population_size, 6)
        self.assertTrue(np.all((0 <= first) & (first <= 1)))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))

        scores = np.sum(first**2, axis=2)
        updated = update_population(first, scores, config, first_rng)
        repeated = update_population(second, scores, config, second_rng)
        np.testing.assert_array_equal(updated, repeated)
        self.assertTrue(np.all((0 <= updated) & (updated <= 1)))

        for dimension in (0, -1, 1.5, True):
            with self.subTest(dimension=dimension), self.assertRaises(ValueError):
                initialize_population(config, dimension)

    def test_operators_match_hand_calculation_with_ties(self):
        config = EHOConfig(
            alpha=0.5, beta=0.5, n_clans=1, elephants_per_clan=4, n_separated=np.uint64(2)
        )
        original = np.array([[[0.2, 0.8], [0.4, 0.4], [0.8, 0.2], [1.0, 0.0]]])
        scores = np.ones((1, 4))
        rng = Mock()
        rng.random.side_effect = [
            np.array([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]]),
            np.array([[0.11, 0.22], [0.33, 0.44]]),
        ]

        updated = update_population(original, scores, config, rng)

        # Index 0 uses the old centroid (Eq. 12.2). Index 1 follows the old matriarch
        # with distinct draws for x and y (Eq. 12.1). Indices 2 and 3 are replaced
        # by p_min + (p_max - p_min + 1) * rand = 2 * rand on [0, 1] (Eq. 12.4).
        np.testing.assert_allclose(
            updated, [[[0.3, 0.175], [0.375, 0.55], [0.22, 0.44], [0.66, 0.88]]]
        )
        np.testing.assert_array_equal(
            original, [[[0.2, 0.8], [0.4, 0.4], [0.8, 0.2], [1.0, 0.0]]]
        )
        np.testing.assert_array_equal(scores, [[1.0, 1.0, 1.0, 1.0]])

    def test_objectives_at_known_points(self):
        optimum = np.array([0.5, 0.5])
        self.assertEqual(sphere(optimum), 0.0)
        self.assertEqual(rastrigin(optimum), 0.0)
        z = (np.array([0.5, -1.0]) + 5.12) / 10.24
        self.assertAlmostEqual(sphere(z), 1.25)
        self.assertAlmostEqual(rastrigin(z), 21.25)

    def test_benchmark_counts_calls_and_tracks_best_without_elitism(self):
        config = EHOConfig(n_clans=1, elephants_per_clan=2, seed=11)
        objective = Mock(side_effect=[0.0, 3.0, 4.0, 5.0, 2.0, 6.0])

        history = run_benchmark(objective, config, dimension=2, generations=2)

        self.assertEqual(objective.call_count, 6)
        self.assertEqual(
            history, [(0, 2, 0.0, 0.0), (1, 4, 4.0, 0.0), (2, 6, 2.0, 0.0)]
        )
        for call in objective.call_args_list:
            (position,) = call.args
            self.assertEqual(position.shape, (2,))
            self.assertTrue(np.all((0 <= position) & (position <= 1)))
