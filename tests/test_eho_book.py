"""EHO operators and TV3 variants checked against the book (ch. 12, Example 3 in section 12.5)."""

import unittest
from unittest.mock import Mock

import numpy as np

from algorithms.astar import incremental_assignment
from algorithms.eho.config import EHOConfig
from algorithms.eho.encoding import OD, Encoding, domain_travel_time, make_fitness
from algorithms.eho.operators import update_population
from algorithms.eho.variants import VARIANTS, run_variant, separation_candidates
from data.loader import read_network
from domain import evaluate
from paths.yen import yen


def rastrigin(x):
    x = np.asarray(x, dtype=float)
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


class TestBookExample(unittest.TestCase):
    """One clan of 5 elephants in 4 dimensions, alpha = 0.5, beta = 0.1, bounds [-5.12, 5.12]."""

    x = np.array([[[-2.542, -2.146, 1.199, -2.403],
                   [3.322, 4.943, 2.358, -1.599],
                   [0.870, -4.016, 4.161, 3.888],
                   [3.254, -2.450, 0.966, -4.890],
                   [-0.765, -1.918, -3.466, -3.290]]])
    config = EHOConfig(alpha=0.5, beta=0.1, n_clans=1, elephants_per_clan=5, n_separated=1,
                       lower=-5.12, upper=5.12)

    def setUp(self):
        self.fitness = np.array([[rastrigin(e) for e in self.x[0]]])
        rng = Mock()
        rng.random.side_effect = [
            np.array([[0.671, 0.459, 0.036, 0.901], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
            np.array([[0.706, 0.032, 0.277, 0.046]]),
        ]
        self.new = update_population(self.x, self.fitness, self.config, rng)[0]

    def test_step_four_fitness(self):
        np.testing.assert_allclose(self.fitness[0], [66.903, 92.995, 59.591, 73.720, 69.718], atol=1e-3)

    def test_step_seven_common_elephant_eq_12_1(self):
        np.testing.assert_allclose(self.new[0], [-1.397, -2.575, 1.252, 0.431], atol=1e-3)

    def test_step_seven_matriarch_eq_12_2_and_12_3(self):
        np.testing.assert_allclose(self.new[2], [0.083, -0.112, 0.104, -0.166], atol=1e-3)

    def test_step_seven_worst_elephant_eq_12_4(self):
        np.testing.assert_allclose(self.new[1], [2.815, -4.760, -2.007, -4.603], atol=1e-3)

    def test_step_eight_new_fitness(self):
        book = {0: 76.424, 1: 89.186, 2: 10.787}
        for j, value in book.items():
            rounded = np.round(self.new[j], 3)
            self.assertAlmostEqual(rastrigin(rounded), value, delta=2e-3)


class TestVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.demand = read_network("braess")
        graph = cls.net.adjacency_costs()
        ods = [OD(o, d, q, tuple(yen(graph, o, d, 3))) for (o, d), q in cls.demand]
        cls.codec = Encoding(cls.net.edge_keys, ods)
        score = make_fitness(cls.codec, domain_travel_time(cls.codec, evaluate, cls.net, cls.demand),
                             cls.net.capacity)
        cls.objective = staticmethod(lambda z: score(z).total)
        cls.astar = incremental_assignment(cls.net, cls.demand, 20, "SO")

    def test_separation_uses_eq_12_4_and_bounds(self):
        rng = Mock()
        rng.random.return_value = np.array([0.1, 0.9])
        fresh, opposite = separation_candidates(np.array([1.0, 4.0]), rng, "V2", -5.0, 5.0)
        np.testing.assert_allclose(fresh, [-3.9, 4.9])
        np.testing.assert_allclose(opposite, [-1.0, -4.0])

    def test_every_variant_runs_and_respects_the_budget(self):
        config = EHOConfig(n_clans=2, elephants_per_clan=5, n_kel=1, max_generations=1000,
                           max_evaluations=600)
        for variant in sorted(VARIANTS):
            with self.subTest(variant=variant):
                result, _ = run_variant(self.objective, self.codec, config, variant, self.astar.path_flows)
                self.assertLessEqual(result.evaluations, 600)
                self.assertEqual(result.stop_reason, "max_evaluations")
                best = [r.best for r in result.history]
                self.assertTrue(all(a >= b for a, b in zip(best, best[1:])))

    def test_v4_starts_from_astar_and_never_does_worse(self):
        config = EHOConfig(max_generations=30)
        result, warm = run_variant(self.objective, self.codec, config, "V4", self.astar.path_flows)
        self.assertTrue(warm)
        self.assertLessEqual(result.history[0].best, self.astar.metrics.tstt + 1e-9)
        self.assertLess(result.best_fitness, self.astar.metrics.tstt)

    def test_eho_beats_incremental_astar_on_braess(self):
        result, _ = run_variant(self.objective, self.codec, EHOConfig(max_generations=100), "V0")
        self.assertLess(result.best_fitness, 510)
        self.assertGreater(self.astar.metrics.tstt, 550)


if __name__ == "__main__":
    unittest.main()
