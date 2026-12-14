import unittest
from types import SimpleNamespace

import numpy as np

from algorithms.eho.encoding import Encoding, OD, make_fitness, domain_travel_time
from algorithms.eho.variants import (
    astar_seed, generation_evaluations, initialize_variant, matriarch,
    separation_candidates, step_variant,
)
from paths.yen import yen, dijkstra, astar_oracle


class TestIntegration(unittest.TestCase):
    def test_evaluate_once_and_limits(self):
        calls = []
        codec = Encoding([(1, 2)], [OD(1, 2, 12, ((1, 2),)), OD(2, 1, 5, ())])
        def evaluate(net, demand, x):
            calls.append(x)
            return SimpleNamespace(tstt=3*x[(1, 2)])
        travel = domain_travel_time(codec, evaluate, None, None)
        result = make_fitness(codec, travel, [8], [10], 7, 11)([1])
        self.assertEqual(result, (93, 36, 5, 2, 1.5))
        self.assertEqual(calls, [{(1, 2): 12}])
        self.assertEqual(make_fitness(codec, travel, [8])([1]).violation, 0)

    def test_astar_bans(self):
        g = {0: {1: 1, 2: 2}, 1: {2: 1, 3: 1}, 2: {3: 1}}
        calls = []
        def astar(net, s, t, cost, h, weight, banned_edges, banned_nodes):
            self.assertEqual(weight, 1.)
            calls.append((banned_edges, banned_nodes))
            return SimpleNamespace(path=dijkstra(net, s, t, banned_edges, banned_nodes))
        got = yen(g, 0, 3, 4, astar_oracle(astar, g, None, None))
        self.assertEqual(got, yen(g, 0, 3, 4))
        self.assertTrue(any(nodes and edges for edges, nodes in calls))

    def test_astar_refuses_a_path_using_an_excluded_link(self):
        graph = {0: {1: 1}}

        def astar(*args, **kwargs):
            return SimpleNamespace(path=np.array([0, 1]))

        with self.assertRaisesRegex(ValueError, "banned"):
            yen(graph, 0, 1, 2, astar_oracle(astar, graph, None, None))

    def test_variant_formulas(self):
        center, best = np.array([.6, .4]), np.array([.2, .8])
        np.testing.assert_allclose(matriarch(center, best, .5, 'V3'), [.4, .6])
        np.testing.assert_allclose(matriarch(center, best, .5, 'V1'), [.3, .2])
        fresh, opp = separation_candidates(best, np.random.default_rng(11), 'V2')
        self.assertTrue(np.all((0 <= fresh) & (fresh <= 1)))
        np.testing.assert_allclose(opp, [.8, .2])

    def test_exact_astar_seed(self):
        codec = Encoding([(1, 2)], [OD(1, 2, 12, ((1, 2),))])
        np.testing.assert_equal(astar_seed(codec, [{(1, 2): 12}]), [1])
        self.assertIsNone(astar_seed(codec, [{(1, 2): 11}]))
        self.assertIsNone(astar_seed(codec, [{(1, 3, 2): 12}]))

    def test_v4_changes_one_elephant_and_falls_back_to_v1(self):
        paths = ((1, 2), (1, 3, 2))
        codec = Encoding([(1, 2), (1, 3), (3, 2)], [OD(1, 2, 12, paths)])

        def initialize(config, dimension):
            rng = np.random.default_rng(11)
            return rng.random((2, 3, dimension)), rng

        base, base_rng, used = initialize_variant(codec, None, "V1", initialize)
        self.assertFalse(used)
        warm, warm_rng, used = initialize_variant(
            codec, None, "V4", initialize, [{paths[0]: 9, paths[1]: 3}]
        )
        self.assertTrue(used)
        np.testing.assert_allclose(warm[0, 0], [.75, .25])
        np.testing.assert_array_equal(warm.reshape(-1, 2)[1:], base.reshape(-1, 2)[1:])
        self.assertEqual(base_rng.random(), warm_rng.random())
        fallback, _, used = initialize_variant(codec, None, "V4", initialize, [{paths[0]: 11}])
        self.assertFalse(used)
        np.testing.assert_array_equal(fallback, base)

    def test_variant_step_scores_both_v2_candidates_and_preserves_elites(self):
        config = SimpleNamespace(
            beta=.5, n_clans=1, n_separated=1, population_size=3, n_kel=1, lower=0.0, upper=1.0
        )
        old = np.array([[[.1], [.5], [.9]]])
        scores = old[:, :, 0].copy()
        seen = []

        def objective(z):
            seen.append(float(z[0]))
            return seen[-1]

        def baseline(*args):
            return np.array([[[.25], [.55], [.65]]])

        rng = np.random.default_rng(11)
        v2 = step_variant(old, scores, config, rng, "V2", objective, baseline)
        np.testing.assert_allclose(seen, [.25, .55, .65, .1])
        self.assertEqual(v2.evaluations, generation_evaluations(config, "V2"))
        np.testing.assert_allclose(v2.scores, [[.25, .1, .1]])
        np.testing.assert_allclose(v2.population[:, :, 0], v2.scores)
        v0 = step_variant(old, scores, config, rng, "V0", objective, baseline)
        self.assertEqual(v0.evaluations, 3)
        np.testing.assert_allclose(v0.scores, [[.25, .55, .65]])
        v3 = step_variant(old, scores, config, rng, "V3", objective, baseline)
        self.assertAlmostEqual(v3.population[0, 0, 0], .3)
        np.testing.assert_array_equal(old[:, :, 0], scores)
