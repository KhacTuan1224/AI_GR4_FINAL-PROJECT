import unittest
from itertools import permutations
import random

import numpy as np

from algorithms.eho.encoding import Encoding, OD
from paths.yen import yen


class TestWeek1(unittest.TestCase):
    def test_independent_path_oracle(self):
        for seed in range(20):
            rng = random.Random(seed)
            g = {u: {v: rng.randrange(4) for v in range(6)
                     if v != u and rng.random() < 0.37} for u in range(6)}
            cost = lambda p: sum(g[u][v] for u, v in zip(p, p[1:]))
            all_paths = [(0,) + mid + (5,) for r in range(5)
                         for mid in permutations(range(1, 5), r)]
            valid = [p for p in all_paths if all(v in g[u] for u, v in zip(p, p[1:]))]
            got = yen(g, 0, 5, 5)
            self.assertEqual(list(map(cost, got)), sorted(map(cost, valid))[:5])
            self.assertEqual(len(got), len(set(got)))
            self.assertTrue(set(got) <= set(valid))

    def test_unreachable_and_trivial(self):
        self.assertEqual(yen({0: {}}, 0, 1, 3), [])
        self.assertEqual(yen({0: {}}, 0, 0, 3), [(0,)])

    def test_invalid_cost_or_k(self):
        for graph, k in [({0: {1: -1}}, 1), ({}, 0)]:
            with self.assertRaises(ValueError):
                yen(graph, 0, 1, k)

    def setUp(self):
        self.codec = Encoding([(1, 2), (2, 3), (1, 3), (3, 4)], [
            OD(1, 4, 120, ((1, 2, 3, 4), (1, 3, 4))),
            OD(3, 4, 30, ((3, 4),)), OD(4, 1, 7, ()), OD(1, 3, 0, ((1, 3),))])

    def test_shared_edge_and_unmet(self):
        d = self.codec.decode([.75, .25, .3, 1])
        np.testing.assert_allclose(d.edge_flows, [90, 90, 30, 150])
        self.assertEqual(d.unmet, 7)
        np.testing.assert_allclose(self.codec.decode(self.codec.encode(d.path_flows)).path_flows, d.path_flows)

    def test_zero_block_and_scaling(self):
        np.testing.assert_allclose(self.codec.decode([0, 0, 0, 0]).path_flows, [60, 60, 30, 0])
        np.testing.assert_allclose(self.codec.decode([1, .5, .9, 0]).edge_flows,
                                   self.codec.decode([.2, .1, .2, 0]).edge_flows)

    def test_all_disconnected(self):
        c = Encoding([(1, 2)], [OD(2, 1, 9, ())])
        np.testing.assert_equal(c.decode([]).edge_flows, [0])
        self.assertEqual(c.decode([]).unmet, 9)

    def test_reject_invalid_inputs(self):
        for z in [[.1], [0, float("nan"), 1, 0], [1.2, 0, 1, 0]]:
            with self.assertRaises(ValueError):
                self.codec.decode(z)
        with self.assertRaises(ValueError):
            self.codec.encode([10, 10, 30, 0])
        with self.assertRaises(ValueError):
            Encoding([(1, 2)], [OD(1, 3, 5, ((1, 3),))])
