"""Chạy ở thư mục gốc: python -m unittest discover -s tests"""
import random
import unittest
from math import inf, isclose

import numpy as np

from algorithms.astar import (
    ALTHeuristic, astar, euclidean_heuristic, incremental_assignment, make_heuristic,
    manhattan_heuristic, path_cost,
)
from algorithms.astar.heuristics import HEURISTICS, shortest_distances
from data.generators import braess, grid, random_geometric
from domain import evaluate
from paths.yen import astar_oracle, dijkstra, yen


def t0_cost(network):
    return lambda u, v: network.edge(u, v).t0


def random_pairs(network, n, seed=0):
    rng, nodes = random.Random(seed), sorted(network.nodes)
    return [tuple(rng.sample(nodes, 2)) for _ in range(n)]


class TestSearch(unittest.TestCase):
    def test_dict_graph_matches_dijkstra(self):
        rng = random.Random(7)
        for _ in range(50):
            g = {u: {v: rng.randint(1, 9) for v in range(8) if v != u and rng.random() < 0.35}
                 for u in range(8)}
            s, t = rng.sample(range(8), 2)
            got, ref = astar(g, s, t), dijkstra(g, s, t, frozenset(), frozenset())
            if ref is None:
                self.assertIsNone(got.path)
            else:
                cost = lambda u, v: g[u][v]
                self.assertEqual(got.cost, path_cost(ref, cost))
                self.assertEqual(got.cost, path_cost(got.path, cost))

    def test_braess_shortest_path(self):
        net, _ = braess()
        r = astar(net, 1, 4, heuristic=euclidean_heuristic(net))
        self.assertEqual((r.path, r.cost), ([1, 2, 3, 4], 12.0))
        self.assertEqual((r.expanded_order[0], r.expanded_order[-1]), (1, 4))
        self.assertEqual(r.n_expanded, len(r.expanded_order))

    def test_heuristics_keep_optimal_cost_and_expand_less(self):
        for net, _ in (braess(), grid(5, 5, seed=1), grid(10, 10, seed=2), random_geometric(60, seed=3)):
            hs = {name: make_heuristic(name, net) for name in HEURISTICS}
            for s, t in random_pairs(net, 30):
                base = astar(net, s, t, t0_cost(net), hs["zero"])
                for name, h in hs.items():
                    r = astar(net, s, t, t0_cost(net), h)
                    self.assertTrue(isclose(r.cost, base.cost), (net.name, name, s, t))
                    self.assertLessEqual(r.n_expanded, base.n_expanded, (net.name, name))

    def test_heuristics_admissible_and_consistent(self):
        net, _ = grid(6, 6, seed=4)
        for h in (euclidean_heuristic(net), manhattan_heuristic(net), ALTHeuristic(net, 4)):
            for t in list(net.nodes)[::5]:
                true = shortest_distances(net, t, reverse=True)
                for v in net.nodes:
                    self.assertLessEqual(h(v, t), true[v] + 1e-9)
                for e in net.edges:
                    self.assertLessEqual(h(e.u, t), e.t0 + h(e.v, t) + 1e-9)

    def test_weighted_astar_bound(self):
        net, _ = random_geometric(100, seed=5)
        h, cost = euclidean_heuristic(net), t0_cost(net)
        for s, t in random_pairs(net, 20, seed=1):
            opt = astar(net, s, t, cost, h).cost
            for w in (1.2, 1.5, 2.0):
                r = astar(net, s, t, cost, h, weight=w)
                self.assertLessEqual(r.cost, w * opt + 1e-9)
                self.assertTrue(isclose(r.cost, path_cost(r.path, cost)))

    def test_bans_and_unreachable(self):
        net, _ = braess()
        self.assertEqual(astar(net, 1, 4, banned_edges={(2, 3)}).cost, 51.0)
        self.assertEqual(astar(net, 1, 4, banned_nodes={2}).path, [1, 3, 4])
        blocked = astar(net, 1, 4, banned_edges={(1, 2), (1, 3)})
        self.assertEqual((blocked.path, blocked.cost), (None, inf))
        self.assertFalse(astar(net, 4, 1).found)

    def test_invalid_weight(self):
        net, _ = braess()
        with self.assertRaises(ValueError):
            astar(net, 1, 4, weight=0.5)


class TestYenIntegration(unittest.TestCase):
    def test_yen_with_astar_matches_dijkstra(self):
        net, demand = grid(5, 5, seed=6)
        graph = net.adjacency_costs()
        oracle = astar_oracle(astar, net, t0_cost(net), euclidean_heuristic(net))
        cost = lambda u, v: graph[u][v]
        for o, d in demand.ods:
            got, ref = yen(graph, o, d, 5, oracle), yen(graph, o, d, 5)
            self.assertEqual([round(path_cost(p, cost), 9) for p in got],
                             [round(path_cost(p, cost), 9) for p in ref])


class TestAssignment(unittest.TestCase):
    def assert_conserved(self, net, demand, result):
        x = np.zeros(net.n_edges)
        for (o, d), used in zip(demand.ods, result.path_flows):
            for p, f in used.items():
                self.assertEqual((p[0], p[-1]), (o, d))
                for e in zip(p, p[1:]):
                    x[net.index[e]] += f
        served = sum(sum(u.values()) for u in result.path_flows)
        self.assertTrue(isclose(served + result.metrics.unmet, demand.total))
        np.testing.assert_allclose([result.edge_flows[k] for k in net.edge_keys], x, atol=1e-9)

    def test_conservation_and_history(self):
        net, demand = grid(5, 5, seed=8)
        for cost in ("SO", "UE"):
            r = incremental_assignment(net, demand, 8, cost)
            self.assert_conserved(net, demand, r)
            self.assertEqual(len(r.history), 8)
            self.assertTrue(isclose(r.history[-1], r.metrics.tstt))
            self.assertEqual(r.stats["searches"], 8 * len(demand))

    def test_heuristic_does_not_change_flows(self):
        for net, demand in (braess(), grid(5, 5, seed=9), grid(10, 10, seed=9)):
            base = incremental_assignment(net, demand, 5, "SO", "zero")
            for name in ("euclid", "manhattan", "alt"):
                r = incremental_assignment(net, demand, 5, "SO", name)
                self.assertEqual(r.edge_flows, base.edge_flows, (net.name, name))
                self.assertLessEqual(r.stats["expanded"], base.stats["expanded"])

    def test_braess_packets_and_cost_type(self):
        net, demand = braess()
        tstt = [incremental_assignment(net, demand, n, "SO").metrics.tstt for n in (1, 6, 60)]
        self.assertEqual(tstt[0], 6 * (61 + 16 + 61))
        self.assertLess(tstt[1], tstt[0])
        self.assertLess(tstt[2], tstt[1])
        ue = incremental_assignment(net, demand, 60, "UE").metrics.tstt
        self.assertLess(tstt[2], ue)

    def test_hard_capacity(self):
        net, demand = braess()
        limited = net.with_limits(1.0)
        r = incremental_assignment(limited, demand, 6, "SO", hard_capacity=True)
        self.assert_conserved(limited, demand, r)
        x = np.array([r.edge_flows[k] for k in limited.edge_keys])
        self.assertTrue(np.all(x <= limited.limit + 1e-9))
        self.assertEqual(r.metrics.violation, 0.0)
        self.assertGreater(r.metrics.unmet, 0.0)

    def test_record_expansions_and_callback(self):
        net, demand = braess()
        calls = []
        r = incremental_assignment(net, demand, 3, record_expansions=True,
                                   on_packet=lambda k, od, res, x: calls.append((k, od)))
        self.assertEqual(len(r.stats["expansions"]), 3)
        self.assertEqual(calls, [(1, (1, 4)), (2, (1, 4)), (3, (1, 4))])

    def test_result_matches_shared_evaluate(self):
        net, demand = random_geometric(50, seed=10)
        r = incremental_assignment(net, demand, 5)
        self.assertTrue(isclose(evaluate(net, demand, r.edge_flows).tstt, r.metrics.tstt))

    def test_v4_warm_start_from_astar(self):
        from algorithms.eho.encoding import Encoding, OD
        from algorithms.eho.variants import astar_seed
        net, demand = grid(5, 5, seed=11)
        r = incremental_assignment(net, demand, 4, "SO")
        ods = [OD(o, d, q, tuple(sorted(used, key=used.get, reverse=True)))
               for ((o, d), q), used in zip(demand, r.path_flows)]
        codec = Encoding(net.edge_keys, ods)
        z = astar_seed(codec, r.path_flows)
        self.assertIsNotNone(z)
        np.testing.assert_allclose(codec.decode(z).edge_flows, [r.edge_flows[k] for k in net.edge_keys])


if __name__ == "__main__":
    unittest.main()
