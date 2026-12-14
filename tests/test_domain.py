"""Kiểm thử domain/ và data/. Chạy: python -m unittest discover -s tests"""
import tempfile
import unittest
from math import inf, isclose

import numpy as np

from data.generators import braess, grid, random_geometric
from data.loader import load_siouxfalls, read_network, write_network
from data.scenarios import make_scenario
from domain import Demand, Edge, Network, derivative, evaluate, marginal_cost, travel_time
from domain.report import write_result


class TestDomain(unittest.TestCase):
    def test_bpr_and_marginal_cost(self):
        net = Network({1: (0, 0), 2: (1, 0)}, [Edge(1, 2, 10.0, 100.0)])
        x = np.array([50.0])
        self.assertTrue(isclose(travel_time(net, x)[0], 10 * (1 + 0.15 * 0.5 ** 4)))
        eps = 1e-5
        numeric = ((x + eps) * travel_time(net, x + eps) - (x - eps) * travel_time(net, x - eps)) / (2 * eps)
        self.assertTrue(isclose(marginal_cost(net, x)[0], numeric[0], rel_tol=1e-7))
        self.assertEqual(derivative(net, np.array([0.0]))[0], 0.0)
        self.assertTrue(np.all(marginal_cost(net, np.array([0.0, 1, 500])[:1]) >= net.t0))

    def test_evaluate_penalties(self):
        net = Network({1: (0, 0), 2: (1, 0)}, [Edge(1, 2, 1.0, 10.0, 0.0, 1.0, limit=5.0)])
        m = evaluate(net, Demand({(1, 2): 8}), {(1, 2): 8.0}, unmet=1.0, lambda_u=10, lambda_v=100)
        self.assertEqual((m.tstt, m.violation, m.objective, m.max_ratio), (8.0, 3.0, 318.0, 0.8))

    def test_network_validation(self):
        with self.assertRaises(ValueError):
            Network({1: (0, 0)}, [Edge(1, 2, 1, 1)])
        with self.assertRaises(ValueError):
            Network({1: (0, 0), 2: (0, 1)}, [Edge(1, 2, 1, 1), Edge(1, 2, 2, 1)])

    def test_txt_roundtrip(self):
        for net, demand in (braess(), grid(4, 3, seed=1), random_geometric(30, seed=2)):
            with tempfile.TemporaryDirectory() as tmp:
                write_network(f"{tmp}/{net.name}", net.with_limits(2.0), demand)
                net2, demand2 = read_network(f"{tmp}/{net.name}")
            self.assertEqual(net2.edge_keys, net.edge_keys)
            np.testing.assert_allclose(net2.t0, net.t0, rtol=1e-5)
            np.testing.assert_allclose(net2.limit, net.capacity * 2.0, rtol=1e-5)
            self.assertEqual(demand2.pairs, demand.pairs)

    def test_siouxfalls(self):
        net, demand = load_siouxfalls()
        self.assertEqual((net.n_nodes, net.n_edges, len(demand)), (24, 76, 528))
        self.assertEqual(demand.total, 360600.0)
        txt_net, txt_demand = read_network("siouxfalls")
        self.assertEqual(txt_net.edge_keys, net.edge_keys)
        self.assertEqual(txt_demand.total, demand.total)

    def test_scenarios(self):
        net, demand = grid(5, 5, n_od=5, seed=3)
        _, k1 = make_scenario("K1", net, demand)
        _, k2 = make_scenario("K2", net, demand)
        self.assertEqual(len(k1), 1)
        self.assertTrue(isclose(k2.total, 30 * k1.total))
        k4, _ = make_scenario("K4", net, demand, n_closed=3)
        self.assertEqual(k4.n_edges, net.n_edges - 3)
        k4b, _ = make_scenario("K4", net, demand, closed=[net.edge_keys[0]], capacity_factor=0.5)
        self.assertEqual(k4b.capacity[0], net.capacity[0] * 0.5)
        _, k5 = make_scenario("K5", net, demand, load=0.5)
        self.assertTrue(isclose(k5.total, demand.total * 0.5))
        k6, _ = make_scenario("K6", net, demand)
        self.assertTrue(np.all(k6.limit == net.capacity))
        self.assertTrue(np.all(net.limit == inf))

    def test_write_result(self):
        from algorithms.astar import incremental_assignment
        net, demand = braess()
        r = incremental_assignment(net, demand, 3)
        with tempfile.TemporaryDirectory() as tmp:
            text = write_result(f"{tmp}/r.txt", net, demand, r).read_text(encoding="utf-8")
        self.assertIn("[edges]", text)
        self.assertIn("[paths]", text)
        self.assertIn(f"tstt = {r.metrics.tstt:.6f}", text)


if __name__ == "__main__":
    unittest.main()
