"""Dựng bài toán EHO, đổi kết quả sang RunResult và bộ tham số mặc định (C08)."""
import unittest
from dataclasses import replace

from algorithms.astar import incremental_assignment
from algorithms.eho.defaults import DEFAULT_CONFIG, DEFAULT_K, DEFAULT_VARIANT, INDEPENDENT_VARIANT
from algorithms.eho.problem import build_problem, candidate_paths, to_run_result
from algorithms.eho.variants import VARIANTS, run_variant
from data.loader import read_network
from domain import evaluate


class TestProblem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.demand = read_network("grid_5x5")
        cls.astar = incremental_assignment(cls.net, cls.demand, 10, "SO")

    def test_candidates_contain_yen_paths_and_astar_paths(self):
        plain = candidate_paths(self.net, self.demand, 2)
        merged = candidate_paths(self.net, self.demand, 2, self.astar)
        for yen_paths, all_paths, used in zip(plain, merged, self.astar.path_flows):
            self.assertEqual(all_paths[:len(yen_paths)], yen_paths)
            self.assertTrue(set(used) <= set(all_paths))
            self.assertEqual(len(set(all_paths)), len(all_paths))

    def test_run_result_matches_shared_evaluate(self):
        problem = build_problem(self.net, self.demand, DEFAULT_K, self.astar)
        config = replace(DEFAULT_CONFIG, max_evaluations=1000)
        result, warm = run_variant(problem.objective, problem.codec, config, DEFAULT_VARIANT, self.astar.path_flows)
        converted = to_run_result(problem, result, DEFAULT_VARIANT)
        self.assertTrue(warm)
        self.assertAlmostEqual(converted.metrics.tstt, result.best_fitness, places=6)
        self.assertAlmostEqual(evaluate(self.net, self.demand, converted.edge_flows).tstt, result.best_fitness, places=6)
        for (od, q), used in zip(self.demand, converted.path_flows):
            self.assertAlmostEqual(sum(used.values()), q, places=6)
        self.assertLessEqual(converted.metrics.tstt, self.astar.metrics.tstt + 1e-9)

    def test_defaults(self):
        self.assertEqual((DEFAULT_CONFIG.alpha, DEFAULT_CONFIG.beta, DEFAULT_K), (1.0, 0.0, 2))
        self.assertTrue({DEFAULT_VARIANT, INDEPENDENT_VARIANT} <= VARIANTS)


if __name__ == "__main__":
    unittest.main()
