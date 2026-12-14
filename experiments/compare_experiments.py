"""E6: A* và EHO trên kịch bản K1-K6; E7: thời gian chạy theo kích thước mạng.

Mọi kết quả chấm bằng evaluate() dùng chung; CSV ghi vào experiments/results/compare.
"""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.astar import incremental_assignment
from algorithms.eho.defaults import DEFAULT_CONFIG, DEFAULT_K
from algorithms.eho.problem import build_problem, to_run_result
from algorithms.eho.variants import run_variant
from data.generators import random_geometric
from data.loader import read_network
from data.scenarios import SCENARIOS, busiest_closures, make_scenario

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "compare"
SEEDS = range(10)
# Ba cách chạy EHO: (tên, biến thể, có thêm đường A* vào tập ứng viên không)
EHO_METHODS = (("EHO V1 (chỉ Yen)", "V1", False), ("EHO V1 (Yen + A*)", "V1", True), ("EHO V4", "V4", True))


def save(df, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return df


def run_astar(network, demand, scenario):
    return incremental_assignment(network, demand, 20, "SO", hard_capacity=scenario == "K6")


def run_eho(network, demand, astar_result, variant, with_astar_paths, seeds=SEEDS, config=DEFAULT_CONFIG):
    """Chạy EHO với nhiều seed; trả về danh sách RunResult (đã chấm lại bằng evaluate())."""
    problem = build_problem(network, demand, DEFAULT_K, astar_result if with_astar_paths else None)
    runs = []
    for seed in seeds:
        result, _ = run_variant(problem.objective, problem.codec, replace(config, seed=seed), variant,
                                astar_result.path_flows)
        runs.append(to_run_result(problem, result, variant))
    return runs


def metric_row(runs):
    objective = np.array([r.metrics.objective for r in runs])
    return {"objective": objective.mean(), "objective_std": objective.std(),
            "tstt": np.mean([r.metrics.tstt for r in runs]), "unmet": np.mean([r.metrics.unmet for r in runs]),
            "violation": np.mean([r.metrics.violation for r in runs]),
            "max_ratio": np.mean([r.metrics.max_ratio for r in runs]), "time_s": np.mean([r.runtime for r in runs])}


def e6_scenarios(networks, scenarios=SCENARIOS, seeds=SEEDS):
    """networks: danh sách (tên mạng, top_k). Mục tiêu so sánh = TSTT + phạt (unmet, vượt sức chứa).

    K4 đóng 2 cạnh đông xe nhất của nghiệm A* ở K3 (vẫn giữ mọi cặp OD còn đường đi).
    """
    rows = []
    for name, top_k in networks:
        base, full_demand = read_network(name)
        _, k3_demand = make_scenario("K3", base, full_demand, top_k=top_k)
        k3_flows = run_astar(base, k3_demand, "K3").edge_flows
        for code in scenarios:
            closed = busiest_closures(base, k3_demand, k3_flows) if code == "K4" else None
            network, demand = make_scenario(code, base, full_demand, top_k=top_k, closed=closed)
            astar_result = run_astar(network, demand, code)
            reference = astar_result.metrics.objective
            rows.append({"network": name, "scenario": code, "method": "A*", **metric_row([astar_result]),
                         "gap_vs_astar_%": 0.0, "beat_astar": np.nan})
            for label, variant, with_paths in EHO_METHODS:
                runs = run_eho(network, demand, astar_result, variant, with_paths, seeds)
                objective = np.array([r.metrics.objective for r in runs])
                rows.append({"network": name, "scenario": code, "method": label, **metric_row(runs),
                             "gap_vs_astar_%": 100 * (objective.mean() / reference - 1),
                             "beat_astar": int((objective < reference - 1e-9).sum())})
    return save(pd.DataFrame(rows), "E6_scenarios")


def e7_scaling(sizes=(50, 100, 200, 400), graph_seeds=(0, 1, 2), n_od=10, eho_seed=0):
    """Đồ thị ngẫu nhiên n nút, cùng số cặp OD; đo thời gian A*, dựng bài toán EHO và chạy EHO V4."""
    rows = []
    for n in sizes:
        for graph_seed in graph_seeds:
            network, demand = random_geometric(n, n_od=n_od, seed=graph_seed)
            start = perf_counter()
            astar_result = incremental_assignment(network, demand, 20, "SO")
            astar_time = perf_counter() - start
            start = perf_counter()
            problem = build_problem(network, demand, DEFAULT_K, astar_result)
            build_time = perf_counter() - start
            result, _ = run_variant(problem.objective, problem.codec, replace(DEFAULT_CONFIG, seed=eho_seed), "V4",
                                    astar_result.path_flows)
            rows.append({"n_nodes": n, "n_edges": network.n_edges, "graph_seed": graph_seed,
                         "astar_time_s": astar_time, "astar_ms_per_search": 1000 * astar_time / astar_result.stats["searches"],
                         "astar_expanded": astar_result.stats["expanded"],
                         "eho_build_time_s": build_time, "eho_time_s": result.runtime,
                         "eho_us_per_eval": 1e6 * result.runtime / result.evaluations,
                         "dimension": problem.dimension,
                         "eho_gap_vs_astar_%": 100 * (result.best_fitness / astar_result.metrics.objective - 1)})
    return save(pd.DataFrame(rows), "E7_scaling")
