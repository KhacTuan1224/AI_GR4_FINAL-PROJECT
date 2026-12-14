"""Thí nghiệm E4 (độ nhạy tham số) và E5 (so sánh biến thể V0-V4) của EHO.

Mọi lần chạy dùng cùng ngân sách số lần đánh giá và cùng tập đường ứng viên; kết quả ghi CSV vào
experiments/results/eho.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.astar import incremental_assignment
from algorithms.eho.config import EHOConfig
from algorithms.eho.defaults import DEFAULT_CONFIG
from algorithms.eho.problem import build_problem
from algorithms.eho.variants import run_variant
from data.loader import read_network

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "eho"
SEEDS = range(10)
BUDGET = DEFAULT_CONFIG.max_evaluations
BASE = EHOConfig(alpha=0.5, beta=0.1, n_clans=5, elephants_per_clan=10, n_separated=1, n_kel=2,
                 max_generations=DEFAULT_CONFIG.max_generations, max_evaluations=BUDGET)


@dataclass
class Case:
    name: str
    problem: object
    astar: object       # RunResult của A* (SO, N = 20): mốc so sánh và điểm khởi tạo của V4


def save(df, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return df


def load_case(network_name, top_k=None, k=3, with_astar_paths=True):
    """with_astar_paths: thêm các đường A* đã dùng vào tập ứng viên (cần cho V4)."""
    network, demand = read_network(network_name)
    if top_k:
        demand = demand.top(top_k)
    reference = incremental_assignment(network, demand, 20, "SO")
    label = f"{network_name}" + (f" (top {top_k} OD)" if top_k else "")
    problem = build_problem(network, demand, k, reference if with_astar_paths else None)
    return Case(label, problem, reference)


def run(case, config, variant, seeds=SEEDS):
    """Chạy một cấu hình với nhiều seed; trả về danh sách EHOResult."""
    return [run_variant(case.problem.objective, case.problem.codec, replace(config, seed=s), variant,
                        case.astar.path_flows)[0] for s in seeds]


def summarize(results, reference):
    best = np.array([r.best_fitness for r in results])
    return {"mean_tstt": best.mean(), "std_tstt": best.std(), "min_tstt": best.min(),
            "max_tstt": best.max(), "gap_vs_astar_%": 100 * (best.mean() / reference - 1),
            "std_vs_astar_%": 100 * best.std() / reference,
            "beat_astar": int((best < reference).sum()), "time_s": np.mean([r.runtime for r in results])}


E4_GRID = {
    "alpha": [0.25, 0.5, 0.75, 1.0],
    "beta": [0.0, 0.1, 0.5, 1.0],
    "n_clans": [2, 5, 10],
    "n_separated": [1, 2, 3],
    "K": [2, 3, 5, 10],
}


def e4_sensitivity(network_name="siouxfalls", top_k=30, variant="V1", grid=E4_GRID, seeds=SEEDS):
    """Đổi lần lượt từng tham số quanh cấu hình gốc BASE, giữ nguyên các tham số còn lại."""
    base_case = load_case(network_name, top_k, k=3)
    rows = []
    for param, values in grid.items():
        for value in values:
            case, config = base_case, BASE
            if param == "K":
                case = load_case(network_name, top_k, k=value)
            elif param == "n_clans":
                config = replace(BASE, n_clans=value, elephants_per_clan=BASE.population_size // value)
            else:
                config = replace(BASE, **{param: value})
            results = run(case, config, variant, seeds)
            rows.append({"param": param, "value": value, "dimension": case.problem.dimension,
                         **summarize(results, case.astar.metrics.tstt)})
    return save(pd.DataFrame(rows), "E4_sensitivity")


def e5_variants(cases, config, variants=("V0", "V1", "V2", "V3", "V4"), seeds=SEEDS):
    """So sánh V0-V4 với cùng cấu hình và ngân sách. V0 chạy đúng sách nên không có elitism.

    Trả về (bảng tổng hợp, bảng từng seed, đường hội tụ trung bình).
    """
    rows, per_seed, curves = [], [], {}
    for case in cases:
        reference = case.astar.metrics.tstt
        for variant in variants:
            cfg = replace(config, n_kel=0) if variant == "V0" else config
            results = run(case, cfg, variant, seeds)
            curves[(case.name, variant)] = mean_curve(results)
            reach = [e for e in (first_reach(r, reference) for r in results) if e is not None]
            rows.append({"network": case.name, "variant": variant, "astar_tstt": reference,
                         **summarize(results, reference),
                         "evals_to_reach_astar": np.mean(reach) if reach else np.nan})
            per_seed += [{"network": case.name, "variant": variant, "seed": s, "best_tstt": r.best_fitness}
                         for s, r in zip(seeds, results)]
    save(pd.DataFrame(per_seed), "E5_runs")
    return save(pd.DataFrame(rows), "E5_variants"), pd.DataFrame(per_seed), curves


def mean_curve(results, points=50):
    """Giá trị tốt nhất trung bình theo số lần đánh giá (nội suy về cùng lưới để lấy trung bình)."""
    grid = np.linspace(results[0].history[0].evaluations, BUDGET, points)
    values = [np.interp(grid, [h.evaluations for h in r.history], [h.best for h in r.history]) for r in results]
    return grid, np.mean(values, axis=0)


def first_reach(result, target):
    return next((h.evaluations for h in result.history if h.best <= target), None)
