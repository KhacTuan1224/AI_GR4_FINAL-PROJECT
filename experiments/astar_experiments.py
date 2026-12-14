"""Thí nghiệm E1-E3 cho A*. Mỗi hàm trả về pandas.DataFrame và ghi CSV vào experiments/results/astar."""
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.astar import astar, incremental_assignment, make_heuristic
from algorithms.astar.heuristics import HEURISTICS
from data.loader import read_network
from domain import evaluate

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "astar"


def save(df, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return df


def timed(fn, repeats=3):
    """Chạy fn nhiều lần, trả về (kết quả lần cuối, thời gian trung vị theo giây)."""
    times, result = [], None
    for _ in range(repeats):
        start = perf_counter()
        result = fn()
        times.append(perf_counter() - start)
    return result, median(times)


def e1_heuristics(networks, n_packets=10, cost_type="SO", repeats=3):
    rows = []
    for name in networks:
        net, demand = read_network(name)
        for h in HEURISTICS:
            r, seconds = timed(lambda: incremental_assignment(net, demand, n_packets, cost_type, h), repeats)
            rows.append({"network": name, "heuristic": h, "tstt": r.metrics.tstt,
                         "expanded": r.stats["expanded"], "generated": r.stats["generated"],
                         "max_open": r.stats["max_open"], "time_s": seconds})
    df = pd.DataFrame(rows)
    zero = df[df.heuristic == "zero"].set_index("network")
    df["expanded_vs_zero_%"] = 100 * df.expanded / df.network.map(zero.expanded)
    df["time_vs_zero_%"] = 100 * df.time_s / df.network.map(zero.time_s)
    return save(df, "E1_heuristic")


def e1_single_search(networks, n_pairs=300, repeats=3):
    """Từng lần tìm đường riêng lẻ trên t0: tách riêng chi phí của A* khỏi phần cập nhật luồng."""
    rows = []
    for name in networks:
        net, _ = read_network(name)
        pairs = random_pairs(net, n_pairs)
        for h_name in HEURISTICS:
            h = make_heuristic(h_name, net)
            found, seconds = timed(lambda: [astar(net, s, t, heuristic=h) for s, t in pairs], repeats)
            rows.append({"network": name, "heuristic": h_name,
                         "avg_expanded": np.mean([r.n_expanded for r in found]),
                         "avg_cost": np.mean([r.cost for r in found]),
                         "ms_per_search": 1000 * seconds / n_pairs})
    df = pd.DataFrame(rows)
    zero = df[df.heuristic == "zero"].set_index("network")
    df["expanded_vs_zero_%"] = 100 * df.avg_expanded / df.network.map(zero.avg_expanded)
    df["time_vs_zero_%"] = 100 * df.ms_per_search / df.network.map(zero.ms_per_search)
    return save(df, "E1_single_search")


def random_pairs(network, n, seed=0):
    rng, nodes = random.Random(seed), sorted(network.nodes)
    return [tuple(rng.sample(nodes, 2)) for _ in range(n)]


def e2_single_search(networks, weights, n_pairs=200, heuristic="euclid"):
    """Từng lần tìm đường riêng lẻ trên t0: so với đường tối ưu (w = 1)."""
    rows = []
    for name in networks:
        net, _ = read_network(name)
        h, pairs = make_heuristic(heuristic, net), random_pairs(net, n_pairs)
        optimal = [astar(net, s, t, heuristic=h).cost for s, t in pairs]
        for w in weights:
            found = [astar(net, s, t, heuristic=h, weight=w) for s, t in pairs]
            ratios = np.array([r.cost / opt for r, opt in zip(found, optimal)])
            rows.append({"network": name, "weight": w,
                         "avg_expanded": np.mean([r.n_expanded for r in found]),
                         "avg_cost_ratio": ratios.mean(), "max_cost_ratio": ratios.max(),
                         "optimal_share_%": 100 * np.mean(ratios < 1 + 1e-9)})
    return save(pd.DataFrame(rows), "E2_weighted_search")


def e2_assignment(networks, weights, n_packets=10, cost_type="SO", heuristic="euclid", repeats=3):
    rows = []
    for name in networks:
        net, demand = read_network(name)
        for w in weights:
            r, seconds = timed(lambda: incremental_assignment(net, demand, n_packets, cost_type,
                                                              heuristic, w), repeats)
            rows.append({"network": name, "weight": w, "tstt": r.metrics.tstt,
                         "expanded": r.stats["expanded"], "time_s": seconds})
    df = pd.DataFrame(rows)
    base = df[df.weight == 1.0].set_index("network")
    df["tstt_gap_%"] = 100 * (df.tstt / df.network.map(base.tstt) - 1)
    df["expanded_vs_w1_%"] = 100 * df.expanded / df.network.map(base.expanded)
    return save(df, "E2_weighted_assignment")


def e3_packets(networks, packets, cost_types=("SO", "UE"), heuristic="euclid"):
    rows, histories = [], {}
    for name in networks:
        net, demand = read_network(name)
        for cost in cost_types:
            for n in packets:
                r = incremental_assignment(net, demand, n, cost, heuristic)
                histories[(name, cost, n)] = r.history
                rows.append({"network": name, "cost_type": cost, "N": n, "tstt": r.metrics.tstt,
                             "max_ratio": r.metrics.max_ratio, "astar_calls": r.stats["searches"],
                             "time_s": r.runtime})
    return save(pd.DataFrame(rows), "E3_packets"), histories


def beckmann(network, x):
    """Tích phân của t_e từ 0 đến x_e, cộng trên mọi cạnh. Nghiệm UE là điểm làm hàm này nhỏ nhất."""
    x = np.asarray(x, dtype=float)
    integral = x + network.alpha * x ** (network.beta + 1) / ((network.beta + 1) * network.capacity ** network.beta)
    return float(np.dot(network.t0, integral))


def braess_reference(kind="SO", step=0.01):
    """Duyệt hết mọi cách chia 6 xe lên 3 đường của Braess (bước 0.01).

    SO: chọn cách chia có TSTT nhỏ nhất. UE: chọn cách chia làm hàm Beckmann nhỏ nhất.
    """
    net, demand = read_network("braess")
    q, best = demand.total, (np.inf, None, None)
    for top in np.arange(0, q + 1e-9, step):
        for bridge in np.arange(0, q - top + 1e-9, step):
            bottom = q - top - bridge
            x = {(1, 2): top + bridge, (2, 4): top, (2, 3): bridge, (1, 3): bottom, (3, 4): bottom + bridge}
            tstt = evaluate(net, demand, x).tstt
            score = tstt if kind == "SO" else beckmann(net, [x[k] for k in net.edge_keys])
            if score < best[0]:
                best = (score, tstt, {"1-2-4": round(float(top), 2), "1-2-3-4": round(float(bridge), 2),
                                      "1-3-4": round(float(bottom), 2)})
    return {"kind": kind, "tstt": round(best[1], 4), "split": best[2]}
