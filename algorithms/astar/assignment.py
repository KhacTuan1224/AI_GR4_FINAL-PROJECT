"""Phân luồng tăng dần: mỗi cặp OD chia thành N gói, các gói xếp xoay vòng giữa các cặp OD,
mỗi gói đi theo đường A* rẻ nhất với chi phí hiện tại (SO: chi phí biên, UE: thời gian đi)."""
from collections import defaultdict
from time import perf_counter

import numpy as np

from algorithms.astar.heuristics import make_heuristic
from algorithms.astar.search import astar
from domain.bpr import edge_costs
from domain.metrics import RunResult, evaluate


def incremental_assignment(network, demand, n_packets=10, cost_type="SO", heuristic="euclid",
                           weight=1.0, hard_capacity=False, record_expansions=False,
                           heuristic_options=None, on_packet=None):
    """path_flows theo thứ tự demand.ods, mỗi phần tử là {tuple(path): flow}.

    hard_capacity: cấm cạnh còn dư u_e - x_e < Δ, gói không có đường tính vào unmet.
    on_packet(round, od, search_result, x): gọi sau mỗi gói, dùng cho GUI chạy từng bước.
    """
    if n_packets < 1:
        raise ValueError("n_packets phải >= 1")
    start = perf_counter()
    h = make_heuristic(heuristic, network, **(heuristic_options or {})) \
        if isinstance(heuristic, str) else heuristic
    x = np.zeros(network.n_edges)
    path_flows = [defaultdict(float) for _ in range(len(demand))]
    stats = {"searches": 0, "expanded": 0, "generated": 0, "max_open": 0, "failed": 0}
    unmet, history, expansions = 0.0, [], []

    def route(origin, destination, delta):
        costs = edge_costs(network, x, cost_type)
        banned = saturated_edges(network, x, delta) if hard_capacity else frozenset()
        cost = lambda u, v: costs[network.index[(u, v)]]
        return astar(network, origin, destination, cost, h, weight, banned_edges=banned)

    for round_no in range(1, n_packets + 1):
        for j, ((o, d), q) in enumerate(demand):
            delta = q / n_packets
            found = route(o, d, delta)
            _count(stats, found)
            if found.found:
                _load(network, x, found.path, delta)
                path_flows[j][tuple(found.path)] += delta
            else:
                unmet += delta
            if record_expansions:
                expansions.append({"round": round_no, "od": (o, d), "path": found.path,
                                   "expanded": found.expanded_order})
            if on_packet:
                on_packet(round_no, (o, d), found, x.copy())
        history.append(evaluate(network, demand, x, unmet).tstt)

    if record_expansions:
        stats["expansions"] = expansions
    return RunResult(
        algorithm="A* incremental assignment",
        network=network.name,
        edge_flows={key: float(x[i]) for key, i in network.index.items()},
        path_flows=[dict(p) for p in path_flows],
        metrics=evaluate(network, demand, x, unmet),
        runtime=perf_counter() - start,
        params={"heuristic": heuristic if isinstance(heuristic, str) else type(heuristic).__name__,
                "weight": weight, "n_packets": n_packets, "cost_type": cost_type,
                "hard_capacity": hard_capacity},
        stats=stats,
        history=history,
    )


def all_or_nothing(network, demand, cost_type="UE", heuristic="euclid", **kwargs):
    """N = 1: dồn toàn bộ nhu cầu mỗi cặp OD lên một đường."""
    return incremental_assignment(network, demand, 1, cost_type, heuristic, **kwargs)


def saturated_edges(network, x, delta):
    full = network.limit - x < delta - 1e-9
    return frozenset(key for key, i in network.index.items() if full[i])


def _load(network, x, path, delta):
    for edge in zip(path, path[1:]):
        x[network.index[edge]] += delta


def _count(stats, found):
    stats["searches"] += 1
    stats["expanded"] += found.n_expanded
    stats["generated"] += found.n_generated
    stats["max_open"] = max(stats["max_open"], found.max_open)
    stats["failed"] += not found.found
