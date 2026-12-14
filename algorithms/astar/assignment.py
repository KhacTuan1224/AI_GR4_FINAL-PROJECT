"""Phân luồng tăng dần (Incremental Assignment) dùng A* làm bộ tìm đường.

Mỗi cặp OD chia thành N gói Δ = q / N. Các gói được xếp xoay vòng giữa các cặp OD:
vòng 1 gửi gói thứ nhất của mọi cặp, vòng 2 gửi gói thứ hai, ...
Trước mỗi gói, trọng số cạnh được cập nhật theo luồng hiện tại:
- SO: chi phí biên MC_e = t_e(x_e) + x_e * t'_e(x_e)
- UE: thời gian đi t_e(x_e)
Nếu bật sức chứa cứng, cạnh có u_e - x_e < Δ bị cấm; gói không có đường thì tính là unmet.
"""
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
    """Trả về RunResult. path_flows theo thứ tự demand.ods, dạng {tuple(path): flow}.

    hard_capacity: dùng network.limit (xem Network.with_limits) làm sức chứa cứng.
    record_expansions: lưu thứ tự nút mở rộng của từng lần gọi A* (cho GUI hoạt hình).
    on_packet(round, od, search_result, x): callback sau mỗi gói (cho GUI chạy từng bước).
    """
    if n_packets < 1:
        raise ValueError("n_packets phải >= 1")
    start = perf_counter()
    h = make_heuristic(heuristic, network, **(heuristic_options or {})) \
        if isinstance(heuristic, str) else heuristic

    x = np.zeros(network.n_edges)
    index = network.index
    path_flows = [defaultdict(float) for _ in demand.ods]
    unmet = 0.0
    stats = {"searches": 0, "expanded": 0, "generated": 0, "max_open": 0, "failed": 0}
    expansions, history = [], []

    for k in range(n_packets):
        for j, ((o, d), q) in enumerate(demand):
            delta = q / n_packets
            costs = edge_costs(network, x, cost_type)
            banned = frozenset()
            if hard_capacity:
                free = network.limit - x
                banned = frozenset(key for key, i in index.items() if free[i] < delta - 1e-9)
            result = astar(network, o, d, lambda u, v: costs[index[(u, v)]], h, weight,
                           banned_edges=banned)
            stats["searches"] += 1
            stats["expanded"] += result.n_expanded
            stats["generated"] += result.n_generated
            stats["max_open"] = max(stats["max_open"], result.max_open)
            if record_expansions:
                expansions.append({"round": k + 1, "od": (o, d), "path": result.path,
                                   "expanded": result.expanded_order})
            if result.path is None:
                unmet += delta
                stats["failed"] += 1
            else:
                for u, v in zip(result.path, result.path[1:]):
                    x[index[(u, v)]] += delta
                path_flows[j][tuple(result.path)] += delta
            if on_packet is not None:
                on_packet(k + 1, (o, d), result, x.copy())
        history.append(evaluate(network, demand, x, unmet).tstt)

    runtime = perf_counter() - start
    metrics = evaluate(network, demand, x, unmet)
    if record_expansions:
        stats["expansions"] = expansions
    params = {"heuristic": heuristic if isinstance(heuristic, str) else type(heuristic).__name__,
              "weight": weight, "n_packets": n_packets, "cost_type": cost_type,
              "hard_capacity": hard_capacity}
    return RunResult(
        algorithm="A* incremental assignment",
        network=network.name,
        edge_flows={key: float(x[i]) for key, i in index.items()},
        path_flows=[dict(p) for p in path_flows],
        metrics=metrics,
        runtime=runtime,
        params=params,
        stats=stats,
        history=history,
    )


def all_or_nothing(network, demand, cost_type="UE", heuristic="euclid", **kwargs):
    """N = 1: mỗi cặp OD dồn hết nhu cầu lên một đường rẻ nhất."""
    return incremental_assignment(network, demand, 1, cost_type, heuristic, **kwargs)
