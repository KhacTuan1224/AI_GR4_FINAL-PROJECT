"""Kịch bản K1-K6. Mỗi kịch bản trả về cặp (network, demand) mới, không sửa dữ liệu gốc.

K1 / K2: một cặp OD (mặc định cặp lớn nhất), nhu cầu nhân low / high
K3: nhiều cặp OD (toàn bộ, hoặc top_k cặp lớn nhất)
K4: đóng cạnh `closed` (hoặc n_closed cạnh ngẫu nhiên), hay giảm c_e nếu có capacity_factor
K5: nhu cầu nhân load
K6: bật sức chứa cứng u_e = limit_ratio * c_e
"""
from collections import deque

import numpy as np

SCENARIOS = ("K1", "K2", "K3", "K4", "K5", "K6")


def make_scenario(name, network, demand, *, od=None, low=0.1, high=3.0, top_k=None,
                  closed=None, n_closed=2, capacity_factor=None, load=1.5, limit_ratio=1.0,
                  seed=0):
    name = name.upper()
    if name not in SCENARIOS:
        raise ValueError(f"Kịch bản không hợp lệ: {name}. Chọn một trong {SCENARIOS}")
    if name in ("K1", "K2"):
        pair = od or main_od(demand)
        return network, demand.subset([pair]).scaled(low if name == "K1" else high)

    base = demand.top(top_k) if top_k else demand
    if name == "K3":
        return network, base
    if name == "K4":
        return incident(network, base, closed, n_closed, capacity_factor, seed), base
    if name == "K5":
        return network, base.scaled(load)
    return network.with_limits(limit_ratio, f"{network.name}_K6"), base


def main_od(demand):
    return max(demand.pairs, key=lambda k: (demand.pairs[k], -k[0], -k[1]))


def incident(network, demand, closed=None, n_closed=2, capacity_factor=None, seed=0):
    keys = closed if closed is not None else pick_closures(network, demand, n_closed, seed)
    if capacity_factor is not None:
        return network.scaled_capacity(capacity_factor, keys, f"{network.name}_K4")
    return network.without(keys, f"{network.name}_K4")


def pick_closures(network, demand, n_closed=2, seed=0):
    """Chọn ngẫu nhiên n_closed cạnh để đóng mà mọi cặp OD vẫn còn đường đi."""
    removed = set()
    for i in np.random.default_rng(seed).permutation(network.n_edges):
        if len(removed) == n_closed:
            break
        trial = removed | {network.edge_keys[int(i)]}
        if all(d in reachable(network, o, trial) for o, d in demand.ods):
            removed = trial
    return sorted(removed)


def busiest_closures(network, demand, edge_flows, n_closed=2):
    """n_closed cạnh đông xe nhất (theo edge_flows) mà đóng đi mọi cặp OD vẫn còn đường đi."""
    removed = set()
    for key in sorted(edge_flows, key=edge_flows.get, reverse=True):
        if len(removed) == n_closed:
            break
        trial = removed | {key}
        if all(d in reachable(network, o, trial) for o, d in demand.ods):
            removed = trial
    return sorted(removed)


def reachable(network, source, removed=frozenset()):
    seen, queue = {source}, deque([source])
    while queue:
        u = queue.popleft()
        for v in network.successors(u):
            if v not in seen and (u, v) not in removed:
                seen.add(v)
                queue.append(v)
    return seen
