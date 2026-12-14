"""Kịch bản K1–K6 theo kế hoạch đồ án. Mỗi hàm trả về (network, demand) mới."""
from collections import deque

import numpy as np

SCENARIOS = ("K1", "K2", "K3", "K4", "K5", "K6")


def main_od(demand):
    """Cặp OD có nhu cầu lớn nhất (dùng cho K1, K2)."""
    return max(demand.pairs, key=lambda k: (demand.pairs[k], -k[0], -k[1]))


def single_od(network, demand, factor, od=None):
    od = od or main_od(demand)
    return network, demand.subset([od]).scaled(factor)


def _reachable(network, source, removed):
    seen, queue = {source}, deque([source])
    while queue:
        u = queue.popleft()
        for v in network.successors(u):
            if v not in seen and (u, v) not in removed:
                seen.add(v)
                queue.append(v)
    return seen


def pick_closures(network, demand, n_closed=2, seed=0):
    """Chọn ngẫu nhiên n cạnh để đóng sao cho mọi cặp OD vẫn còn đường đi."""
    rng = np.random.default_rng(seed)
    removed = set()
    for i in rng.permutation(network.n_edges):
        if len(removed) >= n_closed:
            break
        key = network.edge_keys[int(i)]
        trial = removed | {key}
        if all(d in _reachable(network, o, trial) for o, d in demand.ods):
            removed = trial
    return sorted(removed)


def make_scenario(name, network, demand, *, od=None, low=0.1, high=3.0, top_k=None,
                  closed=None, n_closed=2, capacity_factor=None, load=1.5, limit_ratio=1.0,
                  seed=0):
    """
    K1: 1 cặp OD, nhu cầu thấp (q * low)          K2: 1 cặp OD, nhu cầu cao (q * high)
    K3: nhiều cặp OD (toàn bộ, hoặc top_k cặp lớn nhất)
    K4: sự cố, đóng các cạnh `closed` (hoặc n_closed cạnh ngẫu nhiên);
        nếu capacity_factor được đặt thì giảm c_e của các cạnh đó thay vì đóng
    K5: giờ cao điểm, nhu cầu * load (0.5 / 1.0 / 1.5)
    K6: bật sức chứa cứng u_e = limit_ratio * c_e
    """
    name = name.upper()
    base = demand.top(top_k) if top_k else demand
    if name == "K1":
        return single_od(network, demand, low, od)
    if name == "K2":
        return single_od(network, demand, high, od)
    if name == "K3":
        return network, base
    if name == "K4":
        keys = closed if closed is not None else pick_closures(network, base, n_closed, seed)
        if capacity_factor is not None:
            return network.scaled_capacity(capacity_factor, keys, f"{network.name}_K4"), base
        return network.without(keys, f"{network.name}_K4"), base
    if name == "K5":
        return network, base.scaled(load)
    if name == "K6":
        return network.with_limits(limit_ratio, f"{network.name}_K6"), base
    raise ValueError(f"Kịch bản không hợp lệ: {name}. Chọn một trong {SCENARIOS}")
