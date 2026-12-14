"""Heuristic cho A*. Mọi hàm trả về h(node, target).

Vì chi phí biên MC_e >= t_e(x_e) >= t0_e, heuristic nào chấp nhận được với t0
thì vẫn chấp nhận được trong suốt quá trình phân luồng, chỉ cần tính một lần.
"""
from heapq import heappop, heappush
from math import hypot, inf

import numpy as np


def euclid(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def manhattan_dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def speed_bound(network, metric=euclid):
    """rho = min_e t0_e / dist(u, v): tốc độ nhanh nhất trên mạng (bỏ cạnh dài 0)."""
    ratios = []
    for e in network.edges:
        d = metric(network.nodes[e.u], network.nodes[e.v])
        if d > 0:
            ratios.append(e.t0 / d)
    return min(ratios) if ratios else 0.0


def zero_heuristic(network=None):
    """h = 0: A* thành Dijkstra."""
    return lambda node, target: 0.0


def _scaled_metric(network, metric):
    rho = speed_bound(network, metric)
    coords = network.nodes

    def h(node, target):
        return rho * metric(coords[node], coords[target])
    h.rho = rho
    return h


def euclidean_heuristic(network):
    """h(v) = rho * euclid(v, đích). Admissible và consistent nhờ bất đẳng thức tam giác."""
    return _scaled_metric(network, euclid)


def manhattan_heuristic(network):
    """h(v) = rho_M * manhattan(v, đích) với rho_M tính theo khoảng cách Manhattan.

    Manhattan cũng là một metric nên h vẫn admissible với rho_M riêng;
    trên lưới ô vuông h này sát hơn Euclid.
    """
    return _scaled_metric(network, manhattan_dist)


def _dijkstra_all(network, source, reverse=False):
    """Khoảng cách t0 từ source tới mọi nút (reverse=True: từ mọi nút tới source)."""
    adj = {n: [] for n in network.nodes}
    for e in network.edges:
        if reverse:
            adj[e.v].append((e.u, e.t0))
        else:
            adj[e.u].append((e.v, e.t0))
    dist = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        d, u = heappop(queue)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if d + w < dist.get(v, inf):
                dist[v] = d + w
                heappush(queue, (d + w, v))
    return dist


class ALTHeuristic:
    """ALT (A*, Landmarks, Triangle inequality) trên chi phí t0.

    h(v) = max_L max(d(L, t) - d(L, v), d(v, L) - d(t, L)).
    Landmark chọn theo kiểu xa nhất (farthest selection), bắt đầu ngẫu nhiên theo seed.
    """

    def __init__(self, network, n_landmarks=4, seed=0):
        nodes = sorted(network.nodes)
        rng = np.random.default_rng(seed)
        self.landmarks = [nodes[int(rng.integers(len(nodes)))]]
        self.forward, self.backward = [], []
        while True:
            last = self.landmarks[-1]
            self.forward.append(_dijkstra_all(network, last))
            self.backward.append(_dijkstra_all(network, last, reverse=True))
            if len(self.landmarks) >= min(n_landmarks, len(nodes)):
                break
            score = {n: min(f.get(n, inf) + b.get(n, inf) for f, b in zip(self.forward, self.backward))
                     for n in nodes if n not in self.landmarks}
            reachable = {n: s for n, s in score.items() if s < inf}
            pool = reachable or score
            self.landmarks.append(max(pool, key=lambda n: (pool[n], -n)))

    def __call__(self, node, target):
        best = 0.0
        for fwd, bwd in zip(self.forward, self.backward):
            lt, lv = fwd.get(target, inf), fwd.get(node, inf)
            if lt < inf and lv < inf:
                best = max(best, lt - lv)
            vl, tl = bwd.get(node, inf), bwd.get(target, inf)
            if vl < inf and tl < inf:
                best = max(best, vl - tl)
        return best


HEURISTICS = ("zero", "euclid", "manhattan", "alt")


def make_heuristic(name, network, **kwargs):
    name = name.lower()
    if name == "zero":
        return zero_heuristic(network)
    if name == "euclid":
        return euclidean_heuristic(network)
    if name == "manhattan":
        return manhattan_heuristic(network)
    if name == "alt":
        return ALTHeuristic(network, **kwargs)
    raise ValueError(f"Heuristic không hợp lệ: {name}. Chọn một trong {HEURISTICS}")
