"""Heuristic h(node, target) cho A*.

Mọi heuristic đều tính trên t0. Vì MC_e >= t_e(x_e) >= t0_e nên chúng vẫn
admissible và consistent trong suốt quá trình phân luồng, chỉ cần tạo một lần.
"""
from heapq import heappop, heappush
from math import hypot, inf

import numpy as np

HEURISTICS = ("zero", "euclid", "manhattan", "alt")


def euclid(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def speed_bound(network, metric=euclid):
    """rho = min_e t0_e / metric(u, v), bỏ qua cạnh có độ dài 0."""
    ratios = [e.t0 / d for e in network.edges
              if (d := metric(network.nodes[e.u], network.nodes[e.v])) > 0]
    return min(ratios, default=0.0)


def zero_heuristic(network=None):
    return lambda node, target: 0.0


def scaled_heuristic(network, metric):
    rho, coords = speed_bound(network, metric), network.nodes

    def h(node, target):
        return rho * metric(coords[node], coords[target])
    h.rho = rho
    return h


def euclidean_heuristic(network):
    return scaled_heuristic(network, euclid)


def manhattan_heuristic(network):
    return scaled_heuristic(network, manhattan)


def shortest_distances(network, source, reverse=False):
    """Dijkstra trên t0: khoảng cách source -> mọi nút (reverse: mọi nút -> source)."""
    adjacency = {n: [] for n in network.nodes}
    for e in network.edges:
        u, v = (e.v, e.u) if reverse else (e.u, e.v)
        adjacency[u].append((v, e.t0))
    dist, queue = {source: 0.0}, [(0.0, source)]
    while queue:
        d, u = heappop(queue)
        if d > dist[u]:
            continue
        for v, w in adjacency[u]:
            if d + w < dist.get(v, inf):
                dist[v] = d + w
                heappush(queue, (d + w, v))
    return dist


class ALTHeuristic:
    """h(v) = max_L max(d(L, t) - d(L, v), d(v, L) - d(t, L)), landmark chọn theo kiểu xa nhất."""

    def __init__(self, network, n_landmarks=4, seed=0):
        nodes = sorted(network.nodes)
        self.network = network
        self.landmarks, self.forward, self.backward = [], [], []
        self._add(nodes[int(np.random.default_rng(seed).integers(len(nodes)))])
        while len(self.landmarks) < min(n_landmarks, len(nodes)):
            self._add(self._farthest(nodes))

    def __call__(self, node, target):
        best = 0.0
        for to_l, from_l in zip(self.forward, self.backward):
            best = max(best, _gap(to_l, target, node), _gap(from_l, node, target))
        return best

    def _add(self, landmark):
        self.landmarks.append(landmark)
        self.forward.append(shortest_distances(self.network, landmark))
        self.backward.append(shortest_distances(self.network, landmark, reverse=True))

    def _farthest(self, nodes):
        def nearest_landmark(n):
            return min(dist.get(n, inf) for dist in self.forward)
        free = [n for n in nodes if n not in self.landmarks]
        reachable = [n for n in free if nearest_landmark(n) < inf] or free
        return max(reachable, key=nearest_landmark)


def _gap(dist, a, b):
    return dist[a] - dist[b] if a in dist and b in dist else 0.0


def make_heuristic(name, network, **options):
    builders = {"zero": zero_heuristic, "euclid": euclidean_heuristic,
                "manhattan": manhattan_heuristic, "alt": ALTHeuristic}
    if name not in builders:
        raise ValueError(f"Heuristic không hợp lệ: {name}. Chọn một trong {HEURISTICS}")
    return builders[name](network, **options)
