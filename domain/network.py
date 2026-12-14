"""Mạng giao thông có hướng và ma trận nhu cầu OD, dùng chung cho A* và EHO."""
from dataclasses import dataclass, replace
from math import inf

import numpy as np


@dataclass(frozen=True)
class Edge:
    """Cạnh u -> v với tham số BPR. limit là sức chứa cứng (inf = không giới hạn)."""
    u: int
    v: int
    t0: float
    capacity: float
    alpha: float = 0.15
    beta: float = 4.0
    limit: float = inf


class Network:
    """Đồ thị có hướng. nodes: {id: (x, y)}; edges: danh sách Edge, không có cạnh song song."""

    def __init__(self, nodes, edges, name="network"):
        self.name = name
        self.nodes = {int(k): (float(x), float(y)) for k, (x, y) in nodes.items()}
        self.edges = list(edges)
        self.index = {}
        self.adjacency = {n: [] for n in self.nodes}
        for i, e in enumerate(self.edges):
            if e.u not in self.nodes or e.v not in self.nodes:
                raise ValueError(f"Cạnh ({e.u}, {e.v}) dùng nút không tồn tại")
            if (e.u, e.v) in self.index:
                raise ValueError(f"Cạnh song song ({e.u}, {e.v})")
            if e.t0 < 0 or e.capacity <= 0:
                raise ValueError(f"Cạnh ({e.u}, {e.v}) cần t0 >= 0 và capacity > 0")
            self.index[(e.u, e.v)] = i
            self.adjacency[e.u].append(e.v)
        for succ in self.adjacency.values():
            succ.sort()
        self.t0 = np.array([e.t0 for e in self.edges], dtype=float)
        self.capacity = np.array([e.capacity for e in self.edges], dtype=float)
        self.alpha = np.array([e.alpha for e in self.edges], dtype=float)
        self.beta = np.array([e.beta for e in self.edges], dtype=float)
        self.limit = np.array([e.limit for e in self.edges], dtype=float)

    @property
    def edge_keys(self):
        return tuple((e.u, e.v) for e in self.edges)

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_edges(self):
        return len(self.edges)

    def successors(self, u):
        return self.adjacency.get(u, [])

    def edge(self, u, v):
        return self.edges[self.index[(u, v)]]

    def adjacency_costs(self, costs=None):
        """Dạng {u: {v: cost}} mà paths/yen.py dùng. Mặc định cost = t0."""
        costs = self.t0 if costs is None else costs
        graph = {u: {} for u in self.nodes}
        for i, e in enumerate(self.edges):
            graph[e.u][e.v] = float(costs[i])
        return graph

    def with_edges(self, edges, name=None):
        return Network(self.nodes, edges, name or self.name)

    def without(self, removed, name=None):
        removed = set(removed)
        return self.with_edges([e for e in self.edges if (e.u, e.v) not in removed], name)

    def scaled_capacity(self, factor, keys=None, name=None):
        keys = None if keys is None else set(keys)
        edges = [replace(e, capacity=e.capacity * factor)
                 if keys is None or (e.u, e.v) in keys else e for e in self.edges]
        return self.with_edges(edges, name)

    def with_limits(self, ratio=1.0, name=None):
        """Bật sức chứa cứng u_e = ratio * c_e cho mọi cạnh."""
        return self.with_edges([replace(e, limit=e.capacity * ratio) for e in self.edges], name)

    def __repr__(self):
        return f"Network({self.name!r}, nodes={self.n_nodes}, edges={self.n_edges})"


class Demand:
    """Nhu cầu OD. pairs: {(o, d): q}. Thứ tự cặp OD cố định theo (o, d) tăng dần."""

    def __init__(self, pairs):
        clean = {}
        for (o, d), q in pairs.items():
            q = float(q)
            if q < 0:
                raise ValueError(f"Nhu cầu âm ở cặp ({o}, {d})")
            if q > 0 and o != d:
                clean[(int(o), int(d))] = q
        self.pairs = dict(sorted(clean.items()))

    @property
    def ods(self):
        return list(self.pairs)

    @property
    def total(self):
        return sum(self.pairs.values())

    def __len__(self):
        return len(self.pairs)

    def __iter__(self):
        return iter(self.pairs.items())

    def scaled(self, factor):
        return Demand({k: q * factor for k, q in self.pairs.items()})

    def subset(self, ods):
        return Demand({k: self.pairs[k] for k in ods})

    def top(self, k):
        """k cặp có nhu cầu lớn nhất (dùng để rút gọn Sioux Falls)."""
        best = sorted(self.pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return Demand(dict(best))

    @classmethod
    def from_matrix(cls, matrix, node_ids):
        pairs = {}
        for i, o in enumerate(node_ids):
            for j, d in enumerate(node_ids):
                pairs[(o, d)] = matrix[i][j]
        return cls(pairs)

    def to_matrix(self, node_ids):
        pos = {n: i for i, n in enumerate(node_ids)}
        m = np.zeros((len(node_ids), len(node_ids)))
        for (o, d), q in self.pairs.items():
            m[pos[o], pos[d]] = q
        return m

    def __repr__(self):
        return f"Demand(pairs={len(self)}, total={self.total:g})"
