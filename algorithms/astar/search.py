"""A* tìm đường rẻ nhất trên domain.Network hoặc dict kề {u: {v: cost}}."""
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import inf


@dataclass
class SearchResult:
    path: list | None
    cost: float = inf
    expanded_order: list = field(default_factory=list)
    n_expanded: int = 0
    n_generated: int = 0
    max_open: int = 0

    @property
    def found(self):
        return self.path is not None


def astar(network, source, target, edge_cost=None, heuristic=None, weight=1.0,
          banned_edges=frozenset(), banned_nodes=frozenset()):
    """f = g + weight * h. Khi bằng f, ưu tiên nút có h nhỏ hơn, rồi nút vào open list trước."""
    if weight < 1.0:
        raise ValueError("weight phải >= 1")
    edge_cost = edge_cost or _default_cost(network)
    heuristic = heuristic or (lambda node, goal: 0.0)
    result = SearchResult(None)
    if source in banned_nodes or target in banned_nodes:
        return result

    tie = count()
    g, parent, closed = {source: 0.0}, {source: None}, set()
    open_list = [(0.0, 0.0, next(tie), source)]
    result.n_generated = 1
    while open_list:
        result.max_open = max(result.max_open, len(open_list))
        *_, node = heappop(open_list)
        if node in closed:
            continue
        closed.add(node)
        result.expanded_order.append(node)
        if node == target:
            result.path, result.cost = _trace(parent, target), g[target]
            break
        for nxt in _successors(network, node):
            if nxt in closed or nxt in banned_nodes or (node, nxt) in banned_edges:
                continue
            new_g = g[node] + edge_cost(node, nxt)
            if new_g < g.get(nxt, inf):
                g[nxt], parent[nxt] = new_g, node
                h = heuristic(nxt, target)
                heappush(open_list, (new_g + weight * h, h, next(tie), nxt))
                result.n_generated += 1
    result.n_expanded = len(result.expanded_order)
    return result


def path_cost(path, edge_cost):
    return sum(edge_cost(u, v) for u, v in zip(path, path[1:]))


def _successors(network, node):
    if isinstance(network, dict):
        return network.get(node, {}).keys()
    return network.successors(node)


def _default_cost(network):
    if isinstance(network, dict):
        return lambda u, v: network[u][v]
    return lambda u, v: network.edge(u, v).t0


def _trace(parent, target):
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]
