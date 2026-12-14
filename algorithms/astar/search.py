"""A* lõi: open list heapq, closed set, tie-break theo h nhỏ hơn rồi theo thứ tự chèn.

Hàm astar() nhận hai dạng mạng:
- domain.Network (dùng network.successors và chi phí mặc định t0),
- dict kề {u: {v: cost}} như paths/yen.py dùng.
"""
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import inf


@dataclass
class SearchResult:
    path: list | None            # danh sách nút từ source tới target, None nếu không tới được
    cost: float                  # tổng chi phí thật g(target)
    expanded_order: list = field(default_factory=list)   # thứ tự nút được mở rộng (cho GUI)
    n_expanded: int = 0
    n_generated: int = 0
    max_open: int = 0

    @property
    def found(self):
        return self.path is not None


def _neighbors(network, u):
    if isinstance(network, dict):
        return network.get(u, {}).keys()
    return network.successors(u)


def _default_cost(network):
    if isinstance(network, dict):
        return lambda u, v: network[u][v]
    return lambda u, v: network.edge(u, v).t0


def _zero(node, target):
    return 0.0


def astar(network, source, target, edge_cost=None, heuristic=None, weight=1.0,
          banned_edges=frozenset(), banned_nodes=frozenset()):
    """Tìm đường rẻ nhất source -> target.

    edge_cost(u, v) -> chi phí cạnh không âm (mặc định t0).
    heuristic(node, target) -> ước lượng còn lại (mặc định 0, tức Dijkstra).
    weight: Weighted A*, f = g + weight * h; weight = 1 là A* chuẩn.
    banned_edges / banned_nodes: cạnh và nút bị cấm (dùng cho Yen và sức chứa cứng).
    Với heuristic nhất quán và weight = 1, đường trả về là tối ưu và không cần mở lại nút.
    """
    if weight < 1.0:
        raise ValueError("weight phải >= 1")
    edge_cost = edge_cost or _default_cost(network)
    heuristic = heuristic or _zero
    if source in banned_nodes or target in banned_nodes:
        return SearchResult(None, inf)

    tie = count()
    g = {source: 0.0}
    parent = {source: None}
    h0 = heuristic(source, target)
    open_list = [(weight * h0, h0, next(tie), source)]
    closed = set()
    result = SearchResult(None, inf, n_generated=1, max_open=1)

    while open_list:
        _, _, _, node = heappop(open_list)
        if node in closed:
            continue                              # bản ghi cũ trong heap
        closed.add(node)
        result.expanded_order.append(node)
        result.n_expanded += 1

        if node == target:
            path = [node]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            result.path = path[::-1]
            result.cost = g[node]
            return result

        for nxt in _neighbors(network, node):
            if nxt in closed or nxt in banned_nodes or (node, nxt) in banned_edges:
                continue
            step = edge_cost(node, nxt)
            if step < 0:
                raise ValueError(f"Chi phí âm trên cạnh ({node}, {nxt})")
            new_g = g[node] + step
            if new_g < g.get(nxt, inf):
                g[nxt] = new_g
                parent[nxt] = node
                h = heuristic(nxt, target)
                heappush(open_list, (new_g + weight * h, h, next(tie), nxt))
                result.n_generated += 1
        result.max_open = max(result.max_open, len(open_list))

    return result


def path_cost(path, edge_cost):
    return sum(edge_cost(u, v) for u, v in zip(path, path[1:]))
