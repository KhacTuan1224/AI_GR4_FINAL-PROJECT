"""K shortest simple paths on a directed, nonnegative, simple graph."""
from heapq import heappop, heappush
from math import inf, isfinite


def dijkstra(graph, source, target, banned_edges, banned_nodes):
    """graph[u][v] is a nonnegative cost. Return a tuple of nodes or None."""
    if source in banned_nodes or target in banned_nodes:
        return None
    queue = [(0.0, source)]
    distance = {source: 0.0}
    parent = {}
    while queue:
        cost, node = heappop(queue)
        if cost != distance[node]:
            continue
        if node == target:
            path = [target]
            while path[-1] != source:
                path.append(parent[path[-1]])
            return tuple(reversed(path))
        for nxt, length in sorted(graph.get(node, {}).items()):
            if nxt in banned_nodes or (node, nxt) in banned_edges:
                continue
            total = cost + length
            if total < distance.get(nxt, inf):
                distance[nxt] = total
                parent[nxt] = node
                heappush(queue, (total, nxt))
    return None


def yen(graph, source, target, k, shortest=dijkstra):
    """Return up to k distinct paths, ordered by cost. Node IDs are integers.

    shortest(graph, source, target, banned_edges, banned_nodes) must find
    an exact shortest path with the exclusions. Ties may have any fixed order.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if any(not isfinite(w) or w < 0 for row in graph.values() for w in row.values()):
        raise ValueError("Yen requires finite nonnegative costs")
    first = shortest(graph, source, target, frozenset(), frozenset())
    if not first:
        return []
    accepted = [tuple(first)]
    seen = set(accepted)
    candidates = []
    while len(accepted) < k:
        last = accepted[-1]
        for index in range(len(last) - 1):
            root = last[:index + 1]
            blocked = frozenset((p[index], p[index + 1]) for p in accepted
                                if len(p) > index + 1 and p[:index + 1] == root)
            spur = shortest(graph, root[-1], target, blocked, frozenset(root[:-1]))
            if spur:
                candidate = root[:-1] + tuple(spur)
                if candidate not in seen:
                    cost = sum(graph[u][v] for u, v in zip(candidate, candidate[1:]))
                    heappush(candidates, (cost, candidate))
                    seen.add(candidate)
        if not candidates:
            break
        accepted.append(heappop(candidates)[1])
    return accepted


def astar_oracle(astar, network, edge_cost, heuristic):
    """Bind the TV1 Network and callbacks in TV1's own callable format.

    The adjacency map passed to yen must describe the same edges and costs.
    TV1 must return a SearchResult with path=None or [] on an unreachable spur.
    """
    def shortest(graph, source, target, banned_edges, banned_nodes):
        result = astar(network, source, target, edge_cost, heuristic, weight=1.0,
                       banned_edges=banned_edges, banned_nodes=banned_nodes)
        if result is None or result.path is None:
            return None
        path = tuple(result.path)
        if not path:
            return None
        if (path[0], path[-1]) != (source, target) or len(set(path)) != len(path):
            raise ValueError("A* must return a simple path between the requested endpoints")
        if any(node in banned_nodes for node in path) or any(
            v not in graph.get(u, {}) or (u, v) in banned_edges for u, v in zip(path, path[1:])
        ):
            raise ValueError("A* returned a missing or banned link or node")
        return path
    return shortest
