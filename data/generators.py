"""Sinh mạng thử nghiệm có seed: Braess, lưới, đồ thị hình học ngẫu nhiên."""
from math import hypot

import numpy as np

from domain.network import Demand, Edge, Network


def braess():
    """Mạng Braess 4 nút, 1 cặp OD (1 -> 4), nhu cầu 6.

    Cạnh tắc nghẽn 1->2, 3->4: t = 1 + 10x; cạnh cố định 2->4, 1->3: t = 50 + x;
    cầu 2->3: t = 10 + x (BPR với beta = 1). Dùng để thấy SO khác UE.
    """
    nodes = {1: (0.0, 1.0), 2: (1.0, 2.0), 3: (1.0, 0.0), 4: (2.0, 1.0)}
    edges = [
        Edge(1, 2, 1.0, 1.0, 10.0, 1.0),
        Edge(1, 3, 50.0, 50.0, 1.0, 1.0),
        Edge(2, 3, 10.0, 10.0, 1.0, 1.0),
        Edge(2, 4, 50.0, 50.0, 1.0, 1.0),
        Edge(3, 4, 1.0, 1.0, 10.0, 1.0),
    ]
    return Network(nodes, edges, "braess"), Demand({(1, 4): 6.0})


def _edge(rng, u, v, pu, pv, cap_range, slow_range):
    length = hypot(pu[0] - pv[0], pu[1] - pv[1])
    t0 = round(length * rng.uniform(*slow_range), 3)
    cap = round(float(rng.uniform(*cap_range)), 1)
    return Edge(u, v, t0, cap)


def _random_demand(rng, nodes, n_od, demand_range, min_dist=0.0):
    ids = sorted(nodes)
    pairs = {}
    attempts = 0
    while len(pairs) < n_od and attempts < 100 * n_od:
        attempts += 1
        o, d = (int(v) for v in rng.choice(ids, 2, replace=False))
        if (o, d) in pairs:
            continue
        po, pd = nodes[o], nodes[d]
        if hypot(po[0] - pd[0], po[1] - pd[1]) < min_dist:
            continue
        pairs[(o, d)] = round(float(rng.uniform(*demand_range)), 1)
    return Demand(pairs)


def grid(rows, cols, n_od=5, seed=0, cap_range=(400, 1200), slow_range=(1.0, 1.5),
         demand_range=(200, 800)):
    """Lưới rows x cols, cạnh hai chiều giữa 4 ô kề, khoảng cách ô = 1."""
    rng = np.random.default_rng(seed)
    nodes = {r * cols + c + 1: (float(c), float(r)) for r in range(rows) for c in range(cols)}
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c + 1
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < rows and cc < cols:
                    v = rr * cols + cc + 1
                    edges.append(_edge(rng, u, v, nodes[u], nodes[v], cap_range, slow_range))
                    edges.append(_edge(rng, v, u, nodes[v], nodes[u], cap_range, slow_range))
    demand = _random_demand(rng, nodes, n_od, demand_range, min_dist=(rows + cols) / 3)
    return Network(nodes, sorted(edges, key=lambda e: (e.u, e.v)), f"grid_{rows}x{cols}"), demand


def random_geometric(n, k_nearest=3, n_od=10, seed=0, size=10.0, cap_range=(400, 1200),
                     slow_range=(1.0, 1.5), demand_range=(200, 800)):
    """n nút ngẫu nhiên trong hình vuông size x size, nối k láng giềng gần nhất (hai chiều),
    sau đó nối các thành phần rời nhau bằng cặp nút gần nhất để mạng liên thông mạnh."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, size, (n, 2))
    nodes = {i + 1: (round(float(p[0]), 4), round(float(p[1]), 4)) for i, p in enumerate(pts)}
    dist = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(dist, np.inf)

    links = set()
    for i in range(n):
        for j in np.argsort(dist[i])[:k_nearest]:
            links.add((min(i, int(j)), max(i, int(j))))

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in links:
        parent[find(i)] = find(j)
    while len({find(i) for i in range(n)}) > 1:
        comp = np.array([find(i) for i in range(n)])
        main = comp == comp[0]
        sub = dist[np.ix_(main, ~main)]
        a, b = np.unravel_index(np.argmin(sub), sub.shape)
        i, j = int(np.flatnonzero(main)[a]), int(np.flatnonzero(~main)[b])
        links.add((min(i, j), max(i, j)))
        parent[find(i)] = find(j)

    edges = []
    for i, j in sorted(links):
        u, v = i + 1, j + 1
        edges.append(_edge(rng, u, v, nodes[u], nodes[v], cap_range, slow_range))
        edges.append(_edge(rng, v, u, nodes[v], nodes[u], cap_range, slow_range))
    demand = _random_demand(rng, nodes, n_od, demand_range, min_dist=size / 2)
    return Network(nodes, sorted(edges, key=lambda e: (e.u, e.v)), f"random_{n}"), demand
