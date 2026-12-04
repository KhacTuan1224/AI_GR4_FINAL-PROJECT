"""Run from repo root: python -m experiments.tv3_demo"""
from algorithms.eho.encoding import Encoding, OD
from paths.yen import yen


def main():
    graph = {1: {2: 2, 3: 3}, 2: {3: 1, 4: 3}, 3: {4: 3}, 4: {5: 1}}
    edges = tuple((u, v) for u in graph for v in graph[u])
    paths = tuple(yen(graph, 1, 5, 3))
    codec = Encoding(edges, [OD(1, 5, 120, paths), OD(4, 5, 30, ((4, 5),))])
    result = codec.decode([0.6, 0.3, 0.1, 1])
    print("Tuyen theo thu tu Yen:", paths)
    print("Luong tung tuyen:", result.path_flows.tolist())
    print("Luong tung canh:", codec.edge_map(result))
    print("Nhu cau chua phuc vu:", result.unmet)


if __name__ == "__main__":
    main()
