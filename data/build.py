"""Sinh lại toàn bộ file txt trong data/networks.  Chạy: python -m data.build"""
from data.generators import braess, grid, random_geometric
from data.loader import load_siouxfalls, write_network


def build_all(seed=2026):
    datasets = [
        braess(),
        grid(5, 5, n_od=5, seed=seed),
        grid(10, 10, n_od=5, seed=seed),
        random_geometric(50, n_od=5, seed=seed),
        random_geometric(100, n_od=10, seed=seed),
        random_geometric(200, n_od=20, seed=seed),
        load_siouxfalls(),
    ]
    for network, demand in datasets:
        folder = write_network(network.name, network, demand)
        print(f"{network.name:12s} nodes={network.n_nodes:4d} edges={network.n_edges:4d} "
              f"od={len(demand):4d} demand={demand.total:10.1f} -> {folder}")


if __name__ == "__main__":
    build_all()
