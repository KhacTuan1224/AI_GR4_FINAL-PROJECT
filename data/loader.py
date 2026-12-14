"""Đọc / ghi mạng giao thông dạng txt và đọc định dạng TNTP.

Mỗi mạng là một thư mục gồm 3 file txt, dòng bắt đầu bằng '#' là chú thích:
  nodes.txt   n dòng:  id x y
  edges.txt   m dòng:  u v t0 capacity alpha beta limit   (limit = inf nếu không có sức chứa cứng)
  demand.txt  ma trận n x n, hàng i = điểm đi, cột j = điểm đến, theo thứ tự nút trong nodes.txt
"""
from math import inf
from pathlib import Path

import numpy as np

from domain.network import Demand, Edge, Network

NETWORKS_DIR = Path(__file__).resolve().parent / "networks"
RAW_DIR = Path(__file__).resolve().parent / "raw"


def _rows(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            yield line.split()


def read_network(folder):
    """Trả về (Network, Demand). folder có thể là tên trong data/networks hoặc đường dẫn."""
    folder = Path(folder)
    if not folder.exists():
        folder = NETWORKS_DIR / folder
    nodes = {int(r[0]): (float(r[1]), float(r[2])) for r in _rows(folder / "nodes.txt")}
    edges = []
    for r in _rows(folder / "edges.txt"):
        u, v = int(r[0]), int(r[1])
        t0, cap = float(r[2]), float(r[3])
        alpha = float(r[4]) if len(r) > 4 else 0.15
        beta = float(r[5]) if len(r) > 5 else 4.0
        limit = float(r[6]) if len(r) > 6 else inf
        edges.append(Edge(u, v, t0, cap, alpha, beta, limit))
    matrix = [[float(v) for v in r] for r in _rows(folder / "demand.txt")]
    node_ids = list(nodes)
    if len(matrix) != len(node_ids) or any(len(r) != len(node_ids) for r in matrix):
        raise ValueError(f"demand.txt phải là ma trận {len(node_ids)} x {len(node_ids)}")
    return Network(nodes, edges, folder.name), Demand.from_matrix(matrix, node_ids)


def write_network(folder, network, demand):
    folder = Path(folder)
    if not folder.is_absolute() and not folder.exists() and len(folder.parts) == 1:
        folder = NETWORKS_DIR / folder
    folder.mkdir(parents=True, exist_ok=True)
    node_ids = list(network.nodes)

    lines = ["# id x y"]
    lines += [f"{n} {x:.6f} {y:.6f}" for n, (x, y) in network.nodes.items()]
    (folder / "nodes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["# u v t0 capacity alpha beta limit"]
    lines += [f"{e.u} {e.v} {e.t0:.6g} {e.capacity:.6g} {e.alpha:g} {e.beta:g} "
              f"{'inf' if e.limit == inf else f'{e.limit:.6g}'}" for e in network.edges]
    (folder / "edges.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    m = demand.to_matrix(node_ids)
    lines = [f"# Ma tran OD {len(node_ids)} x {len(node_ids)}: hang = diem di, cot = diem den",
             "# thu tu nut: " + " ".join(map(str, node_ids))]
    lines += [" ".join(f"{v:g}" for v in row) for row in m]
    (folder / "demand.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


# ---------- TNTP (Transportation Networks for Research) ----------

def _tntp_body(path):
    text = Path(path).read_text(encoding="utf-8")
    return text.split("<END OF METADATA>", 1)[-1]


def read_tntp(net_file, trips_file, node_file=None, name="tntp"):
    """Đọc *_net.tntp, *_trips.tntp và (tuỳ chọn) *_node.tntp thành (Network, Demand)."""
    edges = []
    for line in _tntp_body(net_file).splitlines():
        line = line.strip().rstrip(";").strip()
        if not line or line.startswith("~"):
            continue
        r = line.split()
        u, v, cap, _length, t0, b, power = r[:7]
        edges.append(Edge(int(u), int(v), float(t0), float(cap), float(b), float(power)))

    node_ids = sorted({e.u for e in edges} | {e.v for e in edges})
    coords = {n: (0.0, 0.0) for n in node_ids}
    if node_file is not None:
        for line in Path(node_file).read_text(encoding="utf-8").splitlines()[1:]:
            r = line.replace(";", " ").split()
            if len(r) >= 3:
                coords[int(r[0])] = (float(r[1]), float(r[2]))

    pairs, origin = {}, None
    for line in _tntp_body(trips_file).splitlines():
        line = line.strip()
        if line.startswith("Origin"):
            origin = int(line.split()[1])
        elif line and origin is not None:
            for item in line.split(";"):
                if ":" in item:
                    d, q = item.split(":")
                    pairs[(origin, int(d))] = float(q)
    return Network(coords, edges, name), Demand(pairs)


def load_siouxfalls():
    raw = RAW_DIR / "siouxfalls"
    return read_tntp(raw / "SiouxFalls_net.tntp", raw / "SiouxFalls_trips.tntp",
                     raw / "SiouxFalls_node.tntp", name="siouxfalls")


def list_networks():
    return sorted(p.name for p in NETWORKS_DIR.iterdir() if (p / "edges.txt").exists())
