"""Ghi kết quả RunResult ra file txt (bảng cạnh, bảng đường, lịch sử)."""
from pathlib import Path

from domain.bpr import travel_time
from domain.metrics import flow_vector


def write_result(path, network, demand, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = flow_vector(network, result.edge_flows)
    t = travel_time(network, x)
    m = result.metrics
    lines = [f"# {result.algorithm} | network = {result.network}", "[summary]"]
    for key, value in result.params.items():
        lines.append(f"{key} = {value}")
    lines += [f"tstt = {m.tstt:.6f}", f"objective = {m.objective:.6f}",
              f"unmet = {m.unmet:.6f}", f"violation = {m.violation:.6f}",
              f"max_ratio = {m.max_ratio:.6f}", f"total_demand = {m.total_flow:.6f}",
              f"runtime_s = {result.runtime:.6f}"]
    for key, value in result.stats.items():
        lines.append(f"{key} = {value}")

    lines += ["", "[edges]", "# u v flow capacity time ratio"]
    for i, e in enumerate(network.edges):
        lines.append(f"{e.u} {e.v} {x[i]:.6f} {e.capacity:g} {t[i]:.6f} {x[i] / e.capacity:.6f}")

    lines += ["", "[paths]", "# origin destination flow node1 node2 ..."]
    for (o, d), used in zip(demand.ods, result.path_flows):
        for p, f in sorted(used.items(), key=lambda kv: -kv[1]):
            lines.append(f"{o} {d} {f:.6f} " + " ".join(map(str, p)))

    if result.history:
        lines += ["", "[history]", "# round tstt"]
        lines += [f"{i + 1} {v:.6f}" for i, v in enumerate(result.history)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
