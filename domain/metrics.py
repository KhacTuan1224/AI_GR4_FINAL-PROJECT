"""Hàm chấm điểm dùng chung: A* và EHO đều trả luồng cạnh rồi gọi evaluate()."""
from dataclasses import dataclass, field

import numpy as np

from domain.bpr import travel_time

LAMBDA_UNMET = 1000.0
LAMBDA_VIOLATION = 1000.0


@dataclass
class Metrics:
    tstt: float          # tổng thời gian hệ thống, chưa phạt
    objective: float     # tstt + lambda_u * unmet + lambda_v * violation
    unmet: float         # nhu cầu không đi được
    violation: float     # tổng phần vượt sức chứa cứng
    max_ratio: float     # max(x_e / c_e)
    total_flow: float


@dataclass
class RunResult:
    """Kết quả một lần chạy, chung định dạng cho A* và EHO."""
    algorithm: str
    network: str
    edge_flows: dict                 # {(u, v): x_e}
    path_flows: list                 # mỗi cặp OD (thứ tự demand.ods) một dict {path: flow}
    metrics: Metrics
    runtime: float
    params: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    history: list = field(default_factory=list)


def flow_vector(network, edge_flows):
    """Nhận dict {(u, v): x} hoặc mảng theo thứ tự network.edges."""
    if isinstance(edge_flows, dict):
        x = np.zeros(network.n_edges)
        for key, value in edge_flows.items():
            x[network.index[key]] = value
        return x
    x = np.asarray(edge_flows, dtype=float)
    if x.shape != (network.n_edges,):
        raise ValueError("Cần một giá trị luồng cho mỗi cạnh")
    return x


def evaluate(network, demand, edge_flows, unmet=0.0,
             lambda_u=LAMBDA_UNMET, lambda_v=LAMBDA_VIOLATION):
    x = flow_vector(network, edge_flows)
    if np.any(x < -1e-9) or not np.all(np.isfinite(x)):
        raise ValueError("Luồng cạnh phải hữu hạn và không âm")
    x = np.maximum(x, 0.0)
    tstt = float(np.dot(x, travel_time(network, x)))
    violation = float(np.maximum(x - network.limit, 0.0).sum())
    max_ratio = float(np.max(x / network.capacity, initial=0.0))
    objective = tstt + lambda_u * unmet + lambda_v * violation
    return Metrics(tstt, objective, float(unmet), violation, max_ratio,
                   float(demand.total) if demand is not None else float("nan"))
