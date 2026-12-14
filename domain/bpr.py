"""Hàm tắc nghẽn BPR: t(x) = t0 * (1 + alpha * (x / c) ** beta)."""
import numpy as np


def travel_time(network, x):
    x = np.asarray(x, dtype=float)
    return network.t0 * (1.0 + network.alpha * (x / network.capacity) ** network.beta)


def derivative(network, x):
    """t'(x) = t0 * alpha * beta * x^(beta-1) / c^beta."""
    x = np.asarray(x, dtype=float)
    ratio = x / network.capacity
    powered = np.where(x > 0, ratio ** (network.beta - 1.0), 0.0)
    return network.t0 * network.alpha * network.beta * powered / network.capacity


def marginal_cost(network, x):
    """Chi phí biên MC = t(x) + x * t'(x), trọng số cạnh cho tối ưu hệ thống (SO)."""
    x = np.asarray(x, dtype=float)
    return travel_time(network, x) + x * derivative(network, x)


def edge_costs(network, x, cost_type="SO"):
    """SO: chi phí biên; UE: thời gian đi hiện tại. Cả hai đều >= t0."""
    if cost_type == "SO":
        return marginal_cost(network, x)
    if cost_type == "UE":
        return travel_time(network, x)
    raise ValueError("cost_type phải là 'SO' hoặc 'UE'")
