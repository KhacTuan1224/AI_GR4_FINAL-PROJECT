"""Dựng bài toán phân luồng cho EHO: đường ứng viên, bộ mã hóa, hàm mục tiêu, đổi kết quả sang RunResult."""
from dataclasses import dataclass
from typing import Callable

from algorithms.astar import astar, make_heuristic
from algorithms.eho.encoding import OD, Encoding, make_fitness
from domain.metrics import RunResult, evaluate
from paths.yen import astar_oracle, yen


@dataclass
class TrafficProblem:
    network: object
    demand: object
    codec: Encoding
    score: Callable          # z -> Score(total, tstt, unmet, violation, max_ratio)

    def objective(self, z):
        return self.score(z).total

    @property
    def dimension(self):
        return self.codec.dimension


def candidate_paths(network, demand, k, astar_result=None, heuristic="euclid"):
    """K đường Yen (A* làm bộ tìm đường, chi phí t0) cho mỗi cặp OD, thêm các đường A* đã dùng nếu có."""
    graph = network.adjacency_costs()
    oracle = astar_oracle(astar, network, lambda u, v: network.edge(u, v).t0,
                          make_heuristic(heuristic, network))
    used_paths = astar_result.path_flows if astar_result else [{} for _ in demand.ods]
    result = []
    for (o, d), used in zip(demand.ods, used_paths):
        paths = list(yen(graph, o, d, k, oracle))
        paths += [p for p in sorted(used, key=used.get, reverse=True) if p not in paths]
        result.append(tuple(paths))
    return result


def build_problem(network, demand, k=3, astar_result=None):
    paths = candidate_paths(network, demand, k, astar_result)
    ods = [OD(o, d, q, p) for ((o, d), q), p in zip(demand, paths)]
    codec = Encoding(network.edge_keys, ods)
    score = make_fitness(codec, lambda x: evaluate(network, demand, x).tstt, network.capacity, network.limit)
    return TrafficProblem(network, demand, codec, score)


def to_run_result(problem, eho_result, variant, params=None):
    """Kết quả EHO theo đúng định dạng RunResult của A*, chấm lại bằng evaluate() dùng chung."""
    decoded = problem.codec.decode(eho_result.best_position)
    path_flows, start = [], 0
    for od in problem.codec.ods:
        flows = decoded.path_flows[start:start + len(od.paths)]
        path_flows.append({p: float(f) for p, f in zip(od.paths, flows) if f > 1e-12})
        start += len(od.paths)
    edge_flows = problem.codec.edge_map(decoded)
    stats = {"generations": eho_result.generations, "evaluations": eho_result.evaluations,
             "stop_reason": eho_result.stop_reason}
    return RunResult(
        algorithm=f"EHO {variant}",
        network=problem.network.name,
        edge_flows=edge_flows,
        path_flows=path_flows,
        metrics=evaluate(problem.network, problem.demand, edge_flows, decoded.unmet),
        runtime=eho_result.runtime,
        params=dict(params or {}, variant=variant),
        stats=stats,
        history=[r.best for r in eho_result.history],
    )
