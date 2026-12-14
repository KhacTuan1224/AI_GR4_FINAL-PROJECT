"""Chạy A* phân luồng tăng dần từ dòng lệnh (ở thư mục gốc repo).

  python -m algorithms.astar.run --network braess --packets 6 --cost SO
  python -m algorithms.astar.run --network siouxfalls --scenario K3 --top-k 30 --heuristic alt
  python -m algorithms.astar.run --network grid_10x10 --compare
"""
import argparse
from pathlib import Path

from algorithms.astar.assignment import incremental_assignment
from algorithms.astar.heuristics import HEURISTICS
from data.loader import read_network
from data.scenarios import SCENARIOS, make_scenario
from domain.report import write_result

RESULTS_DIR = Path(__file__).resolve().parents[2] / "experiments" / "results" / "astar"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="A* incremental traffic assignment")
    p.add_argument("--network", default="braess", help="tên thư mục trong data/networks hoặc đường dẫn")
    p.add_argument("--scenario", default="K3", choices=SCENARIOS)
    p.add_argument("--heuristic", default="euclid", choices=HEURISTICS)
    p.add_argument("--weight", type=float, default=1.0, help="Weighted A*: f = g + w*h")
    p.add_argument("--packets", type=int, default=10, help="số gói N")
    p.add_argument("--cost", default="SO", choices=("SO", "UE"))
    p.add_argument("--top-k", type=int, default=None, help="chỉ lấy k cặp OD lớn nhất")
    p.add_argument("--load", type=float, default=1.5, help="hệ số nhu cầu cho K5")
    p.add_argument("--limit-ratio", type=float, default=1.0, help="u_e = ratio * c_e cho K6")
    p.add_argument("--landmarks", type=int, default=4, help="số landmark cho ALT")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare", action="store_true", help="so sánh 4 heuristic trên cùng dữ liệu")
    p.add_argument("--out", default=None, help="file kết quả .txt")
    return p.parse_args(argv)


def load_case(args):
    network, demand = read_network(args.network)
    return make_scenario(args.scenario, network, demand, top_k=args.top_k, load=args.load,
                         limit_ratio=args.limit_ratio, seed=args.seed)


def solve(network, demand, args, heuristic):
    options = {"n_landmarks": args.landmarks, "seed": args.seed} if heuristic == "alt" else {}
    return incremental_assignment(network, demand, args.packets, args.cost, heuristic, args.weight,
                                  hard_capacity=args.scenario == "K6", heuristic_options=options)


def result_path(args):
    if args.out:
        return Path(args.out)
    name = f"{Path(args.network).name}_{args.scenario}_{args.heuristic}_{args.cost}_N{args.packets}"
    if args.weight != 1.0:
        name += f"_w{args.weight:g}"
    return RESULTS_DIR / f"{name}.txt"


def run(args):
    network, demand = load_case(args)
    result = solve(network, demand, args, args.heuristic)
    result.params["scenario"] = args.scenario
    out = write_result(result_path(args), network, demand, result)
    m, s = result.metrics, result.stats
    print(f"{network} | {demand} | {args.scenario}")
    print(f"TSTT = {m.tstt:.4f} | unmet = {m.unmet:.4f} | max x/c = {m.max_ratio:.3f}")
    print(f"A* calls = {s['searches']} | expanded = {s['expanded']} | generated = {s['generated']} "
          f"| max open = {s['max_open']} | time = {result.runtime:.4f}s")
    print(f"-> {out}")
    return result


def compare(args):
    network, demand = load_case(args)
    print(f"{network} | {demand} | {args.scenario} | N = {args.packets} | {args.cost}")
    print(f"{'heuristic':10s} {'TSTT':>16s} {'expanded':>10s} {'generated':>10s} {'time (s)':>10s}")
    results = {}
    for name in HEURISTICS:
        r = results[name] = solve(network, demand, args, name)
        print(f"{name:10s} {r.metrics.tstt:16.4f} {r.stats['expanded']:10d} "
              f"{r.stats['generated']:10d} {r.runtime:10.4f}")
    return results


if __name__ == "__main__":
    arguments = parse_args()
    compare(arguments) if arguments.compare else run(arguments)
