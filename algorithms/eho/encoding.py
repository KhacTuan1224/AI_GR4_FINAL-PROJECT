"""One gene per candidate path. Coordinates and OD order are explicit."""
from dataclasses import dataclass
from math import isclose, isfinite
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class OD:
    origin: int
    destination: int
    demand: float
    paths: tuple  # tuple of node tuples in Yen order


class Decoded(NamedTuple):
    path_flows: np.ndarray
    edge_flows: np.ndarray
    unmet: float


class Encoding:
    def __init__(self, edges, ods):
        self.edges = tuple(edges)
        self.ods = tuple(ods)
        self.demand_total = sum(od.demand for od in self.ods)
        edge_index = {e: i for i, e in enumerate(self.edges)}
        if len(edge_index) != len(self.edges):
            raise ValueError("Parallel links require distinct edge IDs")
        sizes = []
        path_ids, link_ids, demand = [], [], []
        self.unmet = 0.0
        for od in self.ods:
            if not isfinite(od.demand) or od.demand < 0:
                raise ValueError("Invalid demand")
            if len(set(od.paths)) != len(od.paths):
                raise ValueError("Duplicate path in OD")
            sizes.append(len(od.paths))
            if not od.paths:
                self.unmet += od.demand
            for p in od.paths:
                if not p or (p[0], p[-1]) != (od.origin, od.destination) or len(set(p)) != len(p):
                    raise ValueError("Expected a simple OD path")
                for edge in zip(p, p[1:]):
                    if edge not in edge_index:
                        raise ValueError(f"Missing directed edge {edge}")
                    link_ids.append(edge_index[edge])
                    path_ids.append(len(demand))
                demand.append(od.demand)
        self.dimension = len(demand)
        self.sizes = np.asarray(sizes, dtype=int)
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.active = self.sizes > 0
        self.od_index = np.repeat(np.arange(len(self.ods)), self.sizes)
        self.path_ids = np.asarray(path_ids, dtype=int)
        self.link_ids = np.asarray(link_ids, dtype=int)
        self.demand = np.asarray(demand, dtype=float)

    def decode(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != (self.dimension,) or not np.all(np.isfinite(z)) or np.any((z < 0) | (z > 1)):
            raise ValueError("Expected a finite vector of dimension D in [0,1]")
        totals = np.bincount(self.od_index, weights=z, minlength=len(self.ods))
        den = totals[self.od_index]
        shares = np.divide(z, den, out=1.0 / self.sizes[self.od_index], where=den > 0)
        flows = shares * self.demand
        links = np.bincount(self.link_ids, weights=flows[self.path_ids], minlength=len(self.edges))
        return Decoded(flows, links.astype(float, copy=False), self.unmet)

    def encode(self, path_flows):
        """Canonical representative for known path flows, not an inverse for edge flows."""
        flow = np.asarray(path_flows, dtype=float)
        if flow.shape != (self.dimension,) or not np.all(np.isfinite(flow)) or np.any(flow < 0):
            raise ValueError("Invalid path flows")
        for start, size, od in zip(self.starts, self.sizes, self.ods):
            if size and not isclose(float(flow[start:start + size].sum()), od.demand, abs_tol=1e-9):
                raise ValueError("Path flows must sum to OD demand")
        return np.clip(np.divide(flow, self.demand, out=np.zeros_like(flow),
                                 where=self.demand > 0), 0, 1)

    def edge_map(self, decoded):
        return dict(zip(self.edges, map(float, decoded.edge_flows), strict=True))


class Score(NamedTuple):
    total: float
    tstt: float
    unmet: float
    violation: float
    max_ratio: float


def make_fitness(codec, travel_time, capacities, hard_limits=None, lambda_u=1000., lambda_v=1000.):
    """travel_time(edge_vector) returns *only* the unpenalized system travel time."""
    capacities = np.asarray(capacities, dtype=float)
    if capacities.shape != (len(codec.edges),) or not np.all(np.isfinite(capacities)) or np.any(capacities <= 0):
        raise ValueError("One positive BPR capacity per edge required")
    limits = None if hard_limits is None else np.asarray(hard_limits, dtype=float)
    if limits is not None and (limits.shape != capacities.shape or np.any(np.isnan(limits)) or np.any(limits < 0)):
        raise ValueError("Invalid hard limits; use infinity for unrestricted edges")
    if not all(isfinite(v) and v >= 0 for v in (lambda_u, lambda_v)):
        raise ValueError("Penalty coefficients must be finite and nonnegative")

    def score(z):
        decoded = codec.decode(z)
        x = decoded.edge_flows
        tstt = float(travel_time(x))
        if not isfinite(tstt) or tstt < 0:
            raise ValueError("Invalid unpenalized TSTT")
        excess = 0.0 if limits is None else float(np.maximum(x - limits, 0).sum())
        return Score(tstt + lambda_u * decoded.unmet + lambda_v * excess, tstt,
                     decoded.unmet, excess, float(np.max(x / capacities, initial=0)))
    return score


def domain_travel_time(codec, evaluate, network, demand, get_tstt=lambda m: m.tstt):
    """Adapt the team's evaluate(network, demand, edge_flows) -> Metrics."""
    def travel_time(x):
        by_edge = dict(zip(codec.edges, map(float, x), strict=True))
        return get_tstt(evaluate(network, demand, by_edge))
    return travel_time
