"""Search for NEXUS-Mobility: BFS, Dijkstra and A* over the graph.

Pure Python, no Mesa. Search runs over states (node_id, ride_key) so that
boarding waits, pickup waits and interchange times depend on how the traveller
arrived. A ride_key says which vehicle or walk leg the traveller is on:
("walk", ""), ("road", "auto"), ("bus", "B1"), ("metro", "PINK").

Costs come from a cost function cost_fn(graph, prev_key, edge) -> float. Two are
provided: TimeModel.step_minutes (minutes) and distance_cost (km). A cost must
never be negative.

A* needs a heuristic that never overestimates. The helpers below use the
straight-line distance, which is safe only while every edge has
dist_km >= straight-line distance between its ends. The unit tests check this
for the toy graph, and the data step must check it for the real corridor.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from nexus.graph import ROAD_SUBMODES, TRANSIT_MODES, Edge, Graph

RideKey = Tuple[str, str]
CostFn = Callable[[Graph, Optional[RideKey], Edge], float]
Heuristic = Callable[[str], float]


def ride_key(edge: Edge) -> RideKey:
    """Which vehicle or walk leg an edge belongs to."""
    if edge.mode == "walk":
        return ("walk", "")
    if edge.mode == "road":
        return ("road", edge.submode)
    return (edge.mode, edge.route_id)


def _default_road_kmph() -> Dict[str, float]:
    # Standalone-test defaults; the API loads the same settings from config/models.yaml.
    return {"auto": 25.0, "bike_taxi": 30.0, "cab": 28.0}


def _default_pickup_min() -> Dict[str, float]:
    # Standalone-test defaults; the API loads the same settings from config/models.yaml.
    return {"auto": 4.0, "bike_taxi": 3.0, "cab": 5.0}


@dataclass(frozen=True)
class TimeModel:
    """Expected travel minutes per edge (spec section 6).

    road minutes = dist_km / speed_kmph * 60 * (1 + traffic_a * traffic_level)
    Direct defaults are PLACEHOLDERS for tests. The API loads its values from
    config/models.yaml, where each value is marked SOURCED or ASSUMPTION.
    """

    walk_kmph: float = 5.0
    road_kmph: Dict[str, float] = field(default_factory=_default_road_kmph)
    pickup_min: Dict[str, float] = field(default_factory=_default_pickup_min)
    traffic_a: float = 0.5  # how strongly traffic slows road vehicles (>= 0)
    traffic_level: float = 0.0  # 0 = free flow, 1 = heaviest
    wait_fraction: float = 0.5  # expected wait = wait_fraction * headway_min

    def __post_init__(self) -> None:
        if self.walk_kmph <= 0:
            raise ValueError("walk_kmph must be > 0")
        if set(self.road_kmph) != set(ROAD_SUBMODES):
            raise ValueError(f"road_kmph needs exactly the keys {ROAD_SUBMODES}")
        if set(self.pickup_min) != set(ROAD_SUBMODES):
            raise ValueError(f"pickup_min needs exactly the keys {ROAD_SUBMODES}")
        if any(v <= 0 for v in self.road_kmph.values()):
            raise ValueError("road speeds must be > 0")
        if any(v < 0 for v in self.pickup_min.values()):
            raise ValueError("pickup times must be >= 0")
        if self.traffic_a < 0:
            raise ValueError("traffic_a must be >= 0")
        if not 0.0 <= self.traffic_level <= 1.0:
            raise ValueError("traffic_level must be between 0 and 1")
        if not 0.0 <= self.wait_fraction <= 1.0:
            raise ValueError("wait_fraction must be between 0 and 1")

    def step_minutes(self, graph: Graph, prev_key: Optional[RideKey], edge: Edge) -> float:
        """Minutes to take edge, given how the traveller arrived (prev_key)."""
        key = ride_key(edge)
        boarding = prev_key != key
        if edge.mode == "walk":
            return edge.dist_km / self.walk_kmph * 60.0
        if edge.mode == "road":
            minutes = (
                edge.dist_km
                / self.road_kmph[edge.submode]
                * 60.0
                * (1.0 + self.traffic_a * self.traffic_level)
            )
            if boarding:
                minutes += self.pickup_min[edge.submode]
            return minutes
        minutes = float(edge.ride_min)
        if boarding:
            minutes += edge.headway_min * self.wait_fraction
            if prev_key is not None and prev_key[0] in TRANSIT_MODES:
                minutes += graph.node(edge.src).transfer_time_min
        return minutes

    def max_speed_kmph(self, graph: Graph) -> float:
        """Fastest speed any edge can reach (used for the A* time heuristic)."""
        speeds = [self.walk_kmph, *self.road_kmph.values()]
        for edge in graph.edges():
            if edge.mode in TRANSIT_MODES and edge.dist_km > 0:
                if edge.ride_min == 0:
                    return math.inf
                speeds.append(edge.dist_km / edge.ride_min * 60.0)
        return max(speeds)


def distance_cost(graph: Graph, prev_key: Optional[RideKey], edge: Edge) -> float:
    """Static cost for the C0 baseline: edge length in km, no context."""
    return edge.dist_km


@dataclass(frozen=True)
class SearchResult:
    origin: str
    edges: Tuple[Edge, ...]
    cost: float
    expanded: int  # states (or nodes, for BFS) taken off the queue

    def node_ids(self) -> List[str]:
        return [self.origin] + [e.dst for e in self.edges]


def evaluate_path(
    graph: Graph, origin: str, edges: List[Edge], cost_fn: CostFn
) -> float:
    """Total cost of an explicit list of edges, starting at origin."""
    total = 0.0
    here = origin
    key: Optional[RideKey] = None
    for edge in edges:
        if edge.src != here:
            raise ValueError(f"edge {edge.edge_id} does not start at {here!r}")
        step = cost_fn(graph, key, edge)
        if step < 0:
            raise ValueError(f"negative cost on edge {edge.edge_id}")
        total += step
        here = edge.dst
        key = ride_key(edge)
    return total


def zero_heuristic(node_id: str) -> float:
    return 0.0


def distance_heuristic(graph: Graph, goal: str) -> Heuristic:
    """Straight-line km to the goal. Admissible for distance_cost."""
    return lambda node_id: graph.straight_km(node_id, goal)


def time_heuristic(graph: Graph, goal: str, model: TimeModel) -> Heuristic:
    """Straight-line minutes at the fastest possible speed. Admissible for step_minutes."""
    vmax = model.max_speed_kmph(graph)
    if math.isinf(vmax):
        return zero_heuristic
    return lambda node_id: graph.straight_km(node_id, goal) / vmax * 60.0


def _best_first(
    graph: Graph,
    origin: str,
    goal: str,
    cost_fn: CostFn,
    heuristic: Heuristic,
) -> Optional[SearchResult]:
    graph.node(origin)
    graph.node(goal)
    start = (origin, None)
    best: Dict[tuple, float] = {start: 0.0}
    parent: Dict[tuple, Optional[tuple]] = {start: None}
    counter = itertools.count()  # stable tie-break, avoids comparing states
    heap = [(heuristic(origin), next(counter), 0.0, start)]
    closed = set()
    expanded = 0
    while heap:
        _, _, g, state = heapq.heappop(heap)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1
        node_id, key = state
        if node_id == goal:
            edges: List[Edge] = []
            cursor = state
            while parent[cursor] is not None:
                cursor, edge = parent[cursor]
                edges.append(edge)
            edges.reverse()
            return SearchResult(origin=origin, edges=tuple(edges), cost=g, expanded=expanded)
        for edge in graph.out_edges(node_id):
            step = cost_fn(graph, key, edge)
            if step < 0:
                raise ValueError(f"negative cost on edge {edge.edge_id}")
            new_g = g + step
            new_state = (edge.dst, ride_key(edge))
            if new_g < best.get(new_state, math.inf):
                best[new_state] = new_g
                parent[new_state] = (state, edge)
                heapq.heappush(
                    heap, (new_g + heuristic(edge.dst), next(counter), new_g, new_state)
                )
    return None


def dijkstra(
    graph: Graph, origin: str, goal: str, cost_fn: CostFn
) -> Optional[SearchResult]:
    """Cheapest path under cost_fn, or None if the goal is unreachable."""
    return _best_first(graph, origin, goal, cost_fn, zero_heuristic)


def astar(
    graph: Graph, origin: str, goal: str, cost_fn: CostFn, heuristic: Heuristic
) -> Optional[SearchResult]:
    """Same answer as dijkstra when the heuristic is admissible and consistent."""
    return _best_first(graph, origin, goal, cost_fn, heuristic)


def bfs(
    graph: Graph, origin: str, goal: str, cost_fn: CostFn
) -> Optional[SearchResult]:
    """Path with the fewest edges (baseline). cost_fn only scores the result."""
    graph.node(origin)
    graph.node(goal)
    parent: Dict[str, Optional[Tuple[str, Edge]]] = {origin: None}
    queue = deque([origin])
    expanded = 0
    while queue:
        node_id = queue.popleft()
        expanded += 1
        if node_id == goal:
            edges: List[Edge] = []
            cursor = node_id
            while parent[cursor] is not None:
                cursor, edge = parent[cursor]
                edges.append(edge)
            edges.reverse()
            cost = evaluate_path(graph, origin, edges, cost_fn)
            return SearchResult(origin=origin, edges=tuple(edges), cost=cost, expanded=expanded)
        for edge in graph.out_edges(node_id):
            if edge.dst not in parent:
                parent[edge.dst] = (node_id, edge)
                queue.append(edge.dst)
    return None
