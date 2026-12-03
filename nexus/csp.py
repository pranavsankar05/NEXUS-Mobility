"""Constraint satisfaction for NEXUS-Mobility (spec sections 7 and 10).

Pure Python, no Mesa. The CSP assembles candidate plans from the graph by depth
first search and keeps only plans that satisfy the hard constraints. Pruning
happens DURING assembly: a partial plan is cut as soon as one constraint fails,
and the cut is counted against that constraint.

Plan model. A plan is a tuple of legs. Consecutive edges with the same ride_key
form one leg (one bus ride, one metro ride on one line, one auto ride, one walk).
Mode labels: walk, bus, metro, auto, bike_taxi, cab.

Hard constraints, in the order they are checked. The first one that fails gets
the count. The v0.1 text of these constraints was not available when this file
was written, so every definition below is an ASSUMPTION to check against intent.

  avoided_modes    a leg uses a mode the user asked to avoid (walk cannot be avoided).
  availability     a leg uses a mode or a route that is currently unavailable.
  transfers        transfers = vehicle legs - 1 (at least 0). Walk legs do not count.
  transfer_timing  boarding_min of every vehicle leg after the first is at most
                   max_transfer_min. boarding_min is the time spent waiting for or
                   changing to that vehicle (expected wait, interchange time, pickup).
  walking          total walking minutes over the whole plan is at most walk_limit_min.
  time             total minutes (waits included) is at most max_time_min. During
                   assembly the straight-line time heuristic from search.py is added
                   as a lower bound on the remaining time.
  budget           fare.high of the whole plan is at most max_budget.

Every constraint can only get worse as a plan grows, so pruning a partial plan never
removes a plan that would have been feasible. This needs fares that do not fall as a
leg gets longer. It holds for the bus chart and the road tariffs. It holds for metro
only if the hand-entered station-pair fares never fall along a line (a data check for
M2). The unit tests compare pruned assembly with a brute force filter on the toy graph.

Arrive-by deadlines are used for reliability rollouts, not as a hard CSP constraint.
Road closures are deferred to replanning (M5).

Counts in `pruned` are PARTIAL candidates cut, not finished plans removed. One cut can
stand for many plans below it.

Search size. Assembly lists every simple path (no node visited twice) of at most
max_edges edges. That is fine on the toy graph, but with road edges between about 20
places it can grow fast when no constraint prunes. Check this at M2 and lower
max_edges if needed.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from nexus.fares import (
    Fare,
    MetroFareTable,
    SurgeRange,
    auto_meter_fare,
    bike_taxi_fare,
    bus_fare,
    cab_fare,
    total_fare,
)
from nexus.graph import Edge, Graph
from nexus.search import RideKey, TimeModel, ride_key, time_heuristic

EPS = 1e-9  # tolerance for float comparisons against limits

VEHICLE_MODES = ("bus", "metro", "auto", "bike_taxi", "cab")
CONSTRAINTS = (
    "avoided_modes",
    "availability",
    "transfers",
    "transfer_timing",
    "walking",
    "time",
    "budget",
)
NO_SURGE = SurgeRange(1.0, 1.0)


# ---- inputs ----------------------------------------------------------


@dataclass(frozen=True)
class PlanningContext:
    """Everything the CSP needs besides the request: the world and the pricing data."""

    graph: Graph
    time_model: TimeModel
    metro_fares: Optional[MetroFareTable] = None
    surge: Mapping[str, SurgeRange] = field(default_factory=dict)  # bike_taxi, cab
    service_unavailability_probability: float = 0.0
    service_decline_probability: float = 0.0

    def __post_init__(self) -> None:
        for mode in self.surge:
            if mode not in ("bike_taxi", "cab"):
                raise ValueError(f"surge is only defined for bike_taxi and cab, not {mode!r}")
        for name in ("service_unavailability_probability", "service_decline_probability"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class Request:
    """One planning request. None means "no limit" for every constraint.

    depart_min is the departure as minutes after midnight (it decides night fares).
    """

    origin: str
    destination: str
    depart_min: float
    max_budget: Optional[float] = None  # rupees
    max_time_min: Optional[float] = None  # minutes, whole journey
    max_transfers: Optional[int] = None
    walk_limit_min: Optional[float] = None  # total walking minutes (tiny = cannot walk)
    max_transfer_min: Optional[float] = None  # per transfer, boarding_min of the leg
    avoided_modes: FrozenSet[str] = frozenset()
    unavailable_modes: FrozenSet[str] = frozenset()  # environment, not user choice
    unavailable_routes: FrozenSet[str] = frozenset()
    arrive_by_min: Optional[float] = None  # absolute minutes on the request's service-day timeline

    def __post_init__(self) -> None:
        object.__setattr__(self, "avoided_modes", frozenset(self.avoided_modes))
        object.__setattr__(self, "unavailable_modes", frozenset(self.unavailable_modes))
        object.__setattr__(self, "unavailable_routes", frozenset(self.unavailable_routes))
        if self.depart_min < 0:
            raise ValueError("depart_min must be >= 0")
        if self.arrive_by_min is not None and self.arrive_by_min < 0:
            raise ValueError("arrive_by_min must be >= 0")
        for name in ("max_budget", "max_time_min", "max_transfers", "walk_limit_min", "max_transfer_min"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0")
        if not self.avoided_modes <= set(VEHICLE_MODES):
            raise ValueError(f"avoided_modes must be a subset of {VEHICLE_MODES}")
        if not self.unavailable_modes <= set(VEHICLE_MODES):
            raise ValueError(f"unavailable_modes must be a subset of {VEHICLE_MODES}")


# ---- plans -----------------------------------------------------------


@dataclass(frozen=True)
class Leg:
    mode: str  # walk, bus, metro, auto, bike_taxi, cab
    route_id: str  # bus and metro only, else ""
    edges: Tuple[Edge, ...]
    start_node: str
    end_node: str
    dist_km: float
    minutes: float  # total minutes of this leg, boarding_min included
    boarding_min: float  # wait, interchange or pickup time at the start of the leg
    start_offset_min: float  # minutes after departure when the leg starts
    fare: Fare


@dataclass(frozen=True)
class Plan:
    origin: str
    depart_min: float
    legs: Tuple[Leg, ...]

    @property
    def destination(self) -> str:
        return self.legs[-1].end_node if self.legs else self.origin

    @property
    def total_minutes(self) -> float:
        return sum(leg.minutes for leg in self.legs)

    @property
    def fare(self) -> Fare:
        return total_fare(leg.fare for leg in self.legs)

    @property
    def vehicle_legs(self) -> Tuple[Leg, ...]:
        return tuple(leg for leg in self.legs if leg.mode != "walk")

    @property
    def transfers(self) -> int:
        return max(0, len(self.vehicle_legs) - 1)

    @property
    def walk_minutes(self) -> float:
        return sum(leg.minutes for leg in self.legs if leg.mode == "walk")

    @property
    def modes(self) -> Tuple[str, ...]:
        return tuple(leg.mode for leg in self.legs)

    def edge_ids(self) -> Tuple[str, ...]:
        return tuple(edge.edge_id for leg in self.legs for edge in leg.edges)


def mode_label(key: RideKey) -> str:
    kind, ident = key
    return ident if kind == "road" else kind


def _leg_fare(ctx: PlanningContext, mode: str, edges: List[Edge], start_minute: float) -> Fare:
    """Fare of one leg. ASSUMPTION: an auto fare uses the clock time at which the
    traveller reaches the pickup point (start of the leg, before the pickup wait)."""
    dist = sum(edge.dist_km for edge in edges)
    if mode == "walk":
        return Fare.exact(0.0)
    if mode == "bus":
        return bus_fare(dist)
    if mode == "metro":
        if ctx.metro_fares is None:
            raise ValueError("a MetroFareTable is needed to price metro legs")
        return ctx.metro_fares.fare(edges[0].src, edges[-1].dst)
    if mode == "auto":
        return auto_meter_fare(dist, start_minute)
    surge = ctx.surge.get(mode, NO_SURGE)
    if mode == "bike_taxi":
        return bike_taxi_fare(dist, surge)
    return cab_fare(dist, surge)


def make_plan(
    ctx: PlanningContext, origin: str, depart_min: float, edges: Iterable[Edge]
) -> Plan:
    """Group a connected list of edges into legs and price and time each leg."""
    runs: List[Tuple[RideKey, List[Edge]]] = []
    here = origin
    for edge in edges:
        if edge.src != here:
            raise ValueError(f"edge {edge.edge_id} does not start at {here!r}")
        key = ride_key(edge)
        if runs and runs[-1][0] == key:
            runs[-1][1].append(edge)
        else:
            runs.append((key, [edge]))
        here = edge.dst

    graph, model = ctx.graph, ctx.time_model
    legs: List[Leg] = []
    prev_key: Optional[RideKey] = None
    offset = 0.0
    for key, run in runs:
        minutes = 0.0
        before = prev_key
        for edge in run:
            minutes += model.step_minutes(graph, before, edge)
            before = key
        # boarding time = this leg's first step with and without the boarding extras
        boarding = model.step_minutes(graph, prev_key, run[0]) - model.step_minutes(
            graph, key, run[0]
        )
        mode = mode_label(key)
        legs.append(
            Leg(
                mode=mode,
                route_id=key[1] if key[0] in ("bus", "metro") else "",
                edges=tuple(run),
                start_node=run[0].src,
                end_node=run[-1].dst,
                dist_km=sum(edge.dist_km for edge in run),
                minutes=minutes,
                boarding_min=boarding,
                start_offset_min=offset,
                fare=_leg_fare(ctx, mode, run, depart_min + offset),
            )
        )
        offset += minutes
        prev_key = key
    return Plan(origin=origin, depart_min=depart_min, legs=tuple(legs))


# ---- constraints -----------------------------------------------------


def violations(request: Request, plan: Plan, remaining_min: float = 0.0) -> List[str]:
    """Names of every violated constraint, in CONSTRAINTS order.

    remaining_min is a lower bound on the minutes still needed to reach the goal
    (0 for a finished plan). It only affects the time constraint.
    """
    found: List[str] = []
    vehicle = plan.vehicle_legs
    if any(leg.mode in request.avoided_modes for leg in plan.legs):
        found.append("avoided_modes")
    if any(
        leg.mode in request.unavailable_modes
        or (leg.route_id != "" and leg.route_id in request.unavailable_routes)
        for leg in plan.legs
    ):
        found.append("availability")
    if request.max_transfers is not None and plan.transfers > request.max_transfers:
        found.append("transfers")
    if request.max_transfer_min is not None and any(
        leg.boarding_min > request.max_transfer_min + EPS for leg in vehicle[1:]
    ):
        found.append("transfer_timing")
    if request.walk_limit_min is not None and plan.walk_minutes > request.walk_limit_min + EPS:
        found.append("walking")
    if (
        request.max_time_min is not None
        and plan.total_minutes + remaining_min > request.max_time_min + EPS
    ):
        found.append("time")
    if request.max_budget is not None and plan.fare.high > request.max_budget + EPS:
        found.append("budget")
    return found


# ---- assembly --------------------------------------------------------


@dataclass(frozen=True)
class Assembly:
    plans: Tuple[Plan, ...]  # feasible plans, in depth first order (not ranked)
    pruned: Dict[str, int]  # partial candidates cut, per constraint
    expanded: int  # partial candidates examined, root included
    edge_limit_cuts: int  # candidates stopped by max_edges (not a user constraint)


def assemble_plans(ctx: PlanningContext, request: Request, max_edges: int = 8) -> Assembly:
    """Depth first search over simple paths with constraint pruning."""
    if max_edges < 0:
        raise ValueError("max_edges must be >= 0")
    graph = ctx.graph
    graph.node(request.origin)
    graph.node(request.destination)
    remaining = time_heuristic(graph, request.destination, ctx.time_model)

    pruned: Dict[str, int] = {name: 0 for name in CONSTRAINTS}
    plans: List[Plan] = []
    stats = {"expanded": 0, "edge_limit": 0}

    def visit(edges: List[Edge], node: str, visited: set) -> None:
        stats["expanded"] += 1
        plan = make_plan(ctx, request.origin, request.depart_min, edges)
        found = violations(request, plan, remaining(node))
        if found:
            pruned[found[0]] += 1
            return
        if node == request.destination:
            plans.append(plan)
            return
        if len(edges) >= max_edges:
            stats["edge_limit"] += 1
            return
        for edge in graph.out_edges(node):
            if edge.dst in visited:
                continue
            visited.add(edge.dst)
            edges.append(edge)
            visit(edges, edge.dst, visited)
            edges.pop()
            visited.remove(edge.dst)

    visit([], request.origin, {request.origin})
    return Assembly(
        plans=tuple(plans),
        pruned=pruned,
        expanded=stats["expanded"],
        edge_limit_cuts=stats["edge_limit"],
    )


# ---- relaxation hints ("What would change this?", spec section 10) ----

# (constraint name, Request field, extra amount a plan needs beyond the limit)
_RELAXABLE = (
    ("budget", "max_budget", lambda plan, req: plan.fare.high - req.max_budget),
    ("walking", "walk_limit_min", lambda plan, req: plan.walk_minutes - req.walk_limit_min),
    ("transfers", "max_transfers", lambda plan, req: float(plan.transfers - req.max_transfers)),
    ("time", "max_time_min", lambda plan, req: plan.total_minutes - req.max_time_min),
)


@dataclass(frozen=True)
class Relaxation:
    """Loosening ONE constraint by `needed` makes `plan` feasible.

    Units: rupees (budget), minutes (walking, time), count (transfers).
    """

    constraint: str
    needed: float
    plan: Plan


@dataclass(frozen=True)
class CSPResult:
    plans: Tuple[Plan, ...]
    pruned: Dict[str, int]
    expanded: int
    edge_limit_cuts: int
    relaxations: Tuple[Relaxation, ...]  # only filled when plans is empty


def solve(ctx: PlanningContext, request: Request, max_edges: int = 8) -> CSPResult:
    """Feasible plans, pruning counts and, when nothing fits, relaxation hints.

    For each relaxable constraint that the request sets, the CSP drops that one
    constraint, keeps all others, and reports the plan that needs the smallest extra
    amount. A constraint with no feasible plan even when dropped gets no hint, so an
    empty hint list means no single relaxation is enough. Time is offered besides the
    three constraints named in the spec (budget, walking, transfers).
    """
    base = assemble_plans(ctx, request, max_edges)
    hints: List[Relaxation] = []
    if not base.plans:
        for name, field_name, needed_by in _RELAXABLE:
            if getattr(request, field_name) is None:
                continue
            relaxed = dataclasses.replace(request, **{field_name: None})
            other = assemble_plans(ctx, relaxed, max_edges)
            if not other.plans:
                continue
            best = min(
                other.plans,
                key=lambda p: (needed_by(p, request), p.total_minutes, p.edge_ids()),
            )
            hints.append(Relaxation(name, max(0.0, needed_by(best, request)), best))
    return CSPResult(
        plans=base.plans,
        pruned=base.pruned,
        expanded=base.expanded,
        edge_limit_cuts=base.edge_limit_cuts,
        relaxations=tuple(hints),
    )
