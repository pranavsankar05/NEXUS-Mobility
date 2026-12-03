"""Commuter agent for NEXUS-Mobility (spec section 5). Mesa agent, M3.

Two ways to ask the service agents for offers.

negotiate(...)        one CFP origin to destination, collect Bids and Declines, award the
                      best bid (placeholder rule: by time or by fare). Optional counter
                      round: with counter_round=True, when no bid arrived and the request
                      has a fare or time limit, the Commuter sends one Counter (same limits)
                      to every agent that declined. Agents that cannot concede stay silent.
                      Negotiation.rescued is True when the counter round produced a bid
                      where the first round produced none.

plan_candidates(...)  multi-leg planning with hub sub-CFPs. The Commuter asks for a direct
                      offer and, for the nearest hubs at each end (at most hubs_per_end),
                      for the first mile, the trunk and the last mile. It chains the bid
                      routes (and its own walking legs, which need no bids) into candidate
                      plans, lets the engine price and time every full plan again with
                      make_plan, and keeps the plans that satisfy the request's hard
                      constraints. It sends no Award: ranking and awarding come with scoring.
                      At most 1 + 3 + 3 + 9 = 16 sub-CFPs per request with 3 hubs per end.

Every message goes into the model's log.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mesa

from nexus.agents.service import subgraph
from nexus.csp import CONSTRAINTS, Plan, Request, make_plan, violations
from nexus.hubs import DEFAULT_HUBS_PER_END, hubs_near
from nexus.messages import CFP, Award, Bid, Counter, Decline
from nexus.search import dijkstra

PREFERENCES = ("time", "fare")


@dataclass(frozen=True)
class Negotiation:
    cfps: Tuple[CFP, ...]
    bids: Tuple[Bid, ...]
    declines: Tuple[Decline, ...]
    winner: Optional[Bid]
    award: Optional[Award]
    counters: Tuple[Counter, ...] = ()
    rescued: bool = False


@dataclass(frozen=True)
class Candidates:
    plans: Tuple[Plan, ...]  # feasible plans, in the order they were built (not ranked)
    all_plans: Tuple[Plan, ...]  # distinct complete simple candidates, including rejected ones
    rejected: Dict[str, int]  # finished candidates that broke a constraint (first one named)
    considered: int  # distinct simple candidates that were priced and checked
    sub_cfps: int  # CFP rounds sent (each goes to every service agent)
    hub_pairs: Tuple[Tuple[str, str], ...]  # (origin hub, destination hub) pairs asked
    messages: int  # messages added to the log by this call


def _bid_key(prefer: str):
    if prefer == "time":
        return lambda b: (b.minutes, b.fare_high, b.sender, b.edge_ids)
    return lambda b: (b.fare_high, b.minutes, b.sender, b.edge_ids)


class CommuterAgent(mesa.Agent):
    agent_name = "Commuter"

    def __init__(self, model) -> None:
        super().__init__(model)
        self._walk_net = None  # walking-only subgraph, built on first use

    def step(self) -> None:
        pass

    # ---- asking the service agents ----------------------------------

    def _ask(
        self,
        origin: str,
        destination: str,
        depart_min: float,
        max_fare: Optional[float] = None,
        max_minutes: Optional[float] = None,
    ):
        """One CFP round to every service agent. Returns (cfp_id, cfps, bids, declines)."""
        model = self.model
        cfp_id = model.next_cfp_id()
        minute = model.minute

        cfps = []
        for service in model.services:
            cfp = CFP(
                minute=minute,
                sender=self.agent_name,
                receiver=service.agent_name,
                cfp_id=cfp_id,
                origin=origin,
                destination=destination,
                depart_min=depart_min,
                max_fare=max_fare,
                max_minutes=max_minutes,
            )
            model.log.append(cfp)
            cfps.append(cfp)

        bids, declines = [], []
        for service, cfp in zip(model.services, cfps):
            for reply in service.handle_cfp(cfp):
                model.log.append(reply)
                (bids if isinstance(reply, Bid) else declines).append(reply)
        return cfp_id, cfps, bids, declines

    # ---- single CFP with optional counter round ---------------------

    def negotiate(
        self,
        origin: str,
        destination: str,
        depart_min: float,
        max_fare: Optional[float] = None,
        max_minutes: Optional[float] = None,
        prefer: str = "time",
        counter_round: bool = False,
    ) -> Negotiation:
        if prefer not in PREFERENCES:
            raise ValueError(f"prefer must be one of {PREFERENCES}")
        model = self.model
        model.ctx.graph.node(origin)  # unknown nodes fail before anything is logged
        model.ctx.graph.node(destination)
        minute = model.minute
        cfp_id, cfps, bids, declines = self._ask(
            origin, destination, depart_min, max_fare, max_minutes
        )

        counters = []
        has_limit = max_fare is not None or max_minutes is not None
        if counter_round and not bids and has_limit:
            by_name = {service.agent_name: service for service in model.services}
            for declined in list(declines):
                counter = Counter(
                    minute=minute,
                    sender=self.agent_name,
                    receiver=declined.sender,
                    cfp_id=cfp_id,
                    max_fare=max_fare,
                    max_minutes=max_minutes,
                )
                model.log.append(counter)
                counters.append(counter)
                for reply in by_name[declined.sender].handle_counter(counter):
                    model.log.append(reply)
                    (bids if isinstance(reply, Bid) else declines).append(reply)
        rescued = bool(counters) and bool(bids)

        winner = award = None
        if bids:
            winner = min(bids, key=_bid_key(prefer))
            award = Award(
                minute=minute,
                sender=self.agent_name,
                receiver=winner.sender,
                cfp_id=cfp_id,
                edge_ids=winner.edge_ids,
            )
            model.log.append(award)
        return Negotiation(
            tuple(cfps), tuple(bids), tuple(declines), winner, award, tuple(counters), rescued
        )

    # ---- hub sub-CFPs ------------------------------------------------

    def _walk_edges(self, a: str, b: str) -> Tuple[str, ...]:
        """The Commuter's own walking route a to b (edge ids), or () if none. No messages."""
        graph = self.model.ctx.graph
        if self._walk_net is None:
            self._walk_net = subgraph(graph, lambda edge: edge.mode == "walk")
        found = dijkstra(self._walk_net, a, b, self.model.ctx.time_model.step_minutes)
        if found is None or not found.edges:
            return ()
        return tuple(edge.edge_id for edge in found.edges)

    def plan_candidates(
        self, request: Request, hubs_per_end: int = DEFAULT_HUBS_PER_END
    ) -> Candidates:
        model = self.model
        ctx = model.ctx
        graph = ctx.graph
        origin, destination = request.origin, request.destination
        graph.node(origin)  # unknown nodes fail before anything is logged
        graph.node(destination)
        start_messages = len(model.log)

        sub_cfps = 0
        cache: Dict[Tuple[str, str], List[Tuple[str, ...]]] = {}

        def options(a: str, b: str) -> List[Tuple[str, ...]]:
            """Distinct edge-id routes from a to b: one CFP round, plus walking."""
            nonlocal sub_cfps
            if (a, b) not in cache:
                _, _, bids, _ = self._ask(a, b, request.depart_min)
                sub_cfps += 1
                found = sorted({bid.edge_ids for bid in bids})
                walk = self._walk_edges(a, b)
                if walk and walk not in found:
                    found.append(walk)
                cache[(a, b)] = found
            return cache[(a, b)]

        raw: List[Tuple[str, ...]] = []
        pairs: List[Tuple[str, str]] = []
        if origin == destination:
            raw.append(())
        else:
            raw.extend(options(origin, destination))
            near_origin = hubs_near(graph, origin, hubs_per_end, exclude=(destination,))
            near_dest = hubs_near(graph, destination, hubs_per_end, exclude=(origin,))
            reach_from_origin = [hub for hub in near_origin if options(origin, hub)]
            reach_dest = [hub for hub in near_dest if options(hub, destination)]
            pairs = [(a, b) for a in reach_from_origin for b in reach_dest if a != b]
            for a, b in pairs:
                for first in options(origin, a):
                    for trunk in options(a, b):
                        for last in options(b, destination):
                            raw.append(first + trunk + last)

        plans: List[Plan] = []
        all_plans: List[Plan] = []
        rejected: Dict[str, int] = {name: 0 for name in CONSTRAINTS}
        seen = set()
        considered = 0
        for edge_ids in raw:
            if edge_ids in seen:
                continue
            seen.add(edge_ids)
            edges = [graph.edge(edge_id) for edge_id in edge_ids]
            nodes = [origin] + [edge.dst for edge in edges]
            if len(set(nodes)) != len(nodes):
                continue  # revisits a place, not a sensible plan
            considered += 1
            plan = make_plan(ctx, origin, request.depart_min, edges)
            all_plans.append(plan)
            found = violations(request, plan)
            if found:
                rejected[found[0]] += 1
            else:
                plans.append(plan)
        return Candidates(
            plans=tuple(plans),
            all_plans=tuple(all_plans),
            rejected=rejected,
            considered=considered,
            sub_cfps=sub_cfps,
            hub_pairs=tuple(pairs),
            messages=len(model.log) - start_messages,
        )
