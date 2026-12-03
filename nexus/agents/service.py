"""Service agents for NEXUS-Mobility (spec section 5). Mesa agents, M3.

Each service agent owns only the edges of its own mode and answers a CFP with Bids or one
Decline. It searches its own network (Dijkstra on expected minutes), so a bid is a
single-mode offer between the CFP's origin and destination. Multi-leg plans come from
later steps (hub sub-CFPs).

  Bus       all bus edges
  Metro     all metro edges
  Auto      auto road edges, exact meter fare
  OnDemand  bike_taxi and cab road edges, one bid per submode, estimated fare range

The CFP limits (max_fare against fare.high, max_minutes) turn a bid into a decline.

Counter round (spec section 5). Only agents with can_concede answer a Counter; Bus and
Metro stay silent because their fares and times are fixed. ASSUMPTIONS, not from the spec:
  Auto      can_concede but cannot change the meter fare or the trip time, so it declines.
  OnDemand  can cap its price range at the counter's max_fare if its lowest fare fits
            under the cap (it commits to no surge above the cap). It cannot shorten the
            trip. Changing the pickup time is not implemented yet.

Seeded unavailability and random declines use independent per-agent, per-minute streams
from spec section 11. Their outcomes do not depend on CFP call order.
"""

from typing import Callable, Dict, List, Optional, Tuple

import mesa

from nexus.csp import EPS, Plan, PlanningContext, make_plan
from nexus.graph import Edge, Graph
from nexus.messages import CFP, Bid, Counter, Decline, Message
from nexus.search import dijkstra

EdgeFilter = Callable[[Edge], bool]


def subgraph(graph: Graph, keep: EdgeFilter) -> Graph:
    """All nodes of graph, but only the edges that keep() accepts."""
    sub = Graph()
    for node in graph.nodes():
        sub.add_node(node)
    for edge in graph.edges():
        if keep(edge):
            sub.add_edge(edge)
    return sub


class ServiceAgent(mesa.Agent):
    agent_name = ""
    can_concede = False  # answers a Counter at all
    concedes_price = False  # may cap its fare range at a counter's max_fare

    def __init__(self, model, ctx: PlanningContext) -> None:
        super().__init__(model)
        self.ctx = ctx
        self.networks: Dict[str, Graph] = {
            label: subgraph(ctx.graph, keep) for label, keep in self.offers().items()
        }
        self.cfps: Dict[str, CFP] = {}  # CFPs seen, so a Counter can find its CFP

    def offers(self) -> Dict[str, EdgeFilter]:
        """label -> edge filter. One network and one bid per label."""
        raise NotImplementedError

    def step(self) -> None:
        pass  # agents only react to messages in this milestone

    def _seeded_decline(
        self, minute: float, receiver: str, cfp_id: str
    ) -> Optional[Decline]:
        outcome = self.model.random_streams.service_outcome(
            self.agent_name,
            minute,
            self.ctx.service_unavailability_probability,
            self.ctx.service_decline_probability,
        )
        if outcome is None:
            return None
        return Decline(
            minute=minute,
            sender=self.agent_name,
            receiver=receiver,
            cfp_id=cfp_id,
            reason=f"seeded {outcome}",
        )

    def _route(
        self, network: Graph, label: str, cfp: CFP
    ) -> Tuple[Optional[Plan], str]:
        """The agent's fastest plan for the CFP, or (None, reason)."""
        found = dijkstra(network, cfp.origin, cfp.destination, self.ctx.time_model.step_minutes)
        if found is None:
            return None, f"no {label} route"
        if not found.edges:
            return None, "origin equals destination"
        return make_plan(self.ctx, cfp.origin, cfp.depart_min, found.edges), ""

    def _bid(self, minute: float, receiver: str, cfp_id: str, plan: Plan, fare_high: float) -> Bid:
        return Bid(
            minute=minute,
            sender=self.agent_name,
            receiver=receiver,
            cfp_id=cfp_id,
            edge_ids=plan.edge_ids(),
            minutes=plan.total_minutes,
            fare_low=plan.fare.low,
            fare_high=fare_high,
            estimated=plan.fare.estimated,
        )

    def handle_cfp(self, cfp: CFP) -> List[Message]:
        self.cfps[cfp.cfp_id] = cfp
        seeded_decline = self._seeded_decline(cfp.minute, cfp.sender, cfp.cfp_id)
        if seeded_decline is not None:
            return [seeded_decline]
        replies: List[Message] = []
        reasons: List[str] = []
        for label, network in self.networks.items():
            plan, reason = self._route(network, label, cfp)
            if plan is None:
                reasons.append(reason)
                continue
            if cfp.max_fare is not None and plan.fare.high > cfp.max_fare + EPS:
                reasons.append(f"{label} fare above limit")
                continue
            if cfp.max_minutes is not None and plan.total_minutes > cfp.max_minutes + EPS:
                reasons.append(f"{label} time above limit")
                continue
            replies.append(self._bid(cfp.minute, cfp.sender, cfp.cfp_id, plan, plan.fare.high))
        if not replies:
            replies.append(
                Decline(
                    minute=cfp.minute,
                    sender=self.agent_name,
                    receiver=cfp.sender,
                    cfp_id=cfp.cfp_id,
                    reason="; ".join(reasons),
                )
            )
        return replies

    def handle_counter(self, counter: Counter) -> List[Message]:
        """Answer a Counter with revised Bids or one Decline. Silent if the agent
        cannot concede. Raises KeyError for a CFP this agent never saw."""
        if not self.can_concede:
            return []
        cfp = self.cfps[counter.cfp_id]
        seeded_decline = self._seeded_decline(counter.minute, counter.sender, counter.cfp_id)
        if seeded_decline is not None:
            return [seeded_decline]
        replies: List[Message] = []
        reasons: List[str] = []
        for label, network in self.networks.items():
            plan, reason = self._route(network, label, cfp)
            if plan is None:
                reasons.append(reason)
                continue
            if counter.max_minutes is not None and plan.total_minutes > counter.max_minutes + EPS:
                reasons.append(f"{label} cannot shorten the trip")
                continue
            fare_high = plan.fare.high
            if counter.max_fare is not None and fare_high > counter.max_fare + EPS:
                if not self.concedes_price:
                    reasons.append(f"{label} fare is fixed")
                    continue
                if plan.fare.low > counter.max_fare + EPS:
                    reasons.append(f"{label} lowest fare is above the cap")
                    continue
                fare_high = counter.max_fare  # commits to a price range capped here
            replies.append(self._bid(counter.minute, counter.sender, counter.cfp_id, plan, fare_high))
        if not replies:
            replies.append(
                Decline(
                    minute=counter.minute,
                    sender=self.agent_name,
                    receiver=counter.sender,
                    cfp_id=counter.cfp_id,
                    reason="counter: " + "; ".join(reasons),
                )
            )
        return replies


class BusAgent(ServiceAgent):
    agent_name = "Bus"

    def offers(self) -> Dict[str, EdgeFilter]:
        return {"bus": lambda e: e.mode == "bus"}


class MetroAgent(ServiceAgent):
    agent_name = "Metro"

    def offers(self) -> Dict[str, EdgeFilter]:
        return {"metro": lambda e: e.mode == "metro"}


class AutoAgent(ServiceAgent):
    agent_name = "Auto"
    can_concede = True  # but only to decline: the meter fare is fixed

    def offers(self) -> Dict[str, EdgeFilter]:
        return {"auto": lambda e: e.mode == "road" and e.submode == "auto"}


class OnDemandAgent(ServiceAgent):
    agent_name = "OnDemand"
    can_concede = True
    concedes_price = True

    def offers(self) -> Dict[str, EdgeFilter]:
        return {
            "bike_taxi": lambda e: e.mode == "road" and e.submode == "bike_taxi",
            "cab": lambda e: e.mode == "road" and e.submode == "cab",
        }
