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
Random unavailability is not here yet (it needs the seeded streams of spec section 11).
"""

from typing import Callable, Dict, List

import mesa

from nexus.csp import EPS, PlanningContext, make_plan
from nexus.graph import Edge, Graph
from nexus.messages import CFP, Bid, Decline, Message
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

    def __init__(self, model, ctx: PlanningContext) -> None:
        super().__init__(model)
        self.ctx = ctx
        self.networks: Dict[str, Graph] = {
            label: subgraph(ctx.graph, keep) for label, keep in self.offers().items()
        }

    def offers(self) -> Dict[str, EdgeFilter]:
        """label -> edge filter. One network and one bid per label."""
        raise NotImplementedError

    def step(self) -> None:
        pass  # agents only react to messages in this milestone

    def handle_cfp(self, cfp: CFP) -> List[Message]:
        replies: List[Message] = []
        reasons: List[str] = []
        for label, network in self.networks.items():
            found = dijkstra(network, cfp.origin, cfp.destination, self.ctx.time_model.step_minutes)
            if found is None:
                reasons.append(f"no {label} route")
                continue
            if not found.edges:
                reasons.append("origin equals destination")
                continue
            plan = make_plan(self.ctx, cfp.origin, cfp.depart_min, found.edges)
            if cfp.max_fare is not None and plan.fare.high > cfp.max_fare + EPS:
                reasons.append(f"{label} fare above limit")
                continue
            if cfp.max_minutes is not None and plan.total_minutes > cfp.max_minutes + EPS:
                reasons.append(f"{label} time above limit")
                continue
            replies.append(
                Bid(
                    minute=cfp.minute,
                    sender=self.agent_name,
                    receiver=cfp.sender,
                    cfp_id=cfp.cfp_id,
                    edge_ids=plan.edge_ids(),
                    minutes=plan.total_minutes,
                    fare_low=plan.fare.low,
                    fare_high=plan.fare.high,
                    estimated=plan.fare.estimated,
                )
            )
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

    def offers(self) -> Dict[str, EdgeFilter]:
        return {"auto": lambda e: e.mode == "road" and e.submode == "auto"}


class OnDemandAgent(ServiceAgent):
    agent_name = "OnDemand"

    def offers(self) -> Dict[str, EdgeFilter]:
        return {
            "bike_taxi": lambda e: e.mode == "road" and e.submode == "bike_taxi",
            "cab": lambda e: e.mode == "road" and e.submode == "cab",
        }