"""Commuter agent for NEXUS-Mobility (spec section 5). Mesa agent, M3.

The Commuter sends one CFP to every service agent, collects Bids and Declines, and awards
the best bid. "Best" is by time or by fare (a placeholder rule for this step; scoring comes
later). Every message goes into the model's log.

Counter round (optional, at most one). With counter_round=True, when no bid arrived and the
request has a fare or time limit, the Commuter sends one Counter, with the same limits, to
every agent that declined. Agents that cannot concede stay silent. Negotiation.rescued is
True when the counter round produced a bid where the first round produced none.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import mesa

from nexus.messages import CFP, Award, Bid, Counter, Decline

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


def _bid_key(prefer: str):
    if prefer == "time":
        return lambda b: (b.minutes, b.fare_high, b.sender, b.edge_ids)
    return lambda b: (b.fare_high, b.minutes, b.sender, b.edge_ids)


class CommuterAgent(mesa.Agent):
    agent_name = "Commuter"

    def step(self) -> None:
        pass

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