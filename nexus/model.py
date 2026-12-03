"""The NEXUS-Mobility Mesa model (spec section 4). Mesa 3.5.1, M3.

Holds the planning context (graph, time model, fares), the four service agents, the
Commuter, named deterministic random streams and the message log. `minute` is the
simulation clock in minutes. Mesa's step() advances it by one minute.
"""

import mesa

from nexus.agents.commuter import CommuterAgent
from nexus.agents.service import AutoAgent, BusAgent, MetroAgent, OnDemandAgent
from nexus.csp import PlanningContext
from nexus.messages import MessageLog
from nexus.randomness import RandomStreams


class NexusModel(mesa.Model):
    def __init__(self, ctx: PlanningContext, seed: int = 0) -> None:
        # Mesa 3.5 deprecates the `seed` keyword in favour of `rng`.
        super().__init__(rng=seed)
        self.ctx = ctx
        self.run_seed = seed
        self.random_streams = RandomStreams(seed)
        self.log = MessageLog()
        self.minute = 0.0
        self._cfp_count = 0
        self.services = [
            BusAgent(self, ctx),
            MetroAgent(self, ctx),
            AutoAgent(self, ctx),
            OnDemandAgent(self, ctx),
        ]
        self.commuter = CommuterAgent(self)

    def next_cfp_id(self) -> str:
        self._cfp_count += 1
        return f"cfp{self._cfp_count}"

    def step(self) -> None:
        self.minute += 1.0
