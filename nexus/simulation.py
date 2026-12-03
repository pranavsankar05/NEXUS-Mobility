"""Stateful, seeded execution of a selected journey plan (M5)."""

import math
from statistics import NormalDist
from typing import Optional

import mesa

from nexus.csp import Plan
from nexus.fares import Fare
from nexus.graph import Graph
from nexus.messages import Disruption, MessageLog
from nexus.randomness import RandomStreams


class JourneySimulation(mesa.Model):
    """A Mesa model whose steps advance one simulated journey minute."""

    def __init__(
        self,
        simulation_id: str,
        plan: Plan,
        graph: Graph,
        seed: int,
        time_noise_sigma: float = 0.20,
        weather: str = "clear",
    ) -> None:
        super().__init__(rng=seed)
        if time_noise_sigma < 0:
            raise ValueError("time_noise_sigma must be >= 0")
        self.simulation_id = simulation_id
        self.plan = plan
        self.graph = graph
        self.seed = seed
        self.time_noise_sigma = time_noise_sigma
        self.weather = weather
        self.streams = RandomStreams(seed)
        self.log = MessageLog()
        self.elapsed_min = 0.0
        self.minute = 0.0
        self.leg_index = 0
        self.status = "in_progress" if self.plan.legs else "completed"
        self.replan_needed = False
        self.disruption_reason: Optional[str] = None
        self.blocked_leg: Optional[int] = None
        self.leg_fares = [leg.fare for leg in self.plan.legs]
        self.remaining_by_leg = [self._sample_leg_time(i, leg.minutes) for i, leg in enumerate(self.plan.legs)]

    def _sample_leg_time(self, index: int, expected: float) -> float:
        if self.time_noise_sigma == 0 or expected == 0:
            return expected
        edge_ids = tuple(edge.edge_id for leg in self.plan.legs for edge in leg.edges)
        u = min(max(self.streams.execution_value("journey", edge_ids, index), 1e-12), 1 - 1e-12)
        z = NormalDist().inv_cdf(u)
        return expected * math.exp(self.time_noise_sigma * z - 0.5 * self.time_noise_sigma**2)

    def _matches(self, leg_index: int, target: str) -> bool:
        leg = self.plan.legs[leg_index]
        return target == "all" or target in {
            leg.mode,
            leg.route_id,
            *(edge.edge_id for edge in leg.edges),
            *(edge.submode for edge in leg.edges if edge.submode),
        }

    def _next_matching_leg(self, target: str) -> Optional[int]:
        return next(
            (i for i in range(self.leg_index, len(self.plan.legs)) if self._matches(i, target)),
            None,
        )

    def _advance(self, minutes: float) -> None:
        if minutes <= 0:
            raise ValueError("minutes must be > 0")
        if self.status == "completed" or self.status == "disrupted":
            return
        left = minutes
        while left > 0 and self.leg_index < len(self.plan.legs):
            if self.blocked_leg == self.leg_index:
                self.status = "disrupted"
                break
            used = min(left, self.remaining_by_leg[self.leg_index])
            self.remaining_by_leg[self.leg_index] -= used
            self.elapsed_min += used
            left -= used
            if self.remaining_by_leg[self.leg_index] <= 1e-9:
                self.leg_index += 1
                if self.blocked_leg == self.leg_index:
                    self.status = "disrupted"
                    break
        if self.leg_index >= len(self.plan.legs):
            self.status = "completed"

    def step(self) -> None:
        """Advance one minute, following Mesa's model-step interface."""
        self._advance(1.0)
        self.minute = self.elapsed_min

    def advance(self, minutes: float) -> None:
        """Advance an API-requested duration through one-minute Mesa steps."""
        if minutes <= 0:
            raise ValueError("minutes must be > 0")
        full_minutes = int(minutes)
        for _ in range(full_minutes):
            self.step()
            if self.status in ("completed", "disrupted"):
                return
        fraction = minutes - full_minutes
        if fraction > 1e-9 and self.status not in ("completed", "disrupted"):
            self._advance(fraction)
            self.minute = self.elapsed_min

    def inject(
        self,
        cause: str,
        *,
        target: Optional[str] = None,
        delay_min: float = 0.0,
        value: Optional[float] = None,
    ) -> None:
        if self.status == "completed":
            raise ValueError("cannot add an event to a completed trip")
        current_minute = self.plan.depart_min + self.elapsed_min
        if cause == "rain":
            if value not in (1.0, 2.0):
                raise ValueError("rain value must be 1 (rain) or 2 (heavy rain)")
            self.weather = "rain" if value == 1.0 else "heavy_rain"
            event_target = "all"
        elif cause == "delay":
            if not target or delay_min <= 0:
                raise ValueError("delay needs a target and delay_min > 0")
            index = self._next_matching_leg(target)
            if index is None:
                raise ValueError(f"target {target!r} does not match a remaining journey leg")
            self.remaining_by_leg[index] += delay_min
            event_target = target
        elif cause == "closure":
            if not target:
                raise ValueError("closure needs an edge, route, or mode target")
            index = self._next_matching_leg(target)
            if index is None:
                raise ValueError(f"target {target!r} does not match a remaining journey leg")
            self.blocked_leg = index
            self.replan_needed = True
            self.disruption_reason = f"A closure blocks {target} on the current plan."
            if index == self.leg_index:
                self.status = "disrupted"
            event_target = target
        elif cause == "surge":
            if not target or target not in ("bike_taxi", "cab"):
                raise ValueError("surge target must be bike_taxi or cab")
            if value is None or value < 1.0:
                raise ValueError("surge value must be a multiplier >= 1")
            indices = [i for i in range(self.leg_index, len(self.plan.legs)) if self._matches(i, target)]
            if not indices:
                raise ValueError(f"target {target!r} does not match a remaining journey leg")
            for i in indices:
                fare = self.leg_fares[i]
                self.leg_fares[i] = Fare(
                    fare.low * value, fare.high * value, estimated=True
                )
            event_target = target
        else:
            raise ValueError("cause must be rain, delay, closure, or surge")

        self.log.append(
            Disruption(
                minute=current_minute,
                sender="Environment",
                receiver="Commuter",
                cause=cause,
                target=event_target,
                delay_min=delay_min if cause == "delay" else 0.0,
                value=value,
            )
        )

    def to_dict(self) -> dict:
        if self.leg_index < len(self.plan.legs):
            leg = self.plan.legs[self.leg_index]
            current_node = leg.start_node
            current_leg = self.leg_index
            leg_remaining = self.remaining_by_leg[self.leg_index]
        else:
            current_node = self.plan.destination
            current_leg = None
            leg_remaining = 0.0
        return {
            "simulation_id": self.simulation_id,
            "status": self.status,
            "elapsed_min": self.elapsed_min,
            "arrival_min": self.plan.depart_min + self.elapsed_min if self.status == "completed" else None,
            "current_node": current_node,
            "current_node_name": self.graph.node(current_node).name,
            "current_leg": current_leg,
            "leg_count": len(self.plan.legs),
            "leg_remaining_min": leg_remaining,
            "remaining_min": sum(self.remaining_by_leg[self.leg_index :]),
            "weather": self.weather,
            "replan_needed": self.replan_needed,
            "disruption_reason": self.disruption_reason,
            "fare_low": sum(fare.low for fare in self.leg_fares),
            "fare_high": sum(fare.high for fare in self.leg_fares),
            "events": self.log.rows(),
        }
