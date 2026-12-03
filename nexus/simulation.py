"""Stateful, seeded execution of a selected journey plan (M5)."""

import math
from statistics import NormalDist
from typing import Optional

import mesa

from nexus.csp import Plan, Request
from nexus.fares import Fare
from nexus.graph import Graph
from nexus.messages import Disruption, MessageLog
from nexus.randomness import RandomStreams
from nexus.rules import Situation


class JourneySimulation(mesa.Model):
    """A Mesa model whose steps advance one simulated journey minute."""

    def __init__(
        self,
        simulation_id: str,
        plan: Plan,
        graph: Graph,
        seed: int,
        request: Request,
        situation: Situation,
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
        self.request = request
        self.situation = situation
        self.time_noise_sigma = time_noise_sigma
        self.weather = weather
        self.streams = RandomStreams(seed)
        self.log = MessageLog()
        self.elapsed_min = 0.0
        self.minute = 0.0
        self.trip_depart_min = plan.depart_min
        self.leg_index = 0
        self.status = "in_progress" if self.plan.legs else "completed"
        self.replan_needed = False
        self.disruption_reason: Optional[str] = None
        self.blocked_leg: Optional[int] = None
        self.blocked_edge_ids = set()
        self.fare_paid = Fare.exact(0.0)
        self.walked_minutes = 0.0
        self.completed_vehicle_legs = 0
        self.replan_count = 0
        self.rule_triggers = []
        self.last_replan_message_count = 0
        self.last_replan_reason: Optional[str] = None
        self.route_history = [list(plan.edge_ids())]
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

    def next_matching_leg_index(self, target: str) -> Optional[int]:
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
                leg = self.plan.legs[self.leg_index]
                self.fare_paid = self.fare_paid + self.leg_fares[self.leg_index]
                if leg.mode == "walk":
                    self.walked_minutes += leg.minutes
                else:
                    self.completed_vehicle_legs += 1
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
            index = self.next_matching_leg_index(target)
            if index is None:
                raise ValueError(f"target {target!r} does not match a remaining journey leg")
            self.remaining_by_leg[index] += delay_min
            event_target = target
        elif cause == "closure":
            if not target:
                raise ValueError("closure needs an edge, route, or mode target")
            index = self.next_matching_leg_index(target)
            if index is None:
                raise ValueError(f"target {target!r} does not match a remaining journey leg")
            self.blocked_leg = index
            self.blocked_edge_ids.update(
                edge.edge_id for edge in self.graph.edges()
                if target in {edge.edge_id, edge.route_id, edge.mode, edge.submode}
            )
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

    @property
    def remaining_min(self) -> float:
        return sum(self.remaining_by_leg[self.leg_index :])

    @property
    def current_node(self) -> str:
        if self.leg_index < len(self.plan.legs):
            return self.plan.legs[self.leg_index].start_node
        return self.plan.destination

    @property
    def current_absolute_min(self) -> float:
        return self.trip_depart_min + self.elapsed_min

    def set_situation(self, situation: Situation) -> None:
        self.situation = situation
        self.weather = situation.weather

    def replace_with_replanned_plan(self, plan: Plan) -> None:
        if plan.origin != self.current_node or plan.depart_min < self.current_absolute_min:
            raise ValueError("replanned route must start at the current node and time")
        if plan.destination != self.request.destination:
            raise ValueError("replanned route must keep the original destination")
        self.plan = plan
        self.leg_index = 0
        self.blocked_leg = None
        self.replan_needed = False
        self.disruption_reason = None
        self.leg_fares = [leg.fare for leg in plan.legs]
        self.remaining_by_leg = [
            self._sample_leg_time(i, leg.minutes) for i, leg in enumerate(plan.legs)
        ]
        self.status = "in_progress" if plan.legs else "completed"
        self.replan_count += 1
        self.route_history.append(list(plan.edge_ids()))

    def realize_delay_before_replan(self, leg_index: int, delay_min: float) -> None:
        """Keep an injected delay in elapsed time when replacing the delayed route."""
        self.remaining_by_leg[leg_index] = max(
            0.0, self.remaining_by_leg[leg_index] - delay_min
        )
        self.elapsed_min += delay_min
        self.minute = self.elapsed_min

    def to_dict(self) -> dict:
        if self.leg_index < len(self.plan.legs):
            current_leg = self.leg_index
            leg_remaining = self.remaining_by_leg[self.leg_index]
        else:
            current_leg = None
            leg_remaining = 0.0
        remaining_fare = Fare.exact(0.0)
        for fare in self.leg_fares[self.leg_index :]:
            remaining_fare = remaining_fare + fare
        total_fare = self.fare_paid + remaining_fare
        current_node = self.current_node
        return {
            "simulation_id": self.simulation_id,
            "status": self.status,
            "elapsed_min": self.elapsed_min,
            "arrival_min": self.current_absolute_min if self.status == "completed" else None,
            "current_node": current_node,
            "current_node_name": self.graph.node(current_node).name,
            "current_leg": current_leg,
            "leg_count": len(self.plan.legs),
            "leg_remaining_min": leg_remaining,
            "remaining_min": self.remaining_min,
            "weather": self.weather,
            "replan_needed": self.replan_needed,
            "disruption_reason": self.disruption_reason,
            "fare_low": total_fare.low,
            "fare_high": total_fare.high,
            "replan_count": self.replan_count,
            "rule_triggers": list(self.rule_triggers),
            "route_history": self.route_history,
            "last_replan_message_count": self.last_replan_message_count,
            "last_replan_reason": self.last_replan_reason,
            "event_count": len(self.log.of_kind("Disruption")),
            "events": self.log.rows(),
        }
