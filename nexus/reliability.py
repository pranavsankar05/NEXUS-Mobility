"""Seeded execution rollouts for candidate journey plans (M5 reliability step)."""

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Optional, Tuple

from nexus.csp import Plan
from nexus.graph import Graph
from nexus.randomness import RandomStreams


@dataclass(frozen=True)
class ReliabilityEstimate:
    simulated: bool
    sample_count: int
    on_time_probability: Optional[float]
    missed_connection_probability: float
    missed_connections_mean: float
    leave_by_min: Optional[float]
    confidence_level: float
    time_p10_min: float
    time_p90_min: float
    fare_p10: float
    fare_p90: float
    assumptions: Tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _uniform(streams: RandomStreams, plan_key: tuple, rollout: int, *keys) -> float:
    return streams.execution_value(*plan_key, rollout, *keys)


def _time_multiplier(
    streams: RandomStreams, plan_key: tuple, rollout: int, leg_index: int, part: str, sigma: float
) -> float:
    if sigma == 0.0:
        return 1.0
    u = min(max(_uniform(streams, plan_key, rollout, "time", leg_index, part), 1e-12), 1 - 1e-12)
    z = NormalDist().inv_cdf(u)
    return math.exp(sigma * z - 0.5 * sigma * sigma)


def _nearest_rank(values, probability: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def _rollout(plan: Plan, graph: Graph, streams: RandomStreams, rollout: int, sigma: float):
    plan_key = plan.edge_ids() or (plan.origin, plan.destination)
    elapsed = 0.0
    missed_count = 0
    sampled_fare = 0.0
    previous_vehicle_mode = None

    for leg_index, leg in enumerate(plan.legs):
        if leg.mode in ("bus", "metro"):
            headway = float(leg.edges[0].headway_min)
            buffer = headway * _uniform(streams, plan_key, rollout, "headway", leg_index)
            is_connection = previous_vehicle_mode in ("bus", "metro")
            transfer = (
                graph.node(leg.start_node).transfer_time_min
                if is_connection
                else 0.0
            )
            ride_min = sum(float(edge.ride_min) for edge in leg.edges)
            ride_min *= _time_multiplier(streams, plan_key, rollout, leg_index, "ride", sigma)

            if is_connection:
                ready = elapsed + transfer
                scheduled_departure = leg.start_offset_min + transfer + buffer
                if ready > scheduled_departure:
                    missed_count += max(1, math.ceil((ready - scheduled_departure) / headway))
                    scheduled_departure += math.ceil((ready - scheduled_departure) / headway) * headway
                actual_departure = max(ready, scheduled_departure)
                elapsed = actual_departure + ride_min
            else:
                elapsed += buffer + ride_min
        elif leg.mode == "road":
            pickup = leg.boarding_min * _time_multiplier(
                streams, plan_key, rollout, leg_index, "pickup", sigma
            )
            ride = max(0.0, leg.minutes - leg.boarding_min)
            ride *= _time_multiplier(streams, plan_key, rollout, leg_index, "ride", sigma)
            elapsed += pickup + ride
        else:  # walking links are variable too, using the same mean-one noise model
            elapsed += leg.minutes * _time_multiplier(
                streams, plan_key, rollout, leg_index, "walk", sigma
            )

        if leg.fare.high == leg.fare.low:
            sampled_fare += leg.fare.low
        else:
            spread = leg.fare.high - leg.fare.low
            sampled_fare += leg.fare.low + spread * _uniform(
                streams, plan_key, rollout, "fare", leg_index
            )
        if leg.mode != "walk":
            previous_vehicle_mode = leg.mode

    return elapsed, sampled_fare, missed_count


def estimate_reliability(
    plan: Plan,
    graph: Graph,
    streams: RandomStreams,
    *,
    rollouts: int = 100,
    arrive_by_min: Optional[float] = None,
    confidence: float = 0.90,
    time_noise_sigma: float = 0.20,
) -> ReliabilityEstimate:
    """Estimate trip variability using stable, plan-keyed random draws.

    A transfer departure offset is uniform over one headway. If a traveller reaches
    the platform after it, the rollout waits for the next departure and records a miss.
    This is a timetable-phase proxy because exact departure timetables are not modeled.
    """
    if rollouts < 1:
        raise ValueError("rollouts must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if time_noise_sigma < 0.0:
        raise ValueError("time_noise_sigma must be >= 0")

    samples = [
        _rollout(plan, graph, streams, rollout, time_noise_sigma)
        for rollout in range(rollouts)
    ]
    times = [sample[0] for sample in samples]
    fares = [sample[1] for sample in samples]
    missed_counts = [sample[2] for sample in samples]
    on_time = None
    leave_by = None
    if arrive_by_min is not None:
        on_time = sum(
            plan.depart_min + duration <= arrive_by_min for duration in times
        ) / rollouts
        leave_by = arrive_by_min - _nearest_rank(times, confidence)

    return ReliabilityEstimate(
        simulated=True,
        sample_count=rollouts,
        on_time_probability=on_time,
        missed_connection_probability=sum(count > 0 for count in missed_counts) / rollouts,
        missed_connections_mean=sum(missed_counts) / rollouts,
        leave_by_min=leave_by,
        confidence_level=confidence,
        time_p10_min=_nearest_rank(times, 0.10),
        time_p90_min=_nearest_rank(times, 0.90),
        fare_p10=_nearest_rank(fares, 0.10),
        fare_p90=_nearest_rank(fares, 0.90),
        assumptions=(
            f"Mean-one lognormal travel-time noise with log sigma {time_noise_sigma:.2f}.",
            "Transit waits are uniform within each headway.",
            "Transfer departures have a uniform headway phase; missed departures add whole headways.",
            "Estimated fares are sampled uniformly within their quoted ranges.",
            "The chosen route stays fixed; service-loss fallback and replanning are not simulated yet.",
        ),
    )
