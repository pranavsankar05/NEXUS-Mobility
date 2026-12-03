"""Load default time and app-fare settings from config/models.yaml."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping

import yaml

from nexus.fares import SurgeRange
from nexus.search import TimeModel

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_APP_MODES = {"auto_app", "bike_taxi", "cab"}


@dataclass(frozen=True)
class ModelSettings:
    """Loaded defaults; the auto_app multiplier is reserved for its fare helper."""

    time_model: TimeModel
    app_fare_multipliers: Mapping[str, SurgeRange]
    service_unavailability_probability: float
    service_decline_probability: float
    rollouts_per_plan: int
    reliability_top_k: int
    on_time_confidence: float
    execution_noise_sigma: float

    def __post_init__(self) -> None:
        for name in ("service_unavailability_probability", "service_decline_probability"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.rollouts_per_plan < 1 or self.reliability_top_k < 1:
            raise ValueError("reliability rollout count and top_k must be >= 1")
        if not 0.0 < self.on_time_confidence < 1.0:
            raise ValueError("on_time_confidence must be between 0 and 1")
        if self.execution_noise_sigma < 0.0:
            raise ValueError("execution_noise_sigma must be >= 0")

    @property
    def planning_surge(self) -> Dict[str, SurgeRange]:
        """Surge multipliers used by the planner's app-based vehicle modes."""
        return {
            mode: self.app_fare_multipliers[mode]
            for mode in ("bike_taxi", "cab")
        }


def load_model_settings(path=None) -> ModelSettings:
    """Read and validate model defaults, including their fare multiplier ranges."""
    source = Path(path) if path else ROOT / "config" / "models.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    expected = {"time_model", "app_fare_multipliers", "service_outcomes", "reliability"}
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError(f"models config must contain {sorted(expected)}")

    time = raw["time_model"]
    if not isinstance(time, dict):
        raise ValueError("time_model config must be a mapping")
    time_model = TimeModel(
        walk_kmph=float(time["walk_kmph"]),
        road_kmph={key: float(value) for key, value in time["road_kmph"].items()},
        pickup_min={key: float(value) for key, value in time["pickup_min"].items()},
        traffic_a=float(time["traffic_a"]),
        wait_fraction=float(time["wait_fraction"]),
    )

    multipliers = raw["app_fare_multipliers"]
    if not isinstance(multipliers, dict) or set(multipliers) != EXPECTED_APP_MODES:
        raise ValueError(f"app_fare_multipliers needs exactly {sorted(EXPECTED_APP_MODES)}")
    ranges = {}
    for mode, values in multipliers.items():
        if not isinstance(values, dict) or set(values) != {"low", "high"}:
            raise ValueError(f"{mode} multiplier needs low and high")
        ranges[mode] = SurgeRange(low=float(values["low"]), high=float(values["high"]))

    outcomes = raw["service_outcomes"]
    if not isinstance(outcomes, dict) or set(outcomes) != {
        "unavailability_probability", "decline_probability"
    }:
        raise ValueError(
            "service_outcomes needs unavailability_probability and decline_probability"
        )
    reliability = raw["reliability"]
    reliability_keys = {
        "rollouts_per_plan", "top_k", "on_time_confidence", "execution_noise_sigma"
    }
    if not isinstance(reliability, dict) or set(reliability) != reliability_keys:
        raise ValueError(f"reliability needs exactly {sorted(reliability_keys)}")
    return ModelSettings(
        time_model=time_model,
        app_fare_multipliers=ranges,
        service_unavailability_probability=float(outcomes["unavailability_probability"]),
        service_decline_probability=float(outcomes["decline_probability"]),
        rollouts_per_plan=int(reliability["rollouts_per_plan"]),
        reliability_top_k=int(reliability["top_k"]),
        on_time_confidence=float(reliability["on_time_confidence"]),
        execution_noise_sigma=float(reliability["execution_noise_sigma"]),
    )
