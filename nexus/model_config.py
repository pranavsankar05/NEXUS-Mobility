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
    time_model: TimeModel
    app_fare_multipliers: Mapping[str, SurgeRange]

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
    if not isinstance(raw, dict) or set(raw) != {"time_model", "app_fare_multipliers"}:
        raise ValueError("models config must contain time_model and app_fare_multipliers")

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
    return ModelSettings(time_model=time_model, app_fare_multipliers=ranges)
