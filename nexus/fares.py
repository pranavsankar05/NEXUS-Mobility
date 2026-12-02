"""Fare formulas for NEXUS-Mobility (spec section 6). Pure Python, no Mesa.

Only formulas live here. Station-pair metro fares, surge settings and any
calibrated app tariffs are data and arrive in M2 through config/models.yaml.
Every number below is either taken from the spec table or marked ASSUMPTION or
TODO. Nothing is tuned.

Money is in rupees. Distances are in km. Times of day are minutes after
midnight (0 to 1439).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

EPS = 1e-9  # guards ceil() against floating point sums such as 5.999999999999999


@dataclass(frozen=True)
class Fare:
    """A fare in rupees. low == high for exact fares. estimated marks app-based ranges."""

    low: float
    high: float
    estimated: bool = False

    def __post_init__(self) -> None:
        if self.low < 0:
            raise ValueError("fare low must be >= 0")
        if self.high < self.low:
            raise ValueError("fare high must be >= low")

    @classmethod
    def exact(cls, rupees: float) -> "Fare":
        return cls(rupees, rupees, False)

    @property
    def is_exact(self) -> bool:
        return self.low == self.high and not self.estimated

    def __add__(self, other: "Fare") -> "Fare":
        return Fare(
            self.low + other.low,
            self.high + other.high,
            self.estimated or other.estimated,
        )


def total_fare(fares: Iterable[Fare]) -> Fare:
    """Sum of fares. Budget checks use .high of the result."""
    total = Fare.exact(0.0)
    for fare in fares:
        total = total + fare
    return total


# ---- bus (BMTC ordinary, January 2025 chart, spec section 6) ----------

BUS_STAGE_KM = 2.0
# (first stage, last stage, adult fare in rupees). TODO-VERIFY stages 4, 11, 21.
BUS_STAGE_FARES = (
    (1, 1, 6.0),
    (2, 2, 12.0),
    (3, 3, 18.0),
    (4, 5, 23.0),
    (6, 7, 24.0),
    (8, 10, 28.0),
    (11, 20, 30.0),
    (21, 25, 32.0),
)
BUS_MAX_STAGE = 25


def bus_stage(dist_km: float) -> int:
    """stage = ceil(distance_km / 2), at least 1."""
    if dist_km < 0:
        raise ValueError("dist_km must be >= 0")
    return max(1, math.ceil(dist_km / BUS_STAGE_KM - EPS))


def bus_fare(dist_km: float) -> Fare:
    """Exact adult fare for one bus ride, from the summed distance of the ride."""
    stage = bus_stage(dist_km)
    for first, last, rupees in BUS_STAGE_FARES:
        if first <= stage <= last:
            return Fare.exact(rupees)
    raise ValueError(f"stage {stage} is beyond the {BUS_MAX_STAGE}-stage chart")


# ---- metro (BMRCL, looked up per station pair) ------------------------

# Rupee values in the spec table. TODO-VERIFY: the spec says ten slabs but lists nine
# amounts, and gives km ranges only for 60 and above. Fares are therefore looked up
# per station pair and checked against these amounts, not computed from distance.
METRO_FARE_VALUES = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0)


class MetroFareTable:
    """Hand-entered fares per station pair. A pair is the same fare in both directions."""

    def __init__(self, pairs: Mapping[Tuple[str, str], float]) -> None:
        self._fares: Dict[Tuple[str, str], float] = {}
        for (a, b), rupees in pairs.items():
            if a == b:
                raise ValueError(f"station pair {a!r} to itself")
            if rupees not in METRO_FARE_VALUES:
                raise ValueError(f"{a!r} to {b!r}: {rupees} is not a metro fare value")
            key = self._key(a, b)
            if key in self._fares and self._fares[key] != rupees:
                raise ValueError(f"conflicting fares for {a!r} and {b!r}")
            self._fares[key] = float(rupees)

    @staticmethod
    def _key(a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def fare(self, a: str, b: str) -> Fare:
        if a == b:
            raise ValueError("origin and destination station are the same")
        try:
            return Fare.exact(self._fares[self._key(a, b)])
        except KeyError:
            raise KeyError(f"no metro fare entered for {a!r} and {b!r}") from None


# ---- auto, metered (RTA order effective 1 August 2025) ----------------

AUTO_BASE_FARE = 36.0
AUTO_BASE_KM = 2.0
AUTO_PER_KM = 18.0
AUTO_NIGHT_MULTIPLIER = 1.5
AUTO_NIGHT_START_MIN = 22 * 60  # 10 pm
AUTO_NIGHT_END_MIN = 5 * 60  # 5 am
AUTO_FREE_WAIT_MIN = 5.0
AUTO_WAIT_BLOCK_MIN = 15.0
AUTO_WAIT_BLOCK_FARE = 10.0


def is_night(minute_of_day: float) -> bool:
    """True from 10 pm up to, not including, 5 am."""
    minute = minute_of_day % 1440
    return minute >= AUTO_NIGHT_START_MIN or minute < AUTO_NIGHT_END_MIN


def auto_meter_fare(dist_km: float, minute_of_day: float, wait_min: float = 0.0) -> Fare:
    """Exact meter fare.

    ASSUMPTIONS (spec does not say): distance beyond 2 km is charged pro rata; waiting
    beyond the free 5 minutes is charged per started 15 minute block; the night
    multiplier applies to the whole fare including waiting, and night is decided by
    the start time of the ride.
    """
    if dist_km < 0:
        raise ValueError("dist_km must be >= 0")
    if wait_min < 0:
        raise ValueError("wait_min must be >= 0")
    fare = AUTO_BASE_FARE + AUTO_PER_KM * max(0.0, dist_km - AUTO_BASE_KM)
    if wait_min > AUTO_FREE_WAIT_MIN:
        blocks = math.ceil((wait_min - AUTO_FREE_WAIT_MIN) / AUTO_WAIT_BLOCK_MIN - EPS)
        fare += AUTO_WAIT_BLOCK_FARE * blocks
    if is_night(minute_of_day):
        fare *= AUTO_NIGHT_MULTIPLIER
    return Fare.exact(fare)


# ---- app-based services: ranges, always Estimated ---------------------

@dataclass(frozen=True)
class Tariff:
    """base_fare covers the first base_km, then per_km for each further km (pro rata)."""

    base_fare: float
    base_km: float
    per_km: float

    def __post_init__(self) -> None:
        if self.base_fare < 0 or self.base_km < 0 or self.per_km < 0:
            raise ValueError("tariff values must be >= 0")

    def fare(self, dist_km: float) -> float:
        if dist_km < 0:
            raise ValueError("dist_km must be >= 0")
        return self.base_fare + self.per_km * max(0.0, dist_km - self.base_km)


@dataclass(frozen=True)
class SurgeRange:
    """Multiplier range applied to a tariff. 1.0 means no surge."""

    low: float = 1.0
    high: float = 1.0

    def __post_init__(self) -> None:
        if self.low < 1.0:
            raise ValueError("surge low must be >= 1.0")
        if self.high < self.low:
            raise ValueError("surge high must be >= low")


# Bike taxi: flat base plus per km. Low end Rapido-like, high end Uber and Ola-like.
# TODO calibrate. ASSUMPTION: the base is a flat charge (no free km), and the high end
# uses 11 per km, the upper end of the spec's "10 or 11", so budget checks stay safe.
BIKE_TAXI_LOW = Tariff(base_fare=25.0, base_km=0.0, per_km=7.0)
BIKE_TAXI_HIGH = Tariff(base_fare=35.0, base_km=0.0, per_km=11.0)

# Cab: RTO tariff for vehicles under 10 lakh rupees. TODO calibrate. The spec gives no
# app tariff for the upper bound, so for now only surge widens the range.
CAB_TARIFF = Tariff(base_fare=100.0, base_km=4.0, per_km=24.0)


def auto_app_fare(
    dist_km: float, minute_of_day: float, multiplier: SurgeRange, wait_min: float = 0.0
) -> Fare:
    """Meter fare times a multiplier range. TODO calibrate the multiplier."""
    meter = auto_meter_fare(dist_km, minute_of_day, wait_min).low
    return Fare(meter * multiplier.low, meter * multiplier.high, estimated=True)


def bike_taxi_fare(dist_km: float, surge: SurgeRange) -> Fare:
    return Fare(
        BIKE_TAXI_LOW.fare(dist_km) * surge.low,
        BIKE_TAXI_HIGH.fare(dist_km) * surge.high,
        estimated=True,
    )


def cab_fare(dist_km: float, surge: SurgeRange) -> Fare:
    base = CAB_TARIFF.fare(dist_km)
    return Fare(base * surge.low, base * surge.high, estimated=True)