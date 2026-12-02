import pytest

from nexus.fares import (
    BIKE_TAXI_HIGH,
    BIKE_TAXI_LOW,
    CAB_TARIFF,
    Fare,
    MetroFareTable,
    SurgeRange,
    Tariff,
    auto_app_fare,
    auto_meter_fare,
    bike_taxi_fare,
    bus_fare,
    bus_stage,
    cab_fare,
    is_night,
    total_fare,
)

# ---- Fare ------------------------------------------------------------

@pytest.mark.parametrize("low, high", [(-1.0, 5.0), (10.0, 5.0)])
def test_fare_rejects_bad_ranges(low, high):
    with pytest.raises(ValueError):
        Fare(low, high)


def test_exact_fare_and_flags():
    fare = Fare.exact(30.0)
    assert (fare.low, fare.high) == (30.0, 30.0)
    assert fare.is_exact
    assert not Fare(30.0, 40.0, estimated=True).is_exact
    assert not Fare(30.0, 30.0, estimated=True).is_exact


def test_fares_add_and_estimated_is_sticky():
    both = Fare.exact(23.0) + Fare(95.0, 145.0, estimated=True)
    assert (both.low, both.high, both.estimated) == (118.0, 168.0, True)
    exact_sum = Fare.exact(10.0) + Fare.exact(20.0)
    assert (exact_sum.low, exact_sum.high, exact_sum.estimated) == (30.0, 30.0, False)


def test_total_fare():
    total = total_fare([Fare.exact(10.0), Fare(5.0, 8.0, estimated=True), Fare.exact(1.0)])
    assert (total.low, total.high, total.estimated) == (16.0, 19.0, True)
    empty = total_fare([])
    assert (empty.low, empty.high) == (0.0, 0.0)


# ---- bus -------------------------------------------------------------

# (distance in km, expected stage, expected fare in rupees), taken from the spec chart
BUS_CASES = [
    (0.0, 1, 6.0),
    (0.1, 1, 6.0),
    (2.0, 1, 6.0),
    (2.01, 2, 12.0),
    (4.0, 2, 12.0),
    (4.01, 3, 18.0),
    (6.0, 3, 18.0),
    (6.01, 4, 23.0),
    (10.0, 5, 23.0),
    (10.01, 6, 24.0),
    (14.0, 7, 24.0),
    (14.01, 8, 28.0),
    (20.0, 10, 28.0),
    (20.01, 11, 30.0),
    (40.0, 20, 30.0),
    (40.01, 21, 32.0),
    (50.0, 25, 32.0),
]


@pytest.mark.parametrize("dist_km, stage, rupees", BUS_CASES)
def test_bus_stage_and_fare(dist_km, stage, rupees):
    assert bus_stage(dist_km) == stage
    fare = bus_fare(dist_km)
    assert fare.is_exact
    assert fare.low == rupees


def test_bus_fare_beyond_chart_and_negative():
    with pytest.raises(ValueError):
        bus_fare(50.01)
    with pytest.raises(ValueError):
        bus_fare(-0.1)


def test_bus_stage_survives_floating_point_sums():
    summed = sum([0.6] * 10)  # 6.0 up to rounding error
    assert bus_stage(summed) == 3


# ---- metro -----------------------------------------------------------

def test_metro_lookup_is_symmetric_and_exact():
    table = MetroFareTable({("a", "b"): 30.0, ("a", "c"): 60.0})
    assert table.fare("a", "b").low == 30.0
    assert table.fare("b", "a").low == 30.0
    assert table.fare("c", "a").is_exact


def test_metro_table_rejects_bad_entries():
    with pytest.raises(ValueError):
        MetroFareTable({("a", "a"): 10.0})
    with pytest.raises(ValueError):
        MetroFareTable({("a", "b"): 35.0})  # not a fare value in the spec table
    with pytest.raises(ValueError):
        MetroFareTable({("a", "b"): 10.0, ("b", "a"): 20.0})  # conflicting directions


def test_metro_same_direction_duplicate_is_fine():
    table = MetroFareTable({("a", "b"): 10.0, ("b", "a"): 10.0})
    assert table.fare("a", "b").low == 10.0


def test_metro_missing_pair_and_same_station():
    table = MetroFareTable({("a", "b"): 10.0})
    with pytest.raises(KeyError):
        table.fare("a", "z")
    with pytest.raises(ValueError):
        table.fare("a", "a")


# ---- auto meter ------------------------------------------------------

NOON = 12 * 60


def test_auto_meter_distance_part():
    assert auto_meter_fare(0.0, NOON).low == pytest.approx(36.0)
    assert auto_meter_fare(2.0, NOON).low == pytest.approx(36.0)
    assert auto_meter_fare(5.0, NOON).low == pytest.approx(36.0 + 18.0 * 3.0)
    assert auto_meter_fare(5.0, NOON).is_exact


def test_night_window_edges():
    assert not is_night(21 * 60 + 59)
    assert is_night(22 * 60)
    assert is_night(0)
    assert is_night(4 * 60 + 59)
    assert not is_night(5 * 60)
    assert is_night(1440 + 60)  # wraps past midnight


def test_auto_meter_night_multiplier():
    day = auto_meter_fare(5.0, NOON).low
    assert auto_meter_fare(5.0, 23 * 60).low == pytest.approx(day * 1.5)


def test_auto_meter_waiting():
    base = 36.0
    assert auto_meter_fare(2.0, NOON, wait_min=5.0).low == pytest.approx(base)
    assert auto_meter_fare(2.0, NOON, wait_min=5.01).low == pytest.approx(base + 10.0)
    assert auto_meter_fare(2.0, NOON, wait_min=20.0).low == pytest.approx(base + 10.0)
    assert auto_meter_fare(2.0, NOON, wait_min=20.01).low == pytest.approx(base + 20.0)
    # night multiplier covers the waiting charge too
    assert auto_meter_fare(2.0, 23 * 60, wait_min=20.0).low == pytest.approx((base + 10.0) * 1.5)


def test_auto_meter_rejects_negative_inputs():
    with pytest.raises(ValueError):
        auto_meter_fare(-1.0, NOON)
    with pytest.raises(ValueError):
        auto_meter_fare(1.0, NOON, wait_min=-1.0)


# ---- tariffs and surge -----------------------------------------------

def test_tariff_fare_and_validation():
    tariff = Tariff(base_fare=100.0, base_km=4.0, per_km=24.0)
    assert tariff.fare(3.0) == pytest.approx(100.0)
    assert tariff.fare(10.0) == pytest.approx(100.0 + 24.0 * 6.0)
    with pytest.raises(ValueError):
        tariff.fare(-1.0)
    with pytest.raises(ValueError):
        Tariff(base_fare=-1.0, base_km=0.0, per_km=1.0)


@pytest.mark.parametrize("low, high", [(0.9, 1.0), (1.5, 1.2)])
def test_surge_rejects_bad_values(low, high):
    with pytest.raises(ValueError):
        SurgeRange(low, high)


# ---- app based fares -------------------------------------------------

NO_SURGE = SurgeRange(1.0, 1.0)


def test_bike_taxi_range_without_surge():
    fare = bike_taxi_fare(10.0, NO_SURGE)
    assert fare.estimated
    assert fare.low == pytest.approx(25.0 + 7.0 * 10.0)
    assert fare.high == pytest.approx(35.0 + 11.0 * 10.0)


def test_bike_taxi_surge_scales_both_ends():
    fare = bike_taxi_fare(10.0, SurgeRange(1.0, 2.0))
    assert fare.low == pytest.approx(BIKE_TAXI_LOW.fare(10.0))
    assert fare.high == pytest.approx(BIKE_TAXI_HIGH.fare(10.0) * 2.0)


def test_cab_range():
    base = 100.0 + 24.0 * 6.0
    fare = cab_fare(10.0, SurgeRange(1.0, 1.5))
    assert fare.estimated
    assert fare.low == pytest.approx(base)
    assert fare.high == pytest.approx(base * 1.5)
    assert cab_fare(2.0, NO_SURGE).low == pytest.approx(CAB_TARIFF.base_fare)


def test_auto_app_is_meter_times_multiplier():
    meter = auto_meter_fare(5.0, NOON).low
    fare = auto_app_fare(5.0, NOON, SurgeRange(1.0, 1.5))
    assert fare.estimated
    assert fare.low == pytest.approx(meter)
    assert fare.high == pytest.approx(meter * 1.5)


def test_app_fares_never_inverted_and_grow_with_distance():
    surge = SurgeRange(1.0, 1.8)
    for fare_fn in (
        lambda d: bike_taxi_fare(d, surge),
        lambda d: cab_fare(d, surge),
        lambda d: auto_app_fare(d, NOON, surge),
    ):
        previous = fare_fn(0.0)
        for km in (1.0, 3.0, 8.0, 15.0):
            current = fare_fn(km)
            assert current.low <= current.high
            assert current.low >= previous.low
            assert current.high >= previous.high
            previous = current