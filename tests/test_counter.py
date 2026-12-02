import csv

import pytest

from nexus.csp import PlanningContext
from nexus.fares import MetroFareTable, SurgeRange, auto_meter_fare, bike_taxi_fare, cab_fare
from nexus.messages import Counter
from nexus.model import NexusModel
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

NOON = 12 * 60
SURGE = SurgeRange(1.0, 1.5)
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
# p1 to p3 is 9.0 km by road. All fare numbers come from the fare functions.
BIKE = bike_taxi_fare(9.0, SURGE)
CAB = cab_fare(9.0, SurgeRange(1.0, 1.0))
AUTO = auto_meter_fare(9.0, NOON)
CAP = (BIKE.low + BIKE.high) / 2  # above the bike taxi's lowest fare, below its highest


def make_model(seed=1):
    ctx = PlanningContext(build_toy_graph(), TimeModel(), METRO, surge={"bike_taxi": SURGE})
    return NexusModel(ctx, seed=seed)


def kinds(model):
    return [m.kind for m in model.log.messages()]


def test_scenario_assumptions():
    assert BIKE.low < CAP < BIKE.high
    assert CAP < AUTO.low
    assert CAP < CAB.low


def test_without_counter_round_everyone_declines_and_nothing_is_countered():
    model = make_model()
    result = model.commuter.negotiate("p1", "p3", NOON, max_fare=CAP)
    assert result.winner is None and result.award is None
    assert len(result.declines) == 4
    assert result.counters == () and not result.rescued
    assert "Counter" not in kinds(model)


def test_counter_round_rescues_the_request_with_a_capped_bike_taxi_price():
    model = make_model()
    result = model.commuter.negotiate("p1", "p3", NOON, max_fare=CAP, counter_round=True)
    assert result.rescued
    assert result.winner.sender == "OnDemand"
    assert result.winner.edge_ids == ("road_bike_taxi_p1_p3_ab",)
    assert result.winner.fare_low == pytest.approx(BIKE.low)
    assert result.winner.fare_high == pytest.approx(CAP)
    assert result.winner.estimated
    assert result.award.receiver == "OnDemand"
    assert len(result.counters) == 4
    assert all(c.max_fare == CAP and c.max_minutes is None for c in result.counters)
    assert [c.receiver for c in result.counters] == ["Bus", "Metro", "Auto", "OnDemand"]


def test_log_order_and_silent_agents():
    model = make_model()
    model.commuter.negotiate("p1", "p3", NOON, max_fare=CAP, counter_round=True)
    assert kinds(model) == (
        ["CFP"] * 4
        + ["Decline"] * 4
        + ["Counter", "Counter", "Counter", "Decline", "Counter", "Bid", "Award"]
    )
    declines = model.log.of_kind("Decline")
    # Bus and Metro cannot concede, so each declined once (first round) and never again
    assert [d.sender for d in declines].count("Bus") == 1
    assert [d.sender for d in declines].count("Metro") == 1
    # Auto declined twice: the CFP and the Counter (meter fare is fixed)
    auto_declines = [d for d in declines if d.sender == "Auto"]
    assert len(auto_declines) == 2
    assert "fare is fixed" in auto_declines[1].reason


def test_cap_below_the_lowest_fare_cannot_be_rescued():
    model = make_model()
    result = model.commuter.negotiate(
        "p1", "p3", NOON, max_fare=BIKE.low - 1.0, counter_round=True
    )
    assert result.winner is None and result.award is None
    assert len(result.counters) == 4 and not result.rescued
    on_demand = [d for d in model.log.of_kind("Decline") if d.sender == "OnDemand"]
    assert len(on_demand) == 2
    assert "lowest fare is above the cap" in on_demand[1].reason


def test_time_limit_counter_gets_only_declines():
    model = make_model()
    result = model.commuter.negotiate("p1", "p3", NOON, max_minutes=5.0, counter_round=True)
    assert result.winner is None and not result.rescued
    assert len(result.counters) == 4
    assert all(c.max_minutes == 5.0 and c.max_fare is None for c in result.counters)
    on_demand = [d for d in model.log.of_kind("Decline") if d.sender == "OnDemand"]
    assert "cannot shorten the trip" in on_demand[1].reason


def test_no_counter_when_a_bid_exists_or_there_is_no_limit():
    model = make_model()
    bids_exist = model.commuter.negotiate("p1", "p3", NOON, max_fare=1000.0, counter_round=True)
    assert bids_exist.winner is not None and bids_exist.counters == ()
    nothing_to_ask = model.commuter.negotiate("p1", "p1", NOON, counter_round=True)
    assert nothing_to_ask.winner is None and nothing_to_ask.counters == ()
    assert "Counter" not in kinds(model)


def test_counter_for_an_unknown_cfp_raises_keyerror():
    model = make_model()
    counter = Counter(
        minute=0.0, sender="Commuter", receiver="OnDemand", cfp_id="nope", max_fare=10.0
    )
    with pytest.raises(KeyError):
        model.services[3].handle_counter(counter)
    assert model.services[1].handle_counter(counter) == []  # Metro stays silent


def test_log_with_counters_writes_to_csv(tmp_path):
    model = make_model()
    model.commuter.negotiate("p1", "p3", NOON, max_fare=CAP, counter_round=True)
    path = tmp_path / "logs" / "messages.csv"
    model.log.write_csv(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(model.log)
    assert [row["kind"] for row in rows] == kinds(model)