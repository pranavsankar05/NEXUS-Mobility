import mesa
import pytest

from nexus.csp import PlanningContext, make_plan
from nexus.fares import MetroFareTable
from nexus.model import NexusModel
from nexus.rules import AGENTS
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

GRAPH = build_toy_graph()
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
CTX = PlanningContext(GRAPH, TimeModel(), METRO)
NOON = 12 * 60


def new_model(seed=1):
    return NexusModel(CTX, seed=seed)


def plan_of_bid(origin, bid):
    return make_plan(CTX, origin, NOON, [GRAPH.edge(e) for e in bid.edge_ids])


# ---- the model and its agents ----------------------------------------


def test_model_has_the_five_agents():
    model = new_model()
    assert isinstance(model, mesa.Model)
    agents = list(model.agents)
    assert len(agents) == 5
    assert all(isinstance(a, mesa.Agent) for a in agents)
    assert {a.agent_name for a in agents} == set(AGENTS)
    assert [s.agent_name for s in model.services] == ["Bus", "Metro", "Auto", "OnDemand"]
    assert model.commuter.agent_name == "Commuter"


def test_step_advances_the_clock():
    model = new_model()
    assert model.minute == 0.0
    model.step()
    model.step()
    assert model.minute == 2.0


def test_service_networks_hold_only_their_own_edges():
    model = new_model()
    bus, metro, auto, on_demand = model.services
    assert {e.mode for e in bus.networks["bus"].edges()} == {"bus"}
    assert {e.mode for e in metro.networks["metro"].edges()} == {"metro"}
    assert {e.submode for e in auto.networks["auto"].edges()} == {"auto"}
    assert set(on_demand.networks) == {"bike_taxi", "cab"}
    for label, network in on_demand.networks.items():
        assert {e.submode for e in network.edges()} == {label}
        assert len(network.nodes()) == len(GRAPH.nodes())


# ---- one negotiation: p1 to p3 ---------------------------------------


def test_p1_to_p3_bids_and_declines():
    model = new_model()
    result = model.commuter.negotiate("p1", "p3", NOON)
    assert [c.receiver for c in result.cfps] == ["Bus", "Metro", "Auto", "OnDemand"]
    assert len({c.cfp_id for c in result.cfps}) == 1
    assert sorted(b.sender for b in result.bids) == ["Auto", "OnDemand", "OnDemand"]
    assert sorted(d.sender for d in result.declines) == ["Bus", "Metro"]
    reasons = {d.sender: d.reason for d in result.declines}
    assert reasons["Bus"] == "no bus route"
    assert reasons["Metro"] == "no metro route"
    assert all(b.receiver == "Commuter" for b in result.bids)


def test_bids_match_the_engine_numbers():
    model = new_model()
    result = model.commuter.negotiate("p1", "p3", NOON)
    assert len(result.bids) == 3
    for bid in result.bids:
        plan = plan_of_bid("p1", bid)
        assert bid.minutes == pytest.approx(plan.total_minutes)
        assert bid.fare_low == pytest.approx(plan.fare.low)
        assert bid.fare_high == pytest.approx(plan.fare.high)
        assert bid.estimated == plan.fare.estimated
    by_edge = {b.edge_ids: b for b in result.bids}
    assert by_edge[("road_auto_p1_p3_ab",)].estimated is False
    assert by_edge[("road_bike_taxi_p1_p3_ab",)].estimated is True
    assert by_edge[("road_bike_taxi_p1_p3_ab",)].minutes == pytest.approx(21.0)


def test_award_goes_to_the_fastest_bid_by_default():
    model = new_model()
    result = model.commuter.negotiate("p1", "p3", NOON)
    assert result.winner.minutes == min(b.minutes for b in result.bids)
    assert result.winner.edge_ids == ("road_bike_taxi_p1_p3_ab",)
    assert result.award.receiver == "OnDemand"
    assert result.award.edge_ids == result.winner.edge_ids
    assert result.award.cfp_id == result.cfps[0].cfp_id


def test_award_by_fare():
    model = new_model()
    result = model.commuter.negotiate("p1", "p3", NOON, prefer="fare")
    assert result.winner.fare_high == min(b.fare_high for b in result.bids)


def test_bad_preference():
    with pytest.raises(ValueError):
        new_model().commuter.negotiate("p1", "p3", NOON, prefer="vibes")


# ---- limits turn bids into declines ----------------------------------


def test_fare_limit_removes_expensive_bids():
    result = new_model().commuter.negotiate("p1", "p3", NOON, max_fare=140.0)
    assert [b.edge_ids for b in result.bids] == [("road_bike_taxi_p1_p3_ab",)]
    assert sorted(d.sender for d in result.declines) == ["Auto", "Bus", "Metro"]
    assert "fare above limit" in {d.sender: d.reason for d in result.declines}["Auto"]


def test_time_limit_removes_slow_bids():
    result = new_model().commuter.negotiate("p1", "p3", NOON, max_minutes=22.0)
    assert [b.edge_ids for b in result.bids] == [("road_bike_taxi_p1_p3_ab",)]
    assert "time above limit" in {d.sender: d.reason for d in result.declines}["Auto"]


def test_no_bids_means_no_award():
    model = new_model()
    result = model.commuter.negotiate("p1", "p3", NOON, max_fare=100.0)
    assert result.bids == () and result.winner is None and result.award is None
    assert len(result.declines) == 4
    assert model.log.counts() == {"CFP": 4, "Decline": 4}


# ---- other routes ----------------------------------------------------


def test_bus_route():
    result = new_model().commuter.negotiate("p2", "m2", NOON)
    assert [b.sender for b in result.bids] == ["Bus"]
    assert result.bids[0].edge_ids == ("bus_b1_p2_m2_ab",)
    assert result.bids[0].minutes == pytest.approx(15.0 + 12.0 * 0.5)
    assert result.winner.sender == "Bus"


def test_metro_route_with_an_interchange():
    result = new_model().commuter.negotiate("m1", "m3", NOON)
    assert [b.sender for b in result.bids] == ["Metro"]
    bid = result.bids[0]
    assert bid.edge_ids == ("metro_pink_m1_m2_ab", "metro_yellow_m2_m3_ab")
    assert (bid.fare_low, bid.fare_high) == (50.0, 50.0)
    assert bid.minutes == pytest.approx(plan_of_bid("m1", bid).total_minutes)


def test_origin_equals_destination_gets_only_declines():
    model = new_model()
    result = model.commuter.negotiate("p1", "p1", NOON)
    assert result.bids == () and result.award is None
    assert all("origin equals destination" in d.reason for d in result.declines if d.sender != "Bus")


def test_unknown_nodes_fail_before_anything_is_logged():
    model = new_model()
    with pytest.raises(KeyError):
        model.commuter.negotiate("nope", "p3", NOON)
    with pytest.raises(KeyError):
        model.commuter.negotiate("p1", "nope", NOON)
    assert len(model.log) == 0


# ---- log and determinism ---------------------------------------------


def test_log_order_and_counts():
    model = new_model()
    model.commuter.negotiate("p1", "p3", NOON)
    assert model.log.counts() == {"CFP": 4, "Bid": 3, "Decline": 2, "Award": 1}
    kinds = [m.kind for m in model.log.messages()]
    assert kinds[:4] == ["CFP"] * 4
    assert kinds[-1] == "Award"
    assert all(m.minute == 0.0 for m in model.log.messages())


def test_cfp_ids_and_clock_advance():
    model = new_model()
    first = model.commuter.negotiate("p1", "p3", NOON)
    model.step()
    model.step()
    second = model.commuter.negotiate("p1", "p3", NOON)
    assert first.cfps[0].cfp_id == "cfp1" and second.cfps[0].cfp_id == "cfp2"
    assert second.cfps[0].minute == 2.0
    assert len(model.log) == 2 * 10


def test_negotiation_is_deterministic():
    assert new_model(seed=5).commuter.negotiate("p1", "p3", NOON) == new_model(
        seed=5
    ).commuter.negotiate("p1", "p3", NOON)


def test_log_can_be_written(tmp_path):
    model = new_model()
    model.commuter.negotiate("p1", "p3", NOON)
    path = tmp_path / "logs" / "messages.csv"
    model.log.write_csv(path)
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 1 + 10