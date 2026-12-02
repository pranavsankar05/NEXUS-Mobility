import pytest

from nexus.csp import PlanningContext, Request, assemble_plans
from nexus.fares import MetroFareTable
from nexus.hubs import HUB_KINDS, hubs_near
from nexus.model import NexusModel
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

NOON = 12 * 60
GRAPH = build_toy_graph()
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
CHAIN = (
    "walk_p1_m1_ab",
    "metro_pink_m1_m2_ab",
    "metro_yellow_m2_m3_ab",
    "walk_m3_p3_ab",
)
ROADS = {
    ("road_auto_p1_p3_ab",),
    ("road_bike_taxi_p1_p3_ab",),
    ("road_cab_p1_p3_ab",),
}


def make_ctx():
    return PlanningContext(build_toy_graph(), TimeModel(), METRO)


def make_model(seed=1):
    return NexusModel(make_ctx(), seed=seed)


def ids(candidates):
    return [plan.edge_ids() for plan in candidates.plans]


# ---- hubs_near --------------------------------------------------------


def test_hubs_are_nearest_first_and_exclude_the_node_itself():
    expected = sorted(
        (n.node_id for n in GRAPH.nodes() if n.kind in HUB_KINDS),
        key=lambda hub: (GRAPH.straight_km("p1", hub), hub),
    )
    assert hubs_near(GRAPH, "p1", k=3) == expected
    assert hubs_near(GRAPH, "p1", k=2) == expected[:2]
    assert "m1" not in hubs_near(GRAPH, "m1", k=3)  # a hub is not its own neighbour


def test_hubs_near_exclude_zero_k_and_errors():
    assert "m1" not in hubs_near(GRAPH, "p1", k=3, exclude=("m1",))
    assert hubs_near(GRAPH, "p1", k=0) == []
    with pytest.raises(ValueError):
        hubs_near(GRAPH, "p1", k=-1)
    with pytest.raises(KeyError):
        hubs_near(GRAPH, "nope")


# ---- plan_candidates --------------------------------------------------


def test_p1_to_p3_has_the_road_plans_and_the_metro_chain():
    model = make_model()
    result = model.commuter.plan_candidates(Request("p1", "p3", NOON))
    found = set(ids(result))
    assert ROADS <= found
    assert CHAIN in found
    assert ("m1", "m3") in result.hub_pairs
    assert result.considered == len(result.plans) + sum(result.rejected.values())


def test_every_candidate_is_a_feasible_plan_the_csp_also_finds():
    for request in (
        Request("p1", "p3", NOON),
        Request("p2", "p3", NOON),
        Request("p1", "p3", NOON, max_budget=60.0),
        Request("p3", "p1", NOON, max_time_min=50.0),
    ):
        result = make_model().commuter.plan_candidates(request)
        oracle = {plan.edge_ids() for plan in assemble_plans(make_ctx(), request).plans}
        assert set(ids(result)) <= oracle, request
        assert len(set(ids(result))) == len(result.plans)  # no duplicates


def test_bus_then_metro_then_walk_is_built_from_hub_bids():
    result = make_model().commuter.plan_candidates(Request("p2", "p3", NOON))
    expected = ("bus_b1_p2_m2_ab", "metro_yellow_m2_m3_ab", "walk_m3_p3_ab")
    assert expected in set(ids(result))
    plan = next(p for p in result.plans if p.edge_ids() == expected)
    assert plan.modes == ("bus", "metro", "walk")
    assert plan.transfers == 1


def test_composed_plans_are_priced_by_the_engine():
    result = make_model().commuter.plan_candidates(Request("p1", "p3", NOON))
    chain = next(p for p in result.plans if p.edge_ids() == CHAIN)
    assert (chain.fare.low, chain.fare.high) == (50.0, 50.0)  # 30 + 20 from the table


def test_constraints_filter_candidates_and_are_counted():
    result = make_model().commuter.plan_candidates(Request("p1", "p3", NOON, max_budget=60.0))
    assert CHAIN in set(ids(result))
    assert all(plan.fare.high <= 60.0 for plan in result.plans)
    assert result.rejected["budget"] >= 3  # the three road plans cost more
    no_metro = make_model().commuter.plan_candidates(
        Request("p1", "p3", NOON, avoided_modes={"metro"})
    )
    assert CHAIN not in set(ids(no_metro))
    assert ROADS <= set(ids(no_metro))


def test_messages_are_logged_and_bounded():
    model = make_model()
    before = len(model.log)
    result = model.commuter.plan_candidates(Request("p1", "p3", NOON))
    cfps = model.log.of_kind("CFP")
    assert len(cfps) == 4 * result.sub_cfps
    assert result.sub_cfps <= 1 + 3 + 3 + 9
    assert len(result.hub_pairs) <= 9
    assert len({cfp.cfp_id for cfp in cfps}) == result.sub_cfps
    replies = len(model.log.of_kind("Bid")) + len(model.log.of_kind("Decline"))
    assert replies >= len(cfps)  # every CFP gets at least one reply
    assert result.messages == len(model.log) - before
    assert not model.log.of_kind("Award")  # no award before scoring


def test_fewer_hubs_per_end_means_fewer_messages():
    one = make_model()
    three = make_model()
    request = Request("p1", "p3", NOON)
    a = one.commuter.plan_candidates(request, hubs_per_end=1)
    b = three.commuter.plan_candidates(request, hubs_per_end=3)
    assert a.messages <= b.messages
    assert a.sub_cfps <= b.sub_cfps


def test_origin_equals_destination_sends_nothing():
    model = make_model()
    result = model.commuter.plan_candidates(Request("p1", "p1", NOON))
    assert len(result.plans) == 1 and result.plans[0].legs == ()
    assert result.messages == 0 and result.sub_cfps == 0


def test_unknown_nodes_raise_before_anything_is_logged():
    model = make_model()
    with pytest.raises(KeyError):
        model.commuter.plan_candidates(Request("nope", "p3", NOON))
    with pytest.raises(KeyError):
        model.commuter.plan_candidates(Request("p1", "nope", NOON))
    assert len(model.log) == 0


def test_candidates_are_deterministic():
    request = Request("p2", "p3", NOON)
    first = make_model(1).commuter.plan_candidates(request)
    second = make_model(2).commuter.plan_candidates(request)
    assert ids(first) == ids(second)
    assert first.messages == second.messages