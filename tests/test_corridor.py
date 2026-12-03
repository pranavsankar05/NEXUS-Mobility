import pytest

from nexus.corridor import (
    ASSUMPTION,
    BUS_AVG_KMPH,
    BUS_ROUTES,
    LINES,
    METRO_AVG_KMPH,
    PLACES,
    SOURCED,
    STATIONS,
    WALK_MAX_KM,
    build_corridor_graph,
    build_metro_fares,
    metro_fare_for_km,
)
from nexus.csp import PlanningContext, Request, make_plan
from nexus.fares import METRO_FARE_VALUES, bus_fare
from nexus.graph import ROAD_SUBMODES, Graph
from nexus.model import NexusModel
from nexus.planner import load_ruleset, load_weights, plan_journey
from nexus.rules import Situation
from nexus.search import TimeModel, dijkstra, time_heuristic

GRAPH = build_corridor_graph()
FARES = build_metro_fares()
NOON = 12 * 60


def line_km(ids):
    return sum(GRAPH.straight_km(a, b) for a, b in zip(ids, ids[1:]))


def test_node_counts_and_kinds():
    stations = [n for n in GRAPH.nodes() if n.kind == "metro_station"]
    places = [n for n in GRAPH.nodes() if n.kind == "place"]
    assert len(stations) == len(STATIONS) and len(places) == len(PLACES)
    assert all(n.zone_id for n in GRAPH.nodes())


def test_no_edge_is_shorter_than_the_straight_line():
    """Needed so the A* straight-line heuristic stays admissible on real data."""
    for edge in GRAPH.edges():
        assert edge.dist_km >= GRAPH.straight_km(edge.src, edge.dst) - 1e-9, edge.edge_id


def test_pink_length_is_close_to_the_reported_7_5_km():
    km = line_km(LINES["PINK"])
    assert 6.5 <= km <= 8.5, f"Pink length from coordinates is {km:.2f} km, reported 7.5 km"


def test_station_spacing_is_plausible():
    for line, ids in LINES.items():
        for a, b in zip(ids, ids[1:]):
            km = GRAPH.straight_km(a, b)
            assert 0.4 <= km <= 3.5, f"{line} {a} to {b}: {km:.2f} km"


def test_every_node_is_inside_south_bengaluru():
    for node in GRAPH.nodes():
        assert 12.84 <= node.lat <= 12.96 and 77.55 <= node.lon <= 77.66, node.node_id


def test_jayadeva_is_the_pink_yellow_interchange():
    assert GRAPH.node("m_jayadeva").transfer_time_min > 0
    routes = {e.route_id for e in GRAPH.out_edges("m_jayadeva") if e.mode == "metro"}
    assert routes == {"PINK", "YELLOW"}
    others = [n for n in GRAPH.nodes() if n.node_id != "m_jayadeva"]
    assert all(n.transfer_time_min == 0 for n in others)


def test_metro_edges_follow_the_lines_in_both_directions():
    for line, ids in LINES.items():
        for a, b in zip(ids, ids[1:]):
            forward = GRAPH.edge(f"metro_{line.lower()}_{a}_{b}_ab")
            backward = GRAPH.edge(f"metro_{line.lower()}_{a}_{b}_ba")
            assert (forward.src, forward.dst) == (a, b) and (backward.src, backward.dst) == (b, a)
            assert forward.route_id == line
            assert forward.dist_km / forward.ride_min * 60.0 == pytest.approx(METRO_AVG_KMPH)


def test_walk_edges_link_a_place_to_a_near_station():
    walks = [e for e in GRAPH.edges() if e.mode == "walk"]
    assert walks
    for edge in walks:
        kinds = {GRAPH.node(edge.src).kind, GRAPH.node(edge.dst).kind}
        assert kinds == {"place", "metro_station"}
        assert GRAPH.straight_km(edge.src, edge.dst) <= WALK_MAX_KM + 1e-9


def test_some_places_have_a_walkable_station_and_some_do_not():
    def walkable(place_id):
        return any(e.mode == "walk" for e in GRAPH.out_edges(place_id))

    assert walkable("p_jayanagar_4") and walkable("p_bilekahalli") and walkable("p_madiwala")
    for place_id in ("p_gottigere", "p_arekere", "p_jp_nagar_6", "p_hsr", "p_koramangala"):
        assert not walkable(place_id), place_id


def test_road_edges_join_every_pair_of_nodes_in_all_submodes():
    n = len(GRAPH.nodes())
    roads = [e for e in GRAPH.edges() if e.mode == "road"]
    assert len(roads) == n * (n - 1) * len(ROAD_SUBMODES)


def test_every_place_can_reach_every_other_place():
    model = TimeModel()
    ids = [p[0] for p in PLACES]
    for a in ids:
        for b in ids:
            if a != b:
                assert dijkstra(GRAPH, a, b, model.step_minutes) is not None, (a, b)


def test_time_heuristic_never_overestimates_on_the_corridor():
    model = TimeModel()
    assert model.max_speed_kmph(GRAPH) < float("inf")
    ids = [p[0] for p in PLACES][:6]
    for a in ids:
        for b in ids:
            if a != b:
                true_cost = dijkstra(GRAPH, a, b, model.step_minutes).cost
                assert time_heuristic(GRAPH, b, model)(a) <= true_cost + 1e-9, (a, b)


# ---- bus routes ------------------------------------------------------


def bus_tag(route_id):
    return route_id.lower().replace("-", "")


def test_there_are_six_to_eight_bus_routes_with_unique_ids():
    ids = [route.route_id for route in BUS_ROUTES]
    assert 6 <= len(ids) <= 8
    assert len(set(ids)) == len(ids)
    assert not {"PINK", "YELLOW"} & set(ids)


def test_every_bus_stop_is_an_existing_node_and_a_route_has_two_or_more_stops():
    node_ids = {n.node_id for n in GRAPH.nodes()}
    for route in BUS_ROUTES:
        assert len(route.stops) >= 2, route.route_id
        assert set(route.stops) <= node_ids, route.route_id
        assert all(a != b for a, b in zip(route.stops, route.stops[1:])), route.route_id
        assert len(set(route.stops)) == len(route.stops), route.route_id


def test_bus_headways_are_positive_and_each_is_marked_sourced_or_assumption():
    for route in BUS_ROUTES:
        assert route.headway_min > 0, route.route_id
        assert route.headway_status in (SOURCED, ASSUMPTION), route.route_id
    feeders = [r for r in BUS_ROUTES if r.route_id.startswith("MF-")]
    assert len(feeders) >= 4
    assert all(r.headway_min == 10.0 and r.headway_status == SOURCED for r in feeders)


def test_bus_edges_follow_the_routes_in_both_directions():
    for route in BUS_ROUTES:
        for a, b in zip(route.stops, route.stops[1:]):
            base = f"bus_{bus_tag(route.route_id)}_{a}_{b}"
            forward, backward = GRAPH.edge(f"{base}_ab"), GRAPH.edge(f"{base}_ba")
            assert (forward.src, forward.dst) == (a, b) and (backward.src, backward.dst) == (b, a)
            assert forward.mode == "bus" and forward.route_id == route.route_id
            assert forward.headway_min == route.headway_min
            assert forward.dist_km / forward.ride_min * 60.0 == pytest.approx(BUS_AVG_KMPH)


def test_bus_edge_count_matches_the_routes():
    expected = sum(2 * (len(route.stops) - 1) for route in BUS_ROUTES)
    assert len([e for e in GRAPH.edges() if e.mode == "bus"]) == expected


def test_a_bus_is_slower_than_the_metro_on_the_same_distance():
    assert BUS_AVG_KMPH < METRO_AVG_KMPH


def test_places_without_a_walkable_station_have_a_bus():
    for place_id in ("p_gottigere", "p_arekere", "p_jp_nagar_6", "p_hsr", "p_koramangala"):
        assert any(e.mode == "bus" for e in GRAPH.out_edges(place_id)), place_id


def test_bus_agent_bids_on_the_corridor():
    model = NexusModel(PlanningContext(GRAPH, TimeModel(), FARES), seed=1)
    result = model.commuter.negotiate("p_gottigere", "m_hulimavu", NOON)
    bus_bids = [bid for bid in result.bids if bid.sender == "Bus"]
    assert len(bus_bids) == 1
    bid = bus_bids[0]
    assert bid.edge_ids == ("bus_mf18_m_hulimavu_p_gottigere_ba",)
    edge = GRAPH.edge(bid.edge_ids[0])
    assert bid.fare_high == bus_fare(edge.dist_km).high
    assert bid.minutes == pytest.approx(edge.ride_min + edge.headway_min * TimeModel().wait_fraction)


def test_a_two_hop_ride_on_one_route_is_one_leg_priced_on_the_summed_distance():
    ctx = PlanningContext(GRAPH, TimeModel(), FARES)
    edges = [
        GRAPH.edge("bus_mf18_p_bilekahalli_m_hulimavu_ab"),
        GRAPH.edge("bus_mf18_m_hulimavu_p_gottigere_ab"),
    ]
    plan = make_plan(ctx, "p_bilekahalli", NOON, edges)
    assert plan.modes == ("bus",) and len(plan.legs) == 1
    assert plan.legs[0].route_id == "MF-18"
    assert plan.fare.high == bus_fare(sum(e.dist_km for e in edges)).high


def test_changing_bus_route_starts_a_new_leg_and_a_new_ticket():
    ctx = PlanningContext(GRAPH, TimeModel(), FARES)
    edges = [
        GRAPH.edge("bus_mf18_m_hulimavu_p_gottigere_ba"),  # Gottigere to Hulimavu
        GRAPH.edge("bus_mf22hc_m_hulimavu_p_arekere_ab"),  # then another route
    ]
    plan = make_plan(ctx, "p_gottigere", NOON, edges)
    assert plan.modes == ("bus", "bus") and plan.transfers == 1
    assert plan.fare.high == sum(bus_fare(e.dist_km).high for e in edges)


def test_a_place_with_no_walkable_station_gets_a_bus_then_metro_plan():
    model = NexusModel(PlanningContext(GRAPH, TimeModel(), FARES), seed=1)
    result = model.commuter.plan_candidates(Request("p_gottigere", "p_madiwala", NOON))
    assert result.sub_cfps <= 1 + 3 + 3 + 9
    feeder = [p for p in result.plans if p.modes[0] == "bus" and "metro" in p.modes]
    assert feeder, "no plan rides a bus to the metro from Gottigere"


def test_a_direct_bus_is_far_cheaper_than_an_auto_on_a_feeder_trip():
    model = NexusModel(PlanningContext(GRAPH, TimeModel(), FARES), seed=1)
    result = model.commuter.plan_candidates(Request("p_arekere", "m_silkboard", NOON))
    bus_only = [p for p in result.plans if p.modes == ("bus",)]
    auto_only = [p for p in result.plans if p.modes == ("auto",)]
    assert bus_only and auto_only
    assert min(p.fare.high for p in bus_only) < min(p.fare.high for p in auto_only)


def test_corridor_relaxation_hints_use_discovered_candidates():
    model = NexusModel(PlanningContext(GRAPH, TimeModel(), FARES), seed=1)
    request = Request("m_rvroad", "m_ragigudda", NOON, max_budget=0.0, walk_limit_min=0.0)
    result = plan_journey(model, request, Situation(), load_ruleset(), load_weights())

    assert not result.candidates.plans
    assert result.candidates.all_plans
    assert [hint.constraint for hint in result.relaxations] == ["budget"]
    assert result.relaxations[0].plan in result.candidates.all_plans


# ---- metro fares -----------------------------------------------------

SLAB_CASES = [
    (0.0, 10.0), (2.0, 10.0), (2.01, 20.0), (4.0, 20.0), (6.0, 30.0), (8.0, 40.0),
    (10.0, 50.0), (10.01, 60.0), (15.0, 60.0), (15.01, 70.0), (20.0, 70.0),
    (25.0, 80.0), (25.01, 90.0), (30.0, 90.0), (45.0, 90.0),
]


@pytest.mark.parametrize("km, rupees", SLAB_CASES)
def test_metro_slabs(km, rupees):
    assert metro_fare_for_km(km) == rupees


def test_negative_distance_rejected():
    with pytest.raises(ValueError):
        metro_fare_for_km(-0.1)


def test_fare_table_covers_every_same_line_pair_with_allowed_values():
    for ids in LINES.values():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                fare = FARES.fare(ids[i], ids[j])
                assert fare.is_exact and fare.low in METRO_FARE_VALUES
                assert FARES.fare(ids[j], ids[i]).low == fare.low


def test_metro_fares_never_fall_along_a_line():
    """The CSP pruning argument needs this (see the nexus/csp.py docstring)."""
    for ids in LINES.values():
        for i in range(len(ids)):
            fares = [FARES.fare(ids[i], ids[j]).low for j in range(i + 1, len(ids))]
            assert fares == sorted(fares)
        for j in range(len(ids)):
            fares = [FARES.fare(ids[i], ids[j]).low for i in range(j - 1, -1, -1)]
            assert fares == sorted(fares)


# ---- file and planning on real data ----------------------------------


def test_json_round_trip(tmp_path):
    path = tmp_path / "network.json"
    GRAPH.save_json(path)
    assert Graph.load_json(path).to_dict() == GRAPH.to_dict()


def test_hub_planning_builds_a_pink_then_yellow_plan():
    origin, destination = "p_bilekahalli", "p_madiwala"
    assert any(e.dst == "m_iimb" and e.mode == "walk" for e in GRAPH.out_edges(origin))
    assert any(e.dst == destination and e.mode == "walk" for e in GRAPH.out_edges("m_silkboard"))
    model = NexusModel(PlanningContext(GRAPH, TimeModel(), FARES), seed=1)
    result = model.commuter.plan_candidates(Request(origin, destination, NOON))
    assert result.plans
    assert result.sub_cfps <= 1 + 3 + 3 + 9
    both = [p for p in result.plans if {"PINK", "YELLOW"} <= {leg.route_id for leg in p.legs}]
    assert both, "no candidate rides Pink then Yellow"
    # the fastest such plan may start with a road vehicle, so look for the on-foot one
    on_foot = [p for p in both if p.modes == ("walk", "metro", "metro", "walk")]
    assert on_foot, "no walk, Pink, Yellow, walk candidate"
    assert on_foot[0].transfers == 1
    assert on_foot[0].legs[0].end_node == "m_iimb"
    assert on_foot[0].legs[-1].start_node == "m_silkboard"
