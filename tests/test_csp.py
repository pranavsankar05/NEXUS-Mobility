import pytest

from nexus.csp import (
    CONSTRAINTS,
    PlanningContext,
    Request,
    assemble_plans,
    make_plan,
    solve,
    violations,
)
from nexus.fares import (
    MetroFareTable,
    SurgeRange,
    auto_meter_fare,
    bike_taxi_fare,
    bus_fare,
    cab_fare,
)
from nexus.search import TimeModel, evaluate_path
from nexus.toy import build_toy_graph

GRAPH = build_toy_graph()
FAST = TimeModel()  # free flow, placeholder numbers
JAM = TimeModel(traffic_a=2.0, traffic_level=1.0)  # road minutes tripled
MODELS = [FAST, JAM]
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
NOON = 12 * 60
ALL_ROAD = frozenset({"auto", "bike_taxi", "cab"})

CHAIN_IDS = [
    "walk_p1_m1_ab",
    "metro_pink_m1_m2_ab",
    "metro_yellow_m2_m3_ab",
    "walk_m3_p3_ab",
]


def ctx(model=FAST, metro=METRO, **kwargs):
    return PlanningContext(GRAPH, model, metro, **kwargs)


def edges_of(*edge_ids):
    return [GRAPH.edge(edge_id) for edge_id in edge_ids]


def chain_plan(model=FAST, depart=NOON):
    return make_plan(ctx(model), "p1", depart, edges_of(*CHAIN_IDS))


def all_paths(origin, goal, max_edges):
    """Every path that never revisits a node, up to max_edges edges. Test oracle."""
    found = []

    def walk(node, visited, edges):
        if node == goal:
            found.append(list(edges))
            return
        if len(edges) == max_edges:
            return
        for edge in GRAPH.out_edges(node):
            if edge.dst not in visited:
                visited.add(edge.dst)
                edges.append(edge)
                walk(edge.dst, visited, edges)
                edges.pop()
                visited.remove(edge.dst)

    walk(origin, {origin}, [])
    return found


def all_plans(model, origin, goal, depart=NOON, max_edges=8):
    return [make_plan(ctx(model), origin, depart, p) for p in all_paths(origin, goal, max_edges)]


def oracle_feasible(request, plan):
    """Brute force check of a FINISHED plan, written independently of violations()."""
    legs = plan.legs
    vehicle = [leg for leg in legs if leg.mode != "walk"]
    checks = [
        all(leg.mode not in request.avoided_modes for leg in legs),
        all(leg.mode not in request.unavailable_modes for leg in legs),
        all(leg.route_id not in request.unavailable_routes for leg in legs if leg.route_id),
        request.max_transfers is None or len(vehicle) - 1 <= request.max_transfers,
        request.max_transfer_min is None
        or all(leg.boarding_min <= request.max_transfer_min + 1e-9 for leg in vehicle[1:]),
        request.walk_limit_min is None
        or sum(leg.minutes for leg in legs if leg.mode == "walk") <= request.walk_limit_min + 1e-9,
        request.max_time_min is None
        or sum(leg.minutes for leg in legs) <= request.max_time_min + 1e-9,
        request.max_budget is None
        or sum(leg.fare.high for leg in legs) <= request.max_budget + 1e-9,
    ]
    return all(checks)


def only_pruned_by(result, name):
    assert result.pruned[name] > 0, result.pruned
    assert all(count == 0 for other, count in result.pruned.items() if other != name), result.pruned


# ---- request and context validation ----------------------------------

BAD_REQUESTS = [
    dict(depart_min=-1.0),
    dict(max_budget=-1.0),
    dict(max_time_min=-1.0),
    dict(max_transfers=-1),
    dict(walk_limit_min=-1.0),
    dict(max_transfer_min=-1.0),
    dict(avoided_modes={"walk"}),
    dict(avoided_modes={"teleport"}),
    dict(unavailable_modes={"road"}),
]


@pytest.mark.parametrize("overrides", BAD_REQUESTS)
def test_request_rejects_bad_values(overrides):
    fields = dict(origin="p1", destination="p3", depart_min=NOON)
    fields.update(overrides)
    with pytest.raises(ValueError):
        Request(**fields)


def test_request_accepts_plain_sets():
    request = Request("p1", "p3", NOON, avoided_modes={"bus"}, unavailable_routes={"TOY_B1"})
    assert request.avoided_modes == frozenset({"bus"})
    assert request.unavailable_routes == frozenset({"TOY_B1"})


def test_context_rejects_surge_for_other_modes():
    with pytest.raises(ValueError):
        PlanningContext(GRAPH, FAST, METRO, surge={"auto": SurgeRange(1.0, 2.0)})


# ---- make_plan -------------------------------------------------------


def test_chain_plan_values():
    plan = chain_plan()
    assert plan.modes == ("walk", "metro", "metro", "walk")
    assert plan.edge_ids() == tuple(CHAIN_IDS)
    assert plan.destination == "p3"
    assert plan.fare.is_exact
    assert (plan.fare.low, plan.fare.high) == (50.0, 50.0)  # 30 + 20 from the table
    assert plan.transfers == 1
    assert plan.walk_minutes == pytest.approx((0.4 + 0.7) / 5.0 * 60.0)
    assert plan.total_minutes == pytest.approx(
        evaluate_path(GRAPH, "p1", edges_of(*CHAIN_IDS), FAST.step_minutes)
    )


def test_chain_plan_boarding_times_and_offsets():
    walk1, pink, yellow, walk2 = chain_plan().legs
    assert walk1.boarding_min == 0.0 and walk2.boarding_min == 0.0
    assert pink.boarding_min == pytest.approx(6.0 * 0.5)  # half the headway
    assert yellow.boarding_min == pytest.approx(5.0 * 0.5 + 4.0)  # wait plus interchange at m2
    assert walk1.start_offset_min == 0.0
    assert pink.start_offset_min == pytest.approx(0.4 / 5.0 * 60.0)
    assert pink.route_id == "TOY_PINK" and yellow.route_id == "TOY_YELLOW"
    assert walk1.route_id == ""


def test_consecutive_road_edges_form_one_leg_with_one_pickup():
    edges = edges_of("road_auto_p1_p2_ab", "road_auto_p2_p3_ab")
    plan = make_plan(ctx(), "p1", NOON, edges)
    assert plan.modes == ("auto",)
    assert plan.legs[0].dist_km == pytest.approx(1.5 + 9.5)
    assert plan.total_minutes == pytest.approx(evaluate_path(GRAPH, "p1", edges, FAST.step_minutes))
    assert plan.legs[0].boarding_min == pytest.approx(4.0)  # one pickup wait only
    assert plan.fare.low == pytest.approx(auto_meter_fare(11.0, NOON).low)


def test_changing_road_submode_is_a_transfer():
    plan = make_plan(ctx(), "p1", NOON, edges_of("road_auto_p1_p2_ab", "road_cab_p2_p3_ab"))
    assert plan.modes == ("auto", "cab")
    assert plan.transfers == 1
    assert plan.legs[1].boarding_min == pytest.approx(5.0)  # cab pickup wait


def test_auto_fare_uses_the_time_the_ride_starts():
    edges = edges_of("walk_p1_m1_ba", "road_auto_p1_p3_ab")
    walk_min = 0.4 / 5.0 * 60.0
    late = make_plan(ctx(), "m1", 22 * 60 - 3.0, edges)  # reaches p1 after 10 pm
    early = make_plan(ctx(), "m1", 22 * 60 - 10.0, edges)  # still before 10 pm at p1
    assert walk_min == pytest.approx(4.8)
    assert late.fare.low == pytest.approx(auto_meter_fare(9.0, 23 * 60).low)
    assert early.fare.low == pytest.approx(auto_meter_fare(9.0, NOON).low)
    assert late.fare.low == pytest.approx(early.fare.low * 1.5)


def test_app_fares_are_ranges_and_use_surge():
    surge = SurgeRange(1.0, 2.0)
    context = ctx(surge={"bike_taxi": surge})
    bike = make_plan(context, "p1", NOON, edges_of("road_bike_taxi_p1_p3_ab"))
    cab = make_plan(context, "p1", NOON, edges_of("road_cab_p1_p3_ab"))
    assert bike.fare.estimated
    assert (bike.fare.low, bike.fare.high) == pytest.approx(
        (bike_taxi_fare(9.0, surge).low, bike_taxi_fare(9.0, surge).high)
    )
    assert bike.fare.high > bike.fare.low
    assert cab.fare.high == pytest.approx(cab_fare(9.0, SurgeRange(1.0, 1.0)).high)  # no surge set for cab


def test_bus_leg_is_priced_on_summed_distance():
    plan = make_plan(ctx(), "p2", NOON, edges_of("bus_b1_p2_m2_ab"))
    assert plan.modes == ("bus",)
    assert plan.fare.high == bus_fare(5.0).high
    assert plan.transfers == 0


def test_walk_only_and_empty_plans():
    walk = make_plan(ctx(), "p1", NOON, edges_of("walk_p1_m1_ab"))
    assert walk.transfers == 0 and walk.fare.high == 0.0
    assert walk.walk_minutes == pytest.approx(walk.total_minutes)
    empty = make_plan(ctx(), "p1", NOON, [])
    assert empty.legs == () and empty.destination == "p1"
    assert empty.total_minutes == 0.0 and empty.fare.high == 0.0 and empty.transfers == 0


def test_make_plan_rejects_gaps_and_missing_metro_table():
    with pytest.raises(ValueError):
        make_plan(ctx(), "p1", NOON, edges_of("walk_p1_m1_ab", "walk_m3_p3_ab"))
    with pytest.raises(ValueError):
        make_plan(ctx(metro=None), "m1", NOON, edges_of("metro_pink_m1_m2_ab"))


# ---- violations ------------------------------------------------------


def chain_total():
    return evaluate_path(GRAPH, "p1", edges_of(*CHAIN_IDS), FAST.step_minutes)


VIOLATION_CASES = [
    (dict(), []),
    (dict(max_transfers=0), ["transfers"]),
    (dict(max_transfers=1), []),
    (dict(max_transfer_min=6.0), ["transfer_timing"]),
    (dict(max_transfer_min=6.5), []),  # exactly the 2.5 wait plus 4 interchange
    (dict(walk_limit_min=13.0), ["walking"]),
    (dict(walk_limit_min=13.2), []),
    (dict(max_budget=49.9), ["budget"]),
    (dict(max_budget=50.0), []),
    (dict(avoided_modes={"metro"}), ["avoided_modes"]),
    (dict(avoided_modes={"cab"}), []),
    (dict(unavailable_modes={"metro"}), ["availability"]),
    (dict(unavailable_routes={"TOY_YELLOW"}), ["availability"]),
    (dict(unavailable_routes={"TOY_B1"}), []),
]


@pytest.mark.parametrize("overrides, expected", VIOLATION_CASES)
def test_violations_one_constraint_at_a_time(overrides, expected):
    request = Request("p1", "p3", NOON, **overrides)
    assert violations(request, chain_plan()) == expected


def test_first_boarding_is_not_a_transfer():
    # a single bike taxi has a 3 minute pickup wait, but nothing to transfer from
    bike = make_plan(ctx(), "p1", NOON, edges_of("road_bike_taxi_p1_p3_ab"))
    assert bike.legs[0].boarding_min == pytest.approx(3.0)
    assert violations(Request("p1", "p3", NOON, max_transfer_min=0.0), bike) == []
    # walking first and then boarding the metro is still the first boarding
    walk_then_metro = make_plan(ctx(), "p1", NOON, edges_of("walk_p1_m1_ab", "metro_pink_m1_m2_ab"))
    assert violations(Request("p1", "m2", NOON, max_transfer_min=0.0), walk_then_metro) == []


def test_time_constraint_and_remaining_lower_bound():
    total = chain_total()
    assert violations(Request("p1", "p3", NOON, max_time_min=total - 0.5), chain_plan()) == ["time"]
    assert violations(Request("p1", "p3", NOON, max_time_min=total), chain_plan()) == []
    # the lower bound on the remaining minutes counts against the limit
    tight = Request("p1", "p3", NOON, max_time_min=total)
    assert violations(tight, chain_plan(), remaining_min=1.0) == ["time"]


def test_all_violations_listed_in_constraint_order():
    request = Request(
        "p1", "p3", NOON,
        max_budget=1.0, max_time_min=1.0, walk_limit_min=1.0, max_transfers=0,
        max_transfer_min=1.0, avoided_modes={"metro"}, unavailable_modes={"metro"},
    )
    assert violations(request, chain_plan()) == list(CONSTRAINTS)


# ---- assembly versus the brute force oracle --------------------------

REQUESTS = [
    Request("p1", "p3", NOON),
    Request("p1", "p3", NOON, max_budget=60.0),
    Request("p1", "p3", NOON, max_budget=140.0),
    Request("p1", "p3", NOON, max_time_min=25.0),
    Request("p1", "p3", NOON, max_time_min=40.0),
    Request("p1", "p3", NOON, max_transfers=0),
    Request("p1", "p3", NOON, max_transfers=1),
    Request("p1", "p3", NOON, walk_limit_min=0.0),
    Request("p1", "p3", NOON, walk_limit_min=8.0),
    Request("p1", "p3", NOON, max_transfer_min=2.0),
    Request("p1", "p3", NOON, max_transfer_min=5.0),
    Request("p1", "p3", NOON, max_transfer_min=7.0),
    Request("p1", "p3", NOON, avoided_modes={"metro"}),
    Request("p1", "p3", NOON, avoided_modes=ALL_ROAD),
    Request("p1", "p3", NOON, unavailable_modes={"bike_taxi"}, unavailable_routes={"TOY_YELLOW"}),
    Request("p2", "p3", 23 * 60, max_budget=250.0, max_time_min=45.0, max_transfers=2, walk_limit_min=10.0),
    Request("m1", "p3", NOON, max_budget=200.0, max_transfers=1),
    Request("p3", "p1", NOON, max_time_min=50.0),
    Request("p1", "m3", NOON, walk_limit_min=5.0),
]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("request_", REQUESTS)
def test_pruned_assembly_equals_brute_force_filter(model, request_):
    result = assemble_plans(ctx(model), request_)
    expected = {
        plan.edge_ids()
        for plan in all_plans(model, request_.origin, request_.destination, request_.depart_min)
        if oracle_feasible(request_, plan)
    }
    assert {plan.edge_ids() for plan in result.plans} == expected
    assert len(result.plans) == len(expected)  # no duplicates
    for plan in result.plans:
        assert violations(request_, plan) == []
        assert plan.origin == request_.origin and plan.destination == request_.destination


def test_oracle_requests_are_not_all_trivial():
    sizes = [
        len(assemble_plans(ctx(model), request).plans) for model in MODELS for request in REQUESTS
    ]
    assert min(sizes) == 0  # some request is infeasible
    assert max(sizes) > 1  # some request has several plans
    assert any(0 < size < 19 for size in sizes)  # some request is cut down but not emptied


def test_no_constraints_lists_every_simple_path():
    result = assemble_plans(ctx(), Request("p1", "p3", NOON))
    assert {plan.edge_ids() for plan in result.plans} == {
        tuple(e.edge_id for e in path) for path in all_paths("p1", "p3", 8)
    }
    assert all(count == 0 for count in result.pruned.values())
    assert result.edge_limit_cuts == 0


# ---- pruning counts --------------------------------------------------


def test_avoiding_every_road_mode_leaves_only_the_metro_chain():
    request = Request("p1", "p3", NOON, avoided_modes=ALL_ROAD)
    result = assemble_plans(ctx(), request)
    assert [plan.edge_ids() for plan in result.plans] == [tuple(CHAIN_IDS)]
    only_pruned_by(result, "avoided_modes")


PRUNE_CASES = [
    (dict(avoided_modes={"metro"}), "avoided_modes"),
    (dict(unavailable_modes={"bike_taxi"}), "availability"),
    (dict(max_transfers=0), "transfers"),
    (dict(max_transfer_min=1.0), "transfer_timing"),
    (dict(walk_limit_min=0.0), "walking"),
    (dict(max_budget=0.0), "budget"),
]


@pytest.mark.parametrize("overrides, name", PRUNE_CASES)
def test_single_constraint_is_the_only_one_counted(overrides, name):
    result = assemble_plans(ctx(), Request("p1", "p3", NOON, **overrides))
    only_pruned_by(result, name)


def test_time_lower_bound_cuts_at_the_root():
    # p1 to p3 is about 7 km in a straight line and nothing is faster than 45 km/h
    result = assemble_plans(ctx(), Request("p1", "p3", NOON, max_time_min=5.0))
    assert result.plans == ()
    assert result.expanded == 1
    only_pruned_by(result, "time")
    assert result.pruned["time"] == 1


def test_pruning_shrinks_the_search():
    free = assemble_plans(ctx(), Request("p1", "p3", NOON))
    tight = assemble_plans(ctx(), Request("p1", "p3", NOON, max_budget=60.0))
    assert tight.expanded < free.expanded


def test_edge_limit():
    one = assemble_plans(ctx(), Request("p1", "p3", NOON), max_edges=1)
    assert sorted(plan.edge_ids() for plan in one.plans) == sorted(
        [
            ("road_auto_p1_p3_ab",),
            ("road_bike_taxi_p1_p3_ab",),
            ("road_cab_p1_p3_ab",),
        ]
    )
    assert one.edge_limit_cuts > 0
    none = assemble_plans(ctx(), Request("p1", "p3", NOON), max_edges=0)
    assert none.plans == () and none.edge_limit_cuts == 1
    with pytest.raises(ValueError):
        assemble_plans(ctx(), Request("p1", "p3", NOON), max_edges=-1)


def test_origin_equals_destination():
    result = assemble_plans(ctx(), Request("p1", "p1", NOON, max_budget=0.0))
    assert len(result.plans) == 1
    assert result.plans[0].legs == () and result.expanded == 1


def test_unknown_nodes_raise_keyerror():
    with pytest.raises(KeyError):
        assemble_plans(ctx(), Request("nope", "p3", NOON))
    with pytest.raises(KeyError):
        assemble_plans(ctx(), Request("p1", "nope", NOON))


def test_assembly_is_deterministic():
    request = Request("p2", "p3", NOON, max_budget=250.0)
    first = solve(ctx(), request)
    second = solve(ctx(), request)
    assert [p.edge_ids() for p in first.plans] == [p.edge_ids() for p in second.plans]
    assert first.pruned == second.pruned


def test_missing_metro_table_surfaces_as_an_error():
    with pytest.raises(ValueError):
        solve(ctx(metro=None), Request("p1", "p3", NOON))


# ---- relaxation hints ------------------------------------------------


def test_feasible_request_has_no_hints():
    result = solve(ctx(), Request("p1", "p3", NOON))
    assert result.plans and result.relaxations == ()


def test_budget_hint_matches_brute_force():
    request = Request("p1", "p3", NOON, max_budget=10.0)
    result = solve(ctx(), request)
    assert result.plans == ()
    (hint,) = result.relaxations
    assert hint.constraint == "budget"
    cheapest = min(plan.fare.high for plan in all_plans(FAST, "p1", "p3"))
    assert hint.needed == pytest.approx(cheapest - 10.0)
    assert hint.plan.fare.high == pytest.approx(cheapest)
    # with the budget raised by exactly that amount the plan becomes feasible
    raised = Request("p1", "p3", NOON, max_budget=10.0 + hint.needed)
    assert hint.plan.edge_ids() in {p.edge_ids() for p in assemble_plans(ctx(), raised).plans}


def test_time_hint_matches_brute_force():
    request = Request("p1", "p3", NOON, max_time_min=15.0)
    result = solve(ctx(), request)
    (hint,) = result.relaxations
    assert hint.constraint == "time"
    fastest = min(plan.total_minutes for plan in all_plans(FAST, "p1", "p3"))
    assert hint.needed == pytest.approx(fastest - 15.0)
    assert fastest == pytest.approx(9.0 / 30.0 * 60.0 + 3.0)  # bike taxi, from the search tests


def test_transfer_hint_is_one_more_transfer():
    request = Request("p1", "p3", NOON, max_transfers=0, avoided_modes=ALL_ROAD)
    result = solve(ctx(), request)
    assert result.plans == ()
    (hint,) = result.relaxations
    assert hint.constraint == "transfers"
    assert hint.needed == 1.0
    assert hint.plan.edge_ids() == tuple(CHAIN_IDS)


def test_walking_hint_is_extra_walking_minutes():
    request = Request("p1", "p3", NOON, walk_limit_min=5.0, avoided_modes=ALL_ROAD)
    result = solve(ctx(), request)
    (hint,) = result.relaxations
    assert hint.constraint == "walking"
    assert hint.needed == pytest.approx((0.4 + 0.7) / 5.0 * 60.0 - 5.0)
    assert hint.plan.edge_ids() == tuple(CHAIN_IDS)


def test_hint_only_for_constraints_where_one_relaxation_is_enough():
    # no walking and no money: dropping the budget leaves road plans, dropping the
    # walking limit leaves nothing (every plan to p3 costs money)
    result = solve(ctx(), Request("p1", "p3", NOON, max_budget=0.0, walk_limit_min=0.0))
    assert result.plans == ()
    assert [hint.constraint for hint in result.relaxations] == ["budget"]
    cheapest_road = min(
        plan.fare.high
        for plan in all_plans(FAST, "p1", "p3")
        if plan.walk_minutes == 0.0
    )
    assert result.relaxations[0].needed == pytest.approx(cheapest_road)


def test_no_hint_when_the_problem_is_not_relaxable():
    everything = frozenset({"bus", "metro", "auto", "bike_taxi", "cab"})
    result = solve(ctx(), Request("p1", "p3", NOON, avoided_modes=everything, max_budget=500.0))
    assert result.plans == () and result.relaxations == ()


def test_hint_search_keeps_other_constraints():
    # budget hint must respect the walking limit: no walking allowed, so the hint
    # plan must be road only even though the metro chain is cheaper
    request = Request("p1", "p3", NOON, max_budget=10.0, walk_limit_min=0.0)
    hints = {hint.constraint: hint for hint in solve(ctx(), request).relaxations}
    assert hints["budget"].plan.walk_minutes == 0.0
    assert hints["budget"].plan.edge_ids() != tuple(CHAIN_IDS)