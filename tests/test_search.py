import itertools
import math

import pytest

from nexus.graph import Edge, Graph, Node
from nexus.search import (
    TimeModel,
    astar,
    bfs,
    dijkstra,
    distance_cost,
    distance_heuristic,
    evaluate_path,
    ride_key,
    time_heuristic,
    zero_heuristic,
)
from nexus.toy import build_toy_graph

FAST = TimeModel()  # free flow, placeholder numbers
JAM = TimeModel(traffic_a=2.0, traffic_level=1.0)  # road minutes tripled
MODELS = [FAST, JAM]

CHAIN_IDS = [
    "walk_p1_m1_ab",
    "metro_pink_m1_m2_ab",
    "metro_yellow_m2_m3_ab",
    "walk_m3_p3_ab",
]


def chain(graph):
    return [graph.edge(edge_id) for edge_id in CHAIN_IDS]


def all_simple_paths(graph, origin, goal):
    """Every path that never revisits a node. Slow, used only as a test oracle."""
    found = []

    def walk(node, visited, edges):
        if node == goal:
            found.append(list(edges))
            return
        for edge in graph.out_edges(node):
            if edge.dst not in visited:
                visited.add(edge.dst)
                edges.append(edge)
                walk(edge.dst, visited, edges)
                edges.pop()
                visited.remove(edge.dst)

    walk(origin, {origin}, [])
    return found


def node_pairs(graph):
    ids = [n.node_id for n in graph.nodes()]
    return [(a, b) for a, b in itertools.permutations(ids, 2)]


# ---- ride keys -------------------------------------------------------

def test_ride_key_for_each_mode():
    graph = build_toy_graph()
    assert ride_key(graph.edge("walk_p1_m1_ab")) == ("walk", "")
    assert ride_key(graph.edge("road_cab_p1_p3_ab")) == ("road", "cab")
    assert ride_key(graph.edge("bus_b1_p2_m2_ab")) == ("bus", "TOY_B1")
    assert ride_key(graph.edge("metro_pink_m1_m2_ab")) == ("metro", "TOY_PINK")


# ---- time model validation -------------------------------------------

GOOD_SPEEDS = {"auto": 25.0, "bike_taxi": 30.0, "cab": 28.0}
GOOD_PICKUPS = {"auto": 4.0, "bike_taxi": 3.0, "cab": 5.0}

BAD_MODELS = [
    dict(walk_kmph=0.0),
    dict(road_kmph={"auto": 25.0}),
    dict(road_kmph={"auto": 0.0, "bike_taxi": 30.0, "cab": 28.0}),
    dict(pickup_min={"auto": 4.0}),
    dict(pickup_min={"auto": -1.0, "bike_taxi": 3.0, "cab": 5.0}),
    dict(traffic_a=-0.1),
    dict(traffic_level=1.5),
    dict(wait_fraction=2.0),
]


@pytest.mark.parametrize("overrides", BAD_MODELS)
def test_time_model_rejects_bad_values(overrides):
    with pytest.raises(ValueError):
        TimeModel(**overrides)


# ---- step minutes ----------------------------------------------------

def test_walk_minutes():
    graph = build_toy_graph()
    edge = graph.edge("walk_p1_m1_ab")
    assert FAST.step_minutes(graph, None, edge) == pytest.approx(0.4 / 5.0 * 60.0)


def test_road_minutes_include_pickup_only_when_boarding():
    graph = build_toy_graph()
    edge = graph.edge("road_auto_p1_p3_ab")
    drive = 9.0 / 25.0 * 60.0
    assert FAST.step_minutes(graph, None, edge) == pytest.approx(drive + 4.0)
    assert FAST.step_minutes(graph, ("walk", ""), edge) == pytest.approx(drive + 4.0)
    assert FAST.step_minutes(graph, ("road", "cab"), edge) == pytest.approx(drive + 4.0)
    assert FAST.step_minutes(graph, ("road", "auto"), edge) == pytest.approx(drive)


def test_traffic_slows_road_but_not_transit_or_walk():
    graph = build_toy_graph()
    bike = graph.edge("road_bike_taxi_p1_p3_ab")
    assert JAM.step_minutes(graph, None, bike) == pytest.approx(9.0 / 30.0 * 60.0 * 3.0 + 3.0)
    for edge_id in ("walk_p1_m1_ab", "metro_pink_m1_m2_ab", "bus_b1_p2_m2_ab"):
        edge = graph.edge(edge_id)
        assert JAM.step_minutes(graph, None, edge) == pytest.approx(
            FAST.step_minutes(graph, None, edge)
        )


def test_transit_boarding_wait_and_interchange_time():
    graph = build_toy_graph()
    bus = graph.edge("bus_b1_p2_m2_ab")
    pink = graph.edge("metro_pink_m1_m2_ab")
    yellow = graph.edge("metro_yellow_m2_m3_ab")
    # first boarding: expected wait of half the headway, no interchange time
    assert FAST.step_minutes(graph, None, bus) == pytest.approx(15.0 + 12.0 * 0.5)
    # boarding after a walk: wait, no interchange time
    assert FAST.step_minutes(graph, ("walk", ""), pink) == pytest.approx(8.0 + 6.0 * 0.5)
    # staying on the same route: ride time only
    assert FAST.step_minutes(graph, ("metro", "TOY_PINK"), pink) == pytest.approx(8.0)
    # changing transit route at m2: wait plus the interchange time of m2 (4 min)
    assert FAST.step_minutes(graph, ("metro", "TOY_PINK"), yellow) == pytest.approx(
        6.0 + 5.0 * 0.5 + 4.0
    )
    assert FAST.step_minutes(graph, ("bus", "TOY_B1"), yellow) == pytest.approx(
        6.0 + 5.0 * 0.5 + 4.0
    )


def test_max_speed_is_fastest_edge():
    graph = build_toy_graph()
    # pink: 6 km in 8 min = 45 km/h beats every road speed and walking
    assert FAST.max_speed_kmph(graph) == pytest.approx(6.0 / 8.0 * 60.0)


# ---- evaluate_path ---------------------------------------------------

def test_evaluate_path_matches_hand_formula():
    graph = build_toy_graph()
    expected = (
        0.4 / 5.0 * 60.0  # walk p1 to m1
        + (8.0 + 6.0 * 0.5)  # board pink
        + (6.0 + 5.0 * 0.5 + 4.0)  # change to yellow at m2
        + 0.7 / 5.0 * 60.0  # walk m3 to p3
    )
    assert evaluate_path(graph, "p1", chain(graph), FAST.step_minutes) == pytest.approx(expected)


def test_evaluate_path_rejects_gaps():
    graph = build_toy_graph()
    edges = [graph.edge("walk_p1_m1_ab"), graph.edge("walk_m3_p3_ab")]
    with pytest.raises(ValueError):
        evaluate_path(graph, "p1", edges, FAST.step_minutes)


# ---- dijkstra --------------------------------------------------------

def test_dijkstra_picks_bike_taxi_in_free_flow():
    graph = build_toy_graph()
    result = dijkstra(graph, "p1", "p3", FAST.step_minutes)
    assert [e.edge_id for e in result.edges] == ["road_bike_taxi_p1_p3_ab"]
    assert result.cost == pytest.approx(9.0 / 30.0 * 60.0 + 3.0)
    assert result.node_ids() == ["p1", "p3"]


def test_dijkstra_switches_to_metro_when_roads_jam():
    graph = build_toy_graph()
    result = dijkstra(graph, "p1", "p3", JAM.step_minutes)
    assert [e.edge_id for e in result.edges] == CHAIN_IDS
    assert result.cost == pytest.approx(
        evaluate_path(graph, "p1", chain(graph), JAM.step_minutes)
    )
    assert result.node_ids() == ["p1", "m1", "m2", "m3", "p3"]


def test_origin_equals_goal():
    graph = build_toy_graph()
    for finder in (
        lambda: dijkstra(graph, "p1", "p1", FAST.step_minutes),
        lambda: bfs(graph, "p1", "p1", FAST.step_minutes),
    ):
        result = finder()
        assert result.edges == ()
        assert result.cost == 0.0
        assert result.node_ids() == ["p1"]


def test_unreachable_goal_returns_none():
    graph = build_toy_graph()
    graph.add_node(Node(node_id="island", name="Island", lat=12.95, lon=77.7, zone_id="z9"))
    cost = FAST.step_minutes
    assert dijkstra(graph, "p1", "island", cost) is None
    assert bfs(graph, "p1", "island", cost) is None
    assert astar(graph, "p1", "island", cost, time_heuristic(graph, "island", FAST)) is None


def test_unknown_nodes_raise_keyerror():
    graph = build_toy_graph()
    cost = FAST.step_minutes
    with pytest.raises(KeyError):
        dijkstra(graph, "nope", "p1", cost)
    with pytest.raises(KeyError):
        dijkstra(graph, "p1", "nope", cost)
    with pytest.raises(KeyError):
        bfs(graph, "nope", "p1", cost)


def test_negative_cost_is_rejected():
    graph = build_toy_graph()
    with pytest.raises(ValueError):
        dijkstra(graph, "p1", "p3", lambda g, key, edge: -1.0)


@pytest.mark.parametrize("model", MODELS)
def test_dijkstra_matches_brute_force_on_every_pair(model):
    graph = build_toy_graph()
    for origin, goal in node_pairs(graph):
        paths = all_simple_paths(graph, origin, goal)
        assert paths, (origin, goal)
        oracle = min(evaluate_path(graph, origin, p, model.step_minutes) for p in paths)
        result = dijkstra(graph, origin, goal, model.step_minutes)
        assert result.cost == pytest.approx(oracle), (origin, goal)
        assert result.cost == pytest.approx(
            evaluate_path(graph, origin, list(result.edges), model.step_minutes)
        )


# ---- a* --------------------------------------------------------------

@pytest.mark.parametrize("model", MODELS)
def test_astar_time_matches_dijkstra_on_every_pair(model):
    graph = build_toy_graph()
    for origin, goal in node_pairs(graph):
        plain = dijkstra(graph, origin, goal, model.step_minutes)
        guided = astar(graph, origin, goal, model.step_minutes, time_heuristic(graph, goal, model))
        assert guided.cost == pytest.approx(plain.cost), (origin, goal)


@pytest.mark.parametrize("model", MODELS)
def test_time_heuristic_never_overestimates(model):
    graph = build_toy_graph()
    for origin, goal in node_pairs(graph):
        true_cost = dijkstra(graph, origin, goal, model.step_minutes).cost
        assert time_heuristic(graph, goal, model)(origin) <= true_cost + 1e-9, (origin, goal)


def test_heuristic_falls_back_to_zero_when_a_transit_edge_takes_no_time():
    graph = Graph()
    graph.add_node(Node(node_id="a", name="A", lat=12.90, lon=77.60, zone_id="z1"))
    graph.add_node(Node(node_id="b", name="B", lat=12.91, lon=77.60, zone_id="z1"))
    graph.add_edge(
        Edge(
            edge_id="teleport", src="a", dst="b", mode="metro", dist_km=1.2,
            route_id="R", ride_min=0.0, headway_min=5.0,
        )
    )
    assert math.isinf(FAST.max_speed_kmph(graph))
    assert time_heuristic(graph, "b", FAST)("a") == 0.0


# ---- distance baseline (C0) ------------------------------------------

def test_distance_search_ignores_time_and_context():
    graph = build_toy_graph()
    result = dijkstra(graph, "p1", "p3", distance_cost)
    assert result.cost == pytest.approx(9.0)
    assert len(result.edges) == 1 and result.edges[0].mode == "road"
    again = dijkstra(graph, "p1", "p3", distance_cost)
    assert [e.edge_id for e in again.edges] == [e.edge_id for e in result.edges]


def test_astar_distance_matches_dijkstra_on_every_pair():
    graph = build_toy_graph()
    for origin, goal in node_pairs(graph):
        plain = dijkstra(graph, origin, goal, distance_cost)
        guided = astar(graph, origin, goal, distance_cost, distance_heuristic(graph, goal))
        assert guided.cost == pytest.approx(plain.cost), (origin, goal)


def test_zero_heuristic_is_zero():
    assert zero_heuristic("anything") == 0.0


# ---- bfs -------------------------------------------------------------

def test_bfs_minimises_edges_not_time():
    graph = build_toy_graph()
    one_hop = bfs(graph, "p1", "p3", FAST.step_minutes)
    assert len(one_hop.edges) == 1

    result = bfs(graph, "m1", "p3", FAST.step_minutes)
    assert [e.edge_id for e in result.edges] == ["walk_p1_m1_ba", "road_auto_p1_p3_ab"]
    assert result.cost == pytest.approx(
        evaluate_path(graph, "m1", list(result.edges), FAST.step_minutes)
    )
    best = dijkstra(graph, "m1", "p3", FAST.step_minutes)
    assert best.cost < result.cost