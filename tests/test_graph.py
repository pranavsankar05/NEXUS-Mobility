import math

import pytest

from nexus.graph import EARTH_RADIUS_KM, Edge, Graph, Node, haversine_km
from nexus.toy import build_toy_graph


def make_node(node_id="a", zone_id="z1", **kwargs):
    return Node(
        node_id=node_id, name=node_id.upper(), lat=12.9, lon=77.6, zone_id=zone_id, **kwargs
    )


def two_node_graph():
    graph = Graph()
    graph.add_node(make_node("a", "z1"))
    graph.add_node(make_node("b", "z2"))
    return graph


# ---- validation ------------------------------------------------------

BAD_NODES = [
    dict(node_id=""),
    dict(zone_id=""),
    dict(kind="airport"),
    dict(lat=120.0),
    dict(lon=200.0),
    dict(transfer_time_min=-1.0),
]


@pytest.mark.parametrize("overrides", BAD_NODES)
def test_node_rejects_bad_values(overrides):
    fields = dict(node_id="a", name="A", lat=12.9, lon=77.6, zone_id="z1")
    fields.update(overrides)
    with pytest.raises(ValueError):
        Node(**fields)


BAD_EDGES = [
    dict(mode="teleport"),
    dict(mode="walk", dist_km=-1.0),
    dict(mode="road"),  # road needs a submode
    dict(mode="road", submode="rocket"),
    dict(mode="walk", submode="auto"),  # only road has a submode
    dict(mode="bus"),  # transit needs route_id, ride_min, headway_min
    dict(mode="bus", route_id="r1", ride_min=5.0),  # headway missing
    dict(mode="metro", route_id="r1", ride_min=5.0, headway_min=0.0),
    dict(mode="walk", ride_min=3.0),  # ride_min is transit only
]


@pytest.mark.parametrize("overrides", BAD_EDGES)
def test_edge_rejects_bad_values(overrides):
    fields = dict(edge_id="e", src="a", dst="b", mode="walk", dist_km=1.0)
    fields.update(overrides)
    with pytest.raises(ValueError):
        Edge(**fields)


def test_edge_accepts_valid_values():
    Edge(edge_id="e1", src="a", dst="b", mode="walk", dist_km=0.5)
    Edge(edge_id="e2", src="a", dst="b", mode="road", dist_km=2.0, submode="cab")
    Edge(
        edge_id="e3", src="a", dst="b", mode="bus", dist_km=3.0,
        route_id="r1", ride_min=10.0, headway_min=8.0,
    )


# ---- graph building and lookup ---------------------------------------

def test_add_and_lookup_node():
    graph = two_node_graph()
    assert graph.node("a").zone_id == "z1"
    assert [n.node_id for n in graph.nodes()] == ["a", "b"]


def test_duplicate_node_rejected():
    graph = two_node_graph()
    with pytest.raises(ValueError):
        graph.add_node(make_node("a"))


def test_unknown_lookups_raise_keyerror():
    graph = two_node_graph()
    with pytest.raises(KeyError):
        graph.node("zzz")
    with pytest.raises(KeyError):
        graph.edge("zzz")
    with pytest.raises(KeyError):
        graph.out_edges("zzz")


def test_edge_needs_existing_nodes():
    graph = two_node_graph()
    with pytest.raises(ValueError):
        graph.add_edge(Edge(edge_id="e", src="a", dst="nope", mode="walk", dist_km=1.0))


def test_duplicate_edge_id_rejected():
    graph = two_node_graph()
    graph.add_edge(Edge(edge_id="e", src="a", dst="b", mode="walk", dist_km=1.0))
    with pytest.raises(ValueError):
        graph.add_edge(Edge(edge_id="e", src="b", dst="a", mode="walk", dist_km=1.0))


def test_edge_pair_creates_two_stable_ids():
    graph = two_node_graph()
    forward, backward = graph.add_edge_pair("walk_a_b", "a", "b", "walk", 1.0)
    assert forward.edge_id == "walk_a_b_ab"
    assert backward.edge_id == "walk_a_b_ba"
    assert (forward.src, forward.dst) == ("a", "b")
    assert (backward.src, backward.dst) == ("b", "a")
    assert [e.edge_id for e in graph.out_edges("a")] == ["walk_a_b_ab"]
    assert [e.edge_id for e in graph.out_edges("b")] == ["walk_a_b_ba"]


def test_edge_pair_is_all_or_nothing():
    graph = two_node_graph()
    graph.add_edge(Edge(edge_id="x_ba", src="a", dst="b", mode="walk", dist_km=1.0))
    with pytest.raises(ValueError):
        graph.add_edge_pair("x", "a", "b", "walk", 1.0)
    with pytest.raises(KeyError):
        graph.edge("x_ab")


def test_zone_nodes():
    graph = two_node_graph()
    assert [n.node_id for n in graph.zone_nodes("z2")] == ["b"]
    assert graph.zone_nodes("z9") == []


# ---- distance --------------------------------------------------------

def test_haversine_zero_and_symmetric():
    assert haversine_km(12.9, 77.6, 12.9, 77.6) == 0.0
    forward = haversine_km(12.9, 77.6, 13.0, 77.7)
    backward = haversine_km(13.0, 77.7, 12.9, 77.6)
    assert forward == pytest.approx(backward)


def test_haversine_one_degree_of_latitude():
    expected = EARTH_RADIUS_KM * math.pi / 180.0
    assert haversine_km(12.0, 77.0, 13.0, 77.0) == pytest.approx(expected, rel=1e-9)


# ---- json ------------------------------------------------------------

def test_json_round_trip(tmp_path):
    graph = build_toy_graph()
    clone = Graph.from_dict(graph.to_dict())
    assert clone.to_dict() == graph.to_dict()

    path = tmp_path / "network.json"
    graph.save_json(path)
    loaded = Graph.load_json(path)
    assert loaded.to_dict() == graph.to_dict()


# ---- toy graph -------------------------------------------------------

def test_toy_graph_shape():
    graph = build_toy_graph()
    assert len(graph.nodes()) == 6
    assert len(graph.edges()) == 28
    assert {n.zone_id for n in graph.nodes()} == {"z1", "z2", "z3"}
    assert {n.node_id for n in graph.zone_nodes("z1")} == {"p1", "p2", "m1"}
    assert graph.node("m2").transfer_time_min > 0


def test_toy_graph_has_all_road_submodes_between_p1_and_p3():
    graph = build_toy_graph()
    ids = {e.edge_id for e in graph.out_edges("p1") if e.dst == "p3"}
    assert ids == {
        "road_auto_p1_p3_ab",
        "road_bike_taxi_p1_p3_ab",
        "road_cab_p1_p3_ab",
    }


def test_toy_graph_distances_never_below_straight_line():
    """Needed so the straight-line A* heuristic stays admissible."""
    graph = build_toy_graph()
    for edge in graph.edges():
        assert edge.dist_km >= graph.straight_km(edge.src, edge.dst) - 1e-9, edge.edge_id