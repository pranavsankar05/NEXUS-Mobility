import json

from nexus.geometry import base_map_lines, edge_coordinates, load_route_geometries
from nexus.graph import Edge, Graph, Node


def test_saved_route_geometry_loads_both_directions_and_keeps_node_endpoints(tmp_path):
    source = tmp_path / "geometry.json"
    source.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "from": "a",
                        "to": "b",
                        "coordinates": [[1.0, 2.0], [1.2, 2.2], [1.4, 2.4]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    geometries = load_route_geometries(source)
    graph = Graph()
    graph.add_node(Node("a", "A", 1.01, 2.01, "z"))
    graph.add_node(Node("b", "B", 1.39, 2.39, "z"))
    edge = Edge("road_ab", "a", "b", "road", 1.0, submode="auto")

    assert edge_coordinates(graph, edge, geometries) == [
        (1.01, 2.01), (1.2, 2.2), (1.39, 2.39)
    ]
    assert geometries[("b", "a")] == list(reversed(geometries[("a", "b")]))
    assert len(base_map_lines(geometries)) == 1


def test_missing_route_geometry_falls_back_to_straight_endpoints(tmp_path):
    source = tmp_path / "missing.json"
    graph = Graph()
    graph.add_node(Node("a", "A", 1.0, 2.0, "z"))
    graph.add_node(Node("b", "B", 1.1, 2.1, "z"))
    edge = Edge("road_ab", "a", "b", "road", 1.0, submode="auto")

    assert load_route_geometries(source) == {}
    assert edge_coordinates(graph, edge, {}) == [(1.0, 2.0), (1.1, 2.1)]


def test_metro_and_walk_edges_do_not_reuse_road_geometry():
    graph = Graph()
    graph.add_node(Node("a", "A", 1.0, 2.0, "z", kind="metro_station"))
    graph.add_node(Node("b", "B", 1.1, 2.1, "z", kind="metro_station"))
    road_shape = {("a", "b"): [(1.0, 2.0), (1.05, 2.3), (1.1, 2.1)]}
    metro = Edge(
        "metro_ab", "a", "b", "metro", 1.0, route_id="PINK", ride_min=1, headway_min=8
    )
    walk = Edge("walk_ab", "a", "b", "walk", 1.0)

    assert edge_coordinates(graph, metro, road_shape) == [(1.0, 2.0), (1.1, 2.1)]
    assert edge_coordinates(graph, walk, road_shape) == [(1.0, 2.0), (1.1, 2.1)]
