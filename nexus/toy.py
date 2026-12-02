"""Tiny hand-made graph for unit tests. NOT real Bengaluru data.

Layout (south to north, all in zone z1, z2 or z3):

    p2 (bus B1) ---------> m2 (interchange) -- yellow --> m3 -- walk --> p3
    p1 -- walk --> m1 -- pink --> m2
    p1, p2, p3 are also joined by road (auto, bike_taxi, cab).
"""

from nexus.graph import ROAD_SUBMODES, Graph, Node

# (node_id, name, lat, lon, zone_id, kind, transfer_time_min)
_TOY_NODES = [
    ("p1", "Toy South", 12.900, 77.600, "z1", "place", 0.0),
    ("p2", "Toy West", 12.900, 77.590, "z1", "place", 0.0),
    ("m1", "Toy Metro South", 12.903, 77.600, "z1", "metro_station", 0.0),
    ("m2", "Toy Interchange", 12.930, 77.600, "z2", "metro_station", 4.0),
    ("m3", "Toy Metro North", 12.960, 77.600, "z3", "metro_station", 0.0),
    ("p3", "Toy North", 12.965, 77.600, "z3", "place", 0.0),
]

# road distance in km between each pair of places
_TOY_ROAD_KM = {
    ("p1", "p2"): 1.5,
    ("p1", "p3"): 9.0,
    ("p2", "p3"): 9.5,
}


def build_toy_graph() -> Graph:
    graph = Graph()
    for node_id, name, lat, lon, zone_id, kind, transfer in _TOY_NODES:
        graph.add_node(
            Node(
                node_id=node_id,
                name=name,
                lat=lat,
                lon=lon,
                zone_id=zone_id,
                kind=kind,
                transfer_time_min=transfer,
            )
        )

    graph.add_edge_pair("walk_p1_m1", "p1", "m1", "walk", 0.4)
    graph.add_edge_pair("walk_m3_p3", "m3", "p3", "walk", 0.7)

    graph.add_edge_pair(
        "metro_pink_m1_m2", "m1", "m2", "metro", 6.0,
        route_id="TOY_PINK", ride_min=8.0, headway_min=6.0,
    )
    graph.add_edge_pair(
        "metro_yellow_m2_m3", "m2", "m3", "metro", 4.0,
        route_id="TOY_YELLOW", ride_min=6.0, headway_min=5.0,
    )
    graph.add_edge_pair(
        "bus_b1_p2_m2", "p2", "m2", "bus", 5.0,
        route_id="TOY_B1", ride_min=15.0, headway_min=12.0,
    )

    for (a, b), km in _TOY_ROAD_KM.items():
        for sub in ROAD_SUBMODES:
            graph.add_edge_pair(f"road_{sub}_{a}_{b}", a, b, "road", km, submode=sub)

    return graph