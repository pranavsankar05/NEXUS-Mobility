"""South Bengaluru pilot corridor: data and graph builder (spec section 3). M2.

SOURCED (web, checked 3 December 2026):
  Pink line, opened 14 Nov 2026, six stations south to north: Kalena Agrahara, Hulimavu,
    IIMB, JP Nagar 4th Phase, Jayadeva Hospital, Tavarekere (also called SG Palya).
    Elevated stretch of about 7.5 km. Headway 8 min at peak, 10 min off-peak.
  Yellow line stations in the corridor, north to south: RV Road, Ragigudda, Jayadeva
    Hospital, BTM Layout, Central Silk Board, Bommanahalli. Weekday peak headway 5.5 min
    from 16 Nov 2026. The whole line is 19.15 km and takes about 35 minutes.
  Jayadeva Hospital is a vertical interchange inside the paid area.
  Metro fare slabs (BMRCL, in force since 9 Feb 2025, the 2026 rise is on hold):
    0-2 km 10, 2-4 km 20, 4-6 km 30, 6-8 km 40, 8-10 km 50, 10-15 km 60, 15-20 km 70,
    20-25 km 80, 25-30 km 90, above 30 km 90.

NOT VERIFIED (TODO-VERIFY, every one is a flagged assumption):
  COORDINATES      approximate (about 300 m), typed from memory. Check each on OpenStreetMap.
  JAYADEVA_TRANSFER_MIN  a guess. Walk the interchange once, or ask BMRCL.
  CIRCUITY         road and walk distance = straight line times 1.3.
  Slab distance    the metro fare slab uses distance along the line computed from the
                   approximate coordinates, so a pair near a slab edge may be off by one slab.
                   Boundary rule (a distance equal to a slab edge belongs to the lower slab)
                   is an assumption.
  Headways         weekday peak values. Off-peak and weekend values are not modelled yet.
  Metro speed      average of the whole Yellow line (19.15 km in 35 min), used for every hop.

Not modelled yet: bus routes (next step), Green line, real route geometry, and one joint
fare for a Pink to Yellow journey (make_plan prices each line as its own leg, so such a
trip is priced as two tickets).

Stations are nodes of kind "metro_station", landmarks are "place". Run
`python -m nexus.corridor` from the repo root to write data/network.json.
"""

from pathlib import Path
from typing import Dict, Tuple

from nexus.fares import MetroFareTable
from nexus.graph import ROAD_SUBMODES, Graph, Node, haversine_km

CIRCUITY = 1.3
WALK_MAX_KM = 1.0  # a place gets a walking link to every station within this straight-line km
METRO_AVG_KMPH = 19.15 / 35.0 * 60.0  # sourced: whole Yellow line in about 35 minutes
HEADWAY_MIN = {"PINK": 8.0, "YELLOW": 5.5}  # weekday peak, sourced
JAYADEVA_TRANSFER_MIN = 5.0  # ASSUMPTION
TRANSFER_MIN = {"m_jayadeva": JAYADEVA_TRANSFER_MIN}

# (node_id, name, lat, lon, zone_id). Coordinates are APPROXIMATE.
STATIONS = [
    ("m_kalena", "Kalena Agrahara", 12.8670, 77.6010, "z_south"),
    ("m_hulimavu", "Hulimavu", 12.8790, 77.6010, "z_south"),
    ("m_iimb", "IIMB (Bilekahalli)", 12.8935, 77.6010, "z_south"),
    ("m_jpnagar4", "JP Nagar 4th Phase", 12.9096, 77.5967, "z_jpnagar"),
    ("m_jayadeva", "Jayadeva Hospital", 12.9177, 77.5995, "z_jpnagar"),
    ("m_tavarekere", "Tavarekere (SG Palya)", 12.9385, 77.6018, "z_btm"),
    ("m_rvroad", "RV Road", 12.9211, 77.5806, "z_jayanagar"),
    ("m_ragigudda", "Ragigudda", 12.9186, 77.5905, "z_jpnagar"),
    ("m_btm", "BTM Layout", 12.9163, 77.6105, "z_btm"),
    ("m_silkboard", "Central Silk Board", 12.9172, 77.6228, "z_silk"),
    ("m_bommanahalli", "Bommanahalli", 12.9087, 77.6259, "z_silk"),
]

# Landmarks. Coordinates are APPROXIMATE. Chosen so some have a station within walking
# distance and some do not (Gottigere, Arekere, JP Nagar 6th Phase, HSR, Koramangala).
PLACES = [
    ("p_gottigere", "Gottigere", 12.8575, 77.5935, "z_south"),
    ("p_arekere", "Arekere", 12.8860, 77.6130, "z_south"),
    ("p_bilekahalli", "Bilekahalli", 12.8965, 77.6075, "z_south"),
    ("p_jp_nagar_6", "JP Nagar 6th Phase", 12.8975, 77.5850, "z_jpnagar"),
    ("p_jayanagar_4", "Jayanagar 4th Block", 12.9250, 77.5830, "z_jayanagar"),
    ("p_dairy_circle", "Dairy Circle", 12.9425, 77.6010, "z_btm"),
    ("p_madiwala", "Madiwala", 12.9226, 77.6174, "z_btm"),
    ("p_koramangala", "Koramangala", 12.9352, 77.6245, "z_silk"),
    ("p_hsr", "HSR Layout", 12.9116, 77.6389, "z_silk"),
]

LINES = {
    "PINK": ("m_kalena", "m_hulimavu", "m_iimb", "m_jpnagar4", "m_jayadeva", "m_tavarekere"),
    "YELLOW": ("m_rvroad", "m_ragigudda", "m_jayadeva", "m_btm", "m_silkboard", "m_bommanahalli"),
}

# (upper edge in km, fare in rupees). Above the last edge the fare is still 90.
METRO_SLABS = (
    (2.0, 10.0), (4.0, 20.0), (6.0, 30.0), (8.0, 40.0), (10.0, 50.0),
    (15.0, 60.0), (20.0, 70.0), (25.0, 80.0), (30.0, 90.0),
)


def _coords() -> Dict[str, Tuple[float, float]]:
    return {row[0]: (row[2], row[3]) for row in STATIONS + PLACES}


def metro_fare_for_km(km: float) -> float:
    if km < 0:
        raise ValueError("km must be >= 0")
    for upper, rupees in METRO_SLABS:
        if km <= upper:
            return rupees
    return 90.0


def build_corridor_graph() -> Graph:
    graph = Graph()
    for node_id, name, lat, lon, zone in STATIONS:
        graph.add_node(
            Node(
                node_id=node_id, name=name, lat=lat, lon=lon, zone_id=zone,
                kind="metro_station", transfer_time_min=TRANSFER_MIN.get(node_id, 0.0),
            )
        )
    for node_id, name, lat, lon, zone in PLACES:
        graph.add_node(Node(node_id=node_id, name=name, lat=lat, lon=lon, zone_id=zone, kind="place"))

    coords = _coords()

    def km(a: str, b: str) -> float:
        return haversine_km(*coords[a], *coords[b])

    for line, ids in LINES.items():
        for a, b in zip(ids, ids[1:]):
            dist = km(a, b)  # track length is never below the straight line
            graph.add_edge_pair(
                f"metro_{line.lower()}_{a}_{b}", a, b, "metro", dist,
                route_id=line, ride_min=dist / METRO_AVG_KMPH * 60.0, headway_min=HEADWAY_MIN[line],
            )
    for place_id, *_ in PLACES:
        for station_id, *_ in STATIONS:
            straight = km(place_id, station_id)
            if straight <= WALK_MAX_KM:
                graph.add_edge_pair(
                    f"walk_{place_id}_{station_id}", place_id, station_id, "walk", straight * CIRCUITY
                )
    ids = [row[0] for row in STATIONS + PLACES]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            dist = km(a, b) * CIRCUITY
            for sub in ROAD_SUBMODES:
                graph.add_edge_pair(f"road_{sub}_{a}_{b}", a, b, "road", dist, submode=sub)
    return graph


def build_metro_fares() -> MetroFareTable:
    """Station-pair fares for every pair on the same line (a pair is the same both ways)."""
    coords = _coords()
    pairs: Dict[Tuple[str, str], float] = {}
    for ids in LINES.values():
        along = [0.0]
        for a, b in zip(ids, ids[1:]):
            along.append(along[-1] + haversine_km(*coords[a], *coords[b]))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs[(ids[i], ids[j])] = metro_fare_for_km(along[j] - along[i])
    return MetroFareTable(pairs)


def main() -> None:
    path = Path(__file__).resolve().parent.parent / "data" / "network.json"
    graph = build_corridor_graph()
    graph.save_json(path)
    print(f"Wrote {path.name}: {len(graph.nodes())} nodes, {len(graph.edges())} edges")


if __name__ == "__main__":
    main()