"""Graph model for NEXUS-Mobility.

Pure Python, no Mesa. Nodes are places, metro stations or bus stops.
Edges are directed. Each edge has a stable edge_id so that road closures
and logs can refer to it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODES = ("walk", "bus", "metro", "road")
TRANSIT_MODES = ("bus", "metro")
ROAD_SUBMODES = ("auto", "bike_taxi", "cab")
NODE_KINDS = ("place", "metro_station", "bus_stop")
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two latitude/longitude points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, a)))


@dataclass(frozen=True)
class Node:
    node_id: str
    name: str
    lat: float
    lon: float
    zone_id: str
    kind: str = "place"
    transfer_time_min: float = 0.0  # minutes needed to change line here

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must not be empty")
        if not self.zone_id:
            raise ValueError(f"node {self.node_id}: zone_id must not be empty")
        if self.kind not in NODE_KINDS:
            raise ValueError(f"node {self.node_id}: unknown kind {self.kind!r}")
        if not (-90.0 <= self.lat <= 90.0 and -180.0 <= self.lon <= 180.0):
            raise ValueError(f"node {self.node_id}: lat/lon out of range")
        if self.transfer_time_min < 0:
            raise ValueError(f"node {self.node_id}: transfer_time_min must be >= 0")


@dataclass(frozen=True)
class Edge:
    edge_id: str
    src: str
    dst: str
    mode: str  # walk, bus, metro, road
    dist_km: float
    submode: str = ""  # road only: auto, bike_taxi, cab
    route_id: str = ""  # bus and metro only
    ride_min: Optional[float] = None  # scheduled in-vehicle minutes, bus and metro only
    headway_min: Optional[float] = None  # minutes between vehicles, bus and metro only

    def __post_init__(self) -> None:
        if not self.edge_id:
            raise ValueError("edge_id must not be empty")
        if self.mode not in MODES:
            raise ValueError(f"edge {self.edge_id}: unknown mode {self.mode!r}")
        if self.dist_km < 0:
            raise ValueError(f"edge {self.edge_id}: dist_km must be >= 0")
        if self.mode == "road":
            if self.submode not in ROAD_SUBMODES:
                raise ValueError(
                    f"edge {self.edge_id}: road edge needs submode in {ROAD_SUBMODES}"
                )
        elif self.submode:
            raise ValueError(f"edge {self.edge_id}: only road edges have a submode")
        if self.mode in TRANSIT_MODES:
            if not self.route_id:
                raise ValueError(f"edge {self.edge_id}: transit edge needs route_id")
            if self.ride_min is None or self.ride_min < 0:
                raise ValueError(f"edge {self.edge_id}: transit edge needs ride_min >= 0")
            if self.headway_min is None or self.headway_min <= 0:
                raise ValueError(f"edge {self.edge_id}: transit edge needs headway_min > 0")
        else:
            if self.route_id or self.ride_min is not None or self.headway_min is not None:
                raise ValueError(
                    f"edge {self.edge_id}: route_id, ride_min and headway_min are transit only"
                )


class Graph:
    """Directed multigraph of nodes and edges with stable string ids."""

    def __init__(self) -> None:
        self._nodes: Dict[str, Node] = {}
        self._edges: Dict[str, Edge] = {}
        self._out: Dict[str, List[str]] = {}  # node_id -> outgoing edge_ids

    # building ---------------------------------------------------------
    def add_node(self, node: Node) -> None:
        if node.node_id in self._nodes:
            raise ValueError(f"duplicate node_id {node.node_id!r}")
        self._nodes[node.node_id] = node
        self._out[node.node_id] = []

    def _check_edge(self, edge: Edge) -> None:
        if edge.edge_id in self._edges:
            raise ValueError(f"duplicate edge_id {edge.edge_id!r}")
        for end in (edge.src, edge.dst):
            if end not in self._nodes:
                raise ValueError(f"edge {edge.edge_id}: unknown node {end!r}")

    def _insert_edge(self, edge: Edge) -> None:
        self._edges[edge.edge_id] = edge
        self._out[edge.src].append(edge.edge_id)

    def add_edge(self, edge: Edge) -> None:
        self._check_edge(edge)
        self._insert_edge(edge)

    def add_edge_pair(
        self, base_id: str, a: str, b: str, mode: str, dist_km: float, **fields
    ) -> Tuple[Edge, Edge]:
        """Add a->b with id base_id_ab and b->a with id base_id_ba.

        Both edges are validated before either is inserted.
        """
        forward = Edge(
            edge_id=f"{base_id}_ab", src=a, dst=b, mode=mode, dist_km=dist_km, **fields
        )
        backward = Edge(
            edge_id=f"{base_id}_ba", src=b, dst=a, mode=mode, dist_km=dist_km, **fields
        )
        self._check_edge(forward)
        self._check_edge(backward)
        self._insert_edge(forward)
        self._insert_edge(backward)
        return forward, backward

    # lookup -----------------------------------------------------------
    def node(self, node_id: str) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise KeyError(f"unknown node {node_id!r}") from None

    def edge(self, edge_id: str) -> Edge:
        try:
            return self._edges[edge_id]
        except KeyError:
            raise KeyError(f"unknown edge {edge_id!r}") from None

    def nodes(self) -> List[Node]:
        return list(self._nodes.values())

    def edges(self) -> List[Edge]:
        return list(self._edges.values())

    def out_edges(self, node_id: str) -> List[Edge]:
        if node_id not in self._out:
            raise KeyError(f"unknown node {node_id!r}")
        return [self._edges[eid] for eid in self._out[node_id]]

    def zone_nodes(self, zone_id: str) -> List[Node]:
        return [n for n in self._nodes.values() if n.zone_id == zone_id]

    def straight_km(self, a_id: str, b_id: str) -> float:
        """Straight-line distance in km between two nodes (A* heuristic)."""
        a = self.node(a_id)
        b = self.node(b_id)
        return haversine_km(a.lat, a.lon, b.lat, b.lon)

    # json -------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "nodes": [asdict(n) for n in self._nodes.values()],
            "edges": [asdict(e) for e in self._edges.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Graph":
        graph = cls()
        for item in data["nodes"]:
            graph.add_node(Node(**item))
        for item in data["edges"]:
            graph.add_edge(Edge(**item))
        return graph

    def save_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path) -> "Graph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))