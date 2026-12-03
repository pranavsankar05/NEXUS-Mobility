"""Read the stored OpenStreetMap-derived route shapes used by the local map."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from nexus.graph import Edge, Graph

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEOMETRY_PATH = ROOT / "data" / "geometry" / "route_geometries.json"
Coordinate = Tuple[float, float]  # latitude, longitude
RouteGeometries = Dict[Tuple[str, str], List[Coordinate]]


def load_route_geometries(path=None) -> RouteGeometries:
    """Load saved route shapes in both directions; no network access is performed."""
    source = Path(path) if path else DEFAULT_GEOMETRY_PATH
    if not source.is_file():
        return {}
    payload = json.loads(source.read_text(encoding="utf-8"))
    result: RouteGeometries = {}
    for segment in payload.get("segments", []):
        a, b = segment["from"], segment["to"]
        coordinates = [tuple(map(float, point)) for point in segment["coordinates"]]
        if a == b or len(coordinates) < 2:
            raise ValueError(f"invalid stored route segment {a!r} to {b!r}")
        result[(a, b)] = coordinates
        result[(b, a)] = list(reversed(coordinates))
    return result


def edge_coordinates(
    graph: Graph, edge: Edge, geometries: RouteGeometries
) -> List[Coordinate]:
    """Return a stored shape for an edge, with exact graph coordinates at its ends."""
    src = graph.node(edge.src)
    dst = graph.node(edge.dst)
    # OSRM shapes are for road and bus legs. Walking links and metro tracks use
    # straight station/place connectors rather than an unrelated road route.
    shape = geometries.get((edge.src, edge.dst)) if edge.mode in ("road", "bus") else None
    if shape is None:
        return [(src.lat, src.lon), (dst.lat, dst.lon)]
    return [(src.lat, src.lon), *shape[1:-1], (dst.lat, dst.lon)]


def base_map_lines(geometries: RouteGeometries) -> List[List[Coordinate]]:
    """Unique stored road lines for the offline background layer."""
    return [geometries[pair] for pair in sorted(geometries) if pair[0] < pair[1]]
