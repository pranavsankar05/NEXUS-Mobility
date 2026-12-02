"""Hub selection for NEXUS-Mobility (spec section 5). Pure Python, no Mesa.

A hub is a metro station or a bus stop. The Commuter sends hub sub-CFPs only to the
nearest hubs at each end of the trip, so the number of messages stays bounded.
"Nearest" means straight-line distance, with ties broken by node id.
"""

from typing import Iterable, List

from nexus.graph import Graph

HUB_KINDS = ("metro_station", "bus_stop")
DEFAULT_HUBS_PER_END = 3


def hubs_near(
    graph: Graph,
    node_id: str,
    k: int = DEFAULT_HUBS_PER_END,
    exclude: Iterable[str] = (),
) -> List[str]:
    """Ids of the k hubs nearest to node_id, nearest first. node_id itself and
    every id in exclude are never returned."""
    if k < 0:
        raise ValueError("k must be >= 0")
    graph.node(node_id)  # unknown node raises KeyError
    skip = set(exclude) | {node_id}
    hubs = [n.node_id for n in graph.nodes() if n.kind in HUB_KINDS and n.node_id not in skip]
    hubs.sort(key=lambda hub: (graph.straight_km(node_id, hub), hub))
    return hubs[:k]