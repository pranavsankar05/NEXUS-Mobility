"""Fetch and cache corridor road shapes from the public OSRM demo service.

Run once from the repository root. The demo service is limited to one request per
second; interrupted runs resume from data/geometry/.route_geometries.progress.json.
"""

import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nexus.corridor import build_corridor_graph

OUTPUT = ROOT / "data" / "geometry" / "route_geometries.json"
PROGRESS = ROOT / "data" / "geometry" / ".route_geometries.progress.json"
BASE_URL = "https://router.project-osrm.org/route/v1/driving"
USER_AGENT = "NEXUS-Mobility educational pilot route geometry snapshot"
MIN_REQUEST_INTERVAL_SEC = 1.05


def _save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def fetch_pair(a, b):
    coordinate_path = f"{a.lon},{a.lat};{b.lon},{b.lat}"
    url = f"{BASE_URL}/{coordinate_path}?overview=simplified&geometries=geojson"
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
            if payload.get("code") != "Ok" or not payload.get("routes"):
                raise RuntimeError(f"OSRM returned no route for {a.node_id} to {b.node_id}")
            coordinates = payload["routes"][0]["geometry"]["coordinates"]
            if len(coordinates) < 2:
                raise RuntimeError(
                    f"OSRM returned incomplete geometry for {a.node_id} to {b.node_id}"
                )
            return [[float(lat), float(lon)] for lon, lat in coordinates]
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == 3:
                raise RuntimeError(
                    f"OSRM request failed for {a.node_id} to {b.node_id}: {error}"
                ) from error
            time.sleep(2 ** attempt)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    graph = build_corridor_graph()
    pairs = []
    seen = set()
    for edge in graph.edges():
        if edge.mode != "road" or not edge.edge_id.endswith("_ab"):
            continue
        pair = (edge.src, edge.dst)
        if pair not in seen:
            seen.add(pair)
            pairs.append((graph.node(edge.src), graph.node(edge.dst)))

    progress = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    last_request_at = 0.0
    for index, (a, b) in enumerate(pairs, start=1):
        key = f"{a.node_id}|{b.node_id}"
        if key in progress:
            continue
        delay = MIN_REQUEST_INTERVAL_SEC - (time.monotonic() - last_request_at)
        if last_request_at and delay > 0:
            time.sleep(delay)
        progress[key] = fetch_pair(a, b)
        last_request_at = time.monotonic()
        _save(PROGRESS, progress)
        if index % 10 == 0 or index == len(pairs):
            print(f"Fetched {index}/{len(pairs)} route pairs", flush=True)

    segments = []
    for (a_id, b_id), coordinates in (
        (key.split("|", 1), value) for key, value in progress.items()
    ):
        segments.append({"from": a_id, "to": b_id, "coordinates": coordinates})
    payload = {
        "source": "OpenStreetMap data routed with OSRM",
        "service": BASE_URL,
        "retrieved_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "coordinate_order": "latitude, longitude",
        "note": (
            "Driving geometry, simplified by OSRM; reversed for opposite-direction graph edges."
        ),
        "segments": segments,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    PROGRESS.unlink(missing_ok=True)
    print(f"Wrote {len(segments)} route shapes to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
