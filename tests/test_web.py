from fastapi.testclient import TestClient

from api.app import TOY_METRO_FARES, create_app
from nexus.toy import build_toy_graph

client = TestClient(create_app(build_toy_graph(), metro_fares=TOY_METRO_FARES))
BODY = {"origin": "p1", "destination": "p3"}


def test_options_lists_presets_weather_and_modes():
    data = client.get("/options").json()
    assert "balanced" in data["presets"] and "cheapest" in data["presets"]
    assert "clear" in data["weather"]
    assert set(data["modes"]) == {"bus", "metro", "auto", "bike_taxi", "cab"}


def test_every_offered_preset_and_weather_is_accepted_by_plan():
    options = client.get("/options").json()
    for preset in options["presets"]:
        assert client.post("/plan", json={**BODY, "preset": preset}).status_code == 200, preset
    for weather in options["weather"]:
        assert client.post("/plan", json={**BODY, "weather": weather}).status_code == 200, weather


def test_index_page_is_served_and_uses_the_api():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    page = response.text
    assert "NEXUS-Mobility" in page
    assert "leaflet" in page.lower()
    for endpoint in ("/options", "/places", "/plan", "/geometry"):
        assert endpoint in page
    assert "/geometry" in page and "/static/leaflet.css" in page
    assert 'id="arrive_by"' in page and "Simulated (" in page
    assert "tile.openstreetmap.org" not in page
    assert client.get("/static/leaflet.js").status_code == 200
