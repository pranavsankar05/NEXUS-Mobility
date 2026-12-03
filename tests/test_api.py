import pytest
from fastapi.testclient import TestClient

from api.app import BANNER, TOY_METRO_FARES, app, create_app
from nexus.corridor import PLACES
from nexus.csp import PlanningContext, Request
from nexus.model import NexusModel
from nexus.planner import load_ruleset, load_weights, plan_journey
from nexus.rules import Situation
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

toy_graph = build_toy_graph()
client = TestClient(create_app(toy_graph, metro_fares=TOY_METRO_FARES))
corridor_client = TestClient(app)
BODY = {"origin": "p1", "destination": "p3"}


def edge_ids(plan_data):
    return [edge for leg in plan_data["legs"] for edge in leg["edge_ids"]]


def test_places_lists_only_places():
    data = client.get("/places").json()
    assert {p["id"] for p in data["places"]} == {"p1", "p2", "p3"}
    first = data["places"][0]
    assert set(first) == {"id", "name", "lat", "lon", "zone", }


def test_default_app_uses_the_south_bengaluru_corridor():
    data = corridor_client.get("/places").json()
    assert {place["id"] for place in data["places"]} == {row[0] for row in PLACES}
    response = corridor_client.post(
        "/plan", json={"origin": "p_gottigere", "destination": "p_madiwala"}
    )
    assert response.status_code == 200
    assert response.json()["plans"]
    geometry = corridor_client.get("/geometry").json()
    assert geometry["lines"]
    assert geometry["transit"]["metro"] and geometry["transit"]["bus"]


def test_plan_returns_ranked_plans_with_legs_and_path():
    response = client.post("/plan", json=BODY)
    assert response.status_code == 200
    data = response.json()
    assert data["banner"] == BANNER
    assert data["preset"] == "balanced"
    assert 1 <= len(data["plans"]) <= 3
    assert [p["rank"] for p in data["plans"]] == list(range(1, len(data["plans"]) + 1))
    assert data["message_count"] > 0 and data["sub_cfps"] > 0
    for plan in data["plans"]:
        legs = plan["legs"]
        assert legs[0]["from"]["id"] == "p1" and legs[-1]["to"]["id"] == "p3"
        for before, after in zip(legs, legs[1:]):
            assert before["to"]["id"] == after["from"]["id"]
        assert len(plan["path"]) == 1 + sum(len(leg["edge_ids"]) for leg in legs)
        assert plan["path"][0] == [12.900, 77.600]  # Toy South
        assert plan["path"][-1] == [12.965, 77.600]  # Toy North
        assert plan["explanation"].startswith(f"Option {plan['rank']}: ")
        assert plan["fare"]["low"] <= plan["fare"]["high"]
        assert plan["total_minutes"] == pytest.approx(sum(l["minutes"] for l in legs))
        assert plan["reliability"]["simulated"]
        assert plan["reliability"]["sample_count"] == 100
        assert plan["reliability"]["on_time_probability"] is None


def test_arrive_by_adds_on_time_and_leave_by_estimates():
    data = client.post("/plan", json={**BODY, "arrive_by_min": 850.0}).json()
    reliability = data["plans"][0]["reliability"]

    assert reliability["on_time_probability"] is not None
    assert reliability["leave_by_min"] is not None
    assert reliability["confidence_level"] == 0.90
    assert data["reliability_estimates"]


def test_api_matches_calling_the_planner_directly():
    model = NexusModel(PlanningContext(toy_graph, TimeModel(), TOY_METRO_FARES), seed=0)
    direct = plan_journey(
        model, Request("p1", "p3", 720.0), Situation(), load_ruleset(), load_weights()
    )
    expected = [list(plan.edge_ids()) for plan in direct.top_plans]
    got = [edge_ids(plan) for plan in client.post("/plan", json=BODY).json()["plans"]]
    assert got == expected


def test_same_request_gives_same_response():
    first = client.post("/plan", json=BODY).json()
    second = client.post("/plan", json=BODY).json()
    assert first == second


def test_preset_and_top_n_are_used():
    data = client.post("/plan", json={**BODY, "preset": "cheapest", "top_n": 1}).json()
    assert data["preset"] == "cheapest"
    assert len(data["plans"]) == 1


def test_infeasible_request_returns_hints():
    body = {**BODY, "max_budget": 0.0, "walk_limit_min": 0.0}
    response = client.post("/plan", json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["plans"] == []
    assert [h["constraint"] for h in data["what_would_change_this"]] == ["budget"]
    assert data["what_would_change_this"][0]["note"].startswith("What would change this: ")


def test_budget_limit_is_respected():
    data = client.post("/plan", json={**BODY, "max_budget": 60.0}).json()
    assert data["plans"]
    assert all(plan["fare"]["high"] <= 60.0 for plan in data["plans"])


def test_unknown_or_non_place_origin_is_404():
    assert client.post("/plan", json={"origin": "nope", "destination": "p3"}).status_code == 404
    assert client.post("/plan", json={"origin": "p1", "destination": "m3"}).status_code == 404


@pytest.mark.parametrize(
    "extra",
    [
        {"preset": "fastest-ish"},
        {"weather": "snow"},
        {"max_budget": -1},
        {"traffic_level": 1.5},
        {"avoided_modes": ["walk"]},
        {"top_n": 0},
        {"depart_min": -5},
        {"arrive_by_min": -5},
    ],
)
def test_bad_values_are_422(extra):
    assert client.post("/plan", json={**BODY, **extra}).status_code == 422


def test_traffic_one_is_accepted():
    assert client.post("/plan", json={**BODY, "traffic_level": 1.0}).status_code == 200


def test_missing_fields_are_422():
    assert client.post("/plan", json={"origin": "p1"}).status_code == 422
