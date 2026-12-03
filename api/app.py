"""FastAPI backend for NEXUS-Mobility (spec section 4). M4.

Endpoints in this step: GET / (the page), GET /options, GET /places and POST /plan.
/weather and /simulate/* come later.
The default app uses the South Bengaluru corridor. Tests and other callers can pass a
different graph to create_app(). Every /plan call builds a fresh Mesa model with the
request seed, so the same request and seed give the same answer.

The API uses stored road and bus route geometry, with straight connectors for walking
and metro station hops.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nexus.corridor import build_corridor_graph, build_metro_fares
from nexus.csp import VEHICLE_MODES, Leg, Plan, PlanningContext, Request, make_plan
from nexus.fares import Fare, MetroFareTable
from nexus.geometry import base_map_lines, edge_coordinates, load_route_geometries
from nexus.graph import Graph
from nexus.model import NexusModel
from nexus.model_config import load_model_settings
from nexus.planner import format_fare, load_ruleset, load_weights, plan_journey
from nexus.reliability import estimate_reliability
from nexus.rules import PRESETS, WEATHER, Situation
from nexus.search import TimeModel
from nexus.simulation import JourneySimulation

BANNER = (
    "Fares for app-based services are estimated. Traffic and delays are simulated. "
    "Bus data is hand-built for the pilot corridor."
)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
# Toy fares for explicitly supplied toy graphs in tests.
TOY_METRO_FARES = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})


class PlanBody(BaseModel):
    origin: str
    destination: str
    depart_min: float = Field(720.0, ge=0)  # minutes after midnight, 720 = 12:00
    arrive_by_min: Optional[float] = Field(None, ge=0)  # absolute minutes on the service-day timeline
    preset: str = "balanced"
    weather: str = "clear"
    traffic_level: float = Field(0.0, ge=0, le=1)
    crowding_level: float = Field(0.0, ge=0, le=1)
    dislikes_crowding: bool = False
    max_budget: Optional[float] = Field(None, ge=0)
    max_time_min: Optional[float] = Field(None, ge=0)
    max_transfers: Optional[int] = Field(None, ge=0)
    walk_limit_min: Optional[float] = Field(None, ge=0)
    max_transfer_min: Optional[float] = Field(None, ge=0)
    avoided_modes: List[str] = []
    seed: int = 0
    top_n: int = Field(3, ge=1, le=5)


class SimulationStartBody(BaseModel):
    origin: str
    destination: str
    edge_ids: List[str]
    depart_min: float = Field(720.0, ge=0)
    seed: int = 0
    traffic_level: float = Field(0.0, ge=0, le=1)
    weather: str = "clear"


class SimulationStepBody(BaseModel):
    minutes: float = Field(1.0, gt=0, le=60)


class SimulationEventBody(BaseModel):
    cause: str
    target: Optional[str] = None
    delay_min: float = Field(0.0, ge=0)
    value: Optional[float] = Field(None, ge=0)


# ---- JSON helpers -----------------------------------------------------


def fare_json(fare: Fare) -> Dict[str, Any]:
    return {
        "low": fare.low,
        "high": fare.high,
        "estimated": fare.estimated,
        "text": format_fare(fare),
    }


def place_json(graph: Graph, node_id: str) -> Dict[str, Any]:
    node = graph.node(node_id)
    return {"id": node.node_id, "name": node.name, "lat": node.lat, "lon": node.lon}


def leg_json(graph: Graph, leg: Leg, geometries) -> Dict[str, Any]:
    path = [[graph.node(leg.start_node).lat, graph.node(leg.start_node).lon]]
    for edge in leg.edges:
        path.extend(edge_coordinates(graph, edge, geometries)[1:])
    return {
        "mode": leg.mode,
        "route_id": leg.route_id,
        "from": place_json(graph, leg.start_node),
        "to": place_json(graph, leg.end_node),
        "minutes": leg.minutes,
        "boarding_min": leg.boarding_min,
        "dist_km": leg.dist_km,
        "fare": fare_json(leg.fare),
        "edge_ids": [edge.edge_id for edge in leg.edges],
        "path": path,
    }


def plan_json(graph: Graph, plan: Plan, geometries) -> Dict[str, Any]:
    origin = graph.node(plan.origin)
    path = [[origin.lat, origin.lon]]
    for leg in plan.legs:
        path.extend(leg_json(graph, leg, geometries)["path"][1:])
    return {
        "origin": plan.origin,
        "destination": plan.destination,
        "total_minutes": plan.total_minutes,
        "fare": fare_json(plan.fare),
        "transfers": plan.transfers,
        "walk_minutes": plan.walk_minutes,
        "modes": list(plan.modes),
        "legs": [leg_json(graph, leg, geometries) for leg in plan.legs],
        "path": path,
    }


# ---- app --------------------------------------------------------------


def create_app(
    graph: Optional[Graph] = None,
    time_model: Optional[TimeModel] = None,
    metro_fares: Optional[MetroFareTable] = None,
) -> FastAPI:
    model_settings = load_model_settings()
    default_corridor = graph is None
    graph = graph if graph is not None else build_corridor_graph()
    time_model = time_model if time_model is not None else model_settings.time_model
    if metro_fares is None:
        metro_fares = build_metro_fares() if default_corridor else TOY_METRO_FARES
    ruleset = load_ruleset()
    weights = load_weights()
    places = [node.node_id for node in graph.nodes() if node.kind == "place"]
    geometries = load_route_geometries() if default_corridor else {}

    app = FastAPI(title="NEXUS-Mobility")
    app.mount("/static", StaticFiles(directory=WEB_DIR / "vendor"), name="static")
    simulations: Dict[str, JourneySimulation] = {}

    @app.get("/")
    def get_index() -> FileResponse:
        page = WEB_DIR / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="web/index.html is missing")
        return FileResponse(page)

    @app.get("/options")
    def get_options() -> Dict[str, Any]:
        return {
            "presets": list(PRESETS),
            "weather": list(WEATHER),
            "modes": list(VEHICLE_MODES),
        }

    @app.get("/places")
    def get_places() -> Dict[str, Any]:
        out = []
        for node_id in places:
            node = graph.node(node_id)
            out.append({**place_json(graph, node_id), "zone": node.zone_id})
        return {"places": out}

    @app.get("/geometry")
    def get_geometry() -> Dict[str, Any]:
        transit = {"bus": [], "metro": []}
        for edge in graph.edges():
            if edge.mode in transit and edge.edge_id.endswith("_ab"):
                transit[edge.mode].append(edge_coordinates(graph, edge, geometries))
        return {"lines": base_map_lines(geometries), "transit": transit}

    @app.post("/plan")
    def post_plan(body: PlanBody) -> Dict[str, Any]:
        for node_id in (body.origin, body.destination):
            if node_id not in places:
                raise HTTPException(status_code=404, detail=f"unknown place {node_id!r}")
        try:
            ctx = PlanningContext(
                graph,
                replace(time_model, traffic_level=body.traffic_level),
                metro_fares,
                surge=model_settings.planning_surge,
                service_unavailability_probability=(
                    model_settings.service_unavailability_probability if default_corridor else 0.0
                ),
                service_decline_probability=(
                    model_settings.service_decline_probability if default_corridor else 0.0
                ),
            )
            request = Request(
                origin=body.origin,
                destination=body.destination,
                depart_min=body.depart_min,
                arrive_by_min=body.arrive_by_min,
                max_budget=body.max_budget,
                max_time_min=body.max_time_min,
                max_transfers=body.max_transfers,
                walk_limit_min=body.walk_limit_min,
                max_transfer_min=body.max_transfer_min,
                avoided_modes=frozenset(body.avoided_modes),
            )
            situation = Situation(
                weather=body.weather,
                traffic_level=body.traffic_level,
                crowding_level=body.crowding_level,
                dislikes_crowding=body.dislikes_crowding,
                priority=body.preset,
                max_time_min=body.max_time_min,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))

        model = NexusModel(ctx, seed=body.seed)
        result = plan_journey(model, request, situation, ruleset, weights, top_n=body.top_n)

        reliability_plans = {
            scored.plan.edge_ids(): scored.plan
            for scored in result.ranking.scored[:model_settings.reliability_top_k]
        }
        for scored in result.ranking.top:
            reliability_plans.setdefault(scored.plan.edge_ids(), scored.plan)
        reliability_by_edges = {
            edge_ids: estimate_reliability(
                plan,
                graph,
                model.random_streams,
                rollouts=model_settings.rollouts_per_plan,
                arrive_by_min=request.arrive_by_min,
                confidence=model_settings.on_time_confidence,
                time_noise_sigma=model_settings.execution_noise_sigma,
            )
            for edge_ids, plan in reliability_plans.items()
        }

        plans = []
        for position, (scored, explanation, fallbacks) in enumerate(
            zip(result.ranking.top, result.explanations, result.fallbacks), start=1
        ):
            plans.append(
                {
                    "rank": position,
                    **plan_json(graph, scored.plan, geometries),
                    "score": scored.score,
                    "main_mode": scored.main_mode,
                    "explanation": explanation.text,
                    "rules_fired": {
                        rule_id: count
                        for rule_id, count in scored.evaluation.fired.items()
                        if count > 0
                    },
                    "flags": list(scored.evaluation.emitted),
                    "reliability": reliability_by_edges[
                        scored.plan.edge_ids()
                    ].to_dict(),
                    "fallbacks": [
                        {
                            "transfer": fallback.transfer,
                            "at": place_json(graph, fallback.node_id),
                            "after_edge_count": fallback.after_edge_count,
                            "plan": plan_json(graph, fallback.plan, geometries),
                        }
                        for fallback in fallbacks
                    ],
                }
            )
        suggestions = [
            {
                "plan": plan_json(graph, suggestion.scored.plan, geometries),
                "not_recommended": suggestion.not_recommended,
                "reasons": list(suggestion.reasons),
                "note": note,
            }
            for suggestion, note in zip(result.ranking.suggestions, result.suggestion_notes)
        ]
        hints = [
            {
                "constraint": hint.constraint,
                "needed": hint.needed,
                "plan": plan_json(graph, hint.plan, geometries),
                "note": note,
            }
            for hint, note in zip(result.relaxations, result.relaxation_notes)
        ]
        return {
            "preset": result.ranking.preset,
            "banner": BANNER,
            "plans": plans,
            "reliability_estimates": [
                {"edge_ids": list(edge_ids), **estimate.to_dict()}
                for edge_ids, estimate in reliability_by_edges.items()
            ],
            "suggestions": suggestions,
            "what_would_change_this": hints,
            "message_count": result.message_count,
            "sub_cfps": result.candidates.sub_cfps,
            "considered": result.candidates.considered,
            "rejected": result.candidates.rejected,
        }

    @app.post("/simulate/start")
    def start_simulation(body: SimulationStartBody) -> Dict[str, Any]:
        if body.origin not in places or body.destination not in places:
            raise HTTPException(status_code=404, detail="unknown origin or destination")
        if body.weather not in WEATHER:
            raise HTTPException(status_code=422, detail=f"weather must be one of {WEATHER}")
        try:
            ctx = PlanningContext(
                graph,
                replace(time_model, traffic_level=body.traffic_level),
                metro_fares,
                surge=model_settings.planning_surge,
            )
            edges = [graph.edge(edge_id) for edge_id in body.edge_ids]
            plan = make_plan(ctx, body.origin, body.depart_min, edges)
            if plan.destination != body.destination:
                raise ValueError("edge_ids do not end at the requested destination")
        except (KeyError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error))

        simulation_id = uuid4().hex
        simulation = JourneySimulation(
            simulation_id,
            plan,
            graph,
            body.seed,
            time_noise_sigma=model_settings.execution_noise_sigma,
            weather=body.weather,
        )
        simulations[simulation_id] = simulation
        if len(simulations) > 100:
            oldest = next(iter(simulations))
            if oldest != simulation_id:
                del simulations[oldest]
        return simulation.to_dict()

    @app.get("/simulate/{simulation_id}")
    def get_simulation(simulation_id: str) -> Dict[str, Any]:
        simulation = simulations.get(simulation_id)
        if simulation is None:
            raise HTTPException(status_code=404, detail="unknown simulation_id")
        return simulation.to_dict()

    @app.post("/simulate/{simulation_id}/step")
    def step_simulation(
        simulation_id: str, body: SimulationStepBody
    ) -> Dict[str, Any]:
        simulation = simulations.get(simulation_id)
        if simulation is None:
            raise HTTPException(status_code=404, detail="unknown simulation_id")
        simulation.advance(body.minutes)
        return simulation.to_dict()

    @app.post("/simulate/{simulation_id}/event")
    def inject_simulation_event(
        simulation_id: str, body: SimulationEventBody
    ) -> Dict[str, Any]:
        simulation = simulations.get(simulation_id)
        if simulation is None:
            raise HTTPException(status_code=404, detail="unknown simulation_id")
        try:
            simulation.inject(
                body.cause,
                target=body.target,
                delay_min=body.delay_min,
                value=body.value,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))
        return simulation.to_dict()

    return app


app = create_app()
