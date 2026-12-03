import pytest

from nexus.csp import PlanningContext, Request
from nexus.fares import Fare, MetroFareTable
from nexus.model import NexusModel
from nexus.planner import (
    describe_plan,
    format_fare,
    load_ruleset,
    load_weights,
    plan_journey,
)
from nexus.rules import Situation
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

NOON = 12 * 60
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
RULESET = load_ruleset()
WEIGHTS = load_weights()


def make_model(seed=1):
    return NexusModel(PlanningContext(build_toy_graph(), TimeModel(), METRO), seed=seed)


def run(request, situation=None, model=None, **kwargs):
    model = model or make_model()
    situation = situation or Situation()
    return model, plan_journey(model, request, situation, RULESET, WEIGHTS, **kwargs)


def test_config_files_load():
    assert RULESET.ids()
    assert load_weights().for_preset("balanced")


def test_pipeline_returns_ranked_plans_with_explanations():
    model, result = run(Request("p1", "p3", NOON))
    ranking = result.ranking
    assert 1 <= len(ranking.top) <= 3
    candidate_ids = {plan.edge_ids() for plan in result.candidates.plans}
    assert candidate_ids <= {plan.edge_ids() for plan in result.candidates.all_plans}
    assert {s.plan.edge_ids() for s in ranking.scored} == candidate_ids
    scores = [s.score for s in ranking.scored]
    assert scores == sorted(scores)
    assert result.top_plans == tuple(s.plan for s in ranking.top)
    assert len(result.explanations) == len(ranking.top)
    assert [e.position for e in result.explanations] == list(range(1, len(ranking.top) + 1))
    assert result.relaxations == () and result.relaxation_notes == ()
    assert result.message_count == result.candidates.messages > 0
    assert len(model.log) >= result.message_count


def test_explanation_text_names_places_and_units():
    _, result = run(Request("p1", "p3", NOON))
    first = result.explanations[0]
    assert first.lines[0].startswith("Option 1: ")
    assert "Toy South" in first.text and "Toy North" in first.text
    assert " min" in first.text and "Rs " in first.text
    assert "lower is better" in first.text
    assert first.text == "\n".join(first.lines)


def test_preset_follows_the_situation_priority():
    _, result = run(Request("p1", "p3", NOON), Situation(priority="cheapest"))
    assert result.ranking.preset == "cheapest"


def test_top_n_limits_the_top_plans():
    _, result = run(Request("p1", "p3", NOON), top_n=1)
    assert len(result.ranking.top) == 1
    with pytest.raises(ValueError):
        run(Request("p1", "p3", NOON), top_n=0)


def test_infeasible_request_gives_relaxation_hints():
    request = Request("p1", "p3", NOON, max_budget=0.0, walk_limit_min=0.0)
    _, result = run(request)
    assert result.ranking.top == () and result.explanations == ()
    assert [hint.constraint for hint in result.relaxations] == ["budget"]
    assert result.relaxations[0].plan in result.candidates.all_plans
    assert result.relaxation_notes[0].startswith("What would change this: ")
    assert "rupees more budget" in result.relaxation_notes[0]


def test_hard_constraints_are_respected_by_every_ranked_plan():
    request = Request("p1", "p3", NOON, max_budget=60.0)
    _, result = run(request)
    assert result.ranking.scored
    assert all(s.plan.fare.high <= 60.0 for s in result.ranking.scored)


def test_pipeline_is_deterministic():
    request = Request("p2", "p3", NOON)
    _, first = run(request, model=make_model(1))
    _, second = run(request, model=make_model(2))
    assert [p.edge_ids() for p in first.top_plans] == [p.edge_ids() for p in second.top_plans]
    assert [e.text for e in first.explanations] == [e.text for e in second.explanations]


def test_format_fare_and_describe_plan():
    assert format_fare(Fare.exact(30.0)) == "Rs 30"
    assert format_fare(Fare(95.0, 145.0, estimated=True)) == "Rs 95 to 145 (Estimated)"
    assert format_fare(Fare(100.0, 100.0, estimated=True)) == "Rs 100 (Estimated)"
    model = make_model()
    empty = model.commuter.plan_candidates(Request("p1", "p1", NOON)).plans[0]
    assert describe_plan(model.ctx.graph, empty) == "Already at the destination"
