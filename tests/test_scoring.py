import pytest

from nexus.csp import PlanningContext, Request, assemble_plans, make_plan
from nexus.fares import MetroFareTable
from nexus.rules import PRESETS, RuleSet, Situation, evaluate_plan
from nexus.scoring import (
    DEFAULT_WEIGHTS_PATH,
    TERMS,
    Weights,
    main_mode,
    normalise_terms,
    rank,
    raw_terms,
)
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

GRAPH = build_toy_graph()
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
NOON = 12 * 60
CTX = PlanningContext(GRAPH, TimeModel(), METRO)
RULES = RuleSet.load_json()
WEIGHTS = Weights.load_yaml()

CHAIN_IDS = [
    "walk_p1_m1_ab",
    "metro_pink_m1_m2_ab",
    "metro_yellow_m2_m3_ab",
    "walk_m3_p3_ab",
]
ALL = assemble_plans(CTX, Request("p1", "p3", NOON)).plans
STRESS = Situation(
    weather="rain", traffic_level=0.9, crowding_level=0.9, dislikes_crowding=True,
    availability={"auto": 0.2}, surge={"cab": 2.0},
)


def plan_of(origin, *edge_ids):
    return make_plan(CTX, origin, NOON, [GRAPH.edge(e) for e in edge_ids])


def weights_all(per_term):
    """The same weights for every preset."""
    return Weights.from_dict({"presets": {p: dict(per_term) for p in PRESETS}})


def only(term):
    return weights_all({t: (1.0 if t == term else 0.0) for t in TERMS})


def raw(**values):
    return {t: values.get(t, 0.0) for t in TERMS}


# ---- weights ---------------------------------------------------------


def test_default_weights_file():
    assert DEFAULT_WEIGHTS_PATH.exists()
    assert set(WEIGHTS.presets) == set(PRESETS)
    for preset in PRESETS:
        weights = WEIGHTS.for_preset(preset)
        assert set(weights) == set(TERMS)
        assert sum(weights.values()) == pytest.approx(1.0)
        assert all(v >= 0 for v in weights.values())


@pytest.mark.parametrize(
    "preset, term",
    [("cheapest", "fare"), ("fastest", "time"), ("comfortable", "comfort"), ("safest", "reliability")],
)
def test_each_preset_emphasises_its_own_term(preset, term):
    weights = WEIGHTS.for_preset(preset)
    assert max(weights, key=weights.get) == term


def test_balanced_preset_has_no_dominant_term():
    assert all(v < 0.5 for v in WEIGHTS.for_preset("balanced").values())


def test_weights_are_normalised_keeping_ratios():
    data = {"presets": {p: {t: 1.0 for t in TERMS} for p in PRESETS}}
    data["presets"]["fastest"] = {"time": 2, "fare": 6, "transfers": 0, "walking": 0,
                                  "comfort": 0, "reliability": 0}
    weights = Weights.from_dict(data).for_preset("fastest")
    assert weights["time"] == pytest.approx(0.25)
    assert weights["fare"] == pytest.approx(0.75)
    assert weights["walking"] == 0.0


def good():
    return {"presets": {p: {t: 1.0 for t in TERMS} for p in PRESETS}}


BAD_MUTATIONS = [
    lambda d: d["presets"].pop("safest"),
    lambda d: d["presets"].update(vibes={t: 1.0 for t in TERMS}),
    lambda d: d["presets"]["fastest"].pop("time"),
    lambda d: d["presets"]["fastest"].update(bonus=1.0),
    lambda d: d["presets"]["fastest"].update(time=-1.0),
    lambda d: d["presets"]["fastest"].update({t: 0.0 for t in TERMS}),
    lambda d: d["presets"]["fastest"].update(time="a lot"),
    lambda d: d["presets"]["fastest"].update(time=True),
    lambda d: d.update(terms=["time"]),
]


@pytest.mark.parametrize("mutate", BAD_MUTATIONS)
def test_weights_reject_bad_data(mutate):
    data = good()
    mutate(data)
    with pytest.raises(ValueError):
        Weights.from_dict(data)


def test_unknown_preset_lookup():
    with pytest.raises(KeyError):
        WEIGHTS.for_preset("vibes")


# ---- raw terms -------------------------------------------------------


def test_raw_terms_of_a_calm_metro_chain():
    plan = plan_of("p1", *CHAIN_IDS)
    terms = raw_terms(plan, evaluate_plan(RULES, plan, Situation()))
    assert terms == pytest.approx(
        {
            "time": plan.total_minutes,
            "fare": 50.0,
            "transfers": 1.0,
            "walking": (0.4 + 0.7) / 5.0 * 60.0,
            "comfort": 0.0,
            "reliability": 0.0,
        }
    )


def test_availability_adds_pickup_time_and_reliability_risk():
    plan = plan_of("p1", "road_auto_p1_p3_ab")
    calm = raw_terms(plan, evaluate_plan(RULES, plan, Situation()))
    thin = raw_terms(plan, evaluate_plan(RULES, plan, Situation(availability={"auto": 0.1})))
    r6 = RULES.get("R06").add
    assert thin["time"] == pytest.approx(calm["time"] + r6["extra_pickup_min"])
    assert thin["reliability"] == pytest.approx(calm["reliability"] + r6["availability"])


def test_weather_and_traffic_penalties_reach_comfort_and_reliability():
    plan = plan_of("p1", "road_bike_taxi_p1_p3_ab")
    situation = Situation(weather="heavy_rain", traffic_level=1.0)
    terms = raw_terms(plan, evaluate_plan(RULES, plan, situation))
    assert terms["comfort"] == pytest.approx(RULES.get("R01").add["weather"])
    assert terms["reliability"] == pytest.approx(RULES.get("R03").add["reliability"])


def test_fare_term_is_the_midpoint_of_the_range():
    plan = plan_of("p1", "road_cab_p1_p3_ab")
    terms = raw_terms(plan, evaluate_plan(RULES, plan, Situation()))
    assert terms["fare"] == pytest.approx((plan.fare.low + plan.fare.high) / 2.0)


# ---- normalisation ---------------------------------------------------


def test_min_max_normalisation():
    norms = normalise_terms([raw(time=10.0), raw(time=20.0), raw(time=40.0)])
    assert [n["time"] for n in norms] == pytest.approx([0.0, 1.0 / 3.0, 1.0])
    assert all(n["fare"] == 0.0 for n in norms)  # a tied term is 0


def test_single_candidate_and_empty_list():
    assert normalise_terms([raw(time=5.0, fare=9.0)]) == [{t: 0.0 for t in TERMS}]
    assert normalise_terms([]) == []


def test_negative_values_normalise_too():
    norms = normalise_terms([raw(reliability=-4.0), raw(reliability=2.0)])
    assert [n["reliability"] for n in norms] == pytest.approx([0.0, 1.0])


# ---- main mode -------------------------------------------------------


def test_main_mode():
    assert main_mode(plan_of("p1", *CHAIN_IDS)) == "metro"
    assert main_mode(plan_of("p2", "bus_b1_p2_m2_ab", "metro_yellow_m2_m3_ab")) == "bus"  # 5 km vs 4 km
    assert main_mode(plan_of("p1", "road_auto_p1_p2_ab", "road_cab_p2_p3_ab")) == "cab"  # 9.5 km vs 1.5 km
    assert main_mode(plan_of("p1", "walk_p1_m1_ab")) == "walk"
    assert main_mode(make_plan(CTX, "p1", NOON, [])) == "walk"


# ---- ranking basics --------------------------------------------------


def test_scores_are_consistent_and_sorted():
    ranking = rank(ALL, RULES, Situation(), WEIGHTS)
    assert ranking.preset == "balanced"
    assert ranking.weights == WEIGHTS.for_preset("balanced")
    assert len(ranking.scored) == len(ALL)
    scores = [s.score for s in ranking.scored]
    assert scores == sorted(scores)
    for s in ranking.scored:
        assert -1e-9 <= s.score <= 1.0 + 1e-9
        assert all(0.0 <= v <= 1.0 for v in s.normalised.values())
        assert s.score == pytest.approx(sum(ranking.weights[t] * s.normalised[t] for t in TERMS))


@pytest.mark.parametrize("term", TERMS)
def test_a_single_term_weight_sorts_by_that_term(term):
    ranking = rank(ALL, RULES, STRESS, only(term))
    best = ranking.scored[0]
    assert best.raw[term] == pytest.approx(min(s.raw[term] for s in ranking.scored))


def test_traffic_makes_the_metro_chain_the_most_reliable():
    ranking = rank(ALL, RULES, Situation(traffic_level=0.9), only("reliability"))
    assert ranking.scored[0].plan.edge_ids() == tuple(CHAIN_IDS)


def test_ranking_is_deterministic():
    assert rank(ALL, RULES, STRESS, WEIGHTS) == rank(ALL, RULES, STRESS, WEIGHTS)


def test_empty_candidates_and_bad_top_n():
    ranking = rank([], RULES, Situation(), WEIGHTS)
    assert ranking.top == () and ranking.suggestions == () and ranking.scored == ()
    with pytest.raises(ValueError):
        rank(ALL, RULES, Situation(), WEIGHTS, top_n=0)


# ---- diversity -------------------------------------------------------


def test_top_plans_have_different_main_modes():
    ranking = rank(ALL, RULES, Situation(), only("time"))
    assert len(ranking.top) == 3
    assert len({s.main_mode for s in ranking.top}) == 3
    assert all("bike_taxi" not in s.plan.modes for s in ranking.top)
    scores = [s.score for s in ranking.top]
    assert scores == sorted(scores)
    best_without_bike = next(s for s in ranking.scored if "bike_taxi" not in s.plan.modes)
    assert ranking.top[0] is best_without_bike


def test_fewer_modes_than_slots_fills_with_the_next_best():
    plans = [
        plan_of("p1", "road_auto_p1_p3_ab"),
        plan_of("p1", "road_auto_p1_p2_ab", "road_auto_p2_p3_ab"),
        plan_of("p1", "road_cab_p1_p3_ab"),
    ]
    ranking = rank(plans, RULES, Situation(), only("time"))
    assert {s.plan.edge_ids() for s in ranking.top} == {p.edge_ids() for p in plans}
    two = rank(plans, RULES, Situation(), only("time"), top_n=2)
    assert [s.plan.edge_ids() for s in two.top] == [
        ("road_cab_p1_p3_ab",),
        ("road_auto_p1_p3_ab",),
    ]
    one = rank(plans, RULES, Situation(), only("time"), top_n=1)
    assert [s.plan.edge_ids() for s in one.top] == [("road_cab_p1_p3_ab",)]


# ---- bike taxi policy ------------------------------------------------


def test_bike_taxi_is_a_separate_suggestion_for_other_priorities():
    ranking = rank(ALL, RULES, Situation(priority="balanced"), only("time"))
    assert all("bike_taxi" not in s.plan.modes for s in ranking.top)
    (suggestion,) = ranking.suggestions
    assert "bike_taxi" in suggestion.scored.plan.modes
    assert suggestion.not_recommended is False
    assert RULES.get("R10b").reason in suggestion.reasons
    assert RULES.get("R01").reason not in suggestion.reasons


def test_bike_taxi_competes_for_the_cheapest_priority():
    ranking = rank(ALL, RULES, Situation(priority="cheapest"), only("time"))
    assert any(s.plan.modes == ("bike_taxi",) for s in ranking.top)
    assert ranking.suggestions == ()


def test_heavy_rain_keeps_bike_taxi_out_of_the_top_even_when_cheapest():
    situation = Situation(weather="heavy_rain", priority="cheapest")
    ranking = rank(ALL, RULES, situation, only("time"))
    assert all("bike_taxi" not in s.plan.modes for s in ranking.top)
    (suggestion,) = ranking.suggestions
    assert suggestion.not_recommended is True
    assert RULES.get("R01").reason in suggestion.reasons


def test_heavy_rain_suggestion_for_other_priorities_is_flagged():
    ranking = rank(ALL, RULES, Situation(weather="heavy_rain"), only("time"))
    (suggestion,) = ranking.suggestions
    assert suggestion.not_recommended is True
    assert RULES.get("R01").reason in suggestion.reasons
    assert RULES.get("R10b").reason in suggestion.reasons


def test_bike_taxi_is_the_fallback_when_nothing_else_is_left():
    only_bike = [plan_of("p1", "road_bike_taxi_p1_p3_ab")]
    calm = rank(only_bike, RULES, Situation(), WEIGHTS)
    assert len(calm.top) == 1 and calm.suggestions == ()
    rainy = rank(only_bike, RULES, Situation(weather="heavy_rain"), WEIGHTS)
    assert rainy.top == () and rainy.suggestions[0].not_recommended is True


def test_no_bike_taxi_candidates_means_no_suggestion():
    plans = [p for p in ALL if "bike_taxi" not in p.modes]
    assert rank(plans, RULES, Situation(), WEIGHTS).suggestions == ()