import pytest

from nexus.csp import PlanningContext, make_plan
from nexus.fares import MetroFareTable, SurgeRange
from nexus.rules import (
    AGENT_OF_MODE,
    AGENTS,
    DEFAULT_RULES_PATH,
    Condition,
    Rule,
    RuleSet,
    Situation,
    commuter_facts,
    evaluate_plan,
    leg_facts,
    run_rules,
)
from nexus.search import TimeModel
from nexus.toy import build_toy_graph

GRAPH = build_toy_graph()
METRO = MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0})
NOON = 12 * 60
CTX = PlanningContext(GRAPH, TimeModel(), METRO)
RULES = RuleSet.load_json()

CHAIN_IDS = [
    "walk_p1_m1_ab",
    "metro_pink_m1_m2_ab",
    "metro_yellow_m2_m3_ab",
    "walk_m3_p3_ab",
]


def plan_of(origin, *edge_ids):
    return make_plan(CTX, origin, NOON, [GRAPH.edge(e) for e in edge_ids])


def cond(fact, op, value=None, **kw):
    return Condition(fact, op, value, **kw)


def simple_rule(rule_id, when, agents=("Bus",), **result):
    return Rule(rule_id, agents, "", tuple(when), **result)


# ---- conditions ------------------------------------------------------

CONDITION_CASES = [
    (5, "==", 5, True),
    (5, "==", 6, False),
    (5, "!=", 6, True),
    (5, ">", 4, True),
    (5, ">", 5, False),
    (5, ">=", 5, True),
    (5, "<", 6, True),
    (5, "<=", 5, True),
    (5, "<=", 4, False),
    ("rain", "in", ("rain", "heavy_rain"), True),
    ("clear", "in", ("rain", "heavy_rain"), False),
    ("clear", "not_in", ("rain", "heavy_rain"), True),
    (True, "==", True, True),
    (False, "==", True, False),
]


@pytest.mark.parametrize("fact_value, op, value, expected", CONDITION_CASES)
def test_condition_operators(fact_value, op, value, expected):
    assert cond("x", op, value).holds({"x": fact_value}) is expected


def test_missing_fact_is_false_for_every_operator():
    for op in ("==", "!=", ">", "<", ">=", "<="):
        assert cond("x", op, 1).holds({}) is False
    assert cond("x", "in", ["a"]).holds({}) is False
    assert cond("x", "not_in", ["a"]).holds({}) is False


def test_value_fact_compares_two_facts():
    c = cond("a", ">", value_fact="b")
    assert c.holds({"a": 6, "b": 5}) is True
    assert c.holds({"a": 5, "b": 5}) is False
    assert c.holds({"a": 6}) is False  # the other fact is missing


def test_condition_type_mismatch_is_a_value_error():
    with pytest.raises(ValueError):
        cond("x", ">", 1).holds({"x": "text"})


BAD_CONDITIONS = [
    dict(fact="", op="==", value=1),
    dict(fact="x", op="~", value=1),
    dict(fact="x", op="=="),  # no value
    dict(fact="x", op="==", value=1, value_fact="y"),  # both
    dict(fact="x", op="in", value=3),  # in needs a list
]


@pytest.mark.parametrize("fields", BAD_CONDITIONS)
def test_condition_rejects_bad_definitions(fields):
    with pytest.raises(ValueError):
        Condition(**fields)


# ---- rule and rule set validation ------------------------------------

GOOD_WHEN = (cond("x", "==", 1),)

BAD_RULES = [
    dict(rule_id="", agents=("Bus",), when=GOOD_WHEN, emit=("e",)),
    dict(rule_id="R", agents=(), when=GOOD_WHEN, emit=("e",)),
    dict(rule_id="R", agents=("Taxi",), when=GOOD_WHEN, emit=("e",)),
    dict(rule_id="R", agents=("Bus",), when=(), emit=("e",)),
    dict(rule_id="R", agents=("Bus",), when=GOOD_WHEN),  # no result
    dict(rule_id="R", agents=("Bus",), when=GOOD_WHEN, add={"a": "lots"}),
    dict(rule_id="R", agents=("Bus",), when=GOOD_WHEN, add={"a": True}),
]


@pytest.mark.parametrize("fields", BAD_RULES)
def test_rule_rejects_bad_definitions(fields):
    with pytest.raises(ValueError):
        Rule(description="", **fields)


def test_ruleset_rejects_duplicate_ids():
    rule = simple_rule("R", GOOD_WHEN, emit=("e",))
    with pytest.raises(ValueError):
        RuleSet([rule, rule])


def test_ruleset_get():
    assert RULES.get("R01").rule_id == "R01"
    with pytest.raises(KeyError):
        RULES.get("R99")


BAD_DICTS = [
    {"rules": [{"id": "X", "agents": ["Bus"], "when": [{"fact": "a", "op": "==", "value": 1}],
                "then": {"emit": ["e"]}, "colour": "red"}]},
    {"rules": [{"id": "X", "agents": ["Bus"], "when": [{"fact": "a", "op": "==", "value": 1}]}]},
    {"rules": [{"id": "X", "agents": ["Bus"], "when": [{"fact": "a", "op": "==", "value": 1}],
                "then": {"explode": 1}}]},
    {"rules": [{"id": "X", "agents": ["Bus"],
                "when": [{"fact": "a", "op": "==", "value": 1, "extra": 2}],
                "then": {"emit": ["e"]}}]},
]


@pytest.mark.parametrize("data", BAD_DICTS)
def test_from_dict_rejects_unknown_or_missing_keys(data):
    with pytest.raises(ValueError):
        RuleSet.from_dict(data)


def test_default_rules_file_loads_and_is_complete():
    assert DEFAULT_RULES_PATH.exists()
    assert RULES.ids() == ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09",
                           "R10", "R10b"]
    for rule in RULES.rules:
        assert rule.reason and rule.description


# ---- engine ----------------------------------------------------------


def test_rule_fires_once_and_fixpoint_ends():
    rule = simple_rule("A", [cond("x", ">", 0)], add={"t": 1.0}, emit=("e",))
    result = run_rules(RuleSet([rule]), "Bus", {"x": 5})
    assert result.fired == {"A": 1}
    assert result.totals == {"t": 1.0}  # not added again on later passes
    assert result.emitted == ("e",)


def test_chaining_works_even_when_rules_are_listed_backwards():
    second = simple_rule("B", [cond("a", "==", True)], add={"t": 2.0})
    first = simple_rule("A", [cond("x", ">", 0)], set_facts={"a": True})
    result = run_rules(RuleSet([second, first]), "Bus", {"x": 1})
    assert result.fired == {"B": 1, "A": 1}
    assert [f.rule_id for f in result.trace] == ["A", "B"]
    assert result.facts["a"] is True
    assert result.totals == {"t": 2.0}


def test_a_three_step_chain():
    rules = RuleSet(
        [
            simple_rule("C", [cond("b", "==", True)], emit=("done",)),
            simple_rule("B", [cond("a", "==", True)], set_facts={"b": True}),
            simple_rule("A", [cond("x", ">", 0)], set_facts={"a": True}),
        ]
    )
    result = run_rules(rules, "Bus", {"x": 1})
    assert [f.rule_id for f in result.trace] == ["A", "B", "C"]
    assert result.emitted == ("done",)


def test_totals_add_up_across_rules_and_emits_are_unique():
    rules = RuleSet(
        [
            simple_rule("A", [cond("x", ">", 0)], add={"t": 1.5}, emit=("e", "f")),
            simple_rule("B", [cond("x", ">", 0)], add={"t": 2.0, "u": -1.0}, emit=("e",)),
        ]
    )
    result = run_rules(rules, "Bus", {"x": 1})
    assert result.totals == {"t": 3.5, "u": -1.0}
    assert result.emitted == ("e", "f")


def test_agent_filtering_and_any():
    rules = RuleSet(
        [
            simple_rule("OnlyBus", [cond("x", ">", 0)], agents=("Bus",), emit=("bus",)),
            simple_rule("Everyone", [cond("x", ">", 0)], agents=("any",), emit=("all",)),
        ]
    )
    assert run_rules(rules, "Bus", {"x": 1}).fired == {"OnlyBus": 1, "Everyone": 1}
    assert run_rules(rules, "Metro", {"x": 1}).fired == {"OnlyBus": 0, "Everyone": 1}


def test_engine_adds_the_agent_fact_and_leaves_input_alone():
    rule = simple_rule("A", [cond("agent", "==", "Bus")], emit=("e",))
    facts = {"x": 1}
    result = run_rules(RuleSet([rule]), "Bus", facts)
    assert result.fired == {"A": 1}
    assert facts == {"x": 1}


def test_unknown_agent_and_missing_facts():
    rule = simple_rule("A", [cond("x", ">", 0)], emit=("e",))
    with pytest.raises(ValueError):
        run_rules(RuleSet([rule]), "Taxi", {"x": 1})
    assert run_rules(RuleSet([rule]), "Bus", {}).fired == {"A": 0}


def test_trace_carries_reason_and_leg():
    rule = Rule("A", ("Bus",), "", (cond("x", ">", 0),), emit=("e",), reason="because")
    firing = run_rules(RuleSet([rule]), "Bus", {"x": 1}, leg=3).trace[0]
    assert (firing.rule_id, firing.agent, firing.leg, firing.reason) == ("A", "Bus", 3, "because")


# ---- the production rules, one table ---------------------------------

LEG_MODE = {"Bus": "bus", "Metro": "metro", "Auto": "auto", "OnDemand": "bike_taxi"}


def base_facts(agent, **overrides):
    if agent == "Commuter":
        facts = {"priority": "balanced", "projected_total_min": 10.0}
        # leg facts present too, to prove that leg rules do not run for the Commuter
        facts.update(weather="heavy_rain", traffic_level=1.0, crowding_level=1.0,
                     dislikes_crowding=True, availability=0.0, surge=3.0,
                     mode="bike_taxi", outdoor_wait_min=30.0)
    else:
        facts = {
            "mode": LEG_MODE[agent], "weather": "clear", "traffic_level": 0.0,
            "crowding_level": 0.0, "dislikes_crowding": False, "availability": 1.0,
            "surge": 1.0, "outdoor_wait_min": 0.0, "delay_min": 0.0,
        }
    facts.update(overrides)
    return facts


RULE_CASES = [
    ("OnDemand", dict(weather="heavy_rain"), {"R01"}),
    ("OnDemand", dict(weather="rain"), set()),
    ("OnDemand", dict(mode="cab", weather="heavy_rain"), set()),
    ("Bus", dict(weather="rain", outdoor_wait_min=6.0), {"R02"}),
    ("Bus", dict(weather="heavy_rain", outdoor_wait_min=6.0), {"R02"}),
    ("Bus", dict(weather="rain", outdoor_wait_min=5.0), set()),
    ("Bus", dict(weather="clear", outdoor_wait_min=9.0), set()),
    ("Bus", dict(traffic_level=0.7), {"R03"}),
    ("Auto", dict(traffic_level=0.7), {"R03"}),
    ("OnDemand", dict(mode="cab", traffic_level=0.7), {"R03"}),
    ("Auto", dict(traffic_level=0.69), set()),
    ("Metro", dict(traffic_level=0.7), {"R04"}),
    ("Metro", dict(traffic_level=0.69), set()),
    ("Bus", dict(crowding_level=0.7, dislikes_crowding=True), {"R05"}),
    ("Metro", dict(crowding_level=0.7, dislikes_crowding=True), {"R05"}),
    ("Metro", dict(crowding_level=0.7, dislikes_crowding=False), set()),
    ("Bus", dict(crowding_level=0.69, dislikes_crowding=True), set()),
    ("Auto", dict(availability=0.49), {"R06"}),
    ("OnDemand", dict(mode="cab", availability=0.0), {"R06"}),
    ("Auto", dict(availability=0.5), set()),
    ("Bus", dict(availability=0.0), set()),
    ("OnDemand", dict(mode="cab", surge=1.5), {"R07"}),
    ("OnDemand", dict(surge=1.49), set()),
    ("Auto", dict(surge=2.0), set()),
    ("Metro", dict(delay_min=6.0, slack_min=5.0), {"R08"}),
    ("Auto", dict(delay_min=6.0, slack_min=5.0), {"R08"}),
    ("Metro", dict(delay_min=5.0, slack_min=5.0), set()),
    ("Metro", dict(delay_min=6.0), set()),  # no slack known
    ("Commuter", dict(priority="cheapest"), {"R10"}),
    ("Commuter", dict(priority="safest"), {"R10b"}),
    ("Commuter", dict(projected_total_min=61.0, max_time_min=60.0), {"R09", "R10b"}),
    ("Commuter", dict(projected_total_min=60.0, max_time_min=60.0), {"R10b"}),
    ("Commuter", dict(projected_total_min=90.0), {"R10b"}),  # no max time known
]


@pytest.mark.parametrize("agent, overrides, expected", RULE_CASES)
def test_production_rules_fire_exactly_when_expected(agent, overrides, expected):
    result = run_rules(RULES, agent, base_facts(agent, **overrides))
    assert {rule_id for rule_id, n in result.fired.items() if n} == expected
    assert set(result.fired) == set(RULES.ids())  # zero counts are reported too


def test_production_rule_results():
    r1 = run_rules(RULES, "OnDemand", base_facts("OnDemand", weather="heavy_rain"))
    assert r1.totals["weather"] > 0 and "not_recommended" in r1.emitted
    r3 = run_rules(RULES, "Auto", base_facts("Auto", traffic_level=1.0))
    assert r3.totals["reliability"] > 0
    r4 = run_rules(RULES, "Metro", base_facts("Metro", traffic_level=1.0))
    assert r4.totals["reliability"] < 0
    r6 = run_rules(RULES, "Auto", base_facts("Auto", availability=0.1))
    assert r6.totals["extra_pickup_min"] > 0 and "low_availability" in r6.emitted
    r7 = run_rules(RULES, "OnDemand", base_facts("OnDemand", surge=2.0))
    assert {"widen_price_range", "surge_flag"} <= set(r7.emitted)
    r9 = run_rules(RULES, "Commuter", base_facts("Commuter", projected_total_min=70.0,
                                                  max_time_min=60.0))
    assert "replan" in r9.emitted
    cheap = run_rules(RULES, "Commuter", base_facts("Commuter", priority="cheapest"))
    other = run_rules(RULES, "Commuter", base_facts("Commuter", priority="fastest"))
    assert "include_bike_taxi" in cheap.emitted and "suggest_bike_taxi" not in cheap.emitted
    assert "suggest_bike_taxi" in other.emitted and "include_bike_taxi" not in other.emitted


# ---- situation and facts ---------------------------------------------

BAD_SITUATIONS = [
    dict(weather="snow"),
    dict(priority="vibes"),
    dict(traffic_level=1.5),
    dict(crowding_level=-0.1),
    dict(max_time_min=-1.0),
    dict(slack_min=-1.0),
    dict(availability={"auto": 1.5}),
    dict(availability={"walk": 0.5}),
    dict(surge={"cab": 0.9}),
    dict(delay_min={"metro": -1.0}),
]


@pytest.mark.parametrize("overrides", BAD_SITUATIONS)
def test_situation_rejects_bad_values(overrides):
    with pytest.raises(ValueError):
        Situation(**overrides)


def test_every_vehicle_mode_has_an_agent():
    assert set(AGENT_OF_MODE) == {"bus", "metro", "auto", "bike_taxi", "cab"}
    assert set(AGENT_OF_MODE.values()) <= set(AGENTS)


def test_leg_facts_defaults_and_overrides():
    plan = plan_of("p2", "bus_b1_p2_m2_ab")
    leg = plan.legs[0]
    facts = leg_facts(leg, Situation(surge={"bus": 1.0}, availability={"bus": 0.8}))
    assert facts["mode"] == "bus" and facts["route_id"] == "TOY_B1"
    assert facts["outdoor_wait_min"] == pytest.approx(6.0)  # half of the 12 minute headway
    assert facts["availability"] == 0.8 and facts["surge"] == 1.0 and facts["delay_min"] == 0.0
    assert "slack_min" not in facts
    assert leg_facts(leg, Situation(slack_min=4.0))["slack_min"] == 4.0
    chain_leg = plan_of("p1", *CHAIN_IDS).legs[1]
    assert leg_facts(chain_leg, Situation())["outdoor_wait_min"] == 0.0  # metro, not bus


def test_commuter_facts_add_delays_to_the_projection():
    plan = plan_of("p1", *CHAIN_IDS)
    facts = commuter_facts(plan, Situation(delay_min={"metro": 4.0}, max_time_min=50.0))
    assert facts["projected_total_min"] == pytest.approx(plan.total_minutes + 8.0)  # two metro legs
    assert facts["max_time_min"] == 50.0 and facts["priority"] == "balanced"
    assert "max_time_min" not in commuter_facts(plan, Situation())


# ---- whole plans -----------------------------------------------------


def test_calm_plan_fires_only_the_priority_rule():
    result = evaluate_plan(RULES, plan_of("p1", *CHAIN_IDS), Situation())
    assert {r for r, n in result.fired.items() if n} == {"R10b"}
    assert set(result.fired) == set(RULES.ids())
    assert result.totals == {}


def test_traffic_counts_once_per_metro_leg_and_skips_walks():
    plan = plan_of("p1", *CHAIN_IDS)
    result = evaluate_plan(RULES, plan, Situation(traffic_level=0.9))
    assert result.fired["R04"] == 2
    assert result.fired["R03"] == 0
    assert result.totals["reliability"] == pytest.approx(2 * RULES.get("R04").add["reliability"])
    legs = [f.leg for f in result.trace if f.rule_id == "R04"]
    assert legs == [1, 2]  # leg 0 and leg 3 are walks


def test_bike_taxi_in_heavy_rain_is_not_recommended():
    plan = plan_of("p1", "road_bike_taxi_p1_p3_ab")
    result = evaluate_plan(RULES, plan, Situation(weather="heavy_rain"))
    assert "not_recommended" in result.emitted
    assert result.totals["weather"] > 0
    cab = evaluate_plan(RULES, plan_of("p1", "road_cab_p1_p3_ab"), Situation(weather="heavy_rain"))
    assert "not_recommended" not in cab.emitted


def test_bus_outdoor_wait_matters_only_in_rain():
    plan = plan_of("p2", "bus_b1_p2_m2_ab")  # expected wait 6 minutes
    rainy = evaluate_plan(RULES, plan, Situation(weather="rain"))
    clear = evaluate_plan(RULES, plan, Situation(weather="clear"))
    assert rainy.fired["R02"] == 1 and rainy.totals["route"] > 0
    assert clear.fired["R02"] == 0


def test_surge_applies_to_cab_through_the_on_demand_agent():
    plan = plan_of("p1", "road_cab_p1_p3_ab")
    result = evaluate_plan(RULES, plan, Situation(surge={"cab": 2.0}))
    assert result.fired["R07"] == 1
    assert "surge_flag" in result.emitted


def test_delay_beyond_slack_emits_disruption_and_can_trigger_replan():
    plan = plan_of("p1", *CHAIN_IDS)
    situation = Situation(
        delay_min={"metro": 10.0}, slack_min=5.0, max_time_min=plan.total_minutes + 1.0
    )
    result = evaluate_plan(RULES, plan, situation)
    assert result.fired["R08"] == 2
    assert "disruption" in result.emitted
    assert result.fired["R09"] == 1 and "replan" in result.emitted  # 20 minutes of delay
    no_limit = evaluate_plan(RULES, plan, Situation(delay_min={"metro": 10.0}, slack_min=5.0))
    assert no_limit.fired["R09"] == 0


def test_trace_lists_leg_runs_in_order_then_the_commuter():
    plan = plan_of("p1", *CHAIN_IDS)
    result = evaluate_plan(RULES, plan, Situation(traffic_level=0.9))
    legs = [f.leg for f in result.trace]
    assert legs == [1, 2, None]
    assert result.trace[-1].agent == "Commuter"


def test_empty_plan_only_runs_the_commuter():
    plan = make_plan(CTX, "p1", NOON, [])
    result = evaluate_plan(RULES, plan, Situation(traffic_level=1.0))
    assert {r for r, n in result.fired.items() if n} == {"R10b"}


def test_evaluation_is_deterministic():
    plan = plan_of("p1", *CHAIN_IDS)
    situation = Situation(weather="rain", traffic_level=0.8, delay_min={"metro": 7.0}, slack_min=2.0)
    assert evaluate_plan(RULES, plan, situation) == evaluate_plan(RULES, plan, situation)