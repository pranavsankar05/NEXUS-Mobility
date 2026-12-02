"""Rule engine for NEXUS-Mobility (spec section 8). Pure Python, no Mesa.

A forward-chaining engine. Facts are a dict. A rule has agents it applies to, a list of
conditions (all must hold) and a result. Each pass tests every rule in file order; a rule
that holds fires, and each rule fires at most once per run. Passes repeat until no new
rule fires (the fixpoint). A rule can set facts that let a later rule fire.

A condition compares one fact with a literal (value) or with another fact (value_fact).
A fact that is missing makes the condition false, for every operator.

A rule result has three parts:
  set   facts to assert (they can enable other rules)
  add   numbers added into named totals
  emit  event names (not_recommended, disruption, replan, ...)

Names used in `add` totals (scoring reads them in Step 7; negative means a bonus):
  weather, route, reliability, crowding, availability, price_risk, extra_pickup_min

Per plan (evaluate_plan): each non-walk leg runs under its agent (bus: Bus, metro: Metro,
auto: Auto, bike_taxi and cab: OnDemand), then one Commuter run for the whole plan.
Rules for the agent "any" run in every run.

ASSUMPTION: the spec's "economical" priority is the Cheapest preset.
All numbers in rules/rules.json are PLACEHOLDERS, not tuned.
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from nexus.csp import Leg, Plan

AGENTS = ("Commuter", "Bus", "Metro", "Auto", "OnDemand")
ANY = "any"
WEATHER = ("clear", "rain", "heavy_rain")
PRESETS = ("cheapest", "fastest", "comfortable", "balanced", "safest")
AGENT_OF_MODE = {
    "bus": "Bus",
    "metro": "Metro",
    "auto": "Auto",
    "bike_taxi": "OnDemand",
    "cab": "OnDemand",
}
DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "rules" / "rules.json"

_COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "in": lambda a, b: a in b,
    "not_in": lambda a, b: a not in b,
}


# ---- rules -----------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    fact: str
    op: str
    value: Any = None
    value_fact: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.fact:
            raise ValueError("condition needs a fact name")
        if self.op not in _COMPARE:
            raise ValueError(f"unknown operator {self.op!r}")
        if self.value_fact is not None and self.value is not None:
            raise ValueError("give value or value_fact, not both")
        if self.value_fact is None and self.value is None:
            raise ValueError("condition needs value or value_fact")
        if self.op in ("in", "not_in") and self.value_fact is None:
            if not isinstance(self.value, (list, tuple)):
                raise ValueError(f"operator {self.op!r} needs a list value")

    def holds(self, facts: Mapping[str, Any]) -> bool:
        if self.fact not in facts:
            return False
        if self.value_fact is not None:
            if self.value_fact not in facts:
                return False
            other = facts[self.value_fact]
        else:
            other = self.value
        try:
            return bool(_COMPARE[self.op](facts[self.fact], other))
        except TypeError as exc:
            raise ValueError(
                f"cannot compare {self.fact!r} ({facts[self.fact]!r}) with {other!r}"
            ) from exc


@dataclass(frozen=True)
class Rule:
    rule_id: str
    agents: Tuple[str, ...]
    description: str
    when: Tuple[Condition, ...]
    set_facts: Mapping[str, Any] = field(default_factory=dict)
    add: Mapping[str, float] = field(default_factory=dict)
    emit: Tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("rule_id must not be empty")
        if not self.agents:
            raise ValueError(f"rule {self.rule_id}: needs at least one agent")
        for agent in self.agents:
            if agent != ANY and agent not in AGENTS:
                raise ValueError(f"rule {self.rule_id}: unknown agent {agent!r}")
        if not self.when:
            raise ValueError(f"rule {self.rule_id}: needs at least one condition")
        if not (self.set_facts or self.add or self.emit):
            raise ValueError(f"rule {self.rule_id}: needs a result (set, add or emit)")
        for key, value in self.add.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"rule {self.rule_id}: add[{key!r}] must be a number")

    def applies_to(self, agent: str) -> bool:
        return ANY in self.agents or agent in self.agents


def _freeze(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


_RULE_KEYS = {"id", "agents", "description", "when", "then", "reason"}
_RULE_REQUIRED = {"id", "agents", "when", "then"}
_THEN_KEYS = {"set", "add", "emit"}
_COND_KEYS = {"fact", "op", "value", "value_fact"}


def _parse_rule(item: Mapping[str, Any]) -> Rule:
    unknown = set(item) - _RULE_KEYS
    if unknown:
        raise ValueError(f"rule {item.get('id')!r}: unknown keys {sorted(unknown)}")
    missing = _RULE_REQUIRED - set(item)
    if missing:
        raise ValueError(f"rule {item.get('id')!r}: missing keys {sorted(missing)}")
    then = item["then"]
    unknown = set(then) - _THEN_KEYS
    if unknown:
        raise ValueError(f"rule {item['id']}: unknown result keys {sorted(unknown)}")
    conditions = []
    for cond in item["when"]:
        unknown = set(cond) - _COND_KEYS
        if unknown:
            raise ValueError(f"rule {item['id']}: unknown condition keys {sorted(unknown)}")
        conditions.append(
            Condition(
                fact=cond["fact"],
                op=cond["op"],
                value=_freeze(cond.get("value")),
                value_fact=cond.get("value_fact"),
            )
        )
    return Rule(
        rule_id=item["id"],
        agents=tuple(item["agents"]),
        description=item.get("description", ""),
        when=tuple(conditions),
        set_facts=dict(then.get("set", {})),
        add=dict(then.get("add", {})),
        emit=tuple(then.get("emit", ())),
        reason=item.get("reason", ""),
    )


class RuleSet:
    """An ordered collection of rules with unique ids."""

    def __init__(self, rules) -> None:
        self.rules: Tuple[Rule, ...] = tuple(rules)
        ids = [rule.rule_id for rule in self.rules]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate rule ids")

    def ids(self) -> List[str]:
        return [rule.rule_id for rule in self.rules]

    def get(self, rule_id: str) -> Rule:
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        raise KeyError(f"unknown rule {rule_id!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RuleSet":
        return cls(_parse_rule(item) for item in data["rules"])

    @classmethod
    def load_json(cls, path=DEFAULT_RULES_PATH) -> "RuleSet":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---- engine ----------------------------------------------------------


@dataclass(frozen=True)
class Firing:
    rule_id: str
    agent: str
    leg: Optional[int]  # index of the plan leg, None for a Commuter or direct run
    reason: str
    add: Mapping[str, float]
    emit: Tuple[str, ...]


@dataclass(frozen=True)
class RunResult:
    facts: Dict[str, Any]  # facts at the fixpoint, including asserted ones
    totals: Dict[str, float]
    emitted: Tuple[str, ...]  # unique, in order of first emission
    trace: Tuple[Firing, ...]
    fired: Dict[str, int]  # every rule id, 0 or 1 for one run


def run_rules(
    ruleset: RuleSet, agent: str, facts: Mapping[str, Any], leg: Optional[int] = None
) -> RunResult:
    """Run every rule that applies to `agent` to a fixpoint."""
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent!r}")
    state: Dict[str, Any] = dict(facts)
    state["agent"] = agent
    totals: Dict[str, float] = {}
    emitted: List[str] = []
    trace: List[Firing] = []
    fired = {rule.rule_id: 0 for rule in ruleset.rules}
    done = set()
    progress = True
    while progress:
        progress = False
        for rule in ruleset.rules:
            if rule.rule_id in done or not rule.applies_to(agent):
                continue
            if not all(cond.holds(state) for cond in rule.when):
                continue
            done.add(rule.rule_id)
            fired[rule.rule_id] += 1
            state.update(rule.set_facts)
            for key, value in rule.add.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            for name in rule.emit:
                if name not in emitted:
                    emitted.append(name)
            trace.append(
                Firing(rule.rule_id, agent, leg, rule.reason, dict(rule.add), tuple(rule.emit))
            )
            progress = True
    return RunResult(state, totals, tuple(emitted), tuple(trace), fired)


# ---- situation and plans ---------------------------------------------


@dataclass(frozen=True)
class Situation:
    """The world around a plan. Levels run from 0 (none) to 1 (worst).

    availability, surge and delay_min are keyed by mode (bus, metro, auto, bike_taxi, cab).
    A mode not listed has availability 1.0, surge 1.0 and delay 0.0.
    slack_min is the time the plan can absorb before it misses a goal; None means unknown.
    """

    weather: str = "clear"
    traffic_level: float = 0.0
    crowding_level: float = 0.0
    dislikes_crowding: bool = False
    priority: str = "balanced"
    max_time_min: Optional[float] = None
    slack_min: Optional[float] = None
    availability: Mapping[str, float] = field(default_factory=dict)
    surge: Mapping[str, float] = field(default_factory=dict)
    delay_min: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.weather not in WEATHER:
            raise ValueError(f"weather must be one of {WEATHER}")
        if self.priority not in PRESETS:
            raise ValueError(f"priority must be one of {PRESETS}")
        for name in ("traffic_level", "crowding_level"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("max_time_min", "slack_min"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("availability", "surge", "delay_min"):
            for mode in getattr(self, name):
                if mode not in AGENT_OF_MODE:
                    raise ValueError(f"{name}: unknown mode {mode!r}")
        if any(not 0.0 <= v <= 1.0 for v in self.availability.values()):
            raise ValueError("availability must be between 0 and 1")
        if any(v < 1.0 for v in self.surge.values()):
            raise ValueError("surge must be >= 1.0")
        if any(v < 0.0 for v in self.delay_min.values()):
            raise ValueError("delay_min must be >= 0")


def leg_facts(leg: Leg, situation: Situation) -> Dict[str, Any]:
    facts: Dict[str, Any] = {
        "mode": leg.mode,
        "route_id": leg.route_id,
        "weather": situation.weather,
        "traffic_level": situation.traffic_level,
        "crowding_level": situation.crowding_level,
        "dislikes_crowding": situation.dislikes_crowding,
        "availability": situation.availability.get(leg.mode, 1.0),
        "surge": situation.surge.get(leg.mode, 1.0),
        # the outdoor wait is the expected wait for a bus (spec rule R02)
        "outdoor_wait_min": leg.boarding_min if leg.mode == "bus" else 0.0,
        "delay_min": situation.delay_min.get(leg.mode, 0.0),
    }
    if situation.slack_min is not None:
        facts["slack_min"] = situation.slack_min
    return facts


def commuter_facts(plan: Plan, situation: Situation) -> Dict[str, Any]:
    delay = sum(situation.delay_min.get(leg.mode, 0.0) for leg in plan.legs)
    facts: Dict[str, Any] = {
        "priority": situation.priority,
        "projected_total_min": plan.total_minutes + delay,
    }
    if situation.max_time_min is not None:
        facts["max_time_min"] = situation.max_time_min
    return facts


@dataclass(frozen=True)
class PlanEvaluation:
    totals: Dict[str, float]  # summed over every run
    emitted: Tuple[str, ...]
    trace: Tuple[Firing, ...]  # leg runs in leg order, then the Commuter run
    fired: Dict[str, int]  # every rule id, count over the whole plan


def evaluate_plan(ruleset: RuleSet, plan: Plan, situation: Situation) -> PlanEvaluation:
    runs: List[RunResult] = []
    for index, leg in enumerate(plan.legs):
        if leg.mode == "walk":
            continue
        runs.append(
            run_rules(ruleset, AGENT_OF_MODE[leg.mode], leg_facts(leg, situation), leg=index)
        )
    runs.append(run_rules(ruleset, "Commuter", commuter_facts(plan, situation)))

    totals: Dict[str, float] = {}
    emitted: List[str] = []
    trace: List[Firing] = []
    fired = {rule_id: 0 for rule_id in ruleset.ids()}
    for run in runs:
        for key, value in run.totals.items():
            totals[key] = totals.get(key, 0.0) + value
        for name in run.emitted:
            if name not in emitted:
                emitted.append(name)
        trace.extend(run.trace)
        for rule_id, count in run.fired.items():
            fired[rule_id] += count
    return PlanEvaluation(totals, tuple(emitted), tuple(trace), fired)