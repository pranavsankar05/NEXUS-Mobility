"""Scoring and selection for NEXUS-Mobility (spec sections 3, 8 and 9). Pure Python, no Mesa.

Lower score is better. Each plan gets six raw terms:
  time         total minutes plus extra pickup minutes from rules
  fare         midpoint of the fare range (ASSUMPTION: ranking uses the midpoint,
               budget checks in the CSP still use the high end)
  transfers    number of transfers
  walking      total walking minutes
  comfort      rule penalties weather + route + crowding
  reliability  rule totals reliability + availability + price_risk (negative = bonus)

Every term is min-max normalised across ALL candidates (0 = best candidate, 1 = worst).
A term where all candidates tie is 0 for everyone. The score is the sum of
weight * normalised term, with weights normalised to sum to 1, so a score is in [0, 1].
The preset (and so the weights) is situation.priority. Weights are PLACEHOLDERS in
config/weights.yaml.

Selection. Plans are sorted by (score, minutes, edge ids). The top plans are chosen for
diversity: go down the list and take the first plan of each main mode until top_n are
taken, then fill the remaining slots with the next best plans. The main mode of a plan
is the vehicle mode with the most km (ASSUMPTION), or "walk" for a walk-only plan.

Bike taxi policy (spec section 3, rules R01, R10):
  Cheapest priority: bike taxi plans compete in the top list.
  Any other priority: bike taxi plans are left out of the top list and the best one is
  offered as a separate suggestion.
  A plan that the rules flag as not_recommended (heavy rain) never enters the top list.
  It can still appear as a suggestion, flagged, with the reasons.
  ASSUMPTION: if no other plan is left, unflagged bike taxi plans go in the top list.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import yaml

from nexus.csp import Plan
from nexus.rules import PRESETS, PlanEvaluation, RuleSet, Situation, evaluate_plan

TERMS = ("time", "fare", "transfers", "walking", "comfort", "reliability")
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parents[1] / "config" / "weights.yaml"
TIE_EPS = 1e-12
SUGGESTION_RULES = ("R01", "R10b")  # reasons shown with a bike taxi suggestion


# ---- weights ---------------------------------------------------------


@dataclass(frozen=True)
class Weights:
    """Per preset weights, already normalised to sum to 1."""

    presets: Mapping[str, Mapping[str, float]]

    @classmethod
    def from_dict(cls, data: Mapping) -> "Weights":
        if "terms" in data and tuple(data["terms"]) != TERMS:
            raise ValueError(f"terms must be exactly {TERMS}")
        raw = data["presets"]
        if set(raw) != set(PRESETS):
            raise ValueError(f"presets must be exactly {PRESETS}")
        presets: Dict[str, Dict[str, float]] = {}
        for name, weights in raw.items():
            if set(weights) != set(TERMS):
                raise ValueError(f"preset {name!r} needs exactly the terms {TERMS}")
            for term, value in weights.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"preset {name!r}: weight for {term!r} must be a number")
                if value < 0:
                    raise ValueError(f"preset {name!r}: weight for {term!r} must be >= 0")
            total = sum(weights.values())
            if total <= 0:
                raise ValueError(f"preset {name!r}: weights must not all be zero")
            presets[name] = {term: weights[term] / total for term in TERMS}
        return cls(presets)

    @classmethod
    def load_yaml(cls, path=DEFAULT_WEIGHTS_PATH) -> "Weights":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def for_preset(self, name: str) -> Dict[str, float]:
        try:
            return dict(self.presets[name])
        except KeyError:
            raise KeyError(f"unknown preset {name!r}") from None


# ---- terms -----------------------------------------------------------


def raw_terms(plan: Plan, evaluation: PlanEvaluation) -> Dict[str, float]:
    totals = evaluation.totals
    return {
        "time": plan.total_minutes + totals.get("extra_pickup_min", 0.0),
        "fare": (plan.fare.low + plan.fare.high) / 2.0,
        "transfers": float(plan.transfers),
        "walking": plan.walk_minutes,
        "comfort": totals.get("weather", 0.0) + totals.get("route", 0.0) + totals.get("crowding", 0.0),
        "reliability": (
            totals.get("reliability", 0.0)
            + totals.get("availability", 0.0)
            + totals.get("price_risk", 0.0)
        ),
    }


def normalise_terms(raws: Sequence[Mapping[str, float]]) -> List[Dict[str, float]]:
    """Min-max per term across the candidates. A term where all tie is 0."""
    out: List[Dict[str, float]] = [{} for _ in raws]
    for term in TERMS:
        values = [raw[term] for raw in raws]
        if not values:
            continue
        low, high = min(values), max(values)
        for index, value in enumerate(values):
            out[index][term] = 0.0 if high - low <= TIE_EPS else (value - low) / (high - low)
    return out


def main_mode(plan: Plan) -> str:
    km: Dict[str, float] = {}
    for leg in plan.vehicle_legs:
        km[leg.mode] = km.get(leg.mode, 0.0) + leg.dist_km
    if not km:
        return "walk"
    return min(km, key=lambda mode: (-km[mode], mode))


# ---- ranking ---------------------------------------------------------


@dataclass(frozen=True)
class ScoredPlan:
    plan: Plan
    evaluation: PlanEvaluation
    raw: Dict[str, float]
    normalised: Dict[str, float]
    score: float
    main_mode: str


@dataclass(frozen=True)
class Suggestion:
    scored: ScoredPlan
    not_recommended: bool
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class Ranking:
    preset: str
    weights: Dict[str, float]  # the normalised weights used
    top: Tuple[ScoredPlan, ...]  # best first
    suggestions: Tuple[Suggestion, ...]
    scored: Tuple[ScoredPlan, ...]  # every candidate, best first


def _order(scored: ScoredPlan) -> tuple:
    return (scored.score, scored.plan.total_minutes, scored.plan.edge_ids())


def _has_bike_taxi(scored: ScoredPlan) -> bool:
    return "bike_taxi" in scored.plan.modes


def _flagged(scored: ScoredPlan) -> bool:
    return "not_recommended" in scored.evaluation.emitted


def _select_diverse(ordered: Sequence[ScoredPlan], top_n: int) -> List[ScoredPlan]:
    chosen: List[int] = []
    seen_modes = set()
    for index, scored in enumerate(ordered):
        if scored.main_mode not in seen_modes:
            seen_modes.add(scored.main_mode)
            chosen.append(index)
            if len(chosen) == top_n:
                break
    if len(chosen) < top_n:
        for index in range(len(ordered)):
            if index not in chosen:
                chosen.append(index)
                if len(chosen) == top_n:
                    break
    return sorted((ordered[i] for i in chosen), key=_order)


def _suggest(scored: ScoredPlan) -> Suggestion:
    reasons: List[str] = []
    for firing in scored.evaluation.trace:
        if firing.rule_id in SUGGESTION_RULES and firing.reason not in reasons:
            reasons.append(firing.reason)
    return Suggestion(scored, _flagged(scored), tuple(reasons))


def rank(
    plans: Iterable[Plan],
    ruleset: RuleSet,
    situation: Situation,
    weights: Weights,
    top_n: int = 3,
) -> Ranking:
    if top_n < 1:
        raise ValueError("top_n must be >= 1")
    candidates = list(plans)
    used = weights.for_preset(situation.priority)
    if not candidates:
        return Ranking(situation.priority, used, (), (), ())

    evaluations = [evaluate_plan(ruleset, plan, situation) for plan in candidates]
    raws = [raw_terms(plan, ev) for plan, ev in zip(candidates, evaluations)]
    norms = normalise_terms(raws)
    scored = [
        ScoredPlan(
            plan=plan,
            evaluation=ev,
            raw=raw,
            normalised=norm,
            score=sum(used[term] * norm[term] for term in TERMS),
            main_mode=main_mode(plan),
        )
        for plan, ev, raw, norm in zip(candidates, evaluations, raws, norms)
    ]
    scored.sort(key=_order)

    bikes = [s for s in scored if _has_bike_taxi(s)]
    others = [s for s in scored if not _has_bike_taxi(s)]
    recommended_bikes = [s for s in bikes if not _flagged(s)]
    flagged_bikes = [s for s in bikes if _flagged(s)]
    if situation.priority == "cheapest" or not others:
        main = sorted(others + recommended_bikes, key=_order)
        leftover = flagged_bikes
    else:
        main = others
        leftover = bikes

    top = _select_diverse(main, top_n)
    suggestions: Tuple[Suggestion, ...] = ()
    if leftover:
        best = min(leftover, key=lambda s: (_flagged(s),) + _order(s))
        suggestions = (_suggest(best),)
    return Ranking(situation.priority, used, tuple(top), suggestions, tuple(scored))