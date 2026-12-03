"""One call from a request to ranked plans (spec section 4, plan request flow). M4 core.

plan_journey runs the whole pipeline on a Mesa model:
  1. the Commuter sends CFPs and sub-CFPs, the service agents bid (plan_candidates)
  2. the CSP hard constraints filter the candidates (done inside plan_candidates)
  3. the rule engine evaluates every candidate (inside rank)
  4. scoring ranks them and picks the diverse top plans and suggestions (rank)
  5. plain-language explanations are built from the plan and its rule firings

When no plan is feasible, the candidates already discovered by the Commuter supply
"what would change this" hints; no second graph search is needed.
Pure Python apart from the model it is given. The API step calls this function.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import yaml

from nexus.agents.commuter import Candidates
from nexus.csp import Leg, Plan, Relaxation, Request, _RELAXABLE, violations
from nexus.fares import Fare
from nexus.graph import Graph
from nexus.hubs import DEFAULT_HUBS_PER_END
from nexus.rules import RuleSet, Situation
from nexus.scoring import Ranking, ScoredPlan, Suggestion, Weights, rank

ROOT = Path(__file__).resolve().parent.parent
LEG_NAMES = {
    "walk": "Walk",
    "bus": "Bus",
    "metro": "Metro",
    "auto": "Auto",
    "bike_taxi": "Bike taxi",
    "cab": "Cab",
}
RELAX_UNITS = {
    "budget": "rupees more budget",
    "walking": "minutes more walking",
    "transfers": "more transfer(s)",
    "time": "minutes more time",
}


def load_ruleset(path=None) -> RuleSet:
    source = Path(path) if path else ROOT / "rules" / "rules.json"
    return RuleSet.from_dict(json.loads(source.read_text(encoding="utf-8")))


def load_weights(path=None) -> Weights:
    source = Path(path) if path else ROOT / "config" / "weights.yaml"
    return Weights.from_dict(yaml.safe_load(source.read_text(encoding="utf-8")))


# ---- text -------------------------------------------------------------


def format_fare(fare: Fare) -> str:
    amount = f"Rs {fare.low:.0f}" if fare.low == fare.high else f"Rs {fare.low:.0f} to {fare.high:.0f}"
    return amount + (" (Estimated)" if fare.estimated else "")


def describe_leg(graph: Graph, leg: Leg) -> str:
    route = f" {leg.route_id}" if leg.route_id else ""
    return (
        f"{LEG_NAMES[leg.mode]}{route} from {graph.node(leg.start_node).name} "
        f"to {graph.node(leg.end_node).name} ({leg.minutes:.0f} min)"
    )


def describe_plan(graph: Graph, plan: Plan) -> str:
    if not plan.legs:
        return "Already at the destination"
    return "; ".join(describe_leg(graph, leg) for leg in plan.legs)


@dataclass(frozen=True)
class Explanation:
    position: int  # 1 = best
    plan: Plan
    lines: Tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class TransferFallback:
    transfer: int
    node_id: str
    after_edge_count: int
    plan: Optional[Plan]


def explain_plan(graph: Graph, scored: ScoredPlan, position: int, weights) -> Explanation:
    plan, ev = scored.plan, scored.evaluation
    lines = [
        f"Option {position}: {describe_plan(graph, plan)}.",
        f"Total {plan.total_minutes:.0f} min, fare {format_fare(plan.fare)}, "
        f"{plan.transfers} transfer(s), {plan.walk_minutes:.0f} min walking.",
    ]
    parts = sorted(
        ((weights[term] * value, term) for term, value in scored.normalised.items()),
        reverse=True,
    )
    penalties = [f"{term} ({amount:.2f})" for amount, term in parts if amount > 0][:2]
    lines.append(
        f"Score {scored.score:.3f} (lower is better). "
        + (f"Largest penalty terms: {', '.join(penalties)}." if penalties else "No penalty terms.")
    )
    fired = [f"{rule_id} x{count}" for rule_id, count in sorted(ev.fired.items()) if count > 0]
    if fired:
        lines.append(f"Rules fired: {', '.join(fired)}.")
    if ev.emitted:
        lines.append(f"Flags: {', '.join(ev.emitted)}.")
    return Explanation(position, plan, tuple(lines))


def explain_suggestion(graph: Graph, suggestion: Suggestion) -> str:
    text = f"Suggestion: {describe_plan(graph, suggestion.scored.plan)}."
    text += f" Total {suggestion.scored.plan.total_minutes:.0f} min, fare {format_fare(suggestion.scored.plan.fare)}."
    if suggestion.not_recommended:
        text += " Not recommended"
        text += f": {'; '.join(suggestion.reasons)}." if suggestion.reasons else "."
    return text


def explain_relaxation(graph: Graph, hint: Relaxation) -> str:
    return (
        f"What would change this: {hint.needed:.0f} {RELAX_UNITS[hint.constraint]} "
        f"would make this possible: {describe_plan(graph, hint.plan)}."
    )


# ---- pipeline ---------------------------------------------------------


@dataclass(frozen=True)
class JourneyPlan:
    request: Request
    candidates: Candidates
    ranking: Ranking
    explanations: Tuple[Explanation, ...]  # one per top plan, same order
    fallbacks: Tuple[Tuple[TransferFallback, ...], ...]  # one group per top plan
    suggestion_notes: Tuple[str, ...]
    relaxations: Tuple[Relaxation, ...]  # only when no plan is feasible
    relaxation_notes: Tuple[str, ...]
    message_count: int  # messages the planning call added to the log

    @property
    def top_plans(self) -> Tuple[Plan, ...]:
        return tuple(scored.plan for scored in self.ranking.top)


def plan_journey(
    model,
    request: Request,
    situation: Situation,
    ruleset: RuleSet,
    weights: Weights,
    top_n: int = 3,
    hubs_per_end: int = DEFAULT_HUBS_PER_END,
) -> JourneyPlan:
    graph = model.ctx.graph
    start_message_count = len(model.log)
    candidates = model.commuter.plan_candidates(request, hubs_per_end)
    ranking = rank(candidates.plans, ruleset, situation, weights, top_n)
    relaxations: Tuple[Relaxation, ...] = ()
    if not candidates.plans:
        hints = []
        for name, field_name, needed_by in _RELAXABLE:
            if getattr(request, field_name) is None:
                continue
            relaxed = replace(request, **{field_name: None})
            eligible = [plan for plan in candidates.all_plans if not violations(relaxed, plan)]
            if not eligible:
                continue
            best = min(
                eligible,
                key=lambda plan: (needed_by(plan, request), plan.total_minutes, plan.edge_ids()),
            )
            hints.append(Relaxation(name, max(0.0, needed_by(best, request)), best))
        relaxations = tuple(hints)
    fallbacks = tuple(
        _transfer_fallbacks(
            model, scored.plan, ranking.scored, request, situation, ruleset,
            weights, hubs_per_end,
        )
        for scored in ranking.top
    )
    candidates = replace(
        candidates,
        messages=len(model.log) - start_message_count,
        sub_cfps=len({
            message.cfp_id for message in model.log.messages()[start_message_count:]
            if message.kind == "CFP"
        }),
    )
    return JourneyPlan(
        request=request,
        candidates=candidates,
        ranking=ranking,
        explanations=tuple(
            explain_plan(graph, scored, i, ranking.weights)
            for i, scored in enumerate(ranking.top, start=1)
        ),
        fallbacks=fallbacks,
        suggestion_notes=tuple(explain_suggestion(graph, s) for s in ranking.suggestions),
        relaxations=relaxations,
        relaxation_notes=tuple(explain_relaxation(graph, hint) for hint in relaxations),
        message_count=candidates.messages,
    )


def _transfer_fallbacks(
    model,
    plan: Plan,
    ranked_candidates,
    request: Request,
    situation: Situation,
    ruleset: RuleSet,
    weights: Weights,
    hubs_per_end: int,
) -> Tuple[TransferFallback, ...]:
    """Find the best feasible alternate continuation after each vehicle transfer.

    A candidate qualifies only when it follows the selected plan through the
    arriving vehicle leg, so its alternate suffix is available at that transfer.
    """
    prefix = []
    transfer_number = 0
    fallbacks = []
    vehicle_legs = [i for i, leg in enumerate(plan.legs) if leg.mode != "walk"]
    for leg_index, leg in enumerate(plan.legs):
        prefix.extend(edge.edge_id for edge in leg.edges)
        if leg_index not in vehicle_legs[:-1]:
            continue
        transfer_number += 1
        prefix_ids = tuple(prefix)
        chosen = next(
            (
                candidate.plan
                for candidate in ranked_candidates
                if candidate.plan.edge_ids()[: len(prefix_ids)] == prefix_ids
                and candidate.plan.edge_ids() != plan.edge_ids()
            ),
            None,
        )
        after_edge_count = len(prefix_ids)
        if chosen is None:
            prefix_legs = plan.legs[: leg_index + 1]
            prefix_minutes = sum(part.minutes for part in prefix_legs)
            prefix_fare = sum(part.fare.high for part in prefix_legs)
            prefix_walk = sum(part.minutes for part in prefix_legs if part.mode == "walk")
            prefix_vehicles = sum(part.mode != "walk" for part in prefix_legs)
            suffix_request = replace(
                request,
                origin=leg.end_node,
                depart_min=request.depart_min + prefix_minutes,
                max_budget=(
                    None if request.max_budget is None
                    else max(0.0, request.max_budget - prefix_fare)
                ),
                max_time_min=(
                    None if request.max_time_min is None
                    else max(0.0, request.max_time_min - prefix_minutes)
                ),
                max_transfers=(
                    None if request.max_transfers is None
                    else max(0, request.max_transfers - prefix_vehicles)
                ),
                walk_limit_min=(
                    None if request.walk_limit_min is None
                    else max(0.0, request.walk_limit_min - prefix_walk)
                ),
            )
            suffix_candidates = model.commuter.plan_candidates(suffix_request, hubs_per_end)
            visited = {plan.origin}
            for edge in (edge for part in prefix_legs for edge in part.edges):
                visited.add(edge.dst)
            eligible = []
            for suffix in suffix_candidates.plans:
                suffix_nodes = {suffix.origin}
                suffix_nodes.update(
                    edge.dst for suffix_leg in suffix.legs for edge in suffix_leg.edges
                )
                if not ((suffix_nodes - {leg.end_node}) & visited):
                    eligible.append(suffix)
            suffix_situation = replace(
                situation, max_time_min=suffix_request.max_time_min
            )
            suffix_ranking = rank(eligible, ruleset, suffix_situation, weights, top_n=1)
            if suffix_ranking.top:
                chosen = suffix_ranking.top[0].plan
                after_edge_count = 0
        fallbacks.append(
            TransferFallback(transfer_number, leg.end_node, after_edge_count, chosen)
        )
    return tuple(fallbacks)
