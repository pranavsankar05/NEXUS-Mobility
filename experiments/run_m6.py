"""Run the M6 corridor comparison and write raw, aggregate, chart, and report artifacts.

Run from the repository root with ``python -m experiments.run_m6``.
The evaluation definitions and fixed scenario inputs live in config/m6_experiment.json.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from nexus.agents.service import subgraph
from nexus.corridor import build_corridor_graph, build_metro_fares
from nexus.csp import PlanningContext, Request, make_plan, violations
from nexus.hubs import hubs_near
from nexus.model import NexusModel
from nexus.model_config import load_model_settings
from nexus.planner import load_ruleset, load_weights, plan_journey
from nexus.rules import Situation
from nexus.scoring import rank
from nexus.search import astar, bfs, dijkstra, distance_cost, time_heuristic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "experiments"
CONFIG = ROOT / "config" / "m6_experiment.json"
CONFIG_ORDER = ("C0", "C1", "BFS", "C2", "C3", "C4", "CC")
METRICS = ("minutes", "fare_rupees", "transfers", "walking_minutes", "messages", "runtime_ms")


def central_candidates(model: NexusModel, request: Request, hubs_per_end: int = 3):
    """Deterministic central controller: compute one best route per service network.

    It uses the same four mode networks and time cost as the service agents, but searches
    centrally and does not send CFPs or sample service availability/declines.
    """
    graph, ctx = model.ctx.graph, model.ctx
    filters = {
        "bus": lambda edge: edge.mode == "bus",
        "metro": lambda edge: edge.mode == "metro",
        "auto": lambda edge: edge.mode == "road" and edge.submode == "auto",
        "bike_taxi": lambda edge: edge.mode == "road" and edge.submode == "bike_taxi",
        "cab": lambda edge: edge.mode == "road" and edge.submode == "cab",
        "walk": lambda edge: edge.mode == "walk",
    }
    networks = {name: subgraph(graph, keep) for name, keep in filters.items()}
    cache = {}

    def options(a, b):
        if (a, b) not in cache:
            paths = []
            for network in networks.values():
                found = dijkstra(network, a, b, ctx.time_model.step_minutes)
                if found is not None and found.edges:
                    paths.append(tuple(edge.edge_id for edge in found.edges))
            cache[(a, b)] = sorted(set(paths))
        return cache[(a, b)]

    raw = list(options(request.origin, request.destination))
    near_o = hubs_near(graph, request.origin, hubs_per_end, exclude=(request.destination,))
    near_d = hubs_near(graph, request.destination, hubs_per_end, exclude=(request.origin,))
    origins = [hub for hub in near_o if options(request.origin, hub)]
    destinations = [hub for hub in near_d if options(hub, request.destination)]
    for first_hub in origins:
        for last_hub in destinations:
            if first_hub == last_hub:
                continue
            for first in options(request.origin, first_hub):
                for trunk in options(first_hub, last_hub):
                    for last in options(last_hub, request.destination):
                        raw.append(first + trunk + last)
    plans, all_plans, seen = [], [], set()
    rejected = defaultdict(int)
    for edge_ids in raw:
        if edge_ids in seen:
            continue
        seen.add(edge_ids)
        edges = [graph.edge(edge_id) for edge_id in edge_ids]
        nodes = [request.origin] + [edge.dst for edge in edges]
        if len(set(nodes)) != len(nodes):
            continue
        plan = make_plan(ctx, request.origin, request.depart_min, edges)
        all_plans.append(plan)
        failed = violations(request, plan)
        if failed:
            rejected[failed[0]] += 1
        else:
            plans.append(plan)
    return plans, all_plans, dict(rejected), len(all_plans)


def plan_row(config_id, pair, seed, plan, messages, elapsed_ms, candidates=0):
    if plan is None:
        return {
            "configuration": config_id, "pair_id": pair["id"], "origin": pair["origin"],
            "destination": pair["destination"], "seed": seed, "success": 0,
            "minutes": "", "fare_rupees": "", "transfers": "", "walking_minutes": "",
            "messages": messages, "runtime_ms": round(elapsed_ms, 4), "candidates": candidates,
            "modes": "", "edge_ids": "",
        }
    return {
        "configuration": config_id, "pair_id": pair["id"], "origin": pair["origin"],
        "destination": pair["destination"], "seed": seed, "success": 1,
        "minutes": round(plan.total_minutes, 4), "fare_rupees": round((plan.fare.low + plan.fare.high) / 2, 4),
        "transfers": plan.transfers, "walking_minutes": round(plan.walk_minutes, 4),
        "messages": messages, "runtime_ms": round(elapsed_ms, 4), "candidates": candidates,
        "modes": "+".join(plan.modes), "edge_ids": "|".join(plan.edge_ids()),
    }


def run():
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    model_settings = load_model_settings()
    ruleset, weights = load_ruleset(), load_weights()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in settings["seeds"]:
        for pair in settings["pairs"]:
            graph = build_corridor_graph()
            tm = replace(model_settings.time_model, traffic_level=settings["traffic_level"])
            ctx = PlanningContext(
                graph=graph, time_model=tm, metro_fares=build_metro_fares(),
                surge=model_settings.planning_surge,
                service_unavailability_probability=model_settings.service_unavailability_probability,
                service_decline_probability=model_settings.service_decline_probability,
            )
            request = Request(pair["origin"], pair["destination"], settings["departure_minute"])
            situation = Situation(
                weather=settings["weather"], traffic_level=settings["traffic_level"],
                crowding_level=settings["crowding_level"], priority=settings["priority"],
            )
            # Search-only baselines have no agent messages and no stochastic service outcomes.
            for config_id, search in (
                ("C0", lambda: dijkstra(graph, request.origin, request.destination, distance_cost)),
                ("C1", lambda: astar(
                    graph, request.origin, request.destination, tm.step_minutes,
                    time_heuristic(graph, request.destination, tm),
                )),
                ("BFS", lambda: bfs(graph, request.origin, request.destination, tm.step_minutes)),
            ):
                started = time.perf_counter()
                found = search()
                plan = None if found is None else make_plan(ctx, request.origin, request.depart_min, found.edges)
                elapsed = (time.perf_counter() - started) * 1000
                rows.append(plan_row(config_id, pair, seed, plan, 0, elapsed, int(found is not None)))

            # C2/C3/CC share deterministic centralized mode-offer candidates. C2 disables
            # rule scoring; C3/CC apply the same configured rules and weights.
            central_model = NexusModel(replace(ctx, service_unavailability_probability=0, service_decline_probability=0), seed)
            started = time.perf_counter()
            plans, all_plans, rejected, considered = central_candidates(central_model, request)
            elapsed_candidates = (time.perf_counter() - started) * 1000
            c2 = min(plans, key=lambda p: (p.total_minutes, p.fare.high, p.edge_ids())) if plans else None
            rows.append(plan_row("C2", pair, seed, c2, 0, elapsed_candidates, considered))
            c3_start = time.perf_counter()
            c3_rank = rank(plans, ruleset, situation, weights, top_n=1)
            rows.append(plan_row("C3", pair, seed, c3_rank.top[0].plan if c3_rank.top else None, 0,
                                 elapsed_candidates + (time.perf_counter() - c3_start) * 1000, considered))
            cc_start = time.perf_counter()
            cc_rank = rank(plans, ruleset, situation, weights, top_n=1)
            rows.append(plan_row("CC", pair, seed, cc_rank.top[0].plan if cc_rank.top else None, 0,
                                 (time.perf_counter() - cc_start) * 1000 + elapsed_candidates, considered))

            # C4 runs the actual seeded decentralized planner on the same scenario.
            c4_model = NexusModel(ctx, seed)
            started = time.perf_counter()
            journey = plan_journey(c4_model, request, situation, ruleset, weights, top_n=1)
            rows.append(plan_row("C4", pair, seed, journey.top_plans[0] if journey.top_plans else None,
                                 journey.message_count, (time.perf_counter() - started) * 1000,
                                 journey.candidates.considered))

    raw_path = OUT / "m6_runs.csv"
    fields = ["configuration", "pair_id", "origin", "destination", "seed", "success",
              "minutes", "fare_rupees", "transfers", "walking_minutes", "messages",
              "runtime_ms", "candidates", "modes", "edge_ids"]
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["configuration"]].append(row)
    summaries = []
    for config_id in CONFIG_ORDER:
        group = grouped[config_id]
        record = {"configuration": config_id, "runs": len(group),
                  "success_rate": sum(row["success"] for row in group) / len(group)}
        for metric in METRICS:
            values = [float(row[metric]) for row in group if row["success"] and row[metric] != ""]
            record[metric + "_mean"] = statistics.mean(values) if values else ""
            record[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
        summaries.append(record)
    summary_path = OUT / "m6_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    write_chart(summaries)
    write_report(settings, summaries, len(rows))
    print(f"M6 complete: {len(rows)} runs; outputs in {OUT.relative_to(ROOT)}/")


def write_chart(summaries):
    """Small dependency-free SVG charts for mean time and fare, with SD error bars."""
    colors = ["#64748b", "#3b82f6", "#0f766e", "#94a3b8", "#8b5cf6", "#d97706", "#334155"]
    panels = [("minutes", "Mean journey time (min)"), ("fare_rupees", "Mean fare (Rs)")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="390" viewBox="0 0 1100 390">',
           '<rect width="1000" height="390" fill="#fff"/>']
    for pidx, (metric, title) in enumerate(panels):
        left, top, width, height = (70 + pidx * 490), 70, 420, 250
        vals = [float(s[metric + "_mean"]) for s in summaries if s[metric + "_mean"] != ""]
        max_val = max(vals, default=1) * 1.18 or 1
        svg += [f'<text x="{left}" y="35" font-family="sans-serif" font-size="18" font-weight="bold">{title}</text>',
                f'<path d="M{left} {top}V{top+height}H{left+width}" fill="none" stroke="#64748b"/>']
        for i, row in enumerate(summaries):
            raw = row[metric + "_mean"]
            if raw == "":
                continue
            value = float(raw); sd = float(row[metric + "_sd"] or 0)
            x = left + 38 + i * 63
            bar_h = value / max_val * (height - 20)
            y = top + height - bar_h
            err = sd / max_val * (height - 20)
            svg += [f'<rect x="{x}" y="{y:.1f}" width="34" height="{bar_h:.1f}" fill="{colors[i]}"/>',
                    f'<path d="M{x+17} {max(top,y-err):.1f}V{min(top+height,y+err):.1f} M{x+10} {max(top,y-err):.1f}H{x+24} M{x+10} {min(top+height,y+err):.1f}H{x+24}" stroke="#111827"/>',
                    f'<text x="{x+17}" y="{top+height+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{row["configuration"]}</text>',
                    f'<text x="{x+17}" y="{y-6:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10">{value:.1f}</text>']
    svg.append('<text x="70" y="375" font-family="sans-serif" font-size="12" fill="#475569">Error bars show ±1 sample standard deviation across successful pair/seed runs.</text>')
    svg.append('</svg>')
    (OUT / "m6_charts.svg").write_text("\n".join(svg), encoding="utf-8")


def write_report(settings, summaries, run_count):
    lines = ["# M6 South Bengaluru corridor evaluation", "",
             f"Generated from {run_count} runs: {len(settings['pairs'])} trip pairs × {len(settings['seeds'])} seeds × six primary configurations, plus the BFS reference baseline.",
             "", "Inputs: departure 12:00, balanced priority, " + settings["weather"] +
             f" weather, traffic {settings['traffic_level']:.1f}, crowding {settings['crowding_level']:.1f}.",
             "", "## Results", "", "Mean ± sample standard deviation; times, fares, transfers, and walking use successful plans only. Success rate uses all scheduled runs.",
             "", "| Config | Success | Time (min) | Fare (Rs) | Transfers | Walking (min) | Messages | Runtime (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(mean, sd, digits=2):
        if mean == "": return "—"
        return f"{float(mean):.{digits}f} ± {float(sd):.{digits}f}"
    for row in summaries:
        lines.append("| {configuration} | {success:.0%} | {time} | {fare} | {transfers} | {walking} | {messages} | {runtime} |".format(
            configuration=row["configuration"], success=row["success_rate"],
            time=fmt(row["minutes_mean"], row["minutes_sd"]), fare=fmt(row["fare_rupees_mean"], row["fare_rupees_sd"]),
            transfers=fmt(row["transfers_mean"], row["transfers_sd"]), walking=fmt(row["walking_minutes_mean"], row["walking_minutes_sd"]),
            messages=fmt(row["messages_mean"], row["messages_sd"], 1), runtime=fmt(row["runtime_ms_mean"], row["runtime_ms_sd"], 2)))
    lines += ["", "## Configuration definitions", ""]
    lines += [f"- **{key}:** {value}" for key, value in settings["configurations"].items()]
    lines += ["", "BFS is shown as the additional reference baseline requested for M6; it is not part of the C0–C4/CC configuration ladder.",
              "", "## Interpretation and limits", "",
              "C0 optimizes distance, so its reported travel time and fare are outcomes rather than objectives. C1 optimizes the configured expected-time model. C2–C4 and CC use mode-specific offer candidates with up to three nearby metro hubs at each end; they do not enumerate every possible path. C2 selects fastest after CSP filtering; C3 and CC use the current placeholder balanced weights and rule values, which have not been calibrated.",
              "", "C4 is the only configuration with seeded service declines/unavailability and CFP message traffic. CC and the ablations are deterministic centralized planning runs; their message count is zero. Runtime is measured in-process and is sensitive to the machine/load. Metrics describe this graph and the assumptions documented in `nexus/corridor.py`, not observed city performance.",
              "", "The runner reports mean and sample standard deviation. No paired significance test is included. Raw per-run routes and measurements are in `m6_runs.csv`; aggregate values are in `m6_summary.csv`; the SVG chart is `m6_charts.svg`.", ""]
    (OUT / "m6_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
