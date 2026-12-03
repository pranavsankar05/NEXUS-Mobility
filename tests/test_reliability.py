import pytest

from nexus.csp import PlanningContext, make_plan
from nexus.fares import MetroFareTable
from nexus.randomness import RandomStreams
from nexus.reliability import estimate_reliability
from nexus.search import TimeModel
from nexus.toy import build_toy_graph


def make_two_line_plan():
    graph = build_toy_graph()
    context = PlanningContext(
        graph,
        TimeModel(),
        MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0}),
    )
    edges = [
        graph.edge(edge_id)
        for edge_id in (
            "walk_p1_m1_ab",
            "metro_pink_m1_m2_ab",
            "metro_yellow_m2_m3_ab",
            "walk_m3_p3_ab",
        )
    ]
    return graph, make_plan(context, "p1", 720, edges)


def test_reliability_rollouts_are_seeded_and_report_requested_metrics():
    graph, plan = make_two_line_plan()
    first = estimate_reliability(
        plan, graph, RandomStreams(31), rollouts=100, arrive_by_min=850
    )
    second = estimate_reliability(
        plan, graph, RandomStreams(31), rollouts=100, arrive_by_min=850
    )

    assert first == second
    assert first.simulated and first.sample_count == 100
    assert 0.0 <= first.on_time_probability <= 1.0
    assert 0.0 <= first.missed_connection_probability <= 1.0
    assert first.time_p10_min <= first.time_p90_min
    assert first.fare_p10 <= first.fare_p90
    assert first.leave_by_min == pytest.approx(850 - first.time_p90_min)
    assert first.assumptions


def test_reliability_without_arrive_by_still_reports_variability():
    graph, plan = make_two_line_plan()
    result = estimate_reliability(plan, graph, RandomStreams(8), rollouts=20)

    assert result.on_time_probability is None
    assert result.leave_by_min is None
    assert result.time_p90_min >= result.time_p10_min
