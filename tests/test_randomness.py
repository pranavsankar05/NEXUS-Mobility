from nexus.csp import PlanningContext
from nexus.fares import MetroFareTable
from nexus.model import NexusModel
from nexus.randomness import RandomStreams
from nexus.search import TimeModel
from nexus.toy import build_toy_graph


def test_named_random_streams_are_repeatable_and_independent():
    streams = RandomStreams(17)
    expected = streams.value("availability", "Auto", 12)

    for event_number in range(10):
        streams.scenario_value("rain", event_number)
    streams.execution_value("candidate-1", 7)
    assert streams.value("availability", "Auto", 12) == expected
    assert RandomStreams(17).value("availability", "Auto", 12) == expected
    assert RandomStreams(17).scenario_value("rain", 12) != expected


def _model(seed, unavailability=0.0, decline=0.0):
    ctx = PlanningContext(
        build_toy_graph(),
        TimeModel(),
        MetroFareTable({("m1", "m2"): 30.0, ("m2", "m3"): 20.0}),
        service_unavailability_probability=unavailability,
        service_decline_probability=decline,
    )
    return NexusModel(ctx, seed=seed)


def test_random_unavailability_is_seeded_by_service_and_minute():
    first = _model(5, unavailability=1.0).commuter.negotiate("p1", "p3", 720)
    second = _model(5, unavailability=1.0).commuter.negotiate("p1", "p3", 720)

    assert first == second
    assert {decline.sender for decline in first.declines} == {"Bus", "Metro", "Auto", "OnDemand"}
    assert all(decline.reason == "seeded unavailability" for decline in first.declines)


def test_seeded_random_declines_are_distinct_from_unavailability():
    result = _model(5, decline=1.0).commuter.negotiate("p1", "p3", 720)

    assert {decline.sender for decline in result.declines} == {"Bus", "Metro", "Auto", "OnDemand"}
    assert all(decline.reason == "seeded random decline" for decline in result.declines)
