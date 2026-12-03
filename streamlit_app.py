"""Interactive Streamlit viewer for the South Bengaluru Mesa journey simulation.

Run with ``streamlit run streamlit_app.py`` from the repository root.
"""

from dataclasses import replace
from datetime import time
import json

import pandas as pd
import streamlit as st

from nexus.corridor import build_corridor_graph, build_metro_fares
from nexus.csp import PlanningContext, Request
from nexus.model import NexusModel
from nexus.model_config import load_model_settings
from nexus.messages import Award, Bid, CFP, Counter, Decline
from nexus.planner import load_ruleset, load_weights, plan_journey
from nexus.rules import PRESETS, WEATHER, Situation
from nexus.simulation import JourneySimulation


st.set_page_config(page_title="NEXUS · Mesa simulation", page_icon="🚌", layout="wide")


@st.cache_resource
def load_world():
    graph = build_corridor_graph()
    settings = load_model_settings()
    return graph, settings, build_metro_fares(), load_ruleset(), load_weights()


graph, settings, metro_fares, ruleset, weights = load_world()
places = sorted((node for node in graph.nodes() if node.kind == "place"), key=lambda n: n.name)
place_name = {node.node_id: node.name for node in places}


def clock_label(minutes):
    total_minutes = int(round(minutes)) % (24 * 60)
    hour, minute = divmod(total_minutes, 60)
    return f"{hour % 12 or 12}:{minute:02d} {'AM' if hour < 12 else 'PM'}"


def route_label(edge_ids):
    edges = [graph.edge(edge_id) for edge_id in edge_ids]
    if not edges:
        return "a walking route"
    node_ids = [edges[0].src, *(edge.dst for edge in edges)]
    names = [place_name.get(node_id, graph.node(node_id).name) for node_id in node_ids]
    if len(names) > 6:
        names = [*names[:3], "…", *names[-2:]]
    return " → ".join(names)


def readable_negotiation(model):
    """Turn the message protocol records into a plain-language transcript."""
    transcript = []
    for sequence, message in enumerate(model.log.messages(), start=1):
        if isinstance(message, CFP):
            origin_name = place_name.get(message.origin, graph.node(message.origin).name)
            destination_name = place_name.get(message.destination, graph.node(message.destination).name)
            text = (
                f"The Commuter asked {message.receiver} for a route from {origin_name} "
                f"to {destination_name}, departing at {clock_label(message.depart_min)}."
            )
        elif isinstance(message, Bid):
            fare = f"₹{message.fare_low:.0f}–₹{message.fare_high:.0f}"
            estimate = " (estimated fare)" if message.estimated else ""
            text = (
                f"{message.sender} offered a route via {route_label(message.edge_ids)}: "
                f"about {message.minutes:.0f} minutes, {fare}{estimate}."
            )
        elif isinstance(message, Decline):
            reason = message.reason.replace("; ", "; ")
            text = f"{message.sender} could not offer a route: {reason}."
        elif isinstance(message, Counter):
            requests = []
            if message.max_fare is not None:
                requests.append(f"fare no higher than ₹{message.max_fare:.0f}")
            if message.max_minutes is not None:
                requests.append(f"travel time no longer than {message.max_minutes:.0f} minutes")
            text = f"The Commuter asked {message.receiver} to reconsider with a {' and '.join(requests)}."
        elif isinstance(message, Award):
            text = (
                f"The Commuter selected {message.receiver}'s offer: "
                f"{route_label(message.edge_ids)}."
            )
        else:
            text = f"{message.sender} sent {message.kind} to {message.receiver}."
        transcript.append({
            "#": sequence,
            "Mesa minute": f"{message.minute:.0f}",
            "Message": message.kind,
            "From": message.sender,
            "To": message.receiver,
            "What happened": text,
        })
    return transcript


def readable_events(simulation):
    events = []
    for row in simulation.log.rows():
        cause = row["detail"]
        details = json.loads(cause)
        event = details.get("cause", "event").replace("_", " ").capitalize()
        target = details.get("target", "the journey").replace("_", " ")
        if event == "Delay":
            description = f"A {details.get('delay_min', 0):.0f}-minute delay was applied to {target}."
        elif event == "Surge":
            description = f"A {details.get('value', 1):.1f}× fare surge was applied to {target}."
        elif event == "Rain":
            severity = "heavy rain" if details.get("value") == 2.0 else "rain"
            description = f"Weather changed to {severity} for the journey."
        elif event == "Closure":
            description = f"A closure was applied to {target}; the journey is marked disrupted when that leg is reached."
        else:
            description = f"{event} affected {target}."
        events.append({"Mesa minute": f"{row['minute']:.1f}", "Update": description})
    return events


def event_targets(simulation, cause):
    """List valid event targets from legs that have not yet been traveled."""
    remaining_legs = simulation.plan.legs[simulation.leg_index:]
    targets = {}

    def add(value, label):
        targets.setdefault(value, label)

    for leg in remaining_legs:
        mode = leg.mode
        mode_name = mode.replace("_", " ").title()
        if cause == "surge":
            if mode in {"bike_taxi", "cab"}:
                add(mode, f"All remaining {mode_name} legs")
            continue

        add(mode, f"All remaining {mode_name} legs")
        if leg.route_id:
            add(leg.route_id, f"{mode_name} route {leg.route_id}")
        for edge in leg.edges:
            start = graph.node(edge.src).name
            end = graph.node(edge.dst).name
            label = f"{mode_name}: {start} to {end}"
            if edge.route_id:
                label += f" · {edge.route_id}"
            add(edge.edge_id, label)

    return [(label, value) for value, label in targets.items()]

st.title("NEXUS Mobility")
st.caption("Mesa journey simulation · South Bengaluru pilot corridor")

with st.sidebar:
    st.header("Journey setup")
    origin = st.selectbox("From", places, format_func=lambda node: node.name, index=0)
    destination_options = [node for node in places if node.node_id != origin.node_id]
    destination = st.selectbox(
        "To", destination_options, format_func=lambda node: node.name,
        index=min(3, len(destination_options) - 1),
    )
    depart_at = st.time_input("Departure", value=time(12, 0))
    priority = st.selectbox("Route priority", PRESETS, index=3)
    weather = st.selectbox("Weather", WEATHER)
    traffic = st.slider("Traffic", 0.0, 1.0, 0.2, 0.1)
    crowding = st.slider("Crowding", 0.0, 1.0, 0.2, 0.1)
    seed = st.number_input("Scenario seed", min_value=0, step=1, value=7)
    if st.button("Find routes", type="primary", use_container_width=True):
        depart_min = depart_at.hour * 60 + depart_at.minute
        context = PlanningContext(
            graph,
            replace(settings.time_model, traffic_level=traffic),
            metro_fares,
            surge=settings.planning_surge,
            service_unavailability_probability=settings.service_unavailability_probability,
            service_decline_probability=settings.service_decline_probability,
        )
        request = Request(origin.node_id, destination.node_id, depart_min)
        situation = Situation(
            weather=weather, traffic_level=traffic, crowding_level=crowding, priority=priority
        )
        model = NexusModel(context, seed=int(seed))
        result = plan_journey(model, request, situation, ruleset, weights, top_n=3)
        st.session_state.planned = (model, result, situation, request, int(seed))
        st.session_state.selected_plan_index = 0
        st.session_state.simulation = None
        st.session_state.history = []

if "planned" not in st.session_state:
    st.info("Choose a corridor trip and select **Find routes** to create a Mesa planning run.")
    st.stop()

model, result, situation, request, run_seed = st.session_state.planned
if not result.top_plans:
    st.warning("No feasible plans were found for this request.")
    st.write("Relaxation hints", result.relaxation_notes or "No relaxation suggestions.")
    st.stop()

plans = result.top_plans
if st.session_state.get("selected_plan_index", 0) >= len(plans):
    st.session_state.selected_plan_index = 0

st.subheader("Choose a route")
route_cards = st.columns(min(3, len(plans)))
for index, (card, plan) in enumerate(zip(route_cards, plans)):
    selected = st.session_state.selected_plan_index == index
    modes = " → ".join(dict.fromkeys(leg.mode.replace("_", " ").title() for leg in plan.legs))
    fare = f"₹{plan.fare.low:.0f}" if plan.fare.low == plan.fare.high else f"₹{plan.fare.low:.0f}–₹{plan.fare.high:.0f}"
    with card:
        with st.container(border=True):
            title = "Recommended" if index == 0 else f"Option {index + 1}"
            st.markdown(f"#### {title}")
            st.caption(modes or "Direct journey")
            metrics = st.columns(2)
            metrics[0].metric("Time", f"{plan.total_minutes:.0f} min")
            metrics[1].metric("Fare", fare)
            st.caption(f"{plan.transfers} transfer(s) · {plan.walk_minutes:.0f} min walking")
            if st.button(
                "Selected" if selected else "Choose route",
                key=f"choose_route_{index}",
                type="primary" if selected else "secondary",
                use_container_width=True,
                disabled=selected,
            ):
                st.session_state.selected_plan_index = index
                st.session_state.simulation = None
                st.session_state.history = []
                st.rerun()

selected_index = st.session_state.selected_plan_index
selected_plan = plans[selected_index]

col_map, col_info = st.columns([1.35, 1])
with col_map:
    st.subheader("Corridor map")
    points = []
    for leg in selected_plan.legs:
        for node_id in (leg.start_node, leg.end_node):
            node = graph.node(node_id)
            points.append({"lat": node.lat, "lon": node.lon})
    if points:
        # Unique consecutive points keep the route path readable at corridor scale.
        route_points = [points[0]]
        for point in points[1:]:
            if point != route_points[-1]:
                route_points.append(point)
        st.map(pd.DataFrame(route_points), latitude="lat", longitude="lon")
    else:
        node = graph.node(selected_plan.origin)
        st.map(pd.DataFrame([{"lat": node.lat, "lon": node.lon}]), latitude="lat", longitude="lon")

with col_info:
    st.subheader("Mesa planning run")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Services", len(model.services))
    metric_cols[1].metric("Negotiation messages", result.message_count)
    metric_cols[2].metric("Feasible plans", len(result.top_plans))
    st.markdown(f"**{place_name.get(request.origin, request.origin)} → {place_name.get(request.destination, request.destination)}**")
    st.caption(f"Seed {run_seed} · {situation.weather.replace('_', ' ')} · {situation.priority}")
    st.markdown("#### Selected route")
    for index, leg in enumerate(selected_plan.legs, start=1):
        mode = leg.mode.replace("_", " ").title()
        route = f" · {leg.route_id}" if leg.route_id else ""
        st.write(f"{index}. **{mode}{route}** — {graph.node(leg.start_node).name} to {graph.node(leg.end_node).name} · {leg.minutes:.0f} min")
    for explanation in result.explanations:
        if explanation.plan == selected_plan:
            st.caption(explanation.text)
            break

start_col, play_col, step_col = st.columns(3)
with start_col:
    if st.button("Start selected journey", type="primary", use_container_width=True):
        st.session_state.simulation = JourneySimulation(
            simulation_id=f"streamlit-{run_seed}", plan=selected_plan, graph=graph, seed=run_seed,
            request=request, situation=situation, time_noise_sigma=settings.execution_noise_sigma,
            weather=situation.weather,
        )
        st.session_state.history = [
            {"Elapsed minutes": 0.0, "Remaining minutes": selected_plan.total_minutes}
        ]
with play_col:
    if st.button("▶ Play to arrival", use_container_width=True):
        simulation = st.session_state.get("simulation")
        if simulation is None or simulation.status != "in_progress":
            simulation = JourneySimulation(
                simulation_id=f"streamlit-{run_seed}", plan=selected_plan, graph=graph, seed=run_seed,
                request=request, situation=situation, time_noise_sigma=settings.execution_noise_sigma,
                weather=situation.weather,
            )
            st.session_state.simulation = simulation
            st.session_state.history = [
                {"Elapsed minutes": 0.0, "Remaining minutes": simulation.remaining_min}
            ]
        while simulation.status == "in_progress":
            simulation.step()
            st.session_state.history.append(
                {"Elapsed minutes": simulation.elapsed_min, "Remaining minutes": simulation.remaining_min}
            )
        st.success(
            "Journey completed in "
            f"{simulation.elapsed_min:.1f} simulated minutes."
            if simulation.status == "completed"
            else f"Journey stopped: {simulation.status.replace('_', ' ')}."
        )
with step_col:
    simulation = st.session_state.get("simulation")
    if st.button(
        "Advance 1 simulated minute",
        disabled=simulation is None or simulation.status != "in_progress",
        use_container_width=True,
    ):
        simulation.step()
        st.session_state.history.append(
            {"Elapsed minutes": simulation.elapsed_min, "Remaining minutes": simulation.remaining_min}
        )

simulation = st.session_state.get("simulation")
if simulation is not None:
    st.divider()
    st.subheader("Live Mesa state")
    state = simulation.to_dict()
    state_cols = st.columns(5)
    state_cols[0].metric("Status", state["status"].replace("_", " ").title())
    state_cols[1].metric("Elapsed", f"{state['elapsed_min']:.1f} min")
    state_cols[2].metric("Remaining", f"{state['remaining_min']:.1f} min")
    state_cols[3].metric("Current location", state["current_node_name"])
    state_cols[4].metric("Events", state["event_count"])
    if st.session_state.history:
        st.line_chart(pd.DataFrame(st.session_state.history).set_index("Elapsed minutes"))

    with st.expander("Inject a scenario event"):
        causes = [
            ("Rain", "rain"),
            ("Delay", "delay"),
            ("Route closure", "closure"),
            ("Fare surge", "surge"),
        ]
        cause_label = st.selectbox("Event type", causes, format_func=lambda item: item[0])
        cause = cause_label[1]
        targets = event_targets(simulation, cause)
        target = None
        if cause != "rain":
            if targets:
                target_label = st.selectbox(
                    "Affects",
                    targets,
                    format_func=lambda item: item[0],
                    key=f"event_target_{simulation.simulation_id}_{cause}_{simulation.leg_index}",
                )
                target = target_label[1]
            elif cause == "surge":
                st.info("This journey has no remaining cab or bike-taxi leg to apply a surge to.")
            else:
                st.info("There are no remaining journey legs to target.")

        value = None
        if cause == "rain":
            rain_options = [("Rain", 1.0), ("Heavy rain", 2.0)]
            value = st.selectbox("Weather severity", rain_options, format_func=lambda item: item[0])[1]
        elif cause == "delay":
            value = st.number_input("Delay (minutes)", min_value=0.1, value=5.0, step=0.5)
        elif cause == "surge":
            value = st.number_input("Fare multiplier", min_value=1.0, value=1.5, step=0.1)

        if st.button(
            "Apply event",
            disabled=(simulation.status != "in_progress" or (cause != "rain" and target is None)),
        ):
            try:
                if cause == "rain":
                    simulation.inject(cause, value=value)
                elif cause == "delay":
                    simulation.inject(cause, target=target, delay_min=float(value))
                elif cause == "surge":
                    simulation.inject(cause, target=target, value=float(value))
                else:
                    simulation.inject(cause, target=target)
                event_name = {value: label for label, value in causes}[cause]
                target_text = "the whole journey" if cause == "rain" else next(
                    label for label, target_value in targets if target_value == target
                )
                st.success(f"Applied {event_name} to {target_text}.")
            except ValueError as error:
                st.error(str(error))

    event_rows = readable_events(simulation)
    if event_rows:
        st.markdown("#### Journey updates")
        st.dataframe(pd.DataFrame(event_rows), use_container_width=True, hide_index=True)
    if simulation.status == "completed":
        st.success(f"Arrived at {place_name.get(request.destination, request.destination)}.")
    elif simulation.status == "disrupted":
        st.warning(simulation.disruption_reason or "The journey was disrupted.")

with st.expander("Negotiation transcript · plain language", expanded=True):
    message_rows = readable_negotiation(model)
    st.caption(
        "Every recorded request, offer, decline, counteroffer, and route selection, "
        "in the order the Mesa agents exchanged it."
    )
    if message_rows:
        st.dataframe(pd.DataFrame(message_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No messages were recorded.")

with st.expander("Raw negotiation messages (technical)"):
    raw_message_rows = model.log.rows()
    if raw_message_rows:
        st.dataframe(pd.DataFrame(raw_message_rows), use_container_width=True, hide_index=True)
