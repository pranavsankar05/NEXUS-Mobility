# NEXUS Mobility — Final Project Overview

**Project:** NEXUS Mobility  
**Focus:** Multi-agent journey planning and adaptive urban transportation in South Bengaluru  
**Project state:** M1–M6 implementation and M6 benchmark artifacts are present in the repository. The IEEE-style academic report and calibration of pilot assumptions remain future work.  
**Last handout update:** 3 December 2026

---

## 1. Project summary

NEXUS Mobility is a prototype multimodal journey planner for a South Bengaluru pilot corridor. A user chooses an origin, destination, departure or arrival time, route priority, and optional limits. The planner constructs feasible journeys using walking, BMTC bus, Namma Metro, auto, bike taxi, and cab options, then returns up to three ranked plans with route legs, estimated time and fare, map geometry, and explanations.

The planning engine uses a Mesa model with a Commuter agent and transit/road service agents. They exchange Contract Net messages: calls for proposals, bids, declines, counteroffers, and awards. A separate Mesa journey simulation advances a selected plan minute by minute and can apply events such as rain, delay, closure, or a road-mode fare surge. Reliability estimates use seeded rollouts, and M6 compares planning configurations over fixed corridor trips and seeds.

This is a research and demonstration prototype. It uses a hand-built, bounded corridor graph and a mixture of sourced values and explicit assumptions. It does not query live transit schedules, vehicle availability, or ride-hail fares.

## 2. Current implementation status

| Milestone | Scope | Status |
|---|---|---|
| M1 | Search, graph, fares, CSP constraints, rule engine, scoring and presets | Implemented |
| M2 | South Bengaluru corridor graph, metro and bus routes, fare tables, model settings and stored route geometry | Implemented; documented geographic and service assumptions remain |
| M3 | Mesa model, Commuter and service agents, CFP/bid protocol, seeded service availability and declines | Implemented |
| M4 | FastAPI service and interactive Leaflet website | Implemented |
| M5 | Seeded reliability rollouts, selected-journey simulation, event injection and replanning | Implemented |
| M6 | Baselines, ablation comparison, raw and aggregate results, chart and generated report | Implemented |
| Academic report | IEEE-style final report using the project evidence | Not yet written |

The latest Streamlit work adds visible selectable route cards, a one-click play-to-arrival control, one-minute stepping, and a plain-language Mesa negotiation transcript. The website and Streamlit app are separate interfaces over the project engine.

## 3. User-facing applications

### Website

The deployable-style website is served from `web/index.html` by FastAPI. It uses a map-first layout, translucent panels, responsive planner controls, and a light/dark theme switch. The planner reveals ranked route cards after the user selects **Find the best routes**. Users can choose a route, inspect its legs and explanation, then start its live simulation.

The map uses Leaflet 1.9.4 vendored under `web/vendor/` and OpenStreetMap raster tiles. It starts at South Bengaluru `[12.93, 77.6]`, zoom 12; the locate control returns to that view. OSM tiles require internet access but do not require a paid map API key. The page keeps OSM attribution visible.

The website navigation includes:

- **Plan:** origin/destination, timing, route preference, travel conditions and limits; ranked route cards and map.
- **Live:** start/advance a selected journey and inject events.
- **Insights:** M6 comparison table, chart and report links.
- **Theme and navigation controls:** dark-mode toggle and responsive menu.

Live weather can be fetched from Open-Meteo. If unavailable, users can use the weather selector. The base map itself is not dependent on that weather service.

### Streamlit Mesa viewer

`streamlit_app.py` is a standalone demo interface for the same South Bengaluru graph and planning engine. After **Find routes**, it shows route cards with mode sequence, time, fare, transfers and walking time. **Choose route** selects the plan used by the map/details and journey controls.

- **Start selected journey** creates a new execution run for the selected route.
- **Play to arrival** steps the Mesa journey model one simulated minute at a time until it completes or is disrupted.
- **Advance 1 simulated minute** performs one step at a time.
- **Negotiation transcript · plain language** describes CFP requests, bids, declines, counters and selections; raw protocol rows remain available separately.
- Scenario event controls are available during the journey.

For delay, closure and surge events, the entered target must match a remaining route leg. Surge targets are `bike_taxi` or `cab`; the Streamlit target field currently defaults to `metro`, so change it when injecting a surge or when the selected trip has no remaining metro leg.

## 4. Running the project

Run these commands from the repository root. Use the same Python environment for installation and execution; Mesa is required by the engine.

```bash
python -m pip install -r requirements.txt
```

Start the website and API:

```bash
python -m uvicorn api.app:app --reload
```

Open `http://127.0.0.1:8000/`. The interactive API documentation is at `http://127.0.0.1:8000/docs`.

Start the Streamlit app in another terminal:

```bash
python -m streamlit run streamlit_app.py
```

Regenerate the corridor graph if the graph builder changes:

```bash
python -m nexus.corridor
```

Run the M6 experiment again (this regenerates files under `data/experiments/`):

```bash
python -m experiments.run_m6
```

Run the automated test suite when validating a code change:

```bash
python -m pytest -q
```

The latest Streamlit interface changes have not been test-run as part of preparing this handout. The test suite is present under `tests/`.

## 5. Architecture and request flow

```text
Browser website ── HTTP/JSON ── FastAPI (api/app.py)
                                      │
                                      ├── corridor graph + model settings
                                      ├── Mesa planning model
                                      │     Commuter ↔ Bus / Metro / Auto / OnDemand
                                      ├── candidate assembly + hard constraints
                                      ├── rules + scoring + explanations
                                      ├── reliability rollouts + transfer fallbacks
                                      └── Mesa journey simulation + event/replan logic

Streamlit viewer ──────────────── same Python planning/simulation modules
M6 runner ─────────────────────── same graph/engine; writes experiment artifacts
```

Planning follows this sequence:

1. The API validates a request and creates a seeded `NexusModel` for the South Bengaluru graph.
2. The Commuter agent asks the service agents for direct and hub-to-hub offers using CFP messages.
3. The service agents return bids or declines. The agent API also implements an optional counter round for direct negotiation; the multi-candidate planner currently assembles plans from CFP/bid/decline rounds.
4. The route assembler combines first-mile, trunk and last-mile offers via up to three nearby hubs at each end, adds walking links, re-prices whole plans and applies hard constraints.
5. The rule engine evaluates risk, comfort, crowding and preference conditions. The scorer ranks feasible plans and selects a diverse top list.
6. The system produces explanations and, for website requests, reliability estimates and transfer fallback plans.
7. A selected plan can be executed by `JourneySimulation`; event handling can trigger updated conditions or replanning.

The graph, search, fare, constraint, rule, scoring and reliability code is mostly kept independent of Mesa. Mesa is used for agents, negotiation and the stateful journey model.

### HTTP API

The main API surface in `api/app.py` is:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serve the website |
| `GET` | `/options` | Return supported presets, weather values and vehicle modes |
| `GET` | `/places` | Return modeled origin/destination places |
| `GET` | `/geometry` | Return map base lines and transit geometry |
| `GET` | `/weather?place_id=…` | Fetch current weather for a corridor place from Open-Meteo |
| `POST` | `/plan` | Build ranked plans, reliability estimates, suggestions and fallbacks |
| `POST` | `/simulate/start` | Start a Mesa journey simulation for the selected edge sequence |
| `GET` | `/simulate/{simulation_id}` | Read simulation state |
| `POST` | `/simulate/{simulation_id}/step` | Advance the simulation by a requested number of minutes |
| `POST` | `/simulate/{simulation_id}/event` | Inject an event and apply any required replan |
| `GET` | `/benchmarks` | Return M6 summary data |
| `GET` | `/benchmarks/chart.svg` | Serve the M6 chart |
| `GET` | `/benchmarks/report` | Download/view the generated M6 report |

`/docs` exposes the interactive FastAPI schema while the server is running.

## 6. South Bengaluru pilot data

`nexus/corridor.py` is the source builder for `data/network.json` and the metro fare table.

- **Corridor places:** 9 named landmarks, including Gottigere, Arekere, Bilekahalli, JP Nagar 6th Phase, Jayanagar 4th Block, Dairy Circle, Madiwala, Koramangala and HSR Layout.
- **Metro stations:** 11 modeled stations on the Pink and Yellow lines, with Jayadeva Hospital represented as the interchange.
- **Bus service:** 8 modeled routes: MF-18, MF-18J, MF-18JT, MF-18JP, MF-22HC, 500KG, 201MD and 343K.
- **Road service:** auto, bike taxi and cab edges connect modeled nodes; walking edges connect nearby places and stations.
- **Fares:** metro station-pair fare slabs and BMTC ordinary-fare logic are implemented. Auto/cab/bike-taxi estimates are formula-based and may be ranges.
- **Stored geometry:** `data/geometry/route_geometries.json` contains route geometry used by the web map; walking and metro connectors may be straight segments.

The code comments identify the modeled Pink/Yellow station sequences, headways and bus route notes. The exact graph is a pilot abstraction, not a full road/transit network.

## 7. Planning and simulation behavior

### Feasibility and ranking

Candidate plans are screened against route constraints such as avoided modes, availability, transfers, transfer timing, walking, time and budget. Priority presets are `cheapest`, `fastest`, `comfortable`, `balanced` and `safest`, with weights in `config/weights.yaml`.

The ranked set is designed to provide mode diversity. A road mode may appear among the alternatives, but auto/cab are not forced to rank first. Bike taxi has a special policy: for most priorities it appears as a separate suggestion; it is eligible in the main list for Cheapest, subject to the heavy-rain rule. The current scoring weights are explicitly placeholders and are not empirically calibrated.

### Reliability

`nexus/reliability.py` estimates trip-time and fare distributions from seeded rollouts. The API reports on-time probability when an arrival deadline is supplied, missed-connection probability, time and fare quantiles, and a leave-by estimate at the configured confidence level. Website plan data includes transfer fallback options. The rollout assumptions include randomized transit wait/headway phase and fare sampling; these are model estimates, not observed service reliability.

### Journey execution and events

`nexus/simulation.py` advances the chosen plan by simulated minutes and tracks the current leg, remaining time, fare, events and status. Supported events include:

- rain or heavy rain;
- delay on a matching remaining leg;
- closure of a matching leg/route/edge, which can disrupt the plan and trigger replanning;
- fare surge for bike taxi or cab.

The API keeps active simulations in process memory, so restarting the server clears them. Simulation steps and event requests are available under `/simulate/...`.

## 8. Mesa agents and messages

`nexus/model.py` defines `NexusModel`, which uses Mesa 3.5.1. The model contains five agents: Commuter, Bus, Metro, Auto and OnDemand. OnDemand can bid for bike-taxi and cab routes. Service availability and decline outcomes are seeded from settings in `config/models.yaml`.

The message model defines and logs:

- **CFP:** request for an offer;
- **Bid:** route, time and fare estimate;
- **Decline:** why an agent cannot provide an offer;
- **Counter:** a request to revise limits/terms;
- **Award:** selected offer;
- **Disruption:** environmental or journey event.

The Streamlit transcript translates recorded planning messages to user-readable sentences while preserving a technical log for inspection. In the multi-candidate planning flow, the final route is chosen by ranking and then by the user; the direct `negotiate` method can emit an Award. The website exposes service/message counts and simulation status.

## 9. M6 experiment and current results

Configuration is in `config/m6_experiment.json`. The saved experiment uses 6 origin/destination pairs, 10 seeds, 12:00 departure, Balanced priority, clear weather, traffic 0.4 and crowding 0.3. It produced **420 runs** across C0, C1, BFS, C2, C3, C4 and CC.

| Configuration | Success | Mean time | Mean fare | Messages |
|---|---:|---:|---:|---:|
| C0 — shortest distance | 100% | 30.07 min | ₹121.81 | 0 |
| C1 — expected-time A* | 100% | 23.06 min | ₹105.24 | 0 |
| BFS — fewest edges | 100% | 28.08 min | ₹150.48 | 0 |
| C2 — centralized candidates + CSP, fastest | 100% | 23.06 min | ₹105.24 | 0 |
| C3 — CSP + rules + balanced scoring | 100% | 44.46 min | ₹70.73 | 0 |
| C4 — full Mesa negotiation + scoring | 100% | 43.14 min | ₹76.44 | 160.2 mean |
| CC — centralized counterpart to C4 | 100% | 44.46 min | ₹70.73 | 0 |

The values above are averages; the generated report also gives sample standard deviations. They describe this graph and its assumptions, not measured Bengaluru performance. C3/C4/CC optimize a placeholder multi-criteria score, so longer travel times than C1 are expected in some runs. C4 is the configuration that includes seeded service outcomes and negotiation messages. Runtime is machine-dependent; no paired significance test is included.

Artifacts:

- `data/experiments/m6_runs.csv` — per-run routes and measures;
- `data/experiments/m6_summary.csv` — aggregate metrics;
- `data/experiments/m6_charts.svg` — chart;
- `data/experiments/m6_report.md` — generated M6 report.

## 10. Assumptions, limitations and known follow-up

Important caveats are documented near their implementation. Main items include:

- Place/station coordinates are approximate; verify them against a map source.
- Road and walk distances use a circuity multiplier rather than measured paths.
- Some bus route headways/stops are assumptions or simplified route mappings; the model projects real services onto the limited pilot nodes.
- Bus and metro service patterns are peak-oriented; off-peak/weekend schedules are not modeled.
- Some transfer, pickup, road speed and app fare parameters are uncalibrated assumptions in `config/models.yaml`.
- Each metro line leg is fare-priced separately; a Pink-to-Yellow interchange is not represented as one joint ticket.
- Green Line, complete Bengaluru coverage, live transit data, ride-hail quote APIs and live traffic feeds are outside this version.
- Reliability rollouts use model distributions. The chosen route is held fixed in the rollout estimator; service-loss fallback behavior is not itself sampled there.
- Rules and score weights need calibration against authoritative data/user goals before presenting rankings as operational recommendations.
- The IEEE-style project paper, formal source bibliography, deployment/hosting configuration, and final end-to-end visual review remain to be completed.

The route ranking does not intentionally favor road modes. However, road speeds, waits, fares and scoring weights affect the outcome; because some are placeholders, frequent auto/cab results should prompt calibration and review rather than an assumption that the model is market-accurate.

## 11. Repository guide

```text
api/app.py                     FastAPI application, planner/simulation endpoints
web/index.html                 Website UI, map, route cards and client-side behavior
web/vendor/                    Vendored Leaflet 1.9.4 assets and license
streamlit_app.py               Streamlit route planner and Mesa simulation viewer
nexus/corridor.py              South Bengaluru graph builder and transit data
nexus/graph.py                 Graph/node/edge data structures
nexus/search.py                BFS, Dijkstra, A* and time model
nexus/fares.py                 Fare models
nexus/csp.py                   Candidate assembly and hard constraints
nexus/rules.py                 Situation rules and plan evaluation
nexus/scoring.py               Weights, scoring and diverse plan selection
nexus/messages.py              Contract Net message definitions and log
nexus/model.py                 Mesa planning agents model
nexus/agents/                  Commuter and transport-service agents
nexus/planner.py               Planning orchestration and explanations
nexus/reliability.py           Seeded plan reliability rollouts
nexus/simulation.py            Mesa selected-journey execution
nexus/randomness.py            Deterministic named random streams
nexus/geometry.py              Stored route geometry helpers
config/                        Weights, model values and M6 experiment inputs
rules/rules.json               Rule definitions
data/network.json              Generated pilot graph
data/geometry/                 Stored route geometry
data/experiments/              M6 raw/summary/report/chart artifacts
experiments/run_m6.py          Reproducible M6 runner
tests/                         Unit and integration tests
requirements.txt               Python dependency set
```

## 12. Useful implementation references

- Corridor and data assumptions: `nexus/corridor.py`
- Search/time settings: `nexus/search.py`, `config/models.yaml`
- Candidate construction and constraints: `nexus/agents/commuter.py`, `nexus/csp.py`
- Mesa negotiation: `nexus/model.py`, `nexus/agents/service.py`, `nexus/messages.py`
- Ranking and rule behavior: `nexus/scoring.py`, `nexus/rules.py`, `config/weights.yaml`, `rules/rules.json`
- API and route/simulation contracts: `api/app.py`
- Streamlit demo: `streamlit_app.py`
- M6 details: `config/m6_experiment.json`, `experiments/run_m6.py`, `data/experiments/m6_report.md`

