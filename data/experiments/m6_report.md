# M6 South Bengaluru corridor evaluation

Generated from 420 runs: 6 trip pairs × 10 seeds × six primary configurations, plus the BFS reference baseline.

Inputs: departure 12:00, balanced priority, clear weather, traffic 0.4, crowding 0.3.

## Results

Mean ± sample standard deviation; times, fares, transfers, and walking use successful plans only. Success rate uses all scheduled runs.

| Config | Success | Time (min) | Fare (Rs) | Transfers | Walking (min) | Messages | Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 100% | 30.07 ± 3.76 | 121.81 ± 15.62 | 1.33 ± 1.11 | 0.00 ± 0.00 | 0.0 ± 0.0 | 1.18 ± 0.19 |
| C1 | 100% | 23.06 ± 3.01 | 105.24 ± 11.29 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | 0.72 ± 0.22 |
| BFS | 100% | 28.08 ± 3.61 | 150.48 ± 22.58 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | 0.06 ± 0.02 |
| C2 | 100% | 23.06 ± 3.01 | 105.24 ± 11.29 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | 11.83 ± 1.34 |
| C3 | 100% | 44.46 ± 18.99 | 70.73 ± 45.99 | 0.33 ± 0.48 | 0.00 ± 0.00 | 0.0 ± 0.0 | 28.92 ± 5.14 |
| C4 | 100% | 43.14 ± 18.82 | 76.44 ± 49.27 | 0.27 ± 0.45 | 0.00 ± 0.00 | 160.2 ± 45.8 | 31.22 ± 14.26 |
| CC | 100% | 44.46 ± 18.99 | 70.73 ± 45.99 | 0.33 ± 0.48 | 0.00 ± 0.00 | 0.0 ± 0.0 | 29.40 ± 6.70 |

## Configuration definitions

- **C0:** Static shortest-distance Dijkstra over the full graph; context and ranking disabled.
- **C1:** Shortest expected-time A* over the full graph using configured traffic and wait times.
- **BFS:** Extra fewest-edges BFS baseline; expected travel time and fare are outcome metrics, not optimization objectives.
- **C2:** Centralized mode-offer candidate generation followed by hard CSP feasibility filtering; fastest feasible candidate selected.
- **C3:** C2 candidate generation and CSP plus rule evaluation and balanced multi-criteria scoring.
- **C4:** Full seeded Mesa service-agent CFP/bid planning, CSP, rules, scoring, and explanations.
- **CC:** Centralized deterministic mode-offer search, CSP, rules, and the same balanced scoring as C4; service decline/unavailability and CFP messages are absent.

BFS is shown as the additional reference baseline requested for M6; it is not part of the C0–C4/CC configuration ladder.

## Interpretation and limits

C0 optimizes distance, so its reported travel time and fare are outcomes rather than objectives. C1 optimizes the configured expected-time model. C2–C4 and CC use mode-specific offer candidates with up to three nearby metro hubs at each end; they do not enumerate every possible path. C2 selects fastest after CSP filtering; C3 and CC use the current placeholder balanced weights and rule values, which have not been calibrated.

C4 is the only configuration with seeded service declines/unavailability and CFP message traffic. CC and the ablations are deterministic centralized planning runs; their message count is zero. Runtime is measured in-process and is sensitive to the machine/load. Metrics describe this graph and the assumptions documented in `nexus/corridor.py`, not observed city performance.

The runner reports mean and sample standard deviation. No paired significance test is included. Raw per-run routes and measurements are in `m6_runs.csv`; aggregate values are in `m6_summary.csv`; the SVG chart is `m6_charts.svg`.
