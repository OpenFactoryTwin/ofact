<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Configuration

## Scenario settings

Route planning is set per scenario under `engine.route_planning` (`RoutePlanningSettings` in
`ofact/twin/agent_control_v2/config/scenario_config.py`):

```yaml
engine:
  route_planning:
    enabled: true        # default false: no route, no station queue
    horizon: 600         # longest route in seconds, waiting included
    station_capacity: 1  # counted active moving resources inside a station at a time (R2)
    queue_depth: 2       # rows of waiting slots in front of an entry (R5)
```

In the UI the same settings are in the scenario configurator, section simulation execution.

The planning of the order agent belongs to it: `parallelism` (default 1) allows at most one Process per Order
planned and not started (R3, T-0355).

## Fixed limits

Constants in `ofact/env/simulation/v2/routing.py`; they are not part of the scenario. Table 1 lists them.

| Constant | Value | Meaning |
|----------|-------|---------|
| `MAX_SEARCH_EXPANSIONS` | 50,000 | States one route search may examine; beyond it the search is aborted and noted (R15) |
| `MAX_EVASIVE_MOVES` | 2 | Waiting resources one search may move aside (R14) |
| `EVASION_RADIUS` | 6 | Cells a resource may move aside at most (R14) |
| `MAX_PARKING_DISTANCE` | 40 | Rings searched around a station for a parking cell (R9) |
| `MAX_OUTWARD_CELLS` | 3 | Cells an entry or exit inside its station is moved outward |

<p class="ofact-caption">Table 1: Fixed limits of the route planning.</p>

## Notes after a run

`RoutePlanner.warnings` collects what the planner noted once per cause, for example a walled-in destination, a
station without waiting area or an aborted search (`aborted_searches` counts them).

## Comparing runs

`projects/bicycle_world/scenarios/current/transport_time_variants.py` runs the bicycle model with a chosen transport
time model, with or without route planning, and writes `executions.xlsx`:

```bash
python -m projects.bicycle_world.scenarios.current.transport_time_variants \
    --transport_time model --route_planning --order_amount 20 --work_in_process 15
```

`--transport_time` takes `model`, `model:SIGMA`, `fixed:S` or `normal:MU,SIGMA`.

## Tests

Table 2 lists the test files and what they cover.

| Test file (`ofact/env/simulation/v2/tests/`) | Covers |
|-----------------------------------------------|--------|
| `test_routing.py` | Routes, reservations, horizon, walled-in destinations |
| `test_route_gate.py` | `RouteGate` in the engine: blocking, retry, cancel |
| `test_station_queue.py` | Station queue rules: capacity, waiting area, call-off, parking, evasive moves, order changes |

<p class="ofact-caption">Table 2: Tests of the route planning.</p>
