<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Route planning

Route planning lets active moving resources (AGVs) drive on a cell grid of the shop floor during a simulation run.
Routes are reserved in space and time: a route reserved first is respected by every later one, so active moving
resources can block each other, wait or detour. It is optional and off by default, because the search costs runtime. Table 1 lists the pages.

| Page | Content |
|------|---------|
| [Station queues](station_queues.md) | Who may drive, wait and enter at a station: rule set R1–R16 with diagrams |
| [Configuration](configuration.md) | Scenario settings, switch in the UI, limits, scripts and tests |

<p class="ofact-caption">Table 1: Pages of the route planning.</p>

Decisions: [ADR 0062](../../architecture/adr/0062-route-planning-in-simulation-execution-v2.md) (route planning in the
v2 simulation execution) and [ADR 0063](../../architecture/adr/0063-station-queues-in-route-planning.md) (station
queues and waiting areas).

## Building blocks

Figure 1 shows the building blocks, from the StateModel layout to the simulation.

```mermaid
flowchart TB
    SM["StateModel<br/><small>layout: positions, sizes, entry and exit edges</small>"]
    AD["DigitalTwinAdapter<br/><small>twin/path_planning/rt_interface.py</small>"]
    MAP["ShopFloorMap<br/><small>cell grid, obstacles, reservation table</small>"]
    AS["space-time A*<br/><small>twin/path_planning/planner.py</small>"]
    RP["RoutePlanner<br/><small>env/simulation/v2/routing.py</small>"]
    GATE["RouteGate<br/><small>env/simulation/v2/claim.py</small>"]
    ENG["SimulationExecution (v2 engine)<br/><small>env/simulation/v2/engine.py</small>"]
    SM --> AD --> MAP
    MAP --> RP
    AS --> RP
    RP --> GATE --> ENG
```

<p class="ofact-caption">Figure 1: Building blocks of the route planning, from the StateModel layout to the simulation.</p>

Table 2 lists where each block lives and what it does.

| Block | Where | Responsibility |
|-------|-------|----------------|
| Path planning core | `ofact/twin/path_planning/` | Cell grid (`ShopFloorMap`), reservations (`TrajectoryPoint`, `Reservation`), space-time A* with several starts and goals |
| Layout adapter | `path_planning/rt_interface.py` | Builds the cell grid from the layout of the StateModel; entry and exit edges become the access cells of a station |
| Route planner | `env/simulation/v2/routing.py` | Plans and reserves routes, holds waiting slots, station queues, parking, evasive moves |
| Route gate | `env/simulation/v2/claim.py` | Part of the all-or-nothing claim of a transport; blocks with `ROUTE_BLOCKED` while no route exists |
| Engine | `env/simulation/v2/engine.py` | Takes the duration of a routed transport from its route; wakes waiting transports by event |

<p class="ofact-caption">Table 2: Building blocks of the route planning.</p>

The `Scheduler` and `RoutingService` of `path_planning` are not used: the v1 coupling was not finished (ADR 0062).

## A routed transport

1. The order agent plans a transport Process of an active moving resource (at most one Process per Order planned and
   not started, T-0355).
2. When the transport may start, the engine claims its resources. The `RouteGate` asks the route planner for a route
   from a free exit cell of the origin to a free cell in front of the destination.
3. If a route exists, it is reserved cell by cell and tick by tick. The transport takes as long as the route.
4. If none exists, nothing is reserved. The transport stays blocked (`ROUTE_BLOCKED`) and is woken by an event, or
   retried later if only time changes the situation.
5. At the destination, the station queue rules decide whether the resource enters, waits on a slot or parks
   (see [Station queues](station_queues.md)).

## Layout requirements

- Every stationary resource needs a position and a size; it becomes an obstacle on the grid.
- Entry and exit edges must lie on the outer edge of their resource. The deserialization checks this: an edge inside
  the resource is moved to the rim with a warning (`static_state_model.py`, `_edge_on_rim`).
- A transport whose destination is walled in runs without a route and is noted once in the planner's warnings.

## Known limits

- Evasive moves take effect at once; no path is reserved for the resource moving aside.
- Parking cells may lie on driving lanes.
- The duration of a routed transport follows the route, not the transport time model of the Process; results with
  and without route planning therefore differ even without blockades.
