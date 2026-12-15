<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0062. Plan AGV routes in the v2 simulation execution as an optional gate

- Status: proposed
- Date: 2026-12-15
- Affects:
    - `ofact/env/simulation/v2/routing.py` (new: `RoutePlanner`)
    - `ofact/env/simulation/v2/claim.py` (`RouteGate`, `BlockingReason.ROUTE_BLOCKED`)
    - `ofact/env/simulation/v2/engine.py` (optional `route_planner`, duration from
      the route, no pauses on a routed transport)
    - `ofact/twin/agent_control_v2/config/scenario_config.py`,
      `ofact/twin/agent_control_v2/simulate.py` (option `route_planning`, default off)
- Related: ADR 0019 (v2 runtime), ADR 0020 (v2 execution), ADR 0036 (failure
  pauses), ADR 0055 (working times, duration fixed at start)
- Epic: E-032, task T-0337

## Context

The v2 engine takes the duration of an AGV transport from the plan-PE; AGVs never
meet, so blockades on the shop floor do not exist. `ofact/twin/path_planning` holds a
space-time A* with a reservation table over a cell grid built from the StateModel
layout (`DigitalTwinAdapter`). The v1 coupling (`EventDiscreteWithRoutePlanningSimulation`)
was not finished: on `base_wo_material_supply` `Scheduler.__init__` raises
`MemoryError` (pairs of 2489 positions), and `Scheduler.schedule_order` calls an
outdated API (checked 2026-12-15, T-0336). A route that is reserved first is respected
by every later route; a later route waits or detours. When no route exists in the
search horizon, the planner returns none. Route planning costs runtime.

## Decision

We will plan the route of an AGV transport in the claim of the v2 engine through an
optional `RouteGate`, built on the planner core and not on `Scheduler` /
`RoutingService`:

1. **Option.** `SimulationExecution` takes an optional `route_planner`; the scenario
   switches it with `route_planning` (default off). Without it no `RouteGate` exists
   and behaviour and runtime stay as they are.
2. **Gate.** A transport plan-PE (`PlanView.is_transport`) whose exclusive resources
   contain an AGV known to the route planner gets one `RouteGate`, last in claim
   order (`kind = 5`, after `StorageGate`), because the search is the most expensive
   check. Claim = search a route from the AGV's cell to the entry cells of the
   destination and reserve it; undo = remove these reservations. The all-or-nothing
   claim thus never keeps a route of a plan-PE that does not start.
3. **Blocked.** No route in the horizon: `BlockingReason.ROUTE_BLOCKED`. The gate is
   time-based (no watch key, reservations are space-time): retry after
   `route_retry` (policy). The allowed start delay (ADR 0020) ends the wait as for
   every other gate.
4. **Duration.** The duration of a routed transport is the route's arrival tick
   minus the start tick; it replaces the `DurationModel`. The working-time start rule
   (ADR 0055) still uses the expected duration to decide whether to start.
5. **No pauses during a route.** A routed transport gets no failure pauses
   (ADR 0036) and no working-time pauses (ADR 0055): its reservations stay valid.
   Replanning a route mid-way is not done.
6. **Time.** One planner time step is one engine tick; the planner works on ticks.
7. **Determinism.** The adapter calls the search and reserves itself; it does not use
   `plan_and_commit_leg` (wall-clock timeout of 10 s) and registers no `IDLE`
   reservations (the debounce paths are defective, T-0336). A parked or bound AGV
   occupies its cell (T-0340).

## Consequences

- Positive: blockades show up as waiting inside a route or as `ROUTE_BLOCKED`; the
  agents see the reason through the existing feedback; the engine core (claim,
  watchers, heap) stays unchanged; off by default.
- Negative: runtime grows with grid size and AGV count; an AGV on a route ignores
  failures and working times; the adapter uses the private
  `_time_astar_multi_goal` of `planner.py`; the start rule decides with the expected
  instead of the routed duration.
- Follow-up: replaces the statement "the v2 engine stays free of route planning" in
  `agent_control_v2/docs/concepts/simulation_execution.md`; gate table in
  `ofact/env/simulation/v2/README.md`; fix of the debounce defects and a public
  search function in `path_planning` as separate tasks.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Route in the `DurationModel` only (no gate) | no answer when no route exists; a route reserved by a plan-PE that is later rolled back stays reserved |
| Reuse `RoutingService` / `Scheduler` | `MemoryError` at construction on the bicycle factory; outdated API; own time and queues next to the engine heap |
| Watch key on released reservations | reservations are space-time; a release does not say which waiting route becomes feasible |
| Replan the rest of a route on a pause (variant b) | much larger change; deferred by the user (2026-12-15) |
