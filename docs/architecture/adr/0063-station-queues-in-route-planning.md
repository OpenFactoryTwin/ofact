<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0063. Capacity, waiting areas and holds of stationary resources in route planning

- Status: accepted (2026-12-15, user)
- Date: 2026-12-15
- Affects:
    - `ofact/env/simulation/v2/routing.py` (capacity, station queue, holds, waiting
      areas, making way)
    - `ofact/env/simulation/v2/claim.py` (`RouteGate` destination rule, new `EnterGate`)
    - `ofact/env/simulation/v2/engine.py` (enter gate for Processes at a stationary
      resource, move added to the duration)
    - `ofact/twin/agent_control_v2/config/scenario_config.py` (`station_capacity`,
      `queue_depth` in `engine.route_planning`)
- Related: ADR 0062 (route planning, extended here), ADR 0020 (claim)
- Epic: E-033, task T-0349; rule overview `docs/twin/route_planning/station_queues.md`

## Context

With route planning (ADR 0062) a route ends on an entry cell of the destination; one
tick later the active moving resource is "inside" the stationary resource, which is an
obstacle in the grid. Any number of active moving resources can be inside at the same
time and nobody waits in front of a resource. In the bicycle model (60 Orders, work in
process 20, single run) every route varies by at most 1 s: blocking in front of
resources does not occur because it is not modelled.

In the engine a Process at a Workstation arrives as a non-transport plan-PE with
origin = destination = Workstation and the active moving resource among its exclusive
resources; at the Warehouse loading / unloading has the Warehouse as origin or
destination (checked 2026-12-15 on `base_wo_material_supply`).

## Decision

Only with route planning (ADR 0062); without it nothing changes.

1. **Capacity.** Every stationary resource takes at most `station_capacity`
   (`engine.route_planning`, default 1) counted active moving resources at the same
   time. An active moving resource is counted at resource S if a non-transport Process
   with its entity type among the resources has S as origin and as destination
   (amended 2026-12-16, user; determined once when the route planner is built). Other active moving resources
   (e.g. suppliers) enter and leave as in ADR 0062. A counted resource is inside S from
   entering until a route of it starts at S.
2. **Station queue (logical).** The route planner keeps, per stationary resource, the
   counted active moving resources that arrived and wait, in arrival order. The engine
   decides who enters (claim of the Process at S); the physical slot does not encode
   the order.
3. **Waiting area (physical).** Derived from geometry: the cells along the entry edge
   × `queue_depth` (default 2) cells outward, without obstacles, cells outside the
   plant, cells directly in front of another entry or exit, and cells claimed by a
   nearer entry; slots ordered front (at the edge) to back. Stage 1 uses the entry
   cells only.
4. **Arrival** (amended 2026-12-15, user). A transport of a counted resource to S
   always ends on a reachable free slot of the waiting area, front row first (amended
   2026-12-16, user: rearmost first enclosed free front slots behind held back slots) and the resource holds it; it enters only when its Process at S starts
   (rule 6), so nobody enters out of the planned order of S. No free slot → the
   transport does not start: `ROUTE_BLOCKED`, i.e. it waits at its origin and is
   woken event-based when a held cell of S is freed (amended 2026-12-16).
   When a slot is freed, the waiting resource behind it in the same lane moves up one
   cell (added 2026-12-16), so the back row stays reachable from outside; a slot
   enclosed by held cells is no goal of a search.
5. **Hold.** A held cell is blocked for every tick until the resource moves away
   (a reservation without end, implemented as a dynamic block of the cell); the static
   reachability check of ADR 0062 ignores holds.
6. **Enter** (amended 2026-12-15, user). A non-transport Process at S with a counted
   active moving resource gets an `EnterGate`: a held resource enters if capacity is
   left or an idle resource inside (no running Process at S) makes way; a resource
   already inside stays. The move's duration is added to the duration of the Process;
   the hold ends when the move starts. Not possible → the Process waits event-based
   until a resource leaves S or finishes its Process there (watch key, no time-based
   retry; section 8.10 of the crosscutting concepts).
7. **Making way** (amended 2026-12-15, user). After its Process at S a counted
   resource drives out to a free entry cell and queues at the back if others wait;
   without a free cell it stays idle inside and is displaced by the next resource
   that enters (it takes the cell of that resource). A route search that fails only because of held cells may move
   waiting resources to a nearby free cell off the required path (at most
   `MAX_EVASIVE_MOVES` per search); evasive moves are reserved first; a moved resource
   keeps its place in the station queue. Moving resources go before waiting ones.
8. **Order changes, cancel, failure.** The engine may call any waiting resource
   (rule 6). A cancelled or failed plan-PE of a waiting resource keeps its hold until
   the resource moves; capacity is freed only by leaving (rule 1). A resource drives
   on from the cell or station it is at, also if its next transport starts at another
   origin; it then leaves that hold or station (amended 2026-12-16, T-0353).
9. **Call-off** (added 2026-12-16, user). A transport of a counted resource to S
   starts only when its Process at S is among the next `slots` waiting Processes of
   the planned order of S (`slots` = entry cells of S; `CallOffGate`,
   `PREDECESSOR_NOT_FINISHED`). Each start, finish or removal of a Process at S wakes
   the waiting transports (watch key `call_off`).
10. **Parking** (added 2026-12-16, user). A counted resource whose Process at S ended
    parks on the nearest free cell off every entry and exit (and their neighbours) if
    others wait and its next Process is elsewhere, or if its next Process is at S but
    not called. A parked resource drives on from its parking cell; it returns to a free
    entry cell of S only when its next Process is at S and called. A called resource
    without a free entry cell takes the cell of a queued resource that is no longer
    called; that one parks.
11. **Evasive moves** (added 2026-12-16, T-0352). The moving resource goes first: if
    its route search fails and the cells held by waiting or parked resources lie on a
    shortest path around obstacles, at most `MAX_EVASIVE_MOVES` of them move to the
    nearest free cell off that path and off every entry, exit and waiting-area cell
    (within `EVASION_RADIUS`) from the next tick on; they keep their place in the
    station queue and pay the distance back when entering. Without such a cell nothing
    moves and the transport retries time-based (`ROUTE_BLOCKED`). The move takes effect
    at once (a simplification: no path is reserved for it).

## Consequences

- Positive: queues in front of resources, blocked doors and blocked routes become
  visible; arrival order and floor space matter; the engine stays free of geometry
  (gates only).
- Negative: more route searches (enter moves, evasive moves) cost runtime; holds can
  lead to deadlocks that the engine's deadlock check reports; one cell per active
  moving resource understates large footprints.
- Rules 4 and 6 require plans in which a main part is at one station at a time; the
  Order agent plans at most one VAP that is not started (T-0355). Parking cells may lie
  on driving lanes.
- A route search examines at most `MAX_SEARCH_EXPANSIONS` states (added 2026-12-16,
  user); beyond it the search is aborted like a blocked route and noted in the
  planner's warnings (`aborted_searches`).

## Alternatives considered

| Alternative | Why not |
|-------------|---------|
| Single-lane queue that moves up | no overtaking: an out-of-order call by the engine is physically impossible; every move-up costs a route |
| Capacity as an engine resource gate only (no geometry) | waiting resources would still not occupy floor space or block routes |
| Waiting areas as new attributes in the Excel model | more modelling effort; geometry derivation first (user decision), explicit areas can follow |
| Reusing `debounce` of `ofact/twin/path_planning` for making way | defective (T-0336 characterisation tests) |
