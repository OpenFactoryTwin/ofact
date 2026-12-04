# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0032. Origin and destination of a process follow its TransitionModel and the route (v2)

- Status: accepted
- Date: 2026-11-05
- Affects (T-0151):
    - `ofact/twin/agent_control_v2/services/execution_planning.py` — locations of a
      single process (no transport chain) resolved against its TransitionModel
    - `ofact/twin/agent_control_v2/behaviours/resource.py` — Block 1 refuses a
      request whose locations cannot be resolved (`no_location`)
    - `ofact/twin/agent_control_v2/behaviours/order.py` — the OrderAgent sends the
      known main part location as origin and follows the actual destination
    - `ofact/twin/agent_control_v2/services/process_organisation.py` — `RefuseReason.NO_LOCATION`
- Related:
    - ADR 0022 — main part selection and carrier
    - ADR 0030 — process sequence from the WorkOrder

## Context

A single process (every ValueAddedProcess, no transport chain) got its executing
resource as origin and destination (E-015 MVP, undocumented: "a VAP takes place
at its station"). A generated model can execute a VAP on another resource than
its origin (t_shirt pipeline result: loading main_warehouse -> AGV, executed by
the AGV). The StateModel checks the origin against the TransitionModel at
execution and raises; the exception stops the simulation clock (E-018 T-0146).

## Decision

1. **Every origin and destination is compatible with the TransitionModel and
   the route of the main entity.** The main entity is the Part or Resource with
   Transformation Type `MAIN_ENTITY` (glossary), e.g. a product part or a box
   that is transported further. For a single process the first candidate that
   the TransitionModel allows wins:
   - origin: request origin, executing resource, location of the main entity
     (owner of its storage or its carrier), the only possible origin;
   - destination: request destination, executing resource, carrier of the
     Order, the only possible destination.
   A process without possible origins / destinations keeps none (e.g. delivery).
2. **The OrderAgent sends what it knows.** A VAP request carries the planned
   location of the main entity as origin when the VAP's TransitionModel allows
   it; no destination (origin + destination still mean a transport request).
3. **Refuse instead of failing.** If no candidate fits, the ResourceAgent
   refuses in Block 1 with `no_location`; no plan-PE with an incompatible
   location reaches the simulation execution.
4. **The route follows the actual execution.** After a finished VAP the
   OrderAgent takes its actual destination as planned location of the main
   entity.

## Consequences

- Models where VAPs take place at their station (t_shirt, bicycle) behave as
  before (rank "executing resource").
- Loading / unloading modelled as VAPs on a carrier are planned from / to the
  right place.
- `origin_id` on a VAP request makes the availability check expect the main
  entity at that origin — intended, it is where the main entity is.
- Open limit: v2 identifies the main entity by `main_part_id` and looks it up
  among the Parts; a Resource as main entity (e.g. a box) is not looked up yet
  (renaming / generalising the v2 fields is a separate change).
