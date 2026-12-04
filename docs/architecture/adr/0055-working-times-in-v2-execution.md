# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0055. The v2 simulation execution keeps the working times of the resources

- Status: accepted (2026-12-01, user)
- Date: 2026-12-01
- Affects:
    - `ofact/env/simulation/v2/policy.py` (`ExecutionPolicy`: working time settings)
    - `ofact/env/simulation/v2/working_times.py` (new: calendar of the blocked times)
    - `ofact/env/simulation/v2/engine.py` (start rule, overtime pause)
    - `ofact/twin/change_handler/change_handler_v2.py` (wires the calendar)
- Related: ADR 0020 (v2 execution), ADR 0036 (failure pauses), ADR 0053 (Availability
  Plan of a scenario)
- Task: T-0292

## Context

A scenario's Availability Plan sets blocked times ("Planner" entries) on the resources'
availability plans (ADR 0053), but a v2 run ignored them (checked 2026-12-01: same result
with and without plan). The engine already asks a `ResourceAvailability` source before a
start (`ResourceTimeGate`), but only `AlwaysAvailable` was wired. The resource agents plan
their windows without working times (`LocalSchedule`).

User decisions (2026-12-01): step 1 the execution, step 2 the planning of the agents; the
behaviour at the shift end is configurable, by default "start when the larger part of the
process lies in the working time, overrun the shift end by at most 5 minutes, a 40-minute
process still starts if technically possible".

## Decision

1. A calendar of the blocked times (`Planner` entries) per resource is wired into the
   engine when any resource has such entries; without, the engine keeps
   `AlwaysAvailable` (results unchanged).
2. `ExecutionPolicy` gets two settings, readable from the scenario's `engine` section:
   - `working_time_start`: `majority` (default) — start if the larger part of the
     process duration lies before the next blocked time, otherwise wait for the next
     working time; `fits` — start only if it ends before the next blocked time; `any` —
     start whenever the resource is inside its working time. A process that starts at
     the beginning of a working time always starts (waiting cannot help; no deadlock for
     processes longer than a shift).
   - `max_overtime` (default 5 min; `null` = no limit): a started process runs at most
     this long into a blocked time, then pauses and continues with its remaining
     duration when the working time begins — like the pause of a failure (ADR 0036).
3. The working times of every resource of a process apply at its start and pause, also
   of locations such as a warehouse (its storages share its availability plan); only
   exclusive resources are occupied.
4. Step 2: the resource agents plan against the same calendar and rules
   (`services/working_time_planning.py`, active only with blocked times): a window
   follows the start rule and spans the pauses over blocked times. Locations are kept
   by the execution only (the agent plans its own resource).

## Consequences

- With an Availability Plan, runs change: starts move to working times, processes pause
  over breaks and nights.
- Without plan entries, results stay identical (golden master test).
- Runtime: no measurable change (A/B, 20 Orders, interleaved, 0.65–0.70 s with plan).

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Start check only (no overtime cap) | user: at most 5 minutes overrun |
| Cancel and restart a process at the overtime cap | user chose to start "if technically possible"; a pause keeps the work done |
