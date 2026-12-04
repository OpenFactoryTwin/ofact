# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0036. Resource failures pause running ProcessExecutions in the v2 simulation

- Status: accepted
- Date: 2026-11-09
- Affects (E-019 M1):
    - `ofact/env/simulation/v2/failures.py` (new, T-0151) — `ResourceFailureClock`, pure pause
      calculation
    - `ofact/env/simulation/v2/engine.py` (T-0162) — extended end at the start, failure /
      repair events
    - `ofact/twin/agent_control_v2/config/scenario_config.py`,
      `ofact/twin/change_handler/change_handler_v2.py` (T-0152) — switch and wiring
    - `ofact/twin/state_model/time.py` (T-0152) — failure entries in the AvailabilityPlan
- Related:
    - ADR 0020 — simulation execution v2 (`ResourceAvailability`, `FailurePolicy`)
    - ADR 0024 — half-open tick intervals
    - ADR 0037 — VAP selection by planned utilization (reads the failure entries)

## Context

`ResourceFailureModel` (MTTF, MTTR distributions) and `ResourceFailureController` exist in
the StateModel and survive persistence (T-0142), but the v2 simulation ignores them. The
controller's own failure / repair state machine (`get_next_available_time`,
`get_repair_downtime_during_window`) has no caller; it counts the time to failure in
calendar time, while the model's docstring defines MTTF as operating time. The
distributions draw from the global `random` / `np.random` state, so sampling failures
inside the run would shift every process time drawn after it. The runtime profile of the
fixed t_shirt run shows the engine at 1.7 % of the self time (E-019 baseline); quality goal
2 forbids a slowdown.

## Decision

1. **Source.** A Resource fails only if it has a `ResourceFailureController`; its
   `ResourceFailureModel` gives the time to the next failure (MTTF) and the repair duration
   (MTTR), both in seconds. Resources without controller never fail.
2. **Operating time (user 2026-11-09).** The time to the next failure counts only the time
   the resource executes ProcessExecutions. An idle resource does not age; a paused
   ProcessExecution does not count as operating time for any of its resources. A failure
   therefore always occurs during a running ProcessExecution.
3. **Failure clock.** `ResourceFailureClock` keeps per resource the remaining operating time
   to the next failure and the sequence of sampled (time to failure, repair duration)
   pairs. Sampling runs in an isolated random state per resource, derived from
   `engine.failures.seed` and the resource identification: the global random state is
   saved, replaced, and restored around each sampling. The run with failures switched on
   draws the same process times as without failures (common random numbers), and the
   failures of a resource do not depend on other resources or on the start order.
4. **Pause of a running ProcessExecution (the simulation waits).** When a ProcessExecution
   starts, the engine asks the clock for its participating resources with controller. A
   pure function walks the work: the next failure is the participating resource with the
   least remaining operating time; if it falls inside the remaining work, the
   ProcessExecution pauses on all participating resources for that repair duration (they
   stay occupied, start nothing else, and do not age), then continues. End = planned end +
   sum of the pauses. The result is committed to the clock once at the start; there is no
   per-tick polling. No new `FailurePolicy`; `max_delay` semantics are unchanged. Plan-PEs
   waiting for a paused resource wait as for any occupied resource.
5. **No start blocking.** Because a failed resource is always held by its paused
   ProcessExecution, the engine keeps `AlwaysAvailable` as `ResourceAvailability`; the
   protocol stays for working-time calendars.
6. **Performance.** Per start: one dict lookup per participating resource (resources
   without controller are skipped), constant work per failure inside the ProcessExecution;
   sampling in chunks ahead of need. Switched off, no clock exists and the engine runs its
   current code path.
7. **Knowledge.** Agents are not informed (no message, no notification). At the failure
   tick the simulation writes an entry into the resource's `AvailabilityPlan`:
   `Blocker Name = "ResourceFailure"`, Event Type `ACTUAL`, Start = failure, End = failure +
   expected repair duration (mean of the MTTR distribution); at the repair end the End is
   corrected to the actual repair end. The engine schedules these two events from the
   result of point 4; the entry is written by a dedicated method without clash check (it
   overlaps the paused ProcessExecution by design). Agents observe only this entry and the
   shifted ProcessExecutions.
8. **Switch.** Scenario YAML `engine.failures: {enabled: bool, seed: int}`; default
   switched off.

## Consequences

- Positive: failures become visible in simulation results and KPIs without changing the
  agents; runs with failures off are unchanged (same code path, same random numbers).
- Positive: process time draws stay comparable across failure variants (common random
  numbers), so KPI differences are caused by the failures.
- Positive: deterministic and cheap: the pause is computed once per start.
- Negative: the `AvailabilityPlan` holds entries that are not ProcessExecutions; the
  glossary term is extended in T-0152 and readers of the plan must filter by
  `Blocker Name` where they expect ProcessExecutions only.
- Negative: the controller's calendar-time state machine stays unused and contradicts
  point 2; it is recorded as debt, not removed here.
- Follow-up: T-0151 (`ResourceFailureClock`, pause function), T-0162 (engine), T-0152
  (switch, wiring, AvailabilityPlan entry, glossary), T-0153 (downtime KPI); agent
  reactions and aborting a running ProcessExecution are a later epic.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Calendar time (resource also fails while idle) | User decision 2026-11-09: operating time |
| Use the controller's state machine (`get_next_available_time`) | Calendar time, stateful per call, draws from the global random state; not reproducible across variants |
| `FailureAvailability` as `ResourceAvailability` with pre-sampled intervals | Only fits calendar time; with operating time the failure tick depends on the executed ProcessExecutions |
| Sample failures on the fly with the global random state | Shifts the random numbers of all later process times |
| Pass a random generator into `ProbabilityDistribution` | Changes the public API of all distributions (state model core) for one caller |
| Inform agents with a failure message | User decision 2026-11-09: agents only observe effects |
| Abort the running ProcessExecution | User decision 2026-11-09: it pauses and resumes |
