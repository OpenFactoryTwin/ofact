# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0020. Execute plan-PEs in a lean event-discrete engine with gates instead of a plan-event queue

- Status: accepted
- Date: 2026-10-31
- Revisions:
    - 2026-11-01 (user: "currently wait for all delays in the simulation
      execution — no fail") — `ExecutionPolicy.max_delay` defaults to `None`
      (no failure by delay); waiting for a predecessor in the planned order
      never counts towards an allowed delay — a configured delay counts again
      once the predecessor is finished, so only the plan-PE's own blockers
      (resource, part, storage) can make it fail. Status unchanged.
    - 2026-11-23 (user: Orders whose parts cannot arrive are deferred, no silent
      hang; E-023 T-0209) — in an execution deadlock a plan-PE blocked by
      `PART_NOT_AVAILABLE` fails with that reason instead of waiting without
      end (section "Deadlock report"); an error while the engine runs inside a
      clock advance ends the run with that error (ADR 0019 clock). Status
      unchanged.
    - 2026-11-23 (user, E-025 F22b: no silently open Orders) — in a deadlock also
      plan-PEs blocked by `STORAGE_FULL` or `PART_NOT_AT_ORIGIN` fail with their
      reason; the deadlock is reported once before. A run names every Order that is
      neither finished nor deferred in its warnings. Status unchanged.
- Affects:
    - `ofact/env/simulation/v2/` (new package, E-014) — `ledgers.py` (T-0095),
      `claim.py`, `watchers.py` (T-0096), `engine.py`, `events.py` (incl. the
      `ExecutionFeedback` protocol), `sequences.py`, `policy.py` (T-0097),
      `completion.py` (T-0098)
    - `ofact/twin/change_handler/change_handler_v2.py` (new, T-0099) —
      `ChangeHandlerSimulationV2`
- Related:
    - Concept `ofact/twin/agent_control_v2/docs/concepts/simulation_execution.md`
      (this ADR decides its open questions 1, 2, 5, 6, 9 for the MVP)
    - ADR 0019 (in-process runtime) — the engine is an external event source of
      the `SimulationClock`; integer ticks
    - v1 `ofact/env/simulation/event_discrete.py`, v1 `ChangeHandlerSimulation`,
      v1 `EnvInterfaceBehaviour` — frozen, not modified
    - Epic E-014, user decisions 2026-10-31 (lean engine; three unavailabilities;
      material parts `dispatched` from the station storage)

## Context

The v1 engine (`EventDiscreteSimulation`) keeps a future calendar of plan-PEs,
fixed per-resource execution orders and predecessor lists, and silently shifts a
plan-PE into the future when it cannot start. Agents never learn why a process
execution is late, storage capacity is not checked at all (`Storage.add_entity`
only checks the entity type), and the engine is driven by the change handler's
round barrier. v2 agents need an environment that tells them when the physical
world deviates from the plan: (1) a part is not at the origin, (2) a resource is
not available as planned (occupied, outside its working times, down), (3) there
is no spatial capacity at the destination. The StateModel already applies the
effects of an actual-PE correctly (`ProcessExecution.create_actual`,
`ProcessExecution.execute` -> transformation, transition, quality).

## Decision

We will execute plan-PEs in a new **event-discrete** simulation
(`ofact.env.simulation.v2.SimulationExecution`) that keeps the existing entry
point `execute_process_execution`, replaces the plan-event queue by an
engine-event heap plus gates, holds only the **state now** of the shop floor,
starts a
plan-PE when all its gates can be claimed at once, reports blocking reasons and
failures to the submitting agent, and reuses the StateModel's own actual-PE
logic.

### 1. Place and shape — event-discrete, one entry point

- New package `ofact/env/simulation/v2/`; v1 stays untouched.
- It is an event-discrete simulation: time jumps from event to event. What
  changes against v1 are the internals, not the paradigm.
- **Entry point:** `execute_process_execution(process_execution,
  deviation_tolerance_time_delta=None, notification_time_delta=None)` — same
  name and signature as `Environment.execute_process_execution`, so the base
  `ChangeHandler.add_planned_process_execution` hands plan-PEs to v1 and v2 the
  same way. This is the only `Environment` method v2 keeps; `SimulationExecution`
  does **not** subclass `Environment` (time getters come from the clock via
  `ChangeHandlerSimulationV2`, order releases from the OPA).
- v2 additions: `cancel(plan_pe)`, `next_event_tick()`, `run_until(tick)`. The
  last two implement the `ExternalEventSource` protocol of the `SimulationClock`
  (ADR 0019); the engine never advances time itself.
- Integer ticks inside the engine; conversion only at the StateModel boundary
  via the clock (`to_tick`, `to_ticks`, `to_datetime`).

### 1a. Event heap + gates instead of the plan-event queue

v1 (`PlannedEventsQueue`) stores **plan-PEs themselves as future events** in a
sorted numpy array: every insert/remove copies the array (`np.insert` /
`np.delete`, O(n)), lookups scan it (`np.where`, O(n)), and a plan-PE that cannot
start is popped, checked and **re-inserted at a later time** — the same PE is
handled again and again, and the plan silently moves.

v2 separates the two things the queue mixes:

| Concern | v1 | v2 |
|---|---|---|
| What happens when | plan-PEs + actual-PEs in one sorted array | `heapq` of **engine events only**: `START_DUE` (planned start reached), `FINISH`, `RETRY` (resource working time / repair), `EXPIRE` (allowed delay over); O(log n) push/pop, tie-break by (tick, kind, sequence) |
| Why a PE waits | re-insert at a guessed later time | the PE waits on **the one gate** that blocks it (`WatcherIndex`); it is touched again only when that gate is released |
| Where a PE is | implicit in the queue | `PERegistry`: pe -> handle with state ADMITTED / BLOCKED / RUNNING / DONE / FAILED / CANCELLED |

Effect: each PE is handled a constant number of times (admit, start, finish,
plus one wake per gate release), independent of how long it waits; a delayed
predecessor blocks its successor through the shared gate without any
re-scheduling; and the engine can always name the blocking reason.

### 2. State-now ledgers (no calendar)

Built once from the StateModel, then updated only by the engine:

| Ledger | Holds | Answers in O(1) |
|---|---|---|
| `ResourceLedger` | holder (running PE) per resource; `unavailable_until` per resource | is the resource free now? |
| `MaterialLedger` | location (resource) per part; reserving PE per part; free parts per (entity type, location) | is the part at the origin and not taken? which free part of type X at L? |
| `StorageLedger` | occupied + reserved slots vs. capacity per (resource, entity type) and per resource | is there room for one more entity of type X at L? |

Capacity comes from the StateModel (`Storage.capacity`, `StoragePlaces` /
`WorkStation` / `Warehouse` `get_available_capacity_entity_type`); the engine
enforces it because `add_entity` does not.

### 3. Gates — one per unavailability

A plan-PE needs all of its gates; each gate maps to one blocking reason:

| Gate | Free when | Blocking reason |
|---|---|---|
| Part gate (pre-planned part) | part is at `origin` and not taken by a running PE | `PART_NOT_AT_ORIGIN` |
| Pool gate (dispatched material part) | a free part of the required entity type is at the location | `PART_NOT_AVAILABLE` |
| Resource gate | resource has no holder | `RESOURCE_OCCUPIED` |
| Resource time gate | now is inside the resource's working time and the resource is not down (`AvailabilityPlan` working times, `get_next_available_time`) | `RESOURCE_NOT_AVAILABLE` |
| Storage gate | destination has a free slot for the moved entity's type | `STORAGE_FULL` |

- **Claim all-or-nothing** in a deterministic order (gate kind, entity id); on
  the first busy gate everything is rolled back. No hold-and-wait, so no
  resource deadlock inside the engine.
- **Waiting:** a PE blocked by an occupancy gate (part, pool, resource, storage)
  registers on exactly that gate in the `WatcherIndex` and is retried only when
  the gate is released (wake the highest-priority waiter; priority = planned
  start time at full precision, then submission sequence — see section 5a).
  A PE blocked by the resource time gate gets one timed
  retry at `unavailable_until`. No polling.
- **Storage slots:** at start the destination slot is reserved and the origin
  slot is freed (the entity leaves the origin); at finish the reservation becomes
  occupancy. Freed slots wake storage waiters.

### 3a. Planned order per entity (predecessor graph) — amendment 2026-10-31

Durations vary (sampled from distributions), so a predecessor may take longer or
shorter than planned. Gates alone would then let a later-planned process
execution overtake an earlier one on the same resource (e.g. A waits for a late
part, B is due and the resource is free). User decision: the planned order must
be kept. Therefore:

- **Sequence per entity.** For every exclusive resource and every (non-created)
  part of a plan-PE, the engine keeps the ordered list of admitted plan-PEs
  (inserted by planned start at full precision, then submission sequence; never
  before a running one). Together these lists form the predecessor graph over
  entities.
- **Sequence gate.** A plan-PE may only start when it is the head of the
  sequence of each of its entities; otherwise it is blocked with reason
  `PREDECESSOR_NOT_FINISHED` and waits on that entity's sequence. A finished
  (or removed) plan-PE leaves its sequences, which wakes the next one.
  Dispatched (anonymous) parts have no sequence.
- Because every sequence is ordered by the same global key, the graph is
  acyclic; `shift` keeps positions, so it stays acyclic.
- **Availability is determined by the engine** from this graph and the gates —
  not from planned data such as `AvailabilityPlan` / `get_next_available_time`
  (which are agent plans). The `ResourceAvailability` hook stays for real
  calendars or disturbances later (default: always available).

### 4. Start policy and failures

- **Start mode** (engine setting, user decision):
  - `PULL_FORWARD` (default): a plan-PE that has a predecessor in one of its
    sequences may start as soon as all predecessors are finished and all gates
    are free — also before its planned start (like v1's pull-forward), limited by
    an optional `max_pull_forward`. A plan-PE without any predecessor starts at
    its planned start.
  - `AS_PLANNED`: never before the planned start.
- The allowed start delay bounds the wait: the plan-PE's
  `deviation_tolerance_time_delta` (existing `execute_process_execution` /
  `ProcessExecutionAction` parameter: "permitted to handle deviations from the
  planned start within the time delta"), falling back to one global engine
  setting `max_delay`. If not started by planned start + allowed delay, the PE
  fails with the reason of its current blocking gate. An expiry event is
  scheduled for every admitted PE, so a blocked PE always ends.
- **Failure policy for the order** (configurable globally, overridable per
  resource, user decision):
  - `ADVANCE` (default): a failed plan-PE leaves its sequences; successors move
    up. A replacement submitted later is inserted behind the already started
    plan-PEs.
  - `HOLD`: on the sequences of resources with this policy the failed plan-PE
    keeps its position as a hole; successors wait until the agent submits a
    replacement with `replace(failed, new)` (takes over the position) or removes
    the hole with `cancel(failed)`.
  Parts follow the global policy.
- `cancel(pe)` removes a plan-PE that has not started (or a failed one's holes);
  successors move up; after start it is a no-op.
- `shift(pe, new_planned_start)` moves a plan-PE that has not started to a new
  planned start; its positions in the sequences stay the same (order kept), its
  start and expiry events are re-scheduled.
- **Deadlock report:** when all admitted PEs are blocked and the only pending
  engine events are expiries, the engine reports an execution deadlock once
  (list of PE + blocking gate). Agents may react; otherwise the expiries fail the
  PEs.
- **Starved plan-PEs (revisions 2026-11-23):** in such a deadlock nothing in the
  engine can bring a part, free a storage place or move a part to the origin any
  more, and the clock advances only when all agents wait (no supply is being
  negotiated). After the deadlock report (once), a plan-PE blocked by
  `PART_NOT_AVAILABLE`, `STORAGE_FULL` or `PART_NOT_AT_ORIGIN` therefore fails at
  once with that reason (also without `max_delay`); successors that then block the
  same way fail too. The agents' failure path (FAILED result, retry budget) defers
  the Order; the run reports deferred Orders in its warnings and as
  `orders_deferred`, and every Order still open at the end with its open step and
  blocking reason. Resource blockers keep the report-once behaviour.
- A later end of a predecessor holds its gates and sequence positions longer;
  successors start later automatically. Reporting larger deviations to the
  agents is a follow-up (section 8).

### 5. Duration

- MVP: deterministic **expected** lead time of the plan-PE
  (`ProcessExecution.get_expected_process_lead_time`, seconds), converted with
  `SimulationClock.to_ticks`: a positive duration rounds up to at least 1 tick,
  a duration of **0 stays 0** (section 5a).
- Behind a `DurationModel` protocol so stochastic sampling
  (`get_process_lead_time`, seeded per resource) can follow without engine
  changes.

### 5a. Zero-duration processes and their order

Some processes take no time, e.g. a switch deciding whether an entity continues
on conveyor belt A or B. They are executed with duration 0 (start = end), not
stretched to one tick. Their order is guaranteed by three rules:

1. **Causality through gates (main rule).** Processes that must follow each other
   share an entity: the switch decision and the following transport both need
   the same part. The second process cannot claim the part before the first one
   has finished and released it, so the order holds even inside one tick, with
   no timestamps involved.
2. **Same-tick processing.** `run_until(t)` processes events until the heap holds
   no event at tick <= t, including events created during the run: a 0-duration
   start pushes its `FINISH` at the same tick; same-tick tie-break is
   `FINISH` < `START_DUE` < `RETRY` < `EXPIRE`, then sequence — so a finished
   process releases its gates before further starts at that tick are tried, and
   the waiting successor starts right after it, still at tick t.
3. **Order without a shared entity.** Several plan-PEs due at the same tick are
   tried in their planned order: planned start time at full precision (sub-tick),
   then the order in which they were submitted (`execute_process_execution`
   call sequence) — never by object id.

Guards: a chain of 0-duration processes is bounded by the number of admitted
PEs; more same-tick events than a configured limit (default: 10 x admitted PEs)
raises an error naming the PEs (zero-time loop). The always-on invariant is
start <= end (not start < end).

**Consequence for ADR 0019:** `SimulationClock.to_ticks` currently returns at
least 1 tick for every duration. It is amended: `to_ticks(0) == 0`, positive
durations still round up to at least 1 tick (so a 5 ms process at 1 s resolution
does not vanish). Code change and test in T-0095 (first E-014 code task).

### 6. Actual-PE creation and state change

At finish the engine creates the actual-PE with the StateModel's own logic:
`plan.create_actual(source_application, time_specification=True,
executed_start_time=..., process_lead_time=...)` and `actual.execute()`
(transformation, transition incl. `situated_in` / storage add and remove,
quality). The actual-PE is then handed to the change handler
(`add_actual_process_execution`), which stores it and informs subscribers. The
engine updates its ledgers from the claimed gates, not by re-reading the
StateModel. Material parts picked through a pool gate are written into the plan-PE's
`parts_involved` (with their entity transformation node) right before
`create_actual` / `execute()`, because `execute()` applies the plan-PE's parts —
the engine fills in what the ResourceAgent left open (T-0098). The open inputs
are derived by `read_plan` from the process's transformation model (root nodes
of type ingredient / sub entity not covered by the plan-PE). The actual-PE's end
time is set to the exact tick time (`create_actual` rounds to whole seconds);
afterwards the material ledger is re-synchronised from `situated_in`.

### 7. Feedback to agents

`ExecutionFeedback` protocol in `ofact/env/simulation/v2/events.py` (producer
side; `twin/change_handler` and agents implement it structurally — revised
2026-10-31, user):

| Callback | When |
|---|---|
| `on_started(plan_pe, tick)` | all gates claimed, PE runs |
| `on_finished(plan_pe, actual_pe, tick)` | PE finished, actual-PE stored (plan-PE for routing) |
| `on_failed(plan_pe, reason, tick)` | allowed start delay expired (reason = blocking gate) or cancelled |
| `on_deadlock(report, tick)` | deadlock report (section 4) |

`ChangeHandlerSimulationV2` (new class, inherits the StateModel write path of
the base `ChangeHandler` and answers the time getters from the clock) routes each callback by **direct call** to the agent
that submitted the plan-PE (the RA of `main_resource`), which wakes itself
(ADR 0019 "wake now"). `act(ProcessExecutionAction)` stores the plan-PE and calls
`engine.submit` in the same call — no batch, no round barrier. The v1
`EnvInterfaceBehaviour` is not extended.

### 8. Out of the MVP (follow-up epic)

- **Deviation feedback** (user requirement, later): report larger deviations to
  the agents while a PE runs or when it ends — e.g. `on_deviation(plan_pe,
  expected_end, tick)` when the expected end moves beyond the tolerance, and the
  existing `notification_time_delta` ("notify before completion"). The
  parameters are already accepted and stored per PE in the MVP, so this needs
  no interface change.
- Stochastic durations, quality-based failures, disturbances during a run,
  dispatching of resources incl. relocation, invariant modes FAST/SAFE/PARANOID
  beyond the always-on cheap checks (monotonic time, holder free before claim,
  start <= end, part at origin at start).

## Consequences

- Positive: agents learn *why* a process execution is late or failed (part,
  resource, storage); the plan stays the agents' business, the engine never
  re-plans or shifts plans.
- Positive: O(1) gate checks, event-driven waiting, no calendar and no polling;
  the engine only consumes CPU when events happen.
- Positive: actual-PEs are created by the same StateModel code as before, so
  results stay comparable to v1.
- Negative: storage capacity becomes a real constraint, so blocking and
  deadlocks become possible where v1 silently overfilled storages; mitigated by
  the deadlock report, `max_delay` and the failure of part-starved plan-PEs.
- Negative: `ProcessExecution.execute()` is comparatively expensive; if the
  benchmark (E-016) shows it as a hotspot, a lighter state applier is the
  follow-up.
- Positive: same entry point `execute_process_execution` as v1 — the change
  handler hands plan-PEs over unchanged, and `deviation_tolerance_time_delta` /
  `notification_time_delta` are reused instead of new parameters.
- Negative: two engines coexist until v1 is retired.
- Follow-up: concept `simulation_execution.md` open questions 1, 2, 5, 6, 9
  marked decided; v2 arc42 ch. 05/08/09 updated in T-0113.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Extend v1 `event_discrete.py` | v1 is frozen; predecessor/queue logic is hard to understand and shifts plans silently |
| Subclass `Environment` | only `execute_process_execution` is needed; the base drags the unused v1 `PlannedEventsQueue` and time setter along |
| Keep the `PlannedEventsQueue` | O(n) array copies and scans per event; plan-PEs re-inserted while waiting; no blocking reason |
| Engine-owned future calendar of plan-PEs | duplicates the agents' local schedules; O(log m) calendar checks instead of O(1) state-now |
| Order only through gates (no predecessor graph, original concept) | with varying durations later-planned process executions overtake earlier ones on the same resource; the planned order must be kept (user, 2026-10-31) |
| Re-implement transformation/transition in a new `StateApplier` | duplicates domain logic already in `ProcessExecution.execute()`; risk of diverging results |
| Extend v1 `EnvInterfaceBehaviour` with new callbacks | v1 is frozen; v2 needs its own small protocol |
| Storage capacity not checked (as v1) | user requirement: spatial capacity is one of the three unavailabilities |
