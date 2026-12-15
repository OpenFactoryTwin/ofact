<!-- This file was developed with AI assistance. -->

# Simulation Execution v2 — Concept (event-discrete execution layer)

**Status:** concept; MVP decisions recorded in ADR 0020 (accepted, 2026-10-31), implemented by epic E-014
**Scope:** `ofact/env/simulation/` — the event-discrete execution engine (`event_discrete.py`
today) and its proposed v2 internal decomposition.
**Companion:** `resource.md` (R-loop: the `main_resource`'s RA submits
plan-PEs and receives actual-PE callbacks); `order.md` (B9: the OA
consumes `INFORM_RESULT`); `system_architecture.md` (Level 1).
**Supersedes:** none. The v1 module `ofact/env/simulation/event_discrete.py` stays in place
and frozen until an epic lands this concept; this document only records the target design.

## 1. Goal & Scope

Provide the event-discrete execution layer that turns accepted **plan Process Executions**
(plan-PEs) into **actual Process Executions** (actual-PEs) under stochastic duration, quality
and disturbance, and reports deviations back. The engine is the **environment**, not the
control. It accepts plan-PEs, decides only about *start, duration and success*, produces
actual-PEs and reports deviations. It **never re-plans** — re-planning stays with the
OrderAgent / ResourceAgent.

### What the engine is (and is not)

- **The engine is the environment.** It holds the physical "now" state of the shop floor
  (resource occupancy, part location, mobile-resource position) and advances it event by
  event. It does not negotiate, does not hold preferences, does not rank branches.
- **The engine is change-handler-driven, not agent-driven.** All plan-PEs enter through the
  `ChangeHandler` (`act` → `add_planned_process_execution` → `_environment.execute_process_execution`);
  all actual-PEs leave through the `ChangeHandler` (`add_actual_process_executions` → fan-out
  to subscribed `EnvInterfaceBehaviour`s). The v1 module already works this way
  (`event_discrete.py` module docstring; `ChangeHandlerSimulation.go_on` calls
  `await self._environment.simulate()`). v2 keeps this hub unchanged and only replaces the
  engine **internals**.
- **The engine has no cyclic behaviour.** It exposes a synchronous `run_until(horizon)` and a
  `next_event_time()`. The `main_resource`'s owning ResourceAgent submits a plan-PE once and
  is called back once per actual-PE / deviation — fire-and-forget on the engine side. Cyclic
  behaviour lives in the RA's `ExecutionBehaviour` (R5, see RA concept §6), not in the engine.
- **No pseudo-agent.** The engine is **not** wrapped in a `SimulationExecutionAgent` that
  drains inboxes or publishes to a `FeedbackSink`. That would bypass the change handler,
  duplicate the feedback channel and create a second time master. The change handler remains
  the single hub between environment and agent control.
- **No engine-owned future calendar of plan-PEs.** The engine keeps the *state-now* of the
  shop floor (occupancy, location, position) plus its own internal event heap. Future
  scheduling knowledge lives in the agents' `LocalSchedule` (RA concept X3). The
  `AvailabilityPlan` (glossary: "Plan for chronological scheduling of process executions on a
  resource") is **consulted** for resource availability windows, not maintained by the engine
  as a calendar.

### Responsibility split (engine vs. agents)

| Concern | Engine | Agent (RA/OA) |
|---|---|---|
| Create plan-PE | — | ✔ (RA on accept-proposal, P9) |
| Allocate `pre-planned` entities (concrete instance) | — | ✔ (RA, before handover) |
| Determine and allocate `dispatched` entities (from the process model), incl. relocation of the nearest free resource | ✔ (at start, `Dispatcher`, §6.10) | — |
| Decide start time (gates free?) | ✔ | — |
| Sample duration, quality | ✔ | — |
| Produce actual-PE + transformation | ✔ | — |
| Detect deviation | ✔ (report) | ✔ (react) |
| Enforce sequence | ✔ (physical, via gates) | ✔ (logical, via work plan / priority chart) |

> **Superseded (ADR 0020 §3a, 2026-10-31):** with sampled durations, gates alone let later-planned process executions overtake earlier ones. The engine now keeps the planned order per entity (predecessor graph over resources and parts), with start mode `PULL_FORWARD` / `AS_PLANNED`, failure policy `ADVANCE` / `HOLD` (per resource) and `shift` / `replace`. The paragraph below is historical.

**Sequencing core idea.** There is no explicitly maintained predecessor DAG inside the
engine. The sequence emerges physically from part location and resource occupancy: the
origin must hold the part, the resource must be free. The planned start time serves only as a
*priority*, not as a gate. This is markedly more robust against shifts than a predecessor
counter: a delayed predecessor automatically blocks the successor through the shared gate,
with no bookkeeping.

## 2. Relationship to existing concepts & ADRs

| Decision / doc | How this concept relates |
|---|---|
| `event_discrete.py` (v1) | Source of the *coupling* (change-handler hub, subscription fan-out). v2 reuses the coupling and replaces the *internals* (entity-event-queues → state-now ledger + watcher index). v1 stays frozen until an epic lands. |
| `ChangeHandlerSimulation` | Stays the sole driver: `go_on` → `await self._environment.simulate()`. The v2 engine is a drop-in replacement for `_environment`. |
| `EnvInterfaceBehaviour` (`twin/agent_control/behaviours/env_release/interface.py`) | Callback surface the change handler already calls (`inform_actual_process_execution`, `request_go_on`). v2 extends it with deviation / failure / deadlock callbacks (§7, §10.2 — ADR-worthy API extension). |
| `resource.md` (R-loop) | Counterpart: the RA owning `plan.main_resource` is the single submitter; R5 forwards due plan-PEs to the env and emits `INFORM_RESULT` on the actual-PE callback. This concept is the *other side* of the RA's open question "Actual-PE / B9 event source — until `ChangeHandlerV2` lands, the same shim pattern as E-006 applies" (RA §10.7). |
| `order.md` (B9) | The OA consumes `INFORM_RESULT` produced by the RA from the engine's actual-PE callback (OA §6, B9). |
| ADR 0012 (v2 SimulationStarter) | Launches the v2 agents + environment. The starter wires `environment_class` to the v2 engine; this concept defines what that class is. |
| ADR 0013 (v2 module layout) | Layer split. The engine lives under `ofact/env/simulation/` (env-owned, not `agent_control_v2/`); this doc lives in `agent_control_v2/docs/` only because it is the companion to the RA/OA push concepts. |
| `ofact/AGENTS.md` | `env/` owns the simulation; new module / public API → ADR first (§10.1). |

## 3. Architecture (Level 1)

```mermaid
flowchart TD
    subgraph IN["Input (from ChangeHandler)"]
        SUB["submit(plan-PEs)"]
        CAN["cancel(pe_id)"]
    end

    subgraph CORE["SimulationExecution (v2 engine)"]
        HEAP["EventHeap<br/>time, kind, seq"]
        REG["PERegistry<br/>pe_id -> PEHandle"]
        LOOP["Event-Loop"]
        DISP["Dispatcher<br/>determine open entities"]
        CLAIM["ClaimEngine<br/>all-or-nothing"]
        WATCH["WatcherIndex<br/>gate -> waiting PEs"]
    end

    subgraph LEDGER["State-now ledger (O(1))"]
        RL["ResourceLedger<br/>holder, binding"]
        ML["MaterialLedger<br/>part -> location, reserved"]
        PL["PositionLedger<br/>mobile resources"]
    end

    subgraph STOCH["Stochastics"]
        DM["DurationModel"]
        QM["QualityModel"]
        DIST["DisturbanceModel"]
        RNG["RngStreams<br/>seed per resource"]
    end

    subgraph OUT["Output (to ChangeHandler)"]
        APPLY["StateApplier<br/>apply actual-PE"]
        FB["Feedback callbacks<br/>PeStarted, PeFinished, PeDeviation, PeFailed, ExecutionDeadlock"]
    end

    SUB --> REG --> HEAP
    CAN --> REG
    HEAP --> LOOP
    LOOP --> DISP --> CLAIM
    CLAIM <--> RL
    CLAIM <--> ML
    CLAIM --> WATCH
    LOOP --> DM --> RNG
    LOOP --> QM
    DIST --> HEAP
    LOOP --> APPLY --> PL
    APPLY --> FB

    classDef in fill:#fef9c3,stroke:#a16207,color:#713f12
    classDef core fill:#fdf6e6,stroke:#b07d2b,color:#5c3e16
    classDef led fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    classDef st fill:#dbeafe,stroke:#1e40af,color:#1e3a8a
    classDef out fill:#fee2e2,stroke:#991b1b,color:#7f1d1d
    class SUB,CAN in
    class HEAP,REG,LOOP,DISP,CLAIM,WATCH core
    class RL,ML,PL led
    class DM,QM,DIST,RNG st
    class APPLY,FB out
```

> **Reconciliation note (vs. an earlier draft).** An earlier draft wrapped the engine in a
> `SimulationExecutionAgent` pseudo-agent that drained `PLAN_PE`/`CANCEL_PE` inboxes and
> published actual-PEs to a `FeedbackSink`. That design is **rejected** here: it bypasses the
> `ChangeHandler`, duplicates the feedback channel, and makes the engine a second time master.
> v2 keeps the existing change-handler hub (§7) and replaces only the engine internals
> shown above.

## 4. v1 → v2 delta

| v1 (`event_discrete.py`) | v2 (this concept) |
|---|---|
| `_planned_events_queue` (`PlannedEventsQueue`) — future calendar of plan-PEs + actual-PEs interleaved | `EventHeap` — engine-internal events only (FINISH/ADMIT/TRY_START/DISTURBANCE/DEADLINE); no future calendar of plan-PEs |
| `_entity_events_queues` per `AvailabilityPlan` (per-resource event queue + part queue) | `ResourceLedger` + `MaterialLedger` + `PositionLedger` — state-now, O(1) gate checks |
| `_resource_execution_orders` / `_part_execution_orders` (fixed predecessor ordering) | removed — sequence emerges from gate occupancy (§1 sequencing core idea); no predecessor bookkeeping |
| `_predecessor_process_executions` (explicit predecessor list) | removed — a delayed predecessor blocks its successor through the shared gate, not through a counter |
| `check_plan_process_executability` → shift into the future via the queue | `try_start` → on the first blocked gate, register one watcher and retry on wake (no future shift of the plan-PE itself) |
| `_handle_actual_process_execution` + `_try_to_bring_process_executions_forward` (pull-forward on negative deviation) | `StateApplier` applies the actual-PE; pull-forward is the watchers' automatic wake-on-release, not a separate pass |
| lead time via `_get_process_lead_time` (plan-derived, no stochastics in base) | `DurationModel.sample` (lognormal, clipped) per resource stream — reproducible |
| no quality / disturbance model | `QualityModel` (resulting quality vs. threshold → FAILED) + `DisturbanceModel` (resource down, finish-token shift) |
| `EventDiscreteWithRoutePlanningSimulation` subclass (routing service coupling) | optional `RouteGate` in the claim (ADR 0062, default off): the route of the active moving resource is searched and reserved at the start, its arrival sets the duration; no route → `ROUTE_BLOCKED`, retry. Off: the transport PE of the active moving resource carries its own lead time, sampled like any other |
| feedback: `change_handler.add_actual_process_executions` (batch) | unchanged — same hub, same method; plus deviation / failure / deadlock callbacks (§7) |
| no cancel path | `cancel(pe_id)` — `discard branch` (RA P10) before RUNNING; no-op after |
| all entities fixed in the plan-PE | allocation mode per entity group (§6.10): `pre-planned` entities verified, `dispatched` entities determined and assigned at start by the `Dispatcher` |

**Removed:** planned-events queue as a plan-PE calendar, fixed resource/part execution
orders, predecessor lists, the pull-forward pass. **New:** state-now ledgers, `ClaimEngine`
(all-or-nothing), `WatcherIndex`, stochastics, `cancel`, `next_event_time`, dispatching of
`dispatched` entities.

## 5. Component mapping (Level 2)

Proposed module decomposition under `ofact/env/simulation/` (code, out of scope here; flagged
ADR-worthy, §10.1). Each module is one concern; the engine class subclasses `Environment`.

```mermaid
flowchart LR
    subgraph ENV["ofact/env/simulation/"]
        direction TB
        ENG["engine.py<br/>SimulationExecution(Environment)"]
        LED["ledgers.py<br/>ResourceLedger - MaterialLedger - PositionLedger"]
        DSP["dispatch.py<br/>Dispatcher"]
        CLM["claim.py<br/>ClaimEngine - Gate - PoolGate"]
        WCH["watchers.py<br/>WatcherIndex"]
        STO["stochastics.py<br/>DurationModel - QualityModel - DisturbanceModel - RngStreams"]
        CMP["completion.py<br/>build_actual - StateApplier"]
        EVT["events.py<br/>EventKind"]
    end

    subgraph CH["ofact/twin/change_handler/"]
        CHS["ChangeHandlerSimulation<br/>(unchanged hub)"]
    end

    subgraph AC["ofact/twin/agent_control_v2/"]
        RA["ResourceAgent.ExecutionBehaviour<br/>submit + INFORM_RESULT"]
        EIB["EnvInterfaceBehaviour (extended)<br/>PeStarted/Finished/Deviation/Failed/Deadlock"]
    end

    ENG --> LED
    ENG --> DSP
    ENG --> CLM
    ENG --> WCH
    ENG --> STO
    ENG --> CMP
    ENG --> EVT
    CHS -->|act / simulate / add_actual| ENG
    ENG -->|callbacks| CHS
    CHS -->|inform_actual + new callbacks| EIB
    EIB --> RA
    RA -->|act(ProcessExecutionAction)| CHS

    classDef env fill:#fdf6e6,stroke:#b07d2b,color:#5c3e16
    classDef ch fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    classDef ac fill:#fee2e2,stroke:#991b1b,color:#7f1d1d
    class ENG,LED,DSP,CLM,WCH,STO,CMP,EVT env
    class CHS ch
    class RA,EIB ac
```

> Scope note: `ChangeHandlerSimulation`, `EnvInterfaceBehaviour` and `Environment` are
> base/adjacent classes. Per `ofact/AGENTS.md` and `agent_control_v2/AGENTS.md` they are only
> editable when a task explicitly lists them; the epic must list them. The change handler
> itself is **not** modified in semantics — only the `EnvInterfaceBehaviour` callback surface
> grows (§7, §10.2).

## 6. Process Execution lifecycle and engine internals

### 6.1 PE lifecycle

```mermaid
stateDiagram-v2
    [*] --> ADMITTED : submit(plan_pe)
    ADMITTED --> READY : release time reached
    READY --> RUNNING : try_start ok
    READY --> RELOCATING : try_start ok, dispatched resource elsewhere
    RELOCATING --> RUNNING : relocation done
    READY --> BLOCKED : gate busy
    BLOCKED --> READY : watcher woke
    RUNNING --> RUNNING : disturbance : end shifted
    RUNNING --> DONE : FINISH
    READY --> FAILED : max_delay exceeded
    BLOCKED --> FAILED : max_delay exceeded
    ADMITTED --> CANCELLED : cancel (discard branch)
    BLOCKED --> CANCELLED : cancel
    DONE --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

### 6.2 Event-Loop

`SimulationExecution.run_until(horizon)` processes every engine event up to `horizon` and
returns the new actual-PEs. It does **not** pull plan-PEs from anywhere — they were admitted
earlier via `submit`. The change handler calls `run_until` from `go_on` and uses
`next_event_time()` to advance simulation time to the next event rather than fixed-stepping.

```python
# simulation/events.py — tie-break priority within the same timestamp
class EventKind(IntEnum):
    FINISH = 0  # release first, then ...
    ADMIT = 1  # admit new plan-PEs, then ...
    TRY_START = 2  # try starts (freed capacity reusable same tick)
    DISTURBANCE = 3
    DEADLINE = 4
```

```python
# simulation/engine.py (sketch)
class SimulationExecution(Environment):
    """Event-discrete execution of plan-PEs with stochastic duration."""

    def __init__(
        self,
        resource_ids,
        duration_model,
        quality_model,
        disturbance_model,
        state_applier,
        rng_streams,
        mode="SAFE",
        start_policy=None,
    ):
        super().__init__(change_handler=None, start_time=...)  # set later
        self._heap: list[tuple] = []
        self._seq = 0
        self._reg: dict[int, PEHandle] = {}
        self._resources = ResourceLedger(resource_ids)
        self._material = MaterialLedger()
        self._watchers = WatcherIndex()
        self._blocked: set[int] = set()
        self._mode = mode
        self._policy = start_policy or StartPolicy()
        ...

    # ---- public API (called by ChangeHandlerSimulation) ----
    def submit(self, plan_pes) -> None: ...
    def cancel(self, pe_id: int) -> bool: ...
    def next_event_time(self):
        return self._heap[0][0] if self._heap else None

    def run_until(self, horizon) -> list: ...

    # ---- internals ----
    def _on_try_start(self, pe_id, token, emitted) -> None: ...
    def _on_finish(self, pe_id, token, emitted) -> None: ...
    def _check_deadlock(self) -> None: ...
```

**Lazy deletion instead of heap deletion.** A shifted end invalidates the old FINISH via a
`finish_token`; the stale event is dropped on pop. No O(n) heap search, no second index.

### 6.3 Claim protocol — the safety guarantee

All-or-nothing claim of every gate a PE needs. Three properties together rule out resource
deadlocks:

| Property | Mechanism | Consequence |
|---|---|---|
| No hold-and-wait | full rollback on first failure | no resource deadlock possible |
| Deterministic claim order | `claim_plan` sorted by (gate_kind, entity_id) | reproducible, no cycles |
| Wait on exactly one gate | `WatcherIndex.register(blocker, …)` | no thundering herd on release |

```python
# simulation/claim.py (sketch)
class ClaimEngine:
    """All-or-nothing claim of all gates of a PE."""

    def try_start(self, h, now) -> "StartResult":
        taken: list[Gate] = []
        for gate in h.claim_plan:  # precomputed, deterministic order
            if gate.try_claim(h.pe_id, now):
                taken.append(gate)
                continue
            for g in reversed(taken):  # full rollback
                g.undo(h.pe_id)
            return StartResult(ok=False, blocker=gate)
        h.bound_gates = taken
        return StartResult(ok=True, blocker=None)
```

Only the **logical material deadlock** remains (a part never arrives), and it is detected:

```python
def _check_deadlock(self) -> None:
    if self._heap or not self._blocked:
        return
    report = [(pid, self._reg[pid].blocker_description()) for pid in self._blocked]
    self._feedback.deadlock(self._now, report)  # agents must re-negotiate
```

### 6.4 WatcherIndex — the performance guarantee

No polling, no ready-queue rescan. Each gate knows its waiters, priority-ordered by planned
start → no order inversion, no starvation.

```python
# simulation/watchers.py (sketch)
class WatcherIndex:
    """Gate-key -> priority heap of waiting PEs."""

    def register(self, gate, pe_id, priority) -> None: ...
    def wake(self, freed_gate_keys) -> list[int]:
        """Wake only the highest-priority waiter per freed gate."""
        ...
```

`priority = (plan.executed_start_time, order.delivery_date, pe_id)` — planned sequence wins,
tie-break deterministic.

### 6.5 Stochastics and reproducibility

One independent stream per resource. Decisive for reproducibility: a changed agent decision
does **not** shift the random numbers of all other resources.

```python
# simulation/stochastics.py (sketch)
class RngStreams:
    def __init__(self, master_seed, resource_ids):
        children = SeedSequence(master_seed).spawn(len(resource_ids))
        self._streams = {
            rid: default_rng(s) for rid, s in zip(sorted(resource_ids), children)
        }

    def for_resource(self, rid):
        return self._streams[rid]
```

Lognormal (not normal) for process times — right-skewed and strictly positive; clipping
prevents absurd outliers that would destabilise negotiation.

**No zero durations (State Model invariant).** No `ProcessExecution` — plan or actual — may
have a duration of 0. A duration of 0 is replaced by `MIN_DURATION`, so the order of PEs can
always be read unambiguously from their timestamps (start < end, successor starts after
predecessor ends). `MIN_DURATION` is the smallest representable time step: 1e-9 for float
ticks; with `datetime` / `timedelta` the resolution is 1 µs, so 1e-9 s would round back to 0
there. The rule belongs to the State Model (it applies to every `ProcessExecution`); the
engine applies it to every sampled duration.

| Model | Drawn at | Effect |
|---|---|---|
| `DurationModel` | start | FINISH event termined directly |
| `QualityModel` | end (`resulting_quality`) | below threshold → FAILED, part possibly rework |
| `DisturbanceModel` | outage / repair time | `down_until`; running PE extended via new `finish_token` |
| Dispatching (§6.10) | concrete part / resource from pool | deterministic `min(free)` |

### 6.6 Start policy and deviations

```python
@dataclass(frozen=True, slots=True)
class StartPolicy:
    mode: str = "WINDOW"  # AS_PLANNED | ASAP | WINDOW
    earliest_lead: timedelta = timedelta(0)  # how early a PE may be pulled forward
    max_delay: timedelta = timedelta(minutes=30)
    review_step: timedelta = timedelta(seconds=30)

    def may_start(self, h, now) -> bool: ...
    def is_expired(self, h, now) -> bool: ...
```

| Situation | Engine reaction | Message to agents |
|---|---|---|
| Gate free, window reached | start, sample duration | `PeStarted` |
| Gate busy | register watcher, no polling | — |
| Dispatched resource only free elsewhere | claim nearest, run relocation PE first | relocation actual-PE |
| No free instance for a `dispatched` group | register watcher on the pool gate, no polling | — |
| Start > `max_delay` late | FAILED, release gates | `PeFailed(START_WINDOW_EXPIRED)` (or `NO_DISPATCH_CANDIDATE` if a pool gate blocked) |
| End later than planned | log only | `PeFinished(deviation=+Δ)` |
| Disturbance during run | shift end, `finish_token++` | `PeDeviation(RESOURCE_DOWN)` |
| Quality below threshold | FAILED after end | `PeFailed(QUALITY)` |
| Branch discarded | `cancel()` before RUNNING | — |
| Heap empty, `Blocked ≠ ∅` | deadlock report | `ExecutionDeadlock` |

Deviations do **not** propagate through the engine. A delayed end only holds the gates longer;
successors are woken later automatically. Whether that still meets the delivery date is
decided by the OrderAgent from `PeFinished` / `PeDeviation`.

### 6.7 actual-PE creation and the StateApplier

```python
# simulation/completion.py (sketch)
def build_actual(plan, handle, quality, source_application):
    """Build the actual-PE and link it bidirectionally to the plan."""
    actual = ProcessExecution(
        event_type=ProcessExecution.EventTypes.ACTUAL,
        process=plan.process,
        executed_start_time=handle.started_at,
        executed_end_time=handle.ends_at,
        parts_involved=handle.resolved_parts,  # late binding resolved
        resources_used=handle.resolved_resources,
        main_resource=plan.main_resource,
        origin=plan.origin,
        destination=plan.destination,
        resulting_quality=quality,
        order=plan.order,
        source_application=source_application,
        connected_process_execution=plan,
        etn_specification=False,  # ETNs already in the tuples -> no re-inspection
    )
    plan._connected_process_execution = actual
    return actual
```

Three points on the shared `ProcessExecution` class:

- `etn_specification=False` on the completion path. `_specify_entity_transformation_nodes`
  is the most expensive part of the constructor and already ran for the plan-PE. The engine
  takes the resolved tuples.
- **Dispatching** in the `PEHandle` (§6.10): for `dispatched` groups the plan-PE holds
  nothing. The `Dispatcher` derives what is missing from the process model, and the
  `ClaimEngine` binds concrete instances — parts via `MaterialLedger.pick()`, resources via
  `ResourceLedger.pick()` — and writes them to `resolved_parts` / `resolved_resources`. `pre-planned` entities are only verified (part location == origin
  and not reserved; resource free).
- The open "re-planning necessary" todo on the PE is **not** a flag on the PE. It is a
  message to the control (`PeDeviation` / `PeFailed`). A flag would make the environment a
  controller.

Transformation and location change go through an injected `StateApplier` so the engine does
not know the State Model:

```python
class StateApplier:
    """Sole write access of the engine to the Digital Twin."""

    def apply(self, actual, material, position) -> None:
        for part, etn in actual.parts_involved:
            ...  # consume / create / assemble per Entity Transformation Node
        if actual.destination is not None:
            for part, _ in actual.parts_involved:
                material.move(part.identification, actual.destination.identification)
            if isinstance(actual.main_resource, NonStationaryResource):
                position.set(
                    actual.main_resource.identification,
                    actual.destination.identification,
                )
        self._change_handler.add_actual_process_execution(actual)
```

> The `StateApplier` is the **only** place where the engine writes to the State Model, and it
> does so **through the change handler** (`add_actual_process_execution`), not directly. This
> keeps the change handler the single integration point and preserves the v1 coupling
> invariant.

### 6.8 Invariants and operating modes

| Invariant | FAST | SAFE | PARANOID |
|---|---|---|---|
| Time monotonic | ✔ | ✔ | ✔ |
| `holder[rid] is None` before claim | ✔ | ✔ | ✔ |
| start < end (no zero duration, §6.5) | – | ✔ | ✔ |
| Part in at most one running PE | – | ✔ | ✔ |
| Part location == origin at start | – | ✔ | ✔ |
| Every ACTUAL has `connected_process_execution` | – | ✔ | ✔ |
| ETN balance: consumed/created == specification | – | – | ✔ |
| Ledger reconstruction from actual-PE history | – | – | ✔ |
| No orphaned reservations after release | – | – | ✔ |

`FAST` keeps only the invariants whose violation would silently corrupt the simulation.
`PARANOID` is for regression runs: after every event the ledger is rebuilt from the PE history
and compared — expensive, but finds ledger drift immediately.

### 6.9 Complexity

| Operation | Cost | Naive alternative |
|---|---|---|
| pop / push event | O(log n) | — |
| `try_start` with k gates | O(k), k ≈ 2–5 | O(k) + calendar search O(log m) |
| gate release + wake | O(g·log w), only affected | rescan all blocked O(B) |
| shifted end | O(log n) (lazy token) | heap search O(n) |
| availability check | O(1) (state now) | interval intersection over calendar |
| part selection | O(p) in slot pool | O(all parts) |
| deadlock detection | O(1) test, O(B) report | wait-for-graph O(V+E) |

No loop runs without an event — the engine consumes exactly as much CPU as events arrive.

### 6.10 Allocation mode — pre-planned vs. dispatched

The ResourceAgent decides per entity group how far it plans before handing the plan-PE over
(`resource_agent.md`, "Allocation mode"). Whatever it leaves open, the engine completes event
by event:

| Allocation mode | In the plan-PE | Engine at start |
|---|---|---|
| `pre-planned` | concrete instance | verify: resource free / part at origin and not reserved |
| `dispatched` | nothing, left open | `Dispatcher` determines the demand, a free instance is picked from the pool and claimed |

The plan-PE never carries a type. What it leaves open, the **`Dispatcher`** derives from the
process model: the required resource group (resource model of the process) and the input
parts (entity transformation nodes), minus everything the plan-PE already holds:

```python
# simulation/dispatch.py (sketch)
class Dispatcher:
    """Determines the entities a plan-PE leaves open (allocation mode `dispatched`)."""

    def open_demand(self, plan) -> list["PoolGate"]:
        required = self._resource_group(plan.process) + self._input_parts(plan.process)
        held = plan.resources_used + plan.parts_involved  # pre-planned
        return [
            PoolGate(entity_type, location) for entity_type, location in required - held
        ]
```

The `claim_plan` of a PE = concrete gates (`pre-planned`) + pool gates from the `Dispatcher`.

Groups and defaults (RA config; for now only these defaults, the groups are not specified
further):

| Entity group | Default |
|---|---|
| main_resource | always `pre-planned` (it is the submitting RA's own resource) |
| further resources (worker, tool, AGV) | `pre-planned` |
| main part (workpiece) | always `pre-planned` |
| order-specific parts (variant parts) | `pre-planned` |
| standard parts (anonymous) | `dispatched` |

**Free residual capacity only.** Dispatching never takes what is committed to a `pre-planned`
PE. "Free" is judged on the **current state** only — the engine has no calendar and does not
look ahead:

| Entity | Free for dispatching when … |
|---|---|
| Resource | no holder, not down, and no admitted `pre-planned` PE is currently waiting for it (READY / BLOCKED) — at L or elsewhere |
| Part | at L and not reserved; parts named by an admitted `pre-planned` PE count as reserved from `submit` on |

**Relocation of dispatched resources.** If no free resource is at L, the `Dispatcher` picks
the **nearest** free one elsewhere and the engine executes a **relocation** before the PE:

- Relocation is a `Process`, not a VAP (it adds no value). The engine creates a relocation PE
  for it (plan + actual, linked to the waiting PE); its duration comes from the relocation
  process lead time and is sampled like any other (§6.5). Route planning stays out of the engine.
- The PE claims all its gates — including the remote resource — when the relocation starts
  (state RELOCATING, §6.1), and starts as soon as the relocation is done. Holding the gates
  during the relocation keeps the all-or-nothing guarantee (§6.3).
- The relocation actual-PE goes to the submitting RA like any actual-PE (§7.2).
- This is executing the dispatch, not re-planning: the engine only fills in what the RA left open.
- Parts are not relocated by the engine: a dispatched part is only picked at L.

Accepted consequence: a `pre-planned` PE that is not yet due may later find its instance taken
by a dispatched PE. It then waits like any blocked PE (watcher, §6.4), and the delay is reported
as a deviation. This also covers resources of other RAs (e.g. a worker from a worker pool): the
engine claims them from the `ResourceLedger` under the same rule; no RA keeps a separate buffer.

**Pool gates.** Each open entity becomes a *pool gate* in the `claim_plan`: "any free
instance of type X at location L", with X derived by the `Dispatcher`. It takes part in the same all-or-nothing claim as concrete
gates (§6.3), so dispatching keeps the deadlock guarantees:

```python
# simulation/claim.py (sketch)
class PoolGate(Gate):
    """Any free instance of an entity type at a location."""

    def try_claim(self, pe_id, now) -> bool:
        # min(free); free = residual capacity on the current state (see table above)
        instance = self._ledger.pick(self.entity_type_id, self.location_id)
        if instance is None:
            return False
        self._ledger.claim(instance, pe_id)
        self.bound_instance = instance
        return True
```

- **Selection** is deterministic (resources: nearest, parts: `min(free)`; ties by id), so runs
  stay reproducible (§6.5).
- **Blocked** pool gates register one watcher on the pool key `(entity_type_id, location_id)`;
  any release of a matching instance wakes the highest-priority waiter (§6.4).
- **Risk moves into execution:** if no instance becomes free within `max_delay`, the PE fails
  with `PeFailed(NO_DISPATCH_CANDIDATE)`. Re-planning stays with the agents.
- The bound instances are written to `resolved_parts` / `resolved_resources` and end up in the
  actual-PE (§6.7), so the agents see which instance was used.

## 7. Coupling to ChangeHandler and TimeProvider (critical reconciliation)

This section is the core reconciliation with the earlier draft. The draft proposed a
`SimulationExecutionAgent` pseudo-agent that registered itself with a Time Management Service,
drained `PLAN_PE`/`CANCEL_PE` inboxes, ran the engine, and published actual-PEs to a
`FeedbackSink`. That design is **not** adopted. Instead, the existing change-handler hub is
kept and the engine is a drop-in replacement for `_environment`.

### 7.1 The hub stays

`ChangeHandlerSimulation` is already the single integration point:

- **Submission** (agents → engine): an agent calls `change_handler.act(ProcessExecutionAction(
  agent_name=..., planned_process_execution=..., ape_subscription=True,
  deviation_tolerance_time_delta=..., notification_time_delta=...))`. The change handler
  validates, stores the plan-PE in the State Model, registers the APE subscription, then
  calls `_environment.execute_process_execution(plan_pe, ...)`. In v2 the engine's
  `execute_process_execution` admits the plan-PE (`submit([plan])`) and arms an `ADMIT` event
  at the plan's release time.
- **Feedback** (engine → agents): the engine builds the actual-PE via `StateApplier`, which
  calls `change_handler.add_actual_process_execution(actual)` (single) or
  `add_actual_process_executions(actuals)` (batch from `run_until`). The change handler fans
  the actual-PE out to every subscriber of the plan-PE and of the resources involved
  (`get_subscribers_process_execution`), via `EnvInterfaceBehaviour.inform_actual_process_execution`.
- **Driving** (change handler → engine): `go_on` loops `await self._environment.simulate()`
  until the queue is empty or a stop condition. v2 replaces `simulate()` with
  `run_until(self.change_handler.get_current_time())` plus the `next_event_time()` hook
  (§7.3).

### 7.2 The main_resource route — submit once, callback once, no cyclic engine behaviour

The RA owning `plan.main_resource` is the single submission route and the single feedback
recipient for a given PE. This is the design the user asked for ("`main_resource` würde
einreichen und wieder zurückinformieren — kein cyclic behaviour"):

```mermaid
sequenceDiagram
    participant OA as OrderAgent
    participant RA as ResourceAgent (main_resource owner)
    participant CH as ChangeHandlerSimulation
    participant ENG as SimulationExecution (v2 engine)

    OA->>RA: accept-proposal (PeCFP, branch_id)
    Note over RA: P9 commit slot, write plan-PE
    RA->>CH: act(ProcessExecutionAction(agent_name=RA, plan_pe, ape_subscription=True))
    CH->>ENG: execute_process_execution(plan_pe)  == submit([plan_pe])
    CH-->>RA: subscription registered

    Note over ENG: ... gates free, sample duration, run ...
    ENG->>CH: add_actual_process_execution(actual)  (via StateApplier)
    CH->>RA: inform_actual_process_execution(actual)
    RA->>OA: INFORM_RESULT (actual-PE, branch_id)
    Note over RA: R5-done: RS.release(branch_id); clear binding; close_branch
```

- **One submit.** The RA calls `act(ProcessExecutionAction)` exactly once per plan-PE, with
  `ape_subscription=True` so it is the registered recipient of the actual-PE.
- **One callback.** The change handler calls `inform_actual_process_execution` on the RA's
  `EnvInterfaceBehaviour` exactly once per actual-PE. The RA then emits `INFORM_RESULT` to the
  OA (B9) and clears its branch/binding.
- **No cyclic engine behaviour.** The engine does not poll, does not re-plan, does not retry.
  Its only loops are `run_until` (event-driven) and the watcher wake-on-release. The cyclic
  behaviour that *drives* submission lives in the RA's `ExecutionBehaviour` (R5-due, RA concept
  §6), which decides *when* a committed plan-PE is due and calls `act` — the engine itself is
  purely reactive.
- **Other resource subscribers.** Non-`main_resource` resources involved in the PE may also
  subscribe on the entity (change handler `_subscriptions_entities`); they receive the same
  actual-PE callback but do not submit and do not emit `INFORM_RESULT`. This matches v1.

### 7.3 TimeProvider and wake-up

The engine is **not** a second time master. It does not advance simulation time on its own
tick. Instead it exposes `next_event_time()`, and the change handler / TimeProvider advances
simulation time to the next engine event. The v1 change handler already loops
`await self._environment.simulate()`; v2 keeps that pull model and adds `next_event_time()`
so the v2 TimeProvider (RA concept X1; OA concept) can register a wake-up at the next engine
event instead of fixed-stepping. The exact wake-up wiring (how `next_event_time()` reaches the
TimeProvider's tick-request mechanism) depends on `ChangeHandlerV2`, which is itself open
(RA §10.7 / OA §10 Q5). Until `ChangeHandlerV2` lands, the v1 pull loop in `go_on` is reused
unchanged — the engine is callable either way.

### 7.4 Feedback callback surface (extension, ADR-worthy)

The v1 callback surface is `inform_actual_process_execution(actual)`. v2 needs the engine's
richer feedback (started / deviation / failed / deadlock). These are **not** new CNET
messages; they are callbacks on `EnvInterfaceBehaviour`, routed through the change handler
exactly like `inform_actual_process_execution`:

| Callback | Recipient | Trigger |
|---|---|---|
| `inform_actual_process_execution(actual)` | subscribing RAs + OA | claim ok (started is implicit in the actual-PE) |
| `inform_pe_finished(actual, deviation)` | both | FINISH |
| `inform_pe_deviation(pe_id, reason, new_end)` | both | disturbance / extension |
| `inform_pe_failed(pe_id, reason)` | both | window / quality / cancel |
| `inform_execution_deadlock(report)` | OPA | heap empty, `Blocked ≠ ∅` |

> This is a **public-API extension** of `EnvInterfaceBehaviour` (and of
> `ChangeHandlerSimulation`'s fan-out). Per guardrails it is proposed, not implemented here;
> it needs an ADR before code (§10.2).

## 8. Configuration knobs

| # | Knob | Default | Effect |
|---|---|---|---|
| 1 | `mode` | `SAFE` | `FAST` / `SAFE` / `PARANOID` invariant set (§6.8) |
| 2 | `start_policy.mode` | `WINDOW` | `AS_PLANNED` / `ASAP` / `WINDOW` |
| 3 | `start_policy.earliest_lead` | `0` | how early a PE may be pulled forward |
| 4 | `start_policy.max_delay` | `30 min` | window expiry → `PeFailed(START_WINDOW_EXPIRED)` |
| 5 | `duration_model.cv` | `0.15` | lognormal coefficient of variation |
| 6 | `duration_model.bias` | `1.0` | systematic factor (1.05 = chronically slow) |
| 7 | `duration_model.min_factor` / `max_factor` | `0.7` / `3.0` | clipping bounds |
| 8 | `rng_streams.master_seed` | scenario-set | reproducibility; one stream per resource |
| 9 | `duration_model.min_duration` | smallest time step (1e-9 float ticks · 1 µs `datetime`) | replaces a duration of 0 (§6.5) |
| 10 | `dispatch.selection` | resources: `nearest` · parts: `min_free` | how a `dispatched` instance is picked (§6.10); ties broken by id, deterministic |

The allocation mode itself is **not** an engine knob: it is RA config and arrives with each
plan-PE (an entity is either in the plan-PE or left open).

## 9. Key objects

### 9.1 Ledgers (`ofact/env/simulation/ledgers.py`, proposed)

```python
class ResourceLedger:
    """Exclusive occupancy of a resource at the current simulation time."""

    __slots__ = ("holder", "binding", "down_until", "by_type")
    # holder:   rid -> pe_id | None
    # binding:  rid -> order_id | None  (resource may be order-bound)
    # down_until: rid -> datetime (disturbance)
    # by_type:  (resource_type_id, location_id) -> set(rid)  (pool for dispatching, §6.10)


class MaterialLedger:
    """Part identity, location and reservation. Dispatching possible (§6.10)."""

    __slots__ = ("location", "by_slot", "reserved")
    # location:  part_id -> resource_id
    # by_slot:   (entity_type_id, location_id) -> set(part_id)
    # reserved:  part_id -> pe_id  (set on submit for pre-planned parts, §6.10)


class PositionLedger:
    """Position of mobile resources (NonStationaryResource)."""

    # rid -> location_id
```

Intentionally no calendar — only the "now" state, which makes every gate check O(1). Future
knowledge lives with the agents (`LocalSchedule`), not in the environment. The
`AvailabilityPlan` is consulted (read) for resource availability windows; the engine does not
maintain it.

### 9.2 PEHandle / PERegistry (proposed)

`PEHandle` holds the resolved claim plan (concrete and pool gates), bound gates, sampled
start/end, `finish_token`, and the resolved concrete parts and resources (dispatching, §6.10). `PERegistry` maps `pe_id -> PEHandle`. Both
are engine-internal; not part of any agent context.

### 9.3 StateApplier (proposed, §6.7)

The sole engine→State-Model write path, and it goes **through the change handler**
(`add_actual_process_execution`). Holds no state of its own; injected so the engine stays
free of State-Model knowledge.

### 9.4 Feedback callbacks (proposed, §7.4)

Extension of the existing `EnvInterfaceBehaviour` surface. Not CNET messages; routed through
the change handler like `inform_actual_process_execution`. ADR-worthy (§10.2).

## 10. Open questions, out of scope, sub-task outline

### Open questions

1. **[Decided — ADR 0020, 2026-10-31: yes, ADR written.]** **ADR for this concept.** The engine internals (state-now ledger, claim, watcher,
   stochastics, cancel) and the `EnvInterfaceBehaviour` callback extension take positions
   against v1 `event_discrete.py` (never formalised into an ADR). Should this land as an ADR
   (`SimulationExecution v2 — state-now ledger / change-handler hub`) before implementation?
   Proposed: yes. Per `ofact/AGENTS.md` a new module / public-API change needs an ADR first.
2. **[Decided — ADR 0020: v1 `EnvInterfaceBehaviour` stays frozen; v2 uses its own `ExecutionFeedback` protocol routed by `ChangeHandlerSimulationV2`.]** **`EnvInterfaceBehaviour` + `ChangeHandlerSimulation` callback extension (§7.4).** Public
   API change (new callbacks `inform_pe_finished` / `…_deviation` / `…_failed` /
   `…_execution_deadlock`). Propose first, then ADR; the concept assumes it lands. The
   existing `inform_actual_process_execution` and the change-handler hub are **not**
   modified in semantics.
3. **Quality failure routing.** `PeFailed(QUALITY)` to the OrderAgent (new negotiation) or to
   the ResourceAgent (local rework)? The latter is faster but breaks routing authority. Open.
4. **Preemption on disturbance.** Extend running PEs (proposed here, simple) vs. abort and
   re-negotiate (more realistic for long outages). Open.
5. **[Decided — ADR 0020: per PE via the existing `deviation_tolerance_time_delta`, fallback global `max_delay`.]** **`max_delay` per PE or global.** Per PE from the PeCFP `reservation_until` would be
   consistent with the RA soft-reservation concept (RA §10.3), but needs an extra field on
   the plan-PE. Open; tied to the `messaging_models.py` extension (RA §10.4).
6. **[Decided — ADR 0020 / user 2026-10-31: yes, storage gate at the destination; deadlock report + `max_delay` mitigate the risk.]** **Storage capacity as a gate.** Today only the origin is checked. A destination-storage
   capacity gate would make blockages realistic but raises deadlock risk considerably. Open.
7. **Ledger persistence.** Snapshot/restore for what-if runs from a point in time — only
   worthwhile if scenario comparison is planned. Open.
8. **`FAST` as default.** Propose `SAFE` as default and `FAST` only for long runs; the
   expensive checks are exactly those that find ledger drift. Open.
9. **[Decided — ADR 0019/0020: the engine is an `ExternalEventSource` of the `SimulationClock` (`next_event_tick` / `run_until`).]** **Wake-up wiring.** How `next_event_time()` reaches the v2 TimeProvider's tick-request
   mechanism depends on `ChangeHandlerV2` (RA §10.7 / OA §10 Q5). Until then the v1 pull loop
   in `go_on` is reused unchanged.
10. **[Revised — ADR 0020 §5a: zero durations are allowed (start = end, e.g. switch decisions); order is ensured by shared gates, same-tick processing and planned start/submission order. Only positive durations round up to 1 tick.]** **Minimum duration in the State Model (§6.5).** The "no zero duration" rule applies to
    every `ProcessExecution`, not only to simulated ones. To be moved into the State Model
    concept and enforced there (e.g. in the `ProcessExecution` constructor); this document only
    records how the engine applies it.
### Out of scope

- Changing v1 (`agent_control/`) — frozen.
- Editing `ChangeHandlerSimulation` semantics — the hub stays; only the
  `EnvInterfaceBehaviour` callback surface grows (§7.4, §10.2).
- Editing `Environment` base semantics beyond what the v2 engine subclasses.
- The RA / OA negotiation side — owned by the push concepts; this concept only defines the
  engine side of the R-loop and the B9 event source.
- Route planning (`EventDiscreteWithRoutePlanningSimulation`) — stays an env concern; the v2
  engine stays free of it. An AMR transport PE carries its own sampled lead time like any
  other PE.
- Implementing the modules — this is a concept, not code. Modules in §5/§9 are proposed
  locations and shapes, flagged ADR-worthy (§10.1).

### Sub-task outline (when converted to an epic, E-006 pattern)

1. **ADR** — `SimulationExecution v2 — state-now ledger / change-handler hub`
   (ledger/claim/watcher/stochastics, `cancel`, callback extension).
2. **Ledgers + claim + watcher + tests** — `ledgers.py`, `claim.py`, `watchers.py`;
   characterisation tests against v1 `event_discrete.py` golden masters first, then new
   behaviour; tests in `ofact/env/simulation/tests/` (mandatory per `ofact/AGENTS.md`).
3. **Stochastics + tests** — `stochastics.py` (lognormal duration, quality, disturbance,
   per-resource streams); reproducibility tests.
4. **Engine + completion + tests** — `engine.py`, `events.py`, `completion.py`,
   `StateApplier`; invariant tests per mode (FAST/SAFE/PARANOID); deadlock detection.
5. **Callback extension + tests** — `EnvInterfaceBehaviour` new callbacks +
   `ChangeHandlerSimulation` fan-out; ADR first (§10.2).
6. **Integration** — `ChangeHandlerSimulation` wired to the v2 engine (drop-in `_environment`);
   `main_resource` submission round-trip with a stub RA; end-to-end plan→actual→`INFORM_RESULT`.
