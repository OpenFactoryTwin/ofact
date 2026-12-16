<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Simulation Execution v2

Event-discrete execution of **planned process executions** (plan-PEs) for the
v2 agent control. The engine turns plan-PEs into **actual process executions**
(actual-PEs), keeps the **planned order per entity**, and tells the submitting
agent **why** something is late or failed (part missing, resource not
available, storage full, predecessor not finished).

- Decisions: [ADR 0019](../../../../docs/architecture/adr/0019-v2-simulation-runtime.md)
  (in-process runtime, `SimulationClock`) and
  [ADR 0020](../../../../docs/architecture/adr/0020-simulation-execution-v2.md)
  (this engine).
- Concept background: `ofact/twin/agent_control_v2/docs/concepts/simulation_execution.md`.
- Built in epic E-014 (`docs/tasks/ready/E-014-simulation-execution-v2/`).
- v1 (`ofact/env/simulation/event_discrete.py`) stays untouched; both share the
  entry point `execute_process_execution`.

---

## Terms

The engine vocabulary, introduced before the diagrams use it (details in the
linked sections; concept source: ADR 0020):

| Term | Meaning |
|---|---|
| **plan-PE** | planned `ProcessExecution`: what is *supposed* to happen — process, parts, resources, planned start. |
| **actual-PE** | actual `ProcessExecution`: what *did* happen, built from the plan-PE when it finishes and stored in the StateModel. |
| **interface** | `ChangeHandlerSimulationV2`: the seam between agents, StateModel and engine — `submit`, `act`, `cancel`, `shift`, `replace` (section 2). |
| **admit** | the one-time registration of a submitted plan-PE in the engine (steps 3a–3e in section 2). |
| **PlanView** | everything the engine needs to know about a plan-PE, extracted once by `read_plan` — the plan itself is not interpreted again during the run (section 2). |
| **entity** | in the engine: a part or an exclusive resource — everything that has its own planned order. |
| **sequence** | the planned order per entity: the ordered list of the admitted plan-PEs; together the sequences form the predecessor graph that prevents overtaking (section 5). |
| **Gate** | one start condition that the plan-PE must pass, and in the same step the reservation of the scarce thing it checks: the position in the planned order (SequenceGate), working time (ResourceTimeGate), a resource (ResourceGate, ResourcePoolGate), a part (PartGate, PoolGate), the carrier of the main part at the step's origin (CarrierGate, E-027 F29) or a storage slot (StorageGate). All gates free in one claim = the plan-PE may start; kinds and claim order: section 4. |
| **claim** (all-or-nothing) | taking all gates of a plan-PE in one go, in deterministic claim order; the first busy gate rolls everything back — the engine never keeps part of a plan-PE's needs (no hold-and-wait) (section 4). |
| **blocker** / `BlockingReason` | the first busy gate; its reason (e.g. `PART_NOT_AT_ORIGIN`) is reported to the agent and decides where the plan-PE waits or when it retries (section 7). |
| **watch key** / `WatcherIndex` | the queue of blocked plan-PEs per gate key; a released gate wakes the highest-priority waiter — waiting without polling (section 7). |
| **Ledgers** | the state-now bookkeeping, built once from the StateModel and afterwards changed only by the engine: `ResourceLedger` (who runs, down until when), `MaterialLedger` (where each part is), `StorageLedger` (free / reserved slots) (section 8). |
| **event heap** / **tick** | the engine's own future events (`START_DUE`, `FINISH`, `RETRY`, `EXPIRE`) in a heap; a tick is the integer time step of the `SimulationClock` (section 6). |
| **sink** | the callback that receives each finished actual-PE exactly once — the change handler stores it in the StateModel (section 9). |
| **allowed start delay** | how long a plan-PE may start later than planned before it fails: the plan-PE's `deviation_tolerance_time_delta`, else `max_delay` (section 6). |
| **`ExecutionFeedback`** | the callbacks the submitting agent receives — `on_started`, `on_finished`, `on_failed`, `on_deadlock`, `on_resource_failed` / `_repaired` — delivered by the change handler (section 2). |

---

## 1. Overview

```mermaid
flowchart LR
    subgraph AC["Agent control v2"]
        RA["ResourceAgent<br/>(implements ExecutionFeedback)"]
    end

    subgraph CH["ofact/twin/change_handler"]
        CHV2["ChangeHandlerSimulationV2<br/>submit · act · cancel<br/>time from the clock"]
    end

    subgraph ENG["ofact/env/simulation/v2"]
        SE["SimulationExecution<br/>event heap · registry"]
        SEQ["EntitySequences<br/>planned order per entity"]
        GATES["Gates + ClaimEngine<br/>all-or-nothing"]
        W["WatcherIndex<br/>wait on one gate"]
        L["Ledgers<br/>Resource · Material · Storage"]
        AC2["ActualCompletion<br/>create_actual + execute"]
    end

    CLOCK(["SimulationClock<br/>only time master"])
    SM[("StateModel")]

    RA -- "submit(plan-PE)" --> CHV2
    CHV2 -- "store plan-PE" --> SM
    CHV2 -- "execute_process_execution" --> SE
    SE --- SEQ
    SE --- GATES
    GATES --- L
    SE --- W
    SE -- "finish" --> AC2
    AC2 -- "actual-PE (sink)" --> CHV2
    CHV2 -- "store actual-PE" --> SM
    SE -- "on_started / on_finished<br/>on_failed / on_deadlock" --> CHV2
    CHV2 -- "direct call" --> RA
    CLOCK -- "next_event_tick · run_until" --> SE
```

| Module | Content |
|---|---|
| `engine.py` | `SimulationExecution`: entry points, event heap, start/finish/fail, waking, deadlock report; `DurationModel` (`ExpectedDuration`), `ResourceAvailability` (`AlwaysAvailable`) |
| `events.py` | `EventKind`, `ExecutionState`, `PlanView` / `PlannedPart` / `DispatchedDemand`, `read_plan`, `ExecutionFeedback` protocol, `NoFeedback` |
| `sequences.py` | `EntitySequences`: planned order per entity (predecessor graph) |
| `claim.py` | `BlockingReason`, gates (`SequenceGate`, `ResourceTimeGate`, `ResourceGate`, `PartGate`, `CarrierGate`, `PoolGate`, `StorageGate`), `ClaimEngine` |
| `watchers.py` | `WatcherIndex`: blocked plan-PEs per gate key |
| `ledgers.py` | `ResourceLedger`, `MaterialLedger`, `StorageLedger`, `Ledgers.from_state_model` |
| `completion.py` | `ActualCompletion`: actual-PE via the StateModel, ledger re-sync |
| `policy.py` | `ExecutionPolicy`: start mode, delays, failure policy |
| `../../twin/change_handler/change_handler_v2.py` | `ChangeHandlerSimulationV2`: agents ↔ StateModel ↔ engine |

---

## 2. Flow of one plan-PE

Routing of one plan-PE, from the interface into the engine and back:

```mermaid
flowchart TD
    AG["ResourceAgent<br/>(implements ExecutionFeedback)"]
    CH["ChangeHandlerSimulationV2<br/>interface to the agents:<br/>submit · act · cancel"]
    SM[("StateModel")]

    AG -- "submit(plan-PE, tolerance)" --> CH
    CH -- "consistency check, store plan-PE" --> SM
    CH -- "execute_process_execution(plan-PE)" --> ADMIT

    CLOCK(["SimulationClock<br/>(only time master)"])

    subgraph ENG["SimulationExecution"]
        HEAP[/"event heap:<br/>START_DUE · FINISH · RETRY · EXPIRE"/]
        ADMIT["admit:<br/>read_plan → PlanView,<br/>insert into entity sequences,<br/>build gates → state ADMITTED"]
        POP{"next heap event"}
        CLAIM{"all gates free?<br/>(ClaimEngine, all-or-nothing)"}
        RUN["claim gates, update ledgers,<br/>reserve destination slot<br/>→ RUNNING, push FINISH<br/>at t + sampled duration"]
        BLOCK["BLOCKED on the first busy gate<br/>(everything claimed is rolled back)"]
        W["WatcherIndex:<br/>waiters per gate key,<br/>priority = planned start, sequence"]
        FIN["FINISH: move parts in the ledgers,<br/>release gates, leave sequences → DONE"]
        AC["ActualCompletion:<br/>dispatched parts → create_actual<br/>→ actual.execute() → ledger re-sync"]
        FAIL["EXPIRE: allowed start delay over<br/>→ FAILED (ADVANCE: successors move up,<br/>HOLD: hole for replace / cancel)"]
    end

    ACT["actual-PE"]

    ADMIT -- "push START_DUE + EXPIRE" --> HEAP
    RUN -- "push FINISH" --> HEAP
    BLOCK -- "time gate: push RETRY" --> HEAP
    CLOCK -- "all agents wait, jump<br/>to the earliest event" --> HEAP

    HEAP -- "next event" --> POP
    POP -- "START_DUE / RETRY" --> CLAIM
    POP -- "FINISH" --> FIN
    POP -- "EXPIRE" --> FAIL

    CLAIM -- "yes" --> RUN
    CLAIM -- "no" --> BLOCK
    BLOCK -- "watch key: register" --> W
    W -- "gate key released: pop the<br/>highest-priority waiter, try start" --> CLAIM

    FIN -- "released gate keys +<br/>changed sequence heads" --> W
    FAIL -- "freed keys: successors move up" --> W
    RUN -- "vacated origin slots" --> W

    FIN -- "start + end tick,<br/>dispatched parts" --> AC
    AC --> ACT
    ACT -- "sink" --> CH
    CH -- "store actual-PE" --> SM

    RUN -. "on_started" .-> CH
    FIN -. "on_finished(plan-PE, actual-PE)" .-> CH
    FAIL -. "on_failed(plan-PE, reason)" .-> CH
    CH -- "direct call" --> AG
```

- Dotted arrows: `ExecutionFeedback` — the change handler calls the submitting
  agent directly.
- Not shown, same interface: `cancel` (remove a waiting plan-PE), `shift`
  (new planned start, same sequence positions), `replace` (a new plan-PE takes
  over the hole of a failed one, HOLD only).
- While the blocking reason is a late predecessor, the allowed start delay does
  not run out; it counts again once the predecessor has finished.

The same flow in temporal order (who calls whom, when):

```mermaid
sequenceDiagram
    autonumber
    participant RA as ResourceAgent
    participant CH as ChangeHandlerSimulationV2
    participant SM as StateModel
    participant SE as SimulationExecution
    participant CL as SimulationClock

    RA->>CH: submit(plan-PE, receiver=RA, tolerance)
    CH->>SM: consistency check + add plan-PE
    CH->>SE: execute_process_execution(plan-PE)
    Note over SE: read_plan -> PlanView<br/>insert into entity sequences<br/>build gates<br/>push START_DUE + EXPIRE
    Note over CL: all agents wait -><br/>t = min(wake-ups, next_event_tick)
    CL->>SE: run_until(t)
    SE->>SE: START_DUE: claim all gates
    alt all gates free
        SE-->>CH: on_started(plan-PE, t)
        CH-->>RA: on_started
        Note over SE: push FINISH at t + duration
        CL->>SE: run_until(t_end)
        SE->>SE: FINISH: release gates, leave sequences
        SE->>SE: ActualCompletion: create_actual + execute()
        SE->>CH: sink(actual-PE)
        CH->>SM: add actual-PE
        SE-->>CH: on_finished(plan-PE, actual-PE, t_end)
        CH-->>RA: on_finished
        Note over SE: wake waiters of released gates
    else a gate is busy
        Note over SE: BLOCKED, wait on that gate<br/>(or timed retry)
        opt allowed delay expires
            SE-->>CH: on_failed(plan-PE, reason, t)
            CH-->>RA: on_failed
        end
    end
```

### Steps from a plan to the completed actual-PE

Which steps a plan has to pass through once, in this order, until it exists as
a completed (executed and stored) actual-PE:

```mermaid
flowchart TD
    P(["plan-PE<br/>planned"]) --> S1["1 · submit at<br/>the interface"]
    S1 --> S2["2 · plan-PE stored<br/>in the StateModel"]
    S2 --> A3
    E3 --> S4["4 · wait for the<br/>planned start<br/>(or pull forward)"]
    S4 --> S5{"5 · claim all gates<br/>at once"}
    S5 -- "claim in gate order,<br/>rollback on first<br/>busy gate" --> G1

    subgraph ADM["3 · admit: translate the plan-PE once"]
        A3["3a · read_plan:<br/>plan-PE → PlanView"]
        B3["3b · handle: tick of the<br/>planned start,<br/>allowed start delay"]
        C3["3c · insert into the<br/>entity sequences<br/>(predecessor graph)"]
        D3["3d · build the gates,<br/>sort into the<br/>deterministic<br/>claim order"]
        E3["3e · state ADMITTED,<br/>push START_DUE<br/>+ EXPIRE"]
        A3 --> B3 --> C3 --> D3 --> E3
    end

    subgraph S5G["Gates in claim order (kind, then identification)"]
        G1["1 SequenceGate<br/>claimed first:<br/>successors wait"]
        G2["2 ResourceTimeGate<br/>within working time"]
        G3["3 ResourceGate<br/>resource free"]
        G3B["3b ResourcePoolGate<br/>free, available<br/>moving resource"]
        G4["4 PartGate<br/>part at the origin,<br/>not taken"]
        G5["5 PoolGate<br/>free part for<br/>an open input"]
        G6["6 StorageGate<br/>free slot at the<br/>destination"]
        G1 --> G2 --> G3 --> G3B --> G4 --> G5 --> G6
    end

    S5 -- "one gate busy:<br/>BLOCKED" --> BLK["blocked<br/>(WatcherIndex<br/>or heap)"]
    BLK -- "woken: gate<br/>released" --> S5
    G6 -- "all gates<br/>claimed" --> S6["6 · RUNNING: ledgers,<br/>slot reserved, FINISH<br/>at t + duration"]
    S6 --> S7["7 · FINISH: ledgers,<br/>release gates,<br/>leave sequences → DONE"]
    S7 --> S8["8 · ActualCompletion:<br/>dispatched parts,<br/>create_actual + execute()"]
    S8 --> S9["9 · actual-PE via sink<br/>in the StateModel,<br/>on_finished"]
    S9 --> E(["actual-PE executed,<br/>linked to the plan-PE"])
    S7 -. "wake released gates:<br/>successors reach<br/>step 5" .-> S5
```

- Step 3 (admit) in full: `read_plan` translates the plan-PE once into a
  **PlanView** — everything the engine needs to know about the plan:
  planned start, exclusive resources (main resource plus every moving
  resource, e.g. AGV, worker), parts with their input / output behaviour
  (created by the process? still there after? main part?), origin and
  destination, open inputs and open resource types (allocation mode
  `dispatched`), transport and carrier flags (ADR 0022). Gates and sequences
  are built from the PlanView; the plan itself is not interpreted again during
  the run. Tests can pass a `PlanView` directly via the `plan_reader` hook
  (section 10).
- Step 1 in full: `ChangeHandlerSimulationV2.submit(plan-PE, tolerance)` —
  consistency check, feedback receiver registered. Step 4: pull forward only
  once all predecessors are finished.
- Step 6 in full: sampling via the `DurationModel`; resource failures extend
  the end (ADR 0036).
- Step 8 in full: dispatched parts / resources are written into the plan-PE
  first; `create_actual` + `execute()` apply the StateModel's own logic
  (transformation, transition, quality — section 9).
- Step 3d in full: **build** — `_gates_of` decides from the PlanView which
  gates the plan-PE needs at all (a transport gets no storage gate, created
  parts no part gate, open inputs a pool gate — section 4). **order** —
  `ClaimEngine.order` sorts them by `order_key`: gate kind first, then the
  entity identification inside a kind (tie-break). The claim runs in exactly
  this sorted order and rolls back at the first busy gate; that gate is the
  blocker, its `BlockingReason` is reported, and it decides where the plan-PE
  waits (watch key) or when it retries.
- Step 5 is the only loop: a plan-PE may be blocked and woken several times,
  but it passes every other step exactly once.
- `cancel` / `shift` / `replace` (via the same interface) remove a plan-PE from
  this ladder or re-schedule it before step 6.

---

## 3. Lifecycle of a plan-PE

```mermaid
stateDiagram-v2
    [*] --> ADMITTED : execute_process_execution / replace
    ADMITTED --> RUNNING : all gates claimed
    ADMITTED --> BLOCKED : a gate is busy
    BLOCKED --> RUNNING : gate released / retry -> all gates claimed
    BLOCKED --> BLOCKED : blocked on another gate
    ADMITTED --> FAILED : allowed delay expired
    BLOCKED --> FAILED : allowed delay expired
    ADMITTED --> CANCELLED : cancel
    BLOCKED --> CANCELLED : cancel
    RUNNING --> DONE : FINISH (actual-PE built)
    FAILED --> [*] : ADVANCE, or HOLD + replace / cancel
    DONE --> [*]
    CANCELLED --> [*]
```

`shift` keeps a waiting plan-PE in its state and re-schedules its start and
expiry; it can only be applied before the start.

---

## 4. Gates — when may a plan-PE start?

A plan-PE starts only if **all** its gates can be claimed at once
(all-or-nothing, deterministic claim order). On the first busy gate everything
already claimed is rolled back, so the engine never holds part of a plan-PE's
needs (no hold-and-wait).

| Order | Gate | Free when | Blocking reason |
|---|---|---|---|
| 1 | `SequenceGate` (per entity) | the plan-PE is next in the planned order of the entity | `PREDECESSOR_NOT_FINISHED` |
| 2 | `ResourceTimeGate` | resource inside working time / not down (`ResourceAvailability`) | `RESOURCE_NOT_AVAILABLE` |
| 3 | `ResourceGate` | resource not held by a running plan-PE | `RESOURCE_OCCUPIED` |
| 4 | `PartGate` | part at the origin and not taken (transport: only not taken; process on a carrier: main part on the carrier) | `PART_NOT_AT_ORIGIN` |
| 5 | `PoolGate` | a free part of the entity type at the location (dispatched) | `PART_NOT_AVAILABLE` |
| 3b | `ResourcePoolGate` | a free, available moving resource of the type (further resource, dispatched) | `RESOURCE_OCCUPIED` |
| 6 | `StorageGate` | the destination has a free slot for the entity type | `STORAGE_FULL` |
| 7 | `RouteGate` (optional, ADR 0062) | a route of the active moving resource from an exit of the origin to an entry of the destination can be reserved; time-based retry after `route_retry` | `ROUTE_BLOCKED` |

Which gates a plan-PE gets (`read_plan` + `_gates_of`):

- **Exclusive resources** = main resource + every non-stationary resource used
  (AGV, worker). Other stationary resources (warehouse, station) are
  **locations**: only their storage capacity is checked.
- **Parts**: every part of `parts_involved` except parts the process creates.
- **Transport** (`PlanView.is_transport`): origin and destination are
  stationary and their base areas do not intersect — the StateModel then moves
  only the transport resource (position change), the parts on it keep their
  location. The part gate checks "not taken" only, no storage gate.
  Intersecting (or position-less) stations are a transfer: parts move.
- **Storage**: when existing parts move to a different destination (not for a
  transport).
- **Carrier** (`PlanView.carrier`, ADR 0022): a moving resource among the
  resources, not the main resource, matching a SUPPORT node of the process
  (AGV, box, tray). The main part must be *on the carrier* at the start; the
  carrier is exclusive like every moving resource. A passive carrier (box) in a
  transport is a part that rides on the transporter; its content stays in it.
- **Pool**: inputs of the process (ingredient / sub entity) the plan-PE leaves
  open — allocation mode `dispatched`.
- **Resource pool** (ADR 0022): resource types of the process's resource group
  the plan-PE does not name and of which the factory has moving resources
  (e.g. the AGV that moves a box) — allocation mode `dispatched`; the assigned
  resource is written into the actual-PE. Relocation of it is not simulated.
- **Route** (ADR 0062, only with a `route_planner`): a transport whose active moving
  resource (named or dispatched) is known to the route planner. The route sets the
  duration; a failure due on the route happens at the arrival; no working-time pauses.
  Between two routes the resource is inside the station (off the grid). A transport
  that cannot have a route at all (no exit, no entry, no connection on the empty shop
  floor, shortest route longer than the horizon) runs without route and the planner warns once (`RoutePlanner.warnings`).
- **Station queue** (ADR 0063, only with a `route_planner`): a resource counted at a
  station (a non-transport Process there with origin = destination) holds a free entry
  slot of its waiting area on arrival (`queue_depth` rows in front of the entry, front row
  first; +1 tick per row behind the front to enter) and enters only when its Process starts (`EnterGate`, at most
  `station_capacity` inside). Its transport there starts only when the Process is
  called, i.e. among the next `slots` waiting Processes of the station (`CallOffGate`).
  After its Process it steps out or parks off the entries if others wait; a parked
  resource drives on from its parking cell or returns when called. All waiting is
  event-based (`station_left`, `station_cell_freed`, `call_off` keys).
  A waiting resource moves up when the slot in front of it is freed. A route search
  stops after `MAX_SEARCH_EXPANSIONS` states and is noted in `RoutePlanner.warnings`.
  If held cells block the only path, up to `MAX_EVASIVE_MOVES` waiting resources move
  aside and keep their place in the queue (ADR 0063 rule 11).

---

## 5. Planned order per entity (predecessor graph)

Durations vary (sampled), so a predecessor can take longer or shorter. Gates
alone would let a later-planned plan-PE overtake an earlier one. The engine
therefore keeps, for every exclusive resource and every part, the ordered list
of admitted plan-PEs; together they form a predecessor graph over entities.

```mermaid
flowchart LR
    subgraph AGV["sequence: AGV"]
        direction LR
        T1["T1 transport shirt_0<br/>planned 07:00"] --> T2["T2 transport shirt_1<br/>planned 07:01"]
    end
    subgraph S0["sequence: shirt_0"]
        direction LR
        T1b["T1 transport"] --> P1["P1 print<br/>planned 07:02"]
    end
    subgraph PR["sequence: printer"]
        direction LR
        P1b["P1 print"]
    end
```

- Inserted by planned start (full precision), then submission sequence; never
  before a running plan-PE. All sequences use the same key, so the graph is
  acyclic.
- **Start mode** (`ExecutionPolicy.start_mode`):
  - `PULL_FORWARD` (default): once all predecessors are finished, a plan-PE may
    start before its planned start (optional limit `max_pull_forward`). A
    plan-PE without predecessors starts at its planned start.
  - `AS_PLANNED`: never before the planned start.
- **Failure policy** (`failure_policy`, per resource via
  `failure_policy_overrides`):
  - `ADVANCE` (default): a failed plan-PE leaves its sequences; successors move up.
  - `HOLD`: the failed plan-PE keeps its position as a hole;
    `replace(failed, new)` takes it over, `cancel(failed)` releases it.
- `shift(pe, new_start)`: new planned start, **same position** in all sequences.
- A plan order against the physical flow (e.g. printing planned before the
  transport of its shirt) blocks both sides and is reported as a deadlock.

---

## 6. Events and time

The engine keeps **only its own events** in a heap — never the plan-PEs
themselves as future events (difference to v1's `PlannedEventsQueue`):

| `EventKind` | Meaning | Tie-break in one tick |
|---|---|---|
| `FINISH` | a running plan-PE ends | 0 (release first) |
| `START_DUE` | planned start reached (or pull-forward limit) | 1 |
| `RETRY` | resource time gate becomes free | 2 |
| `EXPIRE` | allowed start delay over | 3 (fail last) |

Heap entry = (tick, kind, planned start at full precision, sequence, handle,
version). Outdated entries (other state, older version after `shift`) are
skipped lazily.

- **Allowed start delay** = `deviation_tolerance_time_delta` of the plan-PE
  (existing `execute_process_execution` / `ProcessExecutionAction` parameter),
  else `ExecutionPolicy.max_delay`.
- **Zero durations** (e.g. a switch decision) stay 0: the `FINISH` lands in the
  same tick and is processed before further starts, so a successor on the same
  part starts right after it, still in that tick. A guard raises on more than
  `same_tick_factor` × active plan-PEs events in one tick (zero-time loop).
- **Ticks**: integers; resolution `tick_duration` of the `SimulationClock`
  (e.g. 1 ms, 1 s, 1 min). Positive durations round up to at least one tick;
  calendar times are only converted at the StateModel boundary.
- **Clock coupling**: the engine is an `ExternalEventSource`
  (`next_event_tick`, `run_until`). The clock advances only when all agents wait
  and jumps to the earliest agent wake-up or engine event (ADR 0019).

---

## 7. Waiting and waking (no polling)

```mermaid
flowchart TD
    B["plan-PE blocked by gate G"] --> K{"G has a watch key?"}
    K -- "yes (sequence, resource,<br/>part, pool, storage)" --> R["WatcherIndex.register(key, plan-PE,<br/>priority = planned start, sequence)"]
    K -- "no (time gate)" --> T["push RETRY at unavailable_until"]
    F["a plan-PE starts / finishes / fails / is cancelled"] --> REL["keys of released gates<br/>+ changed sequence heads"]
    REL --> P["pop highest-priority waiter"]
    P --> TS["try to start it"]
    TS -- "started, or blocked elsewhere" --> P
    TS -- "blocked on the same key again" --> STOP["stop: gate is busy again"]
```

Each plan-PE is touched a constant number of times (admit, start, finish, plus
one wake per released gate), independent of how long it waits.

---

## 8. State-now ledgers

No calendar — only the current state, built once from the StateModel and then
changed only by the engine:

| Ledger | Holds |
|---|---|
| `ResourceLedger` | running plan-PE per resource; `unavailable_until` |
| `MaterialLedger` | location of each part = **owner of its storage** (e.g. the warehouse, not the storage object); taken parts; free parts per (entity type, location) |
| `StorageLedger` | capacity / occupied / reserved slots per (resource, entity type) plus the resource's overall capacity; the engine enforces capacity because `Storage.add_entity` does not |

Storage slots: reserved at the destination when a moving plan-PE starts, origin
slot vacated at the same time, reservation turned into occupancy at finish.

---

## 9. Actual-PE and dispatched parts

`ActualCompletion` (used by `ChangeHandlerSimulationV2`):

1. Writes the parts picked through pool gates (with their transformation node)
   into the plan-PE's `parts_involved` — `execute()` applies the plan-PE's parts.
2. `plan.create_actual(...)`, then sets the exact end tick time
   (`create_actual` rounds to whole seconds).
3. `actual.execute()` — transformation, transition (`situated_in`, storages),
   quality: the StateModel's own logic, as in v1.
4. Hands the actual-PE to the sink (the change handler stores it).
5. Re-syncs the material ledger from `situated_in` (e.g. consumed ink is
   `part_of` the shirt and leaves the free pool).

Without a completion (pure engine tests), dispatched parts count as consumed.

---

## 10. Configuration

```python
ExecutionPolicy(
    start_mode=StartMode.PULL_FORWARD,  # or AS_PLANNED
    max_pull_forward=None,  # timedelta or None
    max_delay=timedelta(minutes=30),  # fallback allowed start delay
    failure_policy=FailurePolicy.ADVANCE,  # or HOLD
    failure_policy_overrides={printer: FailurePolicy.HOLD},
    route_retry=timedelta(seconds=5),  # ROUTE_BLOCKED retry (ADR 0062)
)
ChangeHandlerSimulationV2(
    state_model, clock, policy=policy, duration_model=..., availability=...
)
```

| Hook | Default | Purpose |
|---|---|---|
| `DurationModel` | `ExpectedDuration` (expected lead time) | stochastic sampling later |
| `ResourceAvailability` | `AlwaysAvailable` | real calendars / disturbances later (not agent plans) |
| `plan_reader` | `read_plan` | builds the `PlanView`; tests pass `PlanView`s directly |
| `route_planner` | `None` | `RoutePlanner` (`routing.py`, ADR 0062): routed transports take the route's duration; scenario `engine.route_planning.enabled` |

---

## 11. Tests

| File | Covers |
|---|---|
| `tests/test_ledgers.py` | ledgers built from the StateModel |
| `tests/test_claim.py`, `tests/test_watchers.py` | gates, all-or-nothing claim, one test per unavailability, watcher order |
| `tests/test_sequences.py` | planned order, failure policy |
| `tests/test_engine.py` | start/finish, order kept, pull forward, failures, HOLD/replace, shift, zero durations, deadlock, determinism |
| `tests/test_completion.py` | `read_plan` and actual-PEs with real `ProcessExecution`s, dispatched ink |
| `ofact/twin/change_handler/tests/test_change_handler_v2.py` | round trip over the clock with feedback to the submitter |
| `tests/test_routing.py`, `tests/test_route_gate.py` | route planner (plan, reserve, release) and the optional route gate (ADR 0062) |
| `tests/test_station_queue.py` | capacity, holds, enter, stepping out, parking and call-off (ADR 0063) |

Fixture `tests/conftest.py::mini_factory`: real StateModel objects — warehouse
with two t-shirts, printer with a one-slot t-shirt buffer and an ink storage,
AGV, processes `transport_p` (AGV, 30 s) and `print_p` (printer, 60 s, consumes
ink).

---

## 12. Not yet included

- Route planning: parking of active moving resources on cells that are no obstacle
  (storage areas), replanning a route on a pause, routes for material supply spots
  ([ADR 0062](../../../../docs/architecture/adr/0062-route-planning-in-simulation-execution-v2.md)).
- Deviation feedback while running (`notification_time_delta`, larger end
  deviations) — parameters are already stored per plan-PE.
- Stochastic durations, quality failures, disturbances, dispatching of
  resources with relocation.
- A real availability source (calendar / failures) for `ResourceAvailability`.
- Known StateModel issue: `TransitionController.transit_entities` reads
  `process.external_identifications["static_model"]` (debug code) and raises
  `KeyError` without it.
