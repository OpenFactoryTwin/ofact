# v2 Design Overview — Diagrams for Discussion

<!-- This file was developed with AI assistance. -->

> **⚠ Partially superseded** by [`order.md`](order-agent-v2-push-concept.md)
> and [`system_architecture.md`](system_architecture.md).
> Sections referencing `SubOrderAgent` — §1, §2 (partial, the reuse note),
> §3, §5, §6, §7, and the A1 row in §10 — are superseded: the v2 `OrderAgent`
> is **persistent** and handles branches in-memory via `branch_id` + Branch-GC;
> there is no `SubOrderAgent` class and no `SubOrderProgress`.
> Unaffected: §4, §8, §9.

> **Purpose**: Visual summary of the agent_control_v2 design for human
> discussion. Each section pairs a Mermaid diagram with a short explanation.
> Source design docs: `planning-modes-design.md`,
> `negotiation-protocol-design.md`, `agent-context-extensions-design.md`,
> `pull-planning-deferral-design.md`, `preferences.md`,
> `open-decisions.md`. After discussion these concepts will be formalized as
> ADRs 0009-0012.

---

## 1. Agent Class Hierarchy

All agents subclass `DigitalTwinAgent`. The split is **order agents**
(plan and track sales orders) vs **resource agents** (offer capacity and
propose feasible slots). The `OrderPoolAgent` (OPA) is the coordinator that
holds the release strategies and the `OrderPoolContext`. The
`SubOrderAgent` (ISA — see decision A1) represents a `WorkOrder` inside an
`Order`; its parent is the `OrderAgent`, which creates it during `setup()`.

```mermaid
classDiagram
    class DigitalTwinAgent {
        <<abstract>>
        +state_model: StateModel
        +agents_org: AgentsOrganization
        +context: AgentContext
        +setup() void
        +get_dynamic_state() DynamicDigitalTwinObject
    }

    class OrderAgent {
        +order_progress: OrderProgress
        +work_orders: list~WorkOrder~
        +setup(DT_object, agents_org) void
        +create_work_orders() list~WorkOrder~
        +create_sub_order_agents() list~SubOrderAgent~
    }

    class SubOrderAgent {
        +sub_order_progress: SubOrderProgress
        +parent: OrderAgent
        +work_order: WorkOrder
        +setup(DT_object, agents_org) void
    }

    class ResourceAgent {
        +resource_state: RessourceState
        +setup(DT_object, agents_org) void
    }

    class OrderPoolAgent {
        +order_pool_context: OrderPoolContext
        +setup(DT_object, agents_org) void
    }

    DigitalTwinAgent <|-- OrderAgent
    DigitalTwinAgent <|-- SubOrderAgent
    DigitalTwinAgent <|-- ResourceAgent
    DigitalTwinAgent <|-- OrderPoolAgent

    OrderAgent "1" o-- "*" SubOrderAgent : creates
    OrderPoolAgent --> OrderAgent : coordinates release
    SubOrderAgent --> ResourceAgent : CFP / Proposal (CNET)
```

Key points:
- **OPA** coordinates release of orders into planning (push, decision A3).
- **OA** creates `WorkOrder`s from the sales `Order` via the
  `ConfigurationProvider` (decision DA3), then spawns one `SubOrderAgent`
  per `WorkOrder`.
- **SubOrderAgent** is the CNET **initiator** — it sends CFPs to candidate
  `ResourceAgent`s for the next open VAP.
- **RA** is the CNET **participant** — it answers with proposals.

---

## 2. FSM Behaviour Structure

Each agent composes reusable FSM behaviours in its `setup()`. The base
classes live in `behaviours/basic.py`, `behaviours/initiator.py`,
`behaviours/participant.py`. Agents subclass these; they never edit the
base classes (AGENTS.md scope discipline).

```mermaid
classDiagram
    class DigitalTwinBehaviour {
        <<abstract>>
        +agent: DigitalTwinAgent
        +current_state: DigitalTwinFSMState
        +start() void
        +on_finish() void
    }

    class OneShotDigitalTwinFSMBehaviour {
        +run_once() void
    }

    class DigitalTwinCyclicBehaviour {
        +tick() void
    }

    class InitiatorSendCFPBehaviour {
        <<abstract>>
        +cfp_template: CFPMessage
        +build_cfp() CFPMessage
        +select_targets() list~Agent~
        +dispatch() void
    }

    class InitiatorEvaluateProposalsBehaviour {
        <<abstract>>
        +expected: set~AgentID~
        +received: dict~AgentID, Proposal~
        +eval_fn() AcceptReject
    }

    class ParticipantBehaviour {
        <<abstract>>
        +handle_cfp(CFPMessage) void
        +build_proposal() Proposal
    }

    DigitalTwinBehaviour <|-- OneShotDigitalTwinFSMBehaviour
    DigitalTwinBehaviour <|-- DigitalTwinCyclicBehaviour
    DigitalTwinBehaviour <|-- InitiatorSendCFPBehaviour
    DigitalTwinBehaviour <|-- InitiatorEvaluateProposalsBehaviour
    DigitalTwinBehaviour <|-- ParticipantBehaviour

    class OrderReleaseSendCFP {
        +order_pool_context: OrderPoolContext
    }
    class OrderReleaseEvaluateProposals {
        +order_pool_context: OrderPoolContext
    }
    class SubOrderSendCFP {
        +sub_order_progress: SubOrderProgress
    }
    class SubOrderEvaluateProposals {
        +sub_order_progress: SubOrderProgress
    }
    class ResourceEvaluateCFP {
        +resource_state: RessourceState
    }
    class ResourceBuildProposal {
        +resource_state: RessourceState
    }

    InitiatorSendCFPBehaviour <|-- OrderReleaseSendCFP
    InitiatorEvaluateProposalsBehaviour <|-- OrderReleaseEvaluateProposals
    InitiatorSendCFPBehaviour <|-- SubOrderSendCFP
    InitiatorEvaluateProposalsBehaviour <|-- SubOrderEvaluateProposals
    ParticipantBehaviour <|-- ResourceEvaluateCFP
    ParticipantBehaviour <|-- ResourceBuildProposal
```

Key points:
- **One-shot** behaviours run a single FSM pass; **cyclic** behaviours tick
  once per simulation cycle.
- The **initiator pair** (`SendCFP` + `EvaluateProposals`) maps directly to
  the FIPA-CNET contract: send call-for-proposals, collect answers, accept
  one, reject the rest.
- **SubOrderAgent** reuses the same initiator pair — each `SubOrderAgent`
  runs its own CNET for its `WorkOrder`'s next open VAP.
- **ResourceAgent** uses participant behaviours: evaluate the CFP
  (capability check, quick feasibility), then build a proposal.

---

## 3. CNET Negotiation Protocol Flow

The sequence below shows a single negotiation round for one VAP. Per
decision P3, the chain is recursive: when a sub-process requires further
sub-components, the RA that wins the bid becomes an initiator for its own
sub-process — the v2 FSM base classes break the chain automatically when
an initiator sends no further CFPs.

```mermaid
sequenceDiagram
    participant ISA as SubOrderAgent (Initiator)
    participant OPA as OrderPoolAgent
    participant RA1 as ResourceAgent A
    participant RA2 as ResourceAgent B
    participant SM as State Model

    Note over ISA: VAP frontier = next open process
    ISA->>ISA: select_targets() = RAs with capability
    Note over ISA: D2 participation gate (mode-dependent)

    ISA->>RA1: CFP (VAP, window, duration)
    ISA->>RA2: CFP (VAP, window, duration)

    Note over RA1,RA2: D3 proposal derivation (mode-dependent)

    par parallel evaluation
        RA1->>SM: find_slots / availability plan
        RA1-->>ISA: Proposal (slot, resource group)
    and
        RA2->>SM: find_slots / availability plan
        RA2-->>ISA: Proposal (slot, resource group)
    end

    Note over ISA: P2 deadline: expected ⊆ received OR N=10 ticks
    Note over ISA: D1 ranking (mode-dependent)

    alt at least one feasible proposal
        ISA->>RA1: ACCEPT (slot)
        ISA->>RA2: REJECT
        Note over ISA: OrderProgress.mark_planned(VAP)
        Note over RA1: recursive CNET if sub-process needs parts
    else no feasible proposal
        Note over ISA: P1 retry: alternative VAP, then re-queue
    end
```

Mode-dependent decisions (D1/D2/D3):

| Decision | Mode 1 (Queue/Light) | Mode 2 (Deep) | Mode 3 (ML) |
|----------|----------------------|---------------|-------------|
| **D1 ranking** | interval + preferred tick + duration | + cost + resource fitness (weighted) | replaced by ML `score()` |
| **D2 gate (RA)** | availability plan free interval | + feasible slot via `find_slots` | same as Mode 2 |
| **D2 gate (OA)** | VAP-capability + capacity | + VAP-frontier + capacity | same as Mode 2 |
| **D3 (RA proposal)** | next free interval from availability plan; duration from Process-Time-Model | feasible slot via `find_slots`; concrete `(start_tick, end_tick)` | same as Mode 2 |
| **D3 (OA proposal)** | echo CFP window + candidate VAP + preferred tick (no resource assignment) | same | same |

Retry strategy (P1): two-stage — first try the next alternative VAP
(prioritized via VAP-Frontier logic in `OrderProgress`); if none, re-queue
the `SubOrderAgent` for the next tick. No backoff, no DF marking, no
escalation.

Deadline (P2): event-driven. `expected.issubset(received)` in
`states/initiator.py:172` triggers evaluation when all expected RAs
answer. Global cap N=10 ticks as a safety net; non-responders are treated
as implicit refusal ("no proposal").

---

## 4. Planning Mode State Transitions

The planning mode is a per-agent field on the context dataclass
(`OrderPoolContext.planning_mode`, decision on config location). Mode
branching lives **only in the FSM behaviour callbacks** — the v2 FSM base
classes are unchanged; the subclasses override `eval_fn`, the
participation gate, and proposal derivation.

```mermaid
stateDiagram-v2
    [*] --> Mode1_Queue_Light : planning_mode = 0
    [*] --> Mode2_Deep : planning_mode = 1
    [*] --> Mode3_ML : planning_mode = 2

    state Mode1_Queue_Light {
        [*] --> DispatchCFP
        DispatchCFP --> CollectProposals : CFPs sent
        CollectProposals --> Evaluate : all expected received OR N ticks
        Evaluate --> Accept : feasible proposal exists
        Evaluate --> Retry : no feasible proposal
        Retry --> DispatchCFP : alternative VAP or re-queue
        Accept --> [*]
    }

    state Mode2_Deep {
        [*] --> DispatchCFP_Deep
        DispatchCFP_Deep --> CollectProposals_Deep
        CollectProposals_Deep --> Evaluate_Deep : all expected received OR N ticks
        Evaluate_Deep --> Accept_Deep : feasible slot via find_slots
        Evaluate_Deep --> Retry_Deep : no feasible slot
        Retry_Deep --> DispatchCFP_Deep : alternative VAP or re-queue
        Accept_Deep --> [*]
    }

    state Mode3_ML {
        [*] --> DispatchCFP_ML
        DispatchCFP_ML --> CollectProposals_ML
        CollectProposals_ML --> Evaluate_ML : all expected received OR N ticks
        Note right of Evaluate_ML: Preference.score()\\nreplaced by ML model
        Evaluate_ML --> Accept_ML : ML-ranked best slot
        Evaluate_ML --> Retry_ML : no feasible slot
        Retry_ML --> DispatchCFP_ML : alternative VAP or re-queue
        Accept_ML --> [*]
    }
```

Complexity comparison:

| Aspect | Mode 1 (Queue/Light) | Mode 2 (Deep) | Mode 3 (ML) |
|--------|----------------------|---------------|-------------|
| RA delivers | availability interval | availability + feasible slot | availability + feasible slot |
| OA applies own prefs | yes (own ranking) | into `find_slots` | into `find_slots` |
| Joint search | no | yes | yes |
| Ranking basis | interval / preferred tick / duration | + cost / resource fitness | ML model replaces `score()` |
| Complexity | low | high | high (+ training) |

One-Function-Change from Mode 2 to Mode 3: only `Preference.score()` is
replaced; the rest is identical to Mode 2.

---

## 5. Agent Context Data Model

Per-agent state lives in dataclasses in `agent_context/` (one module per agent). One
dataclass per agent; existing dataclasses are not modified (extension
order: planning-mode field → resource availability → SubOrderProgress →
negotiation state).

```mermaid
classDiagram
    class OrderPoolContext {
        +planning_mode: int
        +order_queue: deque~Order~
        +capacity_control: CapacityControl
        +release: Release
        +active_order_agents: set
        +reset() void
    }

    class OrderProgress {
        +order: Order
        +planned_vaps: set~ValueAddedProcess~
        +open_vaps: list~ValueAddedProcess~
        +frontier: ValueAddedProcess
        +mark_planned(VAP) void
        +mark_executed(VAP) void
    }

    class SubOrderProgress {
        +work_order: WorkOrder
        +planned_vaps: set~ValueAddedProcess~
        +open_vaps: list~ValueAddedProcess~
        +frontier: ValueAddedProcess
        +negotiation_state: NegotiationProgress
        +mark_planned(VAP) void
    }

    class RessourceState {
        +resource: Resource
        +availability: np.ndarray
        +negotiation_state: NegotiationProgress
        +feasible(duration) np.ndarray
        +book(slot) void
    }

    class NegotiationProgress {
        +sent_cfps: dict~AgentID, CFP~
        +received_proposals: dict~AgentID, Proposal~
        +status: ProposalStatus
        +negotiation_records: list~NegotiationRecord~
    }

    class WorkOrder {
        +process: Process
        +required_parts: list~Part~
        +priority: int
        +created_at: int
    }

    OrderPoolContext "1" o-- "1" CapacityControl
    OrderPoolContext "1" o-- "1" Release
    SubOrderProgress "1" o-- "1" WorkOrder
    SubOrderProgress "1" o-- "1" NegotiationProgress
    OrderProgress "1" o-- "1" NegotiationProgress
    RessourceState "1" o-- "1" NegotiationProgress
```

Extension areas (from `agent-context-extensions-design.md`):

1. **Planning mode state** — `planning_mode: int` field on
   `OrderPoolContext` (and the respective agent context dataclass); set in
   `setup()` from `ConfigurationProvider` (SV2: reads directly from State
   Model). Not on the base class.
2. **Resource availability intervals** — extend methods on
   `ResourceState` (feasible interval queries); D6 caching DEFERRABLE.
3. **SubOrderAgent progress** — new `SubOrderProgress` dataclass (not
   modifying `OrderProgress`); mirrors the VAP-frontier pattern.
4. **Negotiation state tracking** — existing `NegotiationProgress` is
   sufficient; no new classes needed.

---

## 6. Push-Planning Runtime View

Decision A3: push-only for the first iteration. The OPA releases orders
into planning; no pull (resource-driven demand) yet. The sequence below
shows one full planning round from OPA release to VAP acceptance.

```mermaid
sequenceDiagram
    participant OPA as OrderPoolAgent
    participant OA as OrderAgent
    participant ISA as SubOrderAgent
    participant RA as ResourceAgent(s)
    participant SM as State Model

    Note over OPA: Release strategy decides which Orders to release this tick

    OPA->>OPA: order_queue.pop() -> Order
    OPA->>OA: activate(order)

    Note over OA: DA3: create WorkOrders via ConfigurationProvider

    OA->>OA: create_work_orders()
    OA->>OA: create_sub_order_agents()

    loop for each SubOrderAgent
        ISA->>ISA: setup() wires FSM behaviours
        Note over ISA: SubOrderProgress.frontier = next open VAP

        ISA->>RA: CFP (VAP, window, duration)

        alt Mode 1 (Queue/Light)
            RA->>SM: availability plan free interval
            RA-->>ISA: Proposal (interval, duration)
        else Mode 2/3 (Deep/ML)
            RA->>SM: find_slots(duration, participants)
            RA-->>ISA: Proposal (concrete start_tick, end_tick)
        end

        Note over ISA: D1 ranking by planning_mode

        alt feasible proposal
            ISA->>RA: ACCEPT
            ISA->>ISA: mark_planned(VAP)
            Note over ISA: if sub-process needs parts -> recursive CNET (P3)
        else no feasible
            Note over ISA: P1: try alternative VAP, else re-queue
        end
    end

    ISA->>OA: all VAPs planned
    Note over OA: OrderProgress aggregated from SubOrderProgress
    OA->>OPA: order fully planned
```

Key points:
- **OPA** is the sole entry point for push planning; it applies the
  release strategy (ConWIP capacity control — see glossary) to decide
  which orders enter planning this tick.
- **OA** delegates planning to `SubOrderAgent`s — one per `WorkOrder`.
- **Recursive CNET** (P3): when a winning RA needs parts for its
  sub-process, it becomes an initiator for its own sub-CNET. The chain
  terminates domain-driven (DAG, finite VAPs) — no artificial max depth.
- **Aggregation**: `OrderProgress` aggregates across all
  `SubOrderProgress` instances; the order is "fully planned" when all
  its `WorkOrder`s have all VAPs planned.

---

## 7. Scenario Init Sequence

Decision DA2: the t_shirt scenario is the v2 init source.
`main_v2.py` runs alongside the existing `main.py` (v1 frozen). No
declarative scenario format, no Excel replacement.

```mermaid
sequenceDiagram
    participant Main as main_v2.py
    participant SM as State Model
    participant Org as AgentsOrganization
    participant CP as ConfigurationProvider
    participant OA as OrderAgent(s)
    participant RA as ResourceAgent(s)
    participant OPA as OrderPoolAgent
    participant Sim as Simulation Loop

    Main->>SM: deserialize_state_model(t_shirt.pkl)
    Main->>CP: ConfigurationProvider(state_model)
    Main->>Org: AgentsOrganization()

    Note over Main: create resource agents from State Model resources

    loop for each Resource in SM
        Main->>RA: ResourceAgent(DT_object=Resource, agents_org=Org)
        RA->>RA: setup() -> wires participant behaviours
    end

    Note over Main: create order agents from State Model orders

    loop for each Order in SM
        Main->>OA: OrderAgent(DT_object=Order, agents_org=Org)
        OA->>OA: setup()
        OA->>CP: get_work_orders(Order)
        Note over OA: DA3: stateless WorkOrder generation in utils/
        OA->>OA: create_sub_order_agents()
    end

    Main->>OPA: OrderPoolAgent(DT_object=Plant, agents_org=Org)
    OPA->>OPA: setup()
    Note over OPA: planning_mode from ConfigurationProvider (SV2)
    Note over OPA: order_queue seeded from open Orders

    Main->>Sim: tick-based loop
    loop each tick
        Sim->>OPA: tick()
        OPA->>OPA: release strategy (ConWIP capacity control)
        Sim->>OA: tick()
        OA->>OA: activate released SubOrderAgents
        Sim->>RA: tick()
        RA->>RA: handle CFPs / proposals
    end
```

Key points:
- **No declarative scenario format** — the State Model (loaded from
  `t_shirt.pkl`) is the single source of truth for what exists.
- **WorkOrder generation** (DA3) is a stateless pure function in `utils/`
  — derives `WorkOrder`s from the sales `Order` via the
  `ConfigurationProvider`.
- **OPA seeds its `order_queue`** from the open (not-yet-planned) Orders
  in the State Model during `setup()`.
- **Simulation is tick-based** — each tick, OPA releases, OAs activate
  SubOrderAgents, RAs answer CFPs. The tick loop replaces v1's cyclic
  behaviour polling.

---

## 8. Scheduling & Matching

The scheduling module (`ofact/scheduling/`) is extracted from v1's
`preference.py` as **pure stateless functions**. The core API is
`find_slots(duration, participants) -> list[Slot]`, used by Mode 2/3
RA proposal derivation (D3).

### 8.1 Data Model

```mermaid
classDiagram
    class Preference {
        <<abstract>>
        +window(duration) np.ndarray | None
        +candidate_starts(duration) np.ndarray
        +score(starts, duration) np.ndarray
    }

    class Indifferent {
        +score(starts, duration) 1.0
    }

    class EarliestFirst {
        +ref: int
        +tau: float
        +score() exp decay from ref
    }

    class LatestFirst {
        +ref: int
        +tau: float
        +score() just-in-time decay
    }

    class MustBeWithin {
        +earliest: int
        +latest: int
        +window() hard [[earliest, latest]]
    }

    class PreferWithin {
        +earliest: int
        +latest: int
        +tau: float
        +window() soft
        +score() plateau inside, decay outside
    }

    class Deadline {
        +due: int
        +tau: float
        +window() hard end-date
        +score() pull towards finishing early
    }

    class PreferOwnLoad {
        +busy: np.ndarray
        +tau: float
        +score() prefer adjacent to planned work
    }

    class Combine {
        +terms: tuple~(weight, Preference)~
        +mode: str
        +of(*prefs, mode, weights)$
        +window() AND-ed hard windows
        +score() weighted mean / min / product
    }

    Preference <|-- Indifferent
    Preference <|-- EarliestFirst
    Preference <|-- LatestFirst
    Preference <|-- MustBeWithin
    Preference <|-- PreferWithin
    Preference <|-- Deadline
    Preference <|-- PreferOwnLoad
    Preference <|-- Combine
    Combine "1" *-- "*" Preference : aggregates

    class Participant {
        +name: str
        +available: np.ndarray
        +preference: Preference
        +weight: float
        +setup_before: int
        +setup_after: int
        +feasible(duration) np.ndarray
    }

    class Slot {
        +start: int
        +end: int
        +score: float
        +detail: dict
        +as_datetime() tuple
    }

    class find_slots {
        <<function>>
        +find_slots(duration, participants, horizon, k, mode, grid) list~Slot~
    }

    class book {
        <<function>>
        +book(slot, participants) void
    }

    find_slots ..> Participant : takes
    find_slots ..> Slot : returns
    book ..> Slot : commits
    book ..> Participant : updates availability
```

### 8.2 find_slots Flow

```mermaid
flowchart TD
    A[find_slots called] --> B[Intersect all Participant.feasible duration]
    B --> C{feasible region empty?}
    C -- yes --> Z[return empty list]
    C -- no --> D[Compute candidate start points]
    D --> D1[Interval bounds lo, hi]
    D --> D2[Each preference.candidate_starts clipped to bounds]
    D --> D3{grid set?}
    D3 -- yes --> D4[Add grid points in each interval]
    D3 -- no --> E
    D4 --> E[Unique union of all candidate starts]
    E --> F[Score each candidate per participant preference]
    F --> G[Combine utilities weighted mean or min]
    G --> H[Stable argsort descending - ties to earliest]
    H --> I[Take top-k]
    I --> J[Build Slot list with per-participant detail]
    J --> K[return list~Slot~]
```

### 8.3 Feasibility Pipeline (per Participant)

```mermaid
flowchart LR
    P[Participant.available<br/>free periods (n,2)] --> E[erode by setup_before / setup_after]
    E --> W{preference.window is not None?}
    W -- yes --> I[intersect with window]
    W -- no --> R[eroded region]
    I --> R[feasible region for this participant]
```

### 8.4 Booking

```mermaid
sequenceDiagram
    participant Caller as Initiator (ISA)
    participant Slot as Slot
    participant P as Participant(s)

    Caller->>Slot: selected slot
    Caller->>P: book(slot, participants)
    loop each participant
        P->>P: subtract [start - setup_before, end + setup_after] from available
    end
    Note over P: calendars now reflect the booking
```

Key points:
- **Preference is an ABC** with three methods: `window` (hard feasibility
  window, `None` = unconstrained), `candidate_starts` (preferred start
  points), `score` (utility for arbitrary starts). This is the
  One-Function-Change point for Mode 3 (ML replaces `score`).
- **`Combine`** aggregates preferences: windows AND-ed (hard constraint),
  candidate starts unioned, scores combined via mean/min/product.
- **`Participant.feasible`** erodes the available calendar by setup
  before/after, then intersects with the preference window.
- **`find_slots`** is fully stateless — no agent state, no side effects.
  The RA calls it during D3 proposal derivation (Mode 2/3).
- **`book`** is the only mutating operation; it removes the slot (plus
  setup times) from every participant's calendar. Called after ACCEPT.
- **Messaging boundary**: conversion `periods_to_ticks` /
  `ticks_to_periods` lives in `messaging_models.py` (not in
  `ofact/scheduling/`). The scheduling module never imports message
  models; the FSM deserializes before invoking callbacks.

---

## 9. Migration Path (Scheduling)

Phase 1 (~2000 lines) extracts `intervals.py` first (v1 `preference.py`
L42-88). Each phase leaves v1 untouched (frozen) and adds a parallel v2
module.

```mermaid
flowchart TD
    subgraph v1 [v1 - frozen]
        V1P[preference.py<br/>L42-88 intervals<br/>L583 ProcessExecutionPreference<br/>L939-1137 merge methods]
    end

    subgraph v2 [v2 - new ofact/scheduling/]
        P1[Phase 1<br/>intervals.py ~2000 lines]
        P2[Phase 2<br/>preferences.py<br/>pure dataclasses + Preference ABC]
        P3[Phase 3<br/>matching.py<br/>find_slots, book]
        P4[Phase 4<br/>integration<br/>RA proposal derivation]
    end

    V1P -.->|extract| P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
```

Link types extracted from v1 merge methods:

| v1 merge method | v2 function | Link type |
|-----------------|-------------|-----------|
| `merge_resource` L939 | `merge_resource` | resource group (parallel resources) |
| `merge_vertical` L969 | `merge_vertical` | process chain (sequential, FIXED) |
| `merge_horizontal` L1045 | `match_horizontal` | timing (FIXED or LOOSE) |
| `merge_loose` L1074 | `match_horizontal` (LOOSE dispatch) | LOOSE |
| `merge_fixed` L1137 | `match_horizontal` (FIXED dispatch) | FIXED |

`EMPTY_PERIODS = np.array([[]], dtype="datetime64[s]")` is the canonical
infeasible representation. `get_overlaps` (two-pointer sweep, O(n+m)) is
extracted unchanged.

---

## 10. Open vs Resolved Decisions

All design questions are resolved (see `open-decisions.md`, 405 lines).
Summary table for quick reference:

| ID | Topic | Resolution |
|----|-------|------------|
| A1 | SubOrderAgent | in scope — represents WorkOrder, parent is OA |
| A2 | DT feedback loop | included — execute() applies impacts |
| A3 | Push-only first iteration | no pull (resource-driven demand) yet |
| A4 | Architecture scope | v2 additive, v1 frozen |
| DA2 | Scenario init | t_shirt, `main_v2.py` alongside `main.py` |
| DA3 | WorkOrder generation | OA creates via ConfigurationProvider, stateless utils |
| D1 | Ranking function | mode-dependent (see §4 table) |
| D2 | Participation gate | mode-dependent (see §4 table) |
| D3 | Proposal derivation | mode-dependent (see §4 table) |
| D5 | Agent context extensions | four areas, extension order 4→2→3→1 |
| D6 | Resource availability caching | DEFERRABLE |
| P1 | Retry strategy | alternative VAP → re-queue, no backoff |
| P2 | Deadline | event-driven + N=10 ticks safety net |
| P3 | Recursive CNET termination | domain-driven (DAG, finite VAPs) |
| P4 | Partial-failure tolerance | deferred — `NotImplementedError` |
| P5 | Speculative proposals | deferred — No-Op stub |
| SV1 | Time provider | shared (single clock) |
| SV2 | Configuration source | State Model direct, via ConfigurationProvider |
| T1 | Termination of tick loop | all orders planned or simulation horizon reached |

---

## Next Steps

1. **Discuss** these diagrams — clarify any ambiguity, adjust
   relationships, confirm decisions.
2. **Formalize ADRs 0009-0012** after discussion converges:
   - ADR 0009: Planning modes (Mode 1/2/3, D1/D2/D3)
   - ADR 0010: Negotiation protocol (P1-P5, recursive CNET)
   - ADR 0011: Agent context extensions (D5, SubOrderProgress)
   - ADR 0012: Scheduling extraction (`ofact/scheduling/`)
3. **Implement** — each ADR lands before its corresponding code; no
   coding without an accepted ADR (AGENTS.md scope discipline).
