<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# OrderAgent (OA)

> "How do I get part P to location L by time T?"

The OA turns entity requests into executed value-added processes (VAPs). It
does not represent a physical entity. It decomposes what is requested into
executable steps and coordinates them with the ResourceAgents. Every
EntityRequest ends up at an OA: customer orders from the OPA, part and
resource demand from the RAs. Request types are defined in
`request_types.md`.

## Block template

Every block is described with the same elements:

| Element | Question |
|---|---|
| **Trigger** | When does the block run? (request received, deadline, tick, event) |
| **Input** | What comes in? |
| **Output** | What goes out? |
| **Behaviour** | What does the block do, step by step? |
| **State** | What does it read / write? (`OrderProgress`, `NegotiationProgress`, `StateModel`) |
| **Config** | Static parameters, set before the run |
| **Decision** | Exchangeable strategy evaluated at runtime (Rule · Preference · ML) |
| **Failure** | What happens on refuse, timeout, slipping estimate? |
| *Pre-/Postconditions* | *optional, as test cases* |

**Config vs. Decision:** Config is fixed (e.g. response mode). Decision is a
strategy that judges at runtime. This split carries the two profiles:

- **fast profile**: response mode `none` or `confirmation`, `fix`, Rule decisions, no offers to evaluate
- **market profile**: `proposal`, `estimate`, price, ML decisions

---

## Level 1 — Overview

```mermaid
flowchart TD
    IN1(["from OPA<br/>PartRequest list"])
    IN4(["from RA<br/>EntityRequest: PartRequest list · ResourceRequest"])
    B1["1 · Order Fulfillment<br/>Evaluation"]
    B4["4 · Entity Supply<br/>Fulfillment Evaluation"]
    B2["2 · Work Order<br/>Resolution"]
    B3["3 · Work Order<br/>Execution"]
    B5["5 · Order<br/>Completion"]
    OUT1(["to RA<br/>ProcessExecutionRequest · ResourceRequest"])
    OUT2(["to OPA / requesting RA<br/>completion report"])

    IN1 --> B1
    IN4 --> B4
    B1 -->|"accepted"| B2
    B4 -->|"part not in stock"| B2
    B4 -->|"part in stock: transport VAP ·<br/>resource elsewhere: relocation"| B3
    B4 -->|"resource: forward"| OUT1
    B2 -->|"WorkOrder"| B3
    B3 --> OUT1
    B3 -->|"all VAPs done / failed"| B5
    B5 --> OUT2

    classDef opa fill:#e6e0f8,stroke:#334155,color:#3b1e6b
    classDef ra fill:#fdf6e6,stroke:#334155,color:#5c3e16
    classDef oa fill:#dce9f7,stroke:#334155,color:#1e3a5f
    classDef ext fill:#f4f4f4,stroke:#555,color:#222
    class IN1 opa
    class IN4,OUT1 ra
    class B1,B2,B3,B4,B5 oa
    class OUT2 ext
```

**Interfaces** (answers are not drawn):

| Block | Receives | Sends |
|---|---|---|
| 1 | PartRequest list (OPA) · award / reject | accept / refuse / offer |
| 3 | accept / refuse / offer · actual-PE (RA) | ProcessExecutionRequest (RA) · award / reject |
| 4 | EntityRequest (RA) · award / reject · confirm / cancel | accept / refuse / offer incl. price (RA) · forwarded ResourceRequest (owning RA) |
| 5 | — | completion report (OPA, customer order) · delivery notice (requesting RA, child order) |

**Recursion:** if a requested part is not in stock, Block 4 creates child
PartRequests and passes them to Work Order Resolution (2) as an internal
call. A child WorkOrder runs through the same blocks as a customer order.

---

## Block 1 — Order Fulfillment Evaluation

| Element | Content |
|---|---|
| **Trigger** | PartRequest list received from the OPA (direct assignment or marketplace tender) |
| **Input** | PartRequest list (P, L, `time`, feature set, time preference, price) with commitment and response mode |
| **Output** | `proposal`: offer (time or estimate, price), then award or reject · `confirmation`: accept / refuse with reason · `none`: no answer, start directly |
| **Behaviour** | 1. check feasibility (rough-cut dry run, nothing booked) · 2. answer (if the mode asks for one) · 3. on accept / award: hand over to Block 2 |
| **State** | reads `StateModel` (capacities, stocks) · writes `NegotiationProgress` |
| **Config** | evaluation policy: always accept · dry-run check · ML estimate · supported channels |
| **Decision** | feasibility, promised time and price: Rule (always / dry-run) · ML (expected completion time + confidence) |
| **Failure** | not feasible → refuse with reason · reject or no award by deadline → discard, stay idle |

---

## Block 2 — Work Order Resolution

| Element | Content |
|---|---|
| **Trigger** | accepted PartRequests (Block 1) or child PartRequests (Block 4) |
| **Input** | PartRequest list |
| **Output** | WorkOrder(s) with plan detail as configured |
| **Behaviour** | 1. group requests (split / combine) · 2. derive VAPs from the feature set · 3. build the plan to the configured depth |
| **State** | reads `StateModel` (process models, assembly priority graph) · writes `OrderProgress` (VAP graph) |
| **Config** | plan depth: adopt plan · full network plan (`plan-then-push`) · processes only (`stepwise-control`) · grouping rules |
| **Decision** | choice between alternative branches of the assembly priority graph: Rule · Preference · ML |
| **Failure** | features not derivable → refuse (child request) or `FAILED` (customer order, via Block 5) |

---

### As built — Blocks 1 + 2 (E-015 T-0100, validated 2026-10-31)

```mermaid
flowchart TD
    OPA(["OrderPoolAgent<br/>Release CFP for Order O"])
    B1{"Block 1 · Order Fulfillment Evaluation<br/>feasibility_strategy = RULE"}
    ACC["OPA accepts the proposal"]
    FP["Feature Pool of the Order<br/>e.g. print, pack, no_gift_wrap"]
    SPLIT{"Feature.is_not_chosen_option?"}
    DONE_F["not chosen option<br/>(e.g. no_gift_wrap)<br/>no VAP needed, marked done"]
    CHOSEN["chosen features<br/>(print, pack)"]
    PCID["Product Configuration<br/>= chosen features"]
    MAP["Feature -> Value Added Processes<br/>(feature_process_mapper)"]
    CHK{"Every chosen feature<br/>has at least one VAP?"}
    PC["Priority Chart<br/>print_vap -> pack_vap<br/>(cached per Product Configuration)"]
    OP["Order Progress<br/>print_vap: ELIGIBLE<br/>pack_vap: PENDING"]
    B3(["Block 3 · Work Order Execution"])
    FAIL["Order FAILED<br/>reason: chosen feature without VAP"]
    B5(["Block 5 · CompletionReport FAILED + reason to the OPA"])

    OPA --> B1 -- "always accept" --> ACC --> FP --> SPLIT
    SPLIT -- "yes" --> DONE_F
    SPLIT -- "no" --> CHOSEN --> PCID --> MAP --> CHK
    CHK -- "yes" --> PC --> OP --> B3
    CHK -- "no" --> FAIL --> B5
```

- Code: `services/work_order_resolver.py` (`WorkOrderResolver.resolve`,
  `WorkOrderResolutionError`), `behaviours/order.py`
  (`OrderCFPResponder._evaluate_order_fulfillment`,
  `OrderProposalReaction._resolve_work_order`), `agent_context/order.py`
  (`OrderProgress.fail`).
- The resolver is activated per simulation run (like the `SimulationClock`); an
  OrderAgent may also carry its own `work_order_resolver`.
- Strategies other than `RULE` for Block 1 raise `NotImplementedError`.

## Block 3 — Work Order Execution

### Level 2 — Sub-blocks

```mermaid
flowchart TD
    IN(["WorkOrder from Block 2"])
    A["3a · Order-level Preparation<br/>binding, destination per VAP"]
    B["3b · VAP Execution<br/>request → award → track"]
    C(["Block 5 · Order Completion"])

    IN --> A --> B
    B -->|"VAP done, more open"| B
    B -->|"all VAPs done / persistent failure"| C
```

### 3a — Order-level Preparation

| Element | Content |
|---|---|
| **Trigger** | WorkOrder created |
| **Input** | WorkOrder (VAP graph) |
| **Output** | VAPs with order-level constraints |
| **Behaviour** | decide once whether a binding is needed (e.g. chassis stays on AGV across several VAPs) · set destination per VAP |
| **State** | writes constraints into `OrderProgress` |
| **Config** | binding on / off |
| **Decision** | binding rule: Rule |
| **Failure** | conflicting constraints → `FAILED` via Block 5 |

#### Concept — main part selection and carrier binding (ADR 0022, E-017; built 2026-11-01, awaiting validation)

As built: `OrderProgress`/`OrderRecord` (`main_part_id`, `carrier_id`, `main_part_location_id`, also moved by awarded VAPs with one stationary destination), tests `test_main_part_selection.py`, `test_carrier_binding.py`, `test_carrier_end_to_end.py` (AGV and box).

Two order-level decisions for factories whose workpiece is taken from stock and
travels on or in a **carrier** (AGV, box, tray, pallet, workpiece carrier).
Example: t_shirt — a Black T Shirt from the warehouse travels on a Main Part AGV
through printing, unloading and delivery.

```mermaid
flowchart TD
    S(["3a · WorkOrder (Priority Chart) ready"])
    MP{"Order has a main part?"}
    TYPE["main entity type of the entry VAPs<br/>e.g. Black T Shirt"]
    RES{"StockProvider: free part of the type?"}
    KEEP["reserve it for the order<br/>OrderRecord.main_part_id"]
    FAIL(["Block 5 · FAILED<br/>reason no_main_part_in_stock"])
    B3(["3b · VAP Execution<br/>every request carries main_part_id"])

    S --> MP
    MP -- "yes (order.products)" --> B3
    MP -- "no" --> TYPE --> RES
    RES -- "yes" --> KEEP --> B3
    RES -- "no" --> FAIL

    subgraph BIND["Carrier binding (Block 4, first supply that needs a carrier)"]
        direction LR
        Q["supply request: keep_on_carrier"] --> T["transport request to the carrier pool's RA<br/>(no carrier_id yet)"]
        T --> C["offer incl. carrier_id<br/>(the pool's RA picked a free carrier)"]
        C --> R["OrderRecord.carrier_id<br/>sent with every later request of the order"]
    end
    B3 -.-> BIND
```

- The OA, not a station, selects the main part and owns the carrier binding:
  the order needs the *same* carrier for all its processes.
- The binding ends with the finish of the unloading (process whose main
  resource is the carrier, or a drop off without `keep_on_carrier`).
- The `Order` object is not written by the agent; the StateModel learns the
  main part from the actual-PEs.

### 3b — VAP Execution

#### Level 3 — Steps

```mermaid
flowchart TD
    S1["Select ready VAP"]
    S2["Build ProcessExecutionRequest<br/>time_window, time preference,<br/>commitment, response mode"]
    S3["Send to candidate RAs"]
    M{"Response mode?"}
    S4["Evaluate offers"]
    S5["Award best, reject rest"]
    S6["Track execution (actual-PE)"]
    F{"Retry left?"}
    X(["Block 5 · Order Completion (FAILED)"])
    D(["next ready VAP or Block 5"])

    S1 --> S2 --> S3 --> M
    M -->|"proposal"| S4
    S4 -->|"acceptable offer"| S5 --> S6
    S4 -->|"no acceptable offer by deadline"| F
    M -->|"confirmation: accepted"| S6
    M -->|"confirmation: refused"| F
    M -->|"none"| S6
    F -->|"yes: new time window"| S2
    F -->|"no"| X
    S6 --> D
```

| Element | Content |
|---|---|
| **Trigger** | first ready VAP (right after 3a) · request timing reached (default: start of the current VAP) · committed supply · reply deadline reached |
| **Input** | ready VAPs · relocations (Block 4) |
| **Output** | ProcessExecutionRequests to RAs · executed VAPs and relocations (actual-PE) |
| **Behaviour** | see steps above |
| **State** | `OrderProgress` (VAP status) · `NegotiationProgress` (open requests) |
| **Config** | response mode · commitment · time preference · request timing (see below) · parallelism (VAPs in flight) · retry budget |
| **Decision** | VAP selection and offer evaluation: Rule (first-fit, earliest) · Preference · ML |
| **Failure** | refused / no offer → retry with new time window · retry exhausted → `FAILED` via Block 5 · counter-offer → accept per policy (open point) · estimate slips → open point |

#### Request timing

When is the next VAP requested? Three nested parameters, plus the reply
deadline:

| Parameter | Question | Values |
|---|---|---|
| **Depth N** | How many VAPs are requested ahead? | 0 · 1…k · all |
| **Anchor** (only for 1…k) | Which event of the current VAP triggers the next request? | commit · start · expected end − lead time |
| **Lead time** (only for anchor "expected end − lead time") | How much lead? | fixed (Config) · dynamic (Decision: Rule · ML) |
| **Reply deadline** | By when must the answer arrive? | e.g. expected end of the current VAP |

**Default:** depth N = 1 · anchor = start · reply deadline = expected end of
the current VAP. The next VAP is requested when the current one starts, and
its answer must be in before the current one ends.

| Variant | Depth N | Anchor | Lead time |
|---|---|---|---|
| Full plan (`plan-then-push`) | all | — | — |
| Look-ahead N | N | commit / start / end − lead time | per anchor |
| On commit | 1 | commit | — |
| **On start (default)** | 1 | start | — |
| Fixed lead time | 1 | end − lead time | fixed (e.g. 10 min) |
| Dynamic lead time | 1 | end − lead time | Rule (negotiation + transport time) · ML |
| On completion | 0 | — | — |

- Every depth N < all corresponds to `stepwise-control`.
- **Depth vs. parallelism:** depth counts VAPs *along* a sequence, parallelism counts VAPs on *parallel* branches of the VAP graph.
- **Planned, not started (T-0355):** `parallelism` (default 1) caps the VAP instances of an Order that are planned but not started, requests ahead included; the next one is unlocked when the planned one starts. With 1 the window of the next VAP starts at the latest expected end of all VAPs in flight of the Order, so the main part is at one station at a time.

---

### As built — Block 3b with a ResourceAgent (E-015 T-0102, validated 2026-10-31)

```mermaid
sequenceDiagram
    autonumber
    participant OA as OrderAgent (Work Order Execution)
    participant DF as Directory Facilitator
    participant RA as ResourceAgent (printer)

    Note over OA: REQUEST: print_vap is ELIGIBLE
    OA->>DF: who can perform print_p?
    DF-->>OA: printer ResourceAgent
    OA->>RA: ProcessExecutionRequest print_p<br/>time window, main part t-shirt,<br/>time preference, commitment
    Note over RA: Blocks 1 + 2 (Process Organisation,<br/>Availability Check)
    alt available
        RA-->>OA: offer (time window 1-60)
        Note over OA: earliest start wins -> award<br/>agent wakes itself in the same tick
        OA->>RA: award (accept-proposal)
        Note over OA: DECIDE: print_vap in flight
        Note over RA: Block 4: time window committed
        RA-->>OA: execution result (T-0107: via the Simulation Execution)
        Note over OA: print_vap completed -> Order DONE -> CompletionReport
    else not capable / no time window
        RA-->>OA: refuse + reason (NOT_CAPABLE / NO_SLOT)
        Note over OA: DECIDE: retry after retry_shift<br/>with a later window
        OA->>RA: new request
        RA-->>OA: refuse
        Note over OA: retry_budget used -><br/>print_vap FAILED -> Order FAILED -> CompletionReport
    end
```

- Code: `behaviours/order.py` (`_RequestState`, `_DecideState`), refusals in
  `states/participant.py` (send), `states/common.py` (register),
  `states/initiator.py` (count as answer, wake on newly concluded negotiation).
- Config: `OrderAgentConfig.retry_budget`, `retry_shift`; reply deadline and
  shift are converted with the tick resolution.
- Response mode `confirmation` uses the 2-round CNET messages with an automatic
  award of the best (earliest) offer.

## Block 4 — Entity Supply Fulfillment Evaluation

```mermaid
flowchart TD
    R(["EntityRequest from RA"])
    T{"Request type?"}
    C{"Part in stock?"}
    TV["Plan transport VAP → 3b"]
    D{"Recursion depth ok?"}
    K["Child PartRequests → Block 2"]
    F["Find owning RA<br/>ContactProvider"]
    LR{"Resource at L?"}
    RV["Plan relocation → 3b"]
    FW["Forward ResourceRequest<br/>wait for answer"]
    A["Answer: accept / offer<br/>incl. price"]
    X["Answer: refuse"]
    W{"Awarded / confirmed?"}
    CM["Commit branch"]
    GC["Discard branch (branch GC)"]

    R --> T
    T -->|"PartRequest"| C
    T -->|"ResourceRequest"| F --> LR
    LR -->|"yes"| FW
    LR -->|"no"| RV --> FW
    FW --> A
    C -->|"yes"| TV --> A
    C -->|"no"| D
    D -->|"yes"| K --> A
    D -->|"no"| X
    A --> W
    W -->|"yes"| CM
    W -->|"no"| GC
```

| Element | Content |
|---|---|
| **Trigger** | EntityRequest received from an RA |
| **Input** | PartRequest list or ResourceRequest (`time` / `time_window`, time preference, price) with commitment and response mode |
| **Output** | accept / refuse or offer incl. price · on commit: transport VAP for a part or relocation for a resource (→ 3b), child WorkOrder (→ 2) or forwarded ResourceRequest (→ owning RA) |
| **Behaviour** | **PartRequest:** 1. check stock · 2a. in stock: plan transport VAP · 2b. not in stock: child PartRequests to Block 2 · **ResourceRequest:** 1. find owning RA · 2. check location: resource not at L → plan relocation (see below) · 3. forward the ResourceRequest for the time window after arrival and wait for the answer · **both:** 4. answer (in `proposal` only after planning) · 5. commit or discard |
| **State** | reads `StateModel` (stocks, resource positions) · writes `OrderProgress` (child branch, `branch_id`) · `NegotiationProgress` |
| **Config** | max recursion depth · propose / refuse policy · kit: all-or-nothing / partial |
| **Decision** | source selection (which stock, which resource instance, e.g. nearest) and price: Rule · ML |
| **Failure** | depth exceeded, not derivable or no owning RA → refuse · relocation not plannable → refuse · reject → discard child branch |

**Relocation.** A resource that is located elsewhere must first get to L,
just like a part. Relocation is a `Process`, not a VAP: it adds no value. It
is requested through 3b like a VAP (ProcessExecutionRequest), but it is not
part of the VAP graph, and it must end before the requested time window
starts. How the resource gets to L (driving, being carried, changeover) is up
to the RA that executes the relocation.

---

### As built — Block 4 with transport (E-015 T-0104, validated 2026-10-31)

```mermaid
sequenceDiagram
    autonumber
    participant RA as ResourceAgent (printer)
    participant OA as OrderAgent (Order O)
    participant SP as Stock Provider
    participant AGV as ResourceAgent (AGV)

    RA->>OA: PartRequest: t-shirt S to the printer,<br/>latest by the last possible start (tick 441)
    Note over OA: Block 4 · Entity Supply Fulfillment Evaluation
    OA->>SP: where is t-shirt S? which transport process?
    SP-->>OA: in the warehouse · transport_p (warehouse -> printer)
    alt t-shirt already at the printer
        OA-->>RA: offer: delivery now
    else in the warehouse: transport as support process
        Note over OA: PartRequest deferred
        OA->>AGV: ProcessExecutionRequest transport_p<br/>main part S · origin warehouse · destination printer
        Note over AGV: Blocks 1 + 2: capable, window free,<br/>t-shirt S at the origin (warehouse)
        AGV-->>OA: offer: transport tick 1-30
        OA->>AGV: award transport
        OA-->>RA: offer: delivery by tick 30
        RA->>OA: award PartRequest
        Note over OA: support process COMMITTED
        Note over RA: branch resumed: print_p from tick 30
        AGV-->>OA: execution result transport -> support process COMPLETED
    else not in stock / no transport process / no AGV accepts
        OA-->>RA: refuse · NOT_IN_STOCK or NO_TRANSPORT
    end
```

- Code: `services/stock_provider.py` (`StockProvider`, `SupplyRefuseReason`),
  `behaviours/order.py` (`OrderCFPResponder._evaluate_entity_supply`,
  `_request_transport`, `build_proposal_fn`), `agent_context/order.py`
  (`SupportProcess`).
- Open: cancelling an awarded transport when the RA rejects the supply (T-0106).

## Block 5 — Order Completion

| Element | Content |
|---|---|
| **Trigger** | all VAPs done or persistent failure (Block 3) |
| **Input** | final `OrderProgress` |
| **Output** | `OrderOutcome` (`DONE` / `FAILED`) · completion report to the OPA (customer order) or delivery notice to the requesting RA (child order) |
| **Behaviour** | 1. set outcome · 2. report to the requester · 3. free WIP slot · 4. go idle |
| **State** | writes `OrderProgress` (final) |
| **Config** | failure handling (report only / escalate) · decommission policy |
| **Decision** | — |
| **Failure** | — (report channel to the OPA decided: direct message, OQ-2, 2026-10-20) |


### As built — tracking, failure and completion (E-015 T-0108, awaiting validation)

```mermaid
flowchart TD
    R[ExecutionResult from the RA] --> K{kind}
    K -- STARTED --> S[VAP started<br/>anchor reached]
    S --> N{successor VAP<br/>within depth N?}
    N -- yes --> Q[request the successor ahead<br/>window from the expected end of the VAP]
    N -- no --> W[wait]
    K -- FINISHED --> C[VAP COMPLETED<br/>successors become eligible]
    K -- FAILED --> F{retry budget left?}
    F -- yes --> E[VAP eligible again<br/>request with a new window]
    F -- no --> X[VAP FAILED<br/>failure reason = VAP: blocking reason]
    E --> V[withdraw successors requested ahead<br/>cancel to their RA]
    X --> V
    C --> D{all VAPs done?}
    D -- yes --> DONE[CompletionReport DONE → OPA]
    X --> FAILED[CompletionReport FAILED + reason → OPA]
```

- Request timing: depth N = 1 / anchor `start` (default), `commit` (on award),
  `end_minus_lead_time` (timed wake at expected end − lead time); depth 0 =
  only after completion; `None` = all VAPs, each once its predecessors are
  awarded.
- A successor requested ahead whose award arrives after its predecessor failed
  is withdrawn at once.

---

## Open points

- **Combine (Block 2):** combining several PartRequests into one WorkOrder conflicts with "1 OA = 1 Order". Who bundles: the OPA or the OA?
- **Merge Blocks 1 and 4?** Both are fulfillment evaluations of an EntityRequest. They differ only in requester and follow-up.
- **Counter-offer policy (3b):** when the OA accepts a weaker commitment or a later slot.
- **Slipping estimate (3b):** request lifecycle with estimate updates and cancellation.