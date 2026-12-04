<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# ResourceAgent (RA)

> "Which task should I schedule on resource R at time T?"

The RA represents a functional unit on the shop floor: an assembly station,
an AGV, a warehouse or a worker. It owns and maintains the **local schedule**
of its resource. For each incoming request it answers two questions:

- **Process organisation:** what do I need for this one process?
- **Availability check:** are the required entities available?

The RA does not resolve open demand alone. For missing parts and foreign
resources it sends an **EntityRequest** to an OA. There is no RA↔RA traffic
(ADR-01). Planning travels upward: the RA offers only once its sub-requests
are covered. Commitment travels downward: once the RA is awarded, it
confirms its sub-requests. Committed processes are passed on to the
environment and reported back as actual-PE.

Request types: `request_types.md`. Block template: see `order_agent.md`.

---

## Level 1 — Overview

```mermaid
flowchart TD
    IN1(["from OA<br/>ProcessExecutionRequest"])
    IN2(["from OA<br/>ResourceRequest"])
    B1["1 · Process Organisation"]
    B2["2 · Availability Check"]
    B3["3 · Entity Request"]
    B4["4 · Offer and Commitment"]
    B5["5 · Execution"]
    OUT1(["to OA<br/>EntityRequest: PartRequest list · ResourceRequest"])
    ANS(["to OA<br/>offer · counter-offer · accept · refuse"])
    AWD(["from OA<br/>award · reject"])
    OUT3(["to Environment: plan-PE<br/>to OA: actual-PE"])

    IN1 --> B1
    IN2 --> B1
    B1 --> B2
    B2 -->|"covered"| B4
    B2 -->|"missing"| B3
    B3 -->|"covered"| B4
    B3 --> OUT1
    B3 -.->|"later supply: shift window"| B2
    B3 -.->|"no supplier: try alternative"| B1
    B4 --> ANS
    AWD -.->|"proposal mode only"| B4
    B4 -->|"committed"| B5 --> OUT3
    B5 -.->|"deviation: re-commit"| B4

    classDef ra fill:#fdf6e6,stroke:#334155,color:#5c3e16
    classDef oa fill:#dce9f7,stroke:#334155,color:#1e3a5f
    classDef ext fill:#f4f4f4,stroke:#555,color:#222
    class B1,B2,B3,B4,B5 ra
    class IN1,IN2,OUT1,ANS,AWD oa
    class OUT3 ext
```

Dashed arrows are **optional**, switched on via config:

- **Backflows** (Entity Request, Execution): without them the RA refuses instead (fast profile).
- **Award loop** (OA → Offer and Commitment): only in response mode `proposal`. In `confirmation` the RA's accept is already binding. In `none` the RA does not answer at all and commits directly.

**Interfaces** (answers are not drawn):

| Block | Receives | Sends |
|---|---|---|
| 1 | ProcessExecutionRequest · ResourceRequest (OA) | refuse: not capable |
| 2 | — | refuse: no slot |
| 3 | accept / refuse / offer (OA) | EntityRequest: PartRequest list · ResourceRequest (OA) · reject for offers not selected |
| 4 | award / reject (OA) | **upward:** offer / counter-offer / accept / refuse (OA) · **downward:** confirm / cancel (OA, own sub-requests) |
| 5 | actual-PE (Environment) | plan-PE (Environment) · actual-PE (OA) |

---

## Allocation mode

Per entity group, config decides how far the RA plans before it hands the
plan-PE over to the execution:

- **`pre-planned`**: the RA fixes the concrete resource or part instance and
  reserves it (Blocks 2–4).
- **`dispatched`**: the plan-PE leaves the entity open. The execution
  (`simulation_execution.md`) determines it from the process and assigns a
  concrete instance at start.

| Entity group | `pre-planned` | `dispatched` | Default |
|---|---|---|---|
| **main_resource** | always | — | `pre-planned` |
| **further resources** (worker, tool, AGV) | slot booked in every schedule | claimed at start from the pool | `pre-planned` |
| **main part** (workpiece) | concrete instance | — | `pre-planned` |
| **order-specific parts** (variant parts) | instance reserved | picked from the pool at start | `pre-planned` |
| **standard parts** (anonymous, e.g. M6 screws) | instance reserved | picked from the pool at start | `dispatched` |

For now only these defaults apply; the part groups are not specified further.

**Effect on the blocks:**

| Block | `pre-planned` group | `dispatched` group |
|---|---|---|
| 2 · Availability Check | concrete check (schedule, stock) | skipped (optional: aggregate check by type) |
| 3 · Entity Request | EntityRequest if missing | none, no negotiation |
| 4 · Offer and Commitment | booked / reserved | left open in the plan-PE |
| 5 · Execution | instance in the plan-PE | determined and assigned by the execution (resources: nearest free one, relocated if needed) |

The execution dispatches only **free residual capacity**, judged on the
current state: whatever a `pre-planned` PE holds or is waiting for is never
taken.

`dispatched` saves negotiation (fast profile), but moves the risk into the
execution: if nothing is free at start, the plan-PE waits up to `max_delay`,
then the execution reports `PeFailed` or a deviation.

---

## Blocks 1 and 2 — Process Organisation and Availability Check

### Level 2 — Steps

```mermaid
flowchart TD
    IN(["ProcessExecutionRequest / ResourceRequest"])
    CC{"1a · Capability Check<br/>can my resource do this?"}
    RG["1b · Resource Group<br/>which resources at the same time?"]
    PD["1c · Part Demand<br/>which input parts?"]
    RS{"2a · Resource Schedule<br/>all free in time window?"}
    PI{"2b · Part Inventory<br/>all in stock?"}
    J["both covered"]
    OK(["Block 4 · Offer and Commitment"])
    ER(["Block 3 · Entity Request<br/>branch parked"])
    RF1(["refuse: not capable"])
    RF2(["refuse: no slot"])

    IN --> CC
    CC -->|"no"| RF1
    CC -->|"yes"| RG
    CC -->|"yes"| PD
    RG --> RS
    PD --> PI
    RS -->|"yes"| J
    PI -->|"yes"| J
    J --> OK
    RS -->|"foreign resource needed"| ER
    RS -->|"no slot at all"| RF2
    PI -->|"missing parts"| ER
```

### Block 1 — Process Organisation

> "What do I need for this one process?"

| Element | Content |
|---|---|
| **Trigger** | ProcessExecutionRequest or ResourceRequest received from an OA |
| **Input** | process or resource type · `time_window` · time preference · price (ResourceRequest) · commitment · response mode |
| **Output** | resource group · part demand · or refuse |
| **Behaviour** | 1a. **Capability Check:** can my resource run this process / am I the requested type? · 1b. **Resource Group:** which resources are needed at the same time (station + worker + tool), `ResourceModelMatcher` · 1c. **Part Demand:** which input parts, `PartDemandDeriver` (empty for a ResourceRequest) |
| **State** | reads own capabilities · reads `StateModel` (resource models, process models) · writes `NegotiationProgress` |
| **Config** | max branches per request |
| **Decision** | choice between alternative resource models: Rule · ML |
| **Failure** | not capable or no resource model fits → refuse (`PeRefuseReason`) |

### Block 2 — Availability Check

> "Are the required entities available?"

| Element | Content |
|---|---|
| **Trigger** | resource group and part demand known (Block 1) |
| **Input** | resource group · part demand · `time_window` · time preference |
| **Output** | covered → Block 4 · missing → Block 3 (branch parked) · no slot → refuse |
| **Behaviour** | 2a. **Resource Schedule:** are all `pre-planned` resources of the group free in the time window? Own resources in the local schedule, foreign resources via Block 3 · 2b. **Part Inventory:** are the `pre-planned` parts in stock at the resources I manage? (`StockProvider`) · `dispatched` groups are skipped |
| **State** | reads local schedule · reads stocks |
| **Config** | slot handling per commitment (fix: firm slot · estimate: earliest slot in queue) · allocation mode per entity group |
| **Decision** | slot search per time preference: Rule (`asap`: earliest · `alap`: latest · `none`: any) · Preference |
| **Failure** | no slot in window → earliest feasible slot goes to Block 4 as counter-offer · no slot at all → refuse |

---

### As built — Blocks 1 + 2 (E-015 T-0101, validated 2026-10-31)

```mermaid
flowchart TD
    REQ(["ProcessExecutionRequest from the OrderAgent<br/>Process = print_p · main part = t-shirt S · time window<br/>(optional: time preference, commitment)"])

    subgraph B1["Block 1 · Process Organisation (precomputed once per ResourceAgent)"]
        CAP{"Can an own resource perform the process<br/>as main resource?<br/>(Resource Group of the Resource Model)"}
        DUR["Duration = Process Time Model estimate<br/>print_p at the printer: 60 s = 60 ticks"]
        DEM["Part demand from the Transformation Model<br/>t-shirt: main part · pre-planned<br/>ink: ingredient · allocation mode of standard parts"]
    end

    subgraph B2["Block 2 · Availability Check (configurable)"]
        CFG["Settings: request value, else ResourceAgentConfig<br/>time preference asap / alap / none<br/>commitment fix / estimate (unsupported -> fix)"]
        WIN{"Free window of the duration<br/>in the own Local Schedule?<br/>asap/none: earliest · alap: latest inside<br/>fix: inside the request · estimate: also after"}
        MP{"Main part (pre-planned)<br/>already at the own resource?"}
        ST{"Pre-planned other parts<br/>in stock at the resource?"}
        SKIP["Dispatched parts (e.g. ink by default):<br/>not checked, the Simulation Execution<br/>picks them at start"]
    end

    R1(["Refuse · reason NOT_CAPABLE"])
    R2(["Refuse · reason NO_SLOT"])
    SUP(["Branch deferred: supply needed<br/>(e.g. t-shirt S -> printer, ink -> printer)<br/>-> Block 3 Entity Request"])
    OK(["Block 4 · offer / accept with the checked window"])

    REQ --> CAP
    CAP -- "no" --> R1
    CAP -- "yes" --> DUR --> DEM --> CFG --> WIN
    WIN -- "no" --> R2
    WIN -- "yes" --> MP
    MP -- "no" --> SUP
    MP -- "yes" --> ST
    ST -- "no" --> SUP
    ST -- "yes" --> OK
    DEM -.-> SKIP
```

- Code: `services/process_organisation.py` (Block 1, `derive_process_capabilities`,
  `RefuseReason`), `services/availability_check.py` (Block 2,
  `check_availability`, `select_window`, `SupplyNeed`), `behaviours/resource.py`
  (`ResourceCFPResponder.eval_cfp_fn`).
- Configurations covered by tests: time preference asap / alap / none, request
  value overriding the agent default, commitment fix / estimate / unsupported
  estimate, allocation mode of standard parts pre-planned / dispatched.
- Not yet: sending the refusal (with reason) to the OrderAgent (T-0102);
  counter-offer handling at the OrderAgent; Work Calendar (empty stub in the
  StateModel); order-specific vs. standard parts are not distinguished in the
  StateModel (all non-main inputs count as standard parts).

## Block 3 — Entity Request

> "Who covers what I am missing?"

Sends an **EntityRequest** to an OA: a PartRequest list for missing parts, a
ResourceRequest for foreign resources. Each carries `time` / `time_window`,
time preference and price.

| Element | Content |
|---|---|
| **Trigger** | missing `pre-planned` parts or foreign resource (Block 2) |
| **Input** | open demand (`pre-planned` groups only) |
| **Output** | EntityRequest → OA (internal: call · external: message) · provisional selection of suppliers |
| **Behaviour** | 1. build requests · 2. find candidate OAs (`ContactProvider`) · 3. send · 4. evaluate answers · 5. select provisionally, reject the rest · 6. resume parked branch → Block 4 |
| **State** | `NegotiationProgress` · branch status (`AWAITING_SUPPLY`) |
| **Config** | response mode and commitment for own requests · max price · kit: all-or-nothing / partial · max recursion depth · resume mechanism (park / resume vs. blocking await) |
| **Decision** | offer evaluation (supply rating incl. price): Rule · ML |
| **Failure** | optional backflows: later supply → Block 2 (shift time window) · no supplier → Block 1 (try alternative) · otherwise refuse the original request, discard branch |

The selection is only **provisional**. It becomes binding in Block 4, once
the RA itself is awarded.

---

### As built — Block 3 Entity Request (E-015 T-0103, validated 2026-10-31)

```mermaid
sequenceDiagram
    autonumber
    participant OA as OrderAgent (Order O)
    participant RA as ResourceAgent (printer)

    OA->>RA: ProcessExecutionRequest print_p<br/>main part t-shirt S, window from tick 1
    Note over RA: Blocks 1 + 2: capable, window free,<br/>but t-shirt S is in the warehouse
    Note over RA: Block 3: branch parked (AWAITING_SUPPLY)<br/>request deferred
    RA->>OA: PartRequest (Entity Request)<br/>t-shirt S to the printer, needed from tick 1
    Note over OA: Block 4 · Entity Supply Fulfillment Evaluation
    OA-->>RA: offer: delivery by tick 1
    Note over RA: earliest fitting offer -> award
    RA->>OA: award (accept-proposal) of the PartRequest
    alt all sub-requests awarded (COVERED)
        Note over RA: branch resumed: window from the promised delivery
        RA-->>OA: offer print_p
        OA->>RA: award print_p
        Note over OA,RA: continue as Block 3b (execution -> Order DONE)
    else no award (NOT_COVERED)
        RA-->>OA: refuse print_p · reason NO_SUPPLY
        Note over OA: retry after retry_shift (T-0102)
    end
```

- Code: `behaviours/resource.py` (`ResourceCFPResponder._request_supply`,
  `_resume_branch`, `ResourceInitiateCFP` with direct addressing),
  `agent_context/resource.py` (`BranchState`, `SupplyBranch`).
- The PartRequest is a child negotiation of the parked request (`parent_id`);
  per_order mode addresses the requester (the order's OA) directly.

### As built — transport chain of a transporting ResourceAgent (E-015 T-0105, validated 2026-10-31)

```mermaid
flowchart LR
    REQ(["ProcessExecutionRequest transport_p<br/>t-shirt S · origin warehouse · destination printer"])

    subgraph CHAIN["Transport chain (from the transition models, not from process names)"]
        direction LR
        P1["1 · pick up at the origin<br/>resource assignment transition<br/>warehouse -> AGV<br/>pick_up_at_warehouse_p · 10 s<br/>(optional)"]
        P2["2 · transport<br/>transport transition<br/>warehouse -> printer<br/>transport_p · 30 s<br/>(required)"]
        P3["3 · drop off at the destination<br/>resource assignment transition<br/>AGV -> printer<br/>drop_off_at_printer_p · 10 s<br/>(optional)"]
        P1 --> P2 --> P3
    end

    WIN{"One free window for the<br/>whole chain (50 ticks)<br/>in the AGV's Local Schedule?"}
    OK(["Offer: one time window 1-50<br/>chain kept for the execution (T-0107)"])
    NO(["Refuse · NO_SLOT<br/>(even if the transport alone would fit)"])
    NC(["Refuse · NOT_CAPABLE<br/>(transport does not connect origin and destination)"])

    REQ --> CHAIN --> WIN
    WIN -- "yes" --> OK
    WIN -- "no" --> NO
    REQ -.-> NC
```

- Code: `utils/transport_chain.py` (`derive_transport_chain`, `TransportChain`),
  `behaviours/resource.py` (`ResourceCFPResponder._capability_for`),
  `ResourceAgent.transport_chains`.

### Concept — carrier (ADR 0022, E-017; built 2026-11-01, awaiting validation)

As built: provisional binding at evaluation (refusal `carrier_bound` for other orders), chain steps filtered by the part's entity type, carrier process = [move] + process, transporter of a passive carrier per allocation mode (`dispatched` → simulation execution); tests `test_transport_chain.py`, `test_process_on_carrier.py`, `test_carrier_end_to_end.py`.

A **carrier** holds the main part across several processes and is a support
resource of the processes running on it: active (AGV, moves itself) or passive
(box, tray, pallet, workpiece carrier; moved by a transporter). The carrier
pool's RA binds one carrier per order; station RAs plan their processes with
the carrier. Example: t_shirt Main Part AGV.

```mermaid
flowchart TD
    REQ(["Transport request · main part P · origin · destination<br/>carrier_id (bound) or none · keep_on_carrier"])
    PICK{"carrier_id given?"}
    FREE["pick a free carrier of the pool<br/>book it for the order (carrier binding)"]
    BOUND["use the bound carrier<br/>(inside its binding booking)"]

    subgraph CHAIN["Chain for the carrier (from the transition models)"]
        direction LR
        A1["access<br/>empty move to the origin<br/>(if not there)"]
        A2["loading<br/>origin -> carrier<br/>(if P not on it)"]
        A3["move<br/>active: the carrier moves itself<br/>passive: transport request for the carrier<br/>to the transporter's RA"]
        A4["unloading<br/>carrier -> destination<br/>(only without keep_on_carrier)"]
        A1 --> A2 --> A3 --> A4
    end

    OFFER(["Offer: one time window + carrier_id"])
    REQ --> PICK
    PICK -- "no" --> FREE --> CHAIN
    PICK -- "yes" --> BOUND --> CHAIN
    CHAIN --> OFFER

    subgraph STATION["Station RA: process on a carrier (e.g. printing)"]
        direction LR
        S1["process has a SUPPORT node<br/>of a carrier type"] --> S2["EntityRequest for P<br/>keep_on_carrier"]
        S2 --> S3["supply offer incl. carrier_id<br/>P on the carrier at my resource at t"]
        S3 --> S4["plan-PE: station + carrier<br/>(further resource, pre-planned)"]
    end
    OFFER -.-> STATION
```

- A process whose main resource is the carrier (t_shirt: `main part
  unloading`) is planned by the pool's RA on the bound carrier; its finish ends
  the binding.
- Simulation execution: the part gate checks P *on the carrier*; a passive
  carrier in transport moves with the transporter, P stays in it.

## Block 4 — Offer and Commitment

> "What do I promise, and to whom do I pass the commitment on?"

### Level 2 — Steps

```mermaid
flowchart TD
    C["Compose branch<br/>slot + resources + parts"]
    P["Rank branches<br/>PrioritizationStrategy"]
    K{"Requested commitment<br/>possible?"}
    CO["Send counter-offer<br/>later slot or estimate"]
    M{"Response mode?"}
    O["Send offer<br/>fix slot or estimate (+ price)"]
    W{"Awarded?"}
    A["Send accept"]
    CM["Commit<br/>book slot, create plan-PE"]
    CF["Confirm sub-requests<br/>downward"]
    GC["Discard branch"]
    CX["Cancel sub-requests<br/>downward"]

    C --> P --> K
    K -->|"no"| CO --> W
    K -->|"yes"| M
    M -->|"proposal"| O --> W
    W -->|"yes"| CM
    W -->|"no / timeout"| GC --> CX
    M -->|"confirmation"| A --> CM
    M -->|"none"| CM
    CM --> CF
```

| Element | Content |
|---|---|
| **Trigger** | availability covered (Block 2 or Block 3) · award / reject received |
| **Input** | covered branch(es) |
| **Output** | **upward:** offer / counter-offer / accept / refuse to the OA (none in mode `none`) · **downward:** confirm / cancel own sub-requests · on commit: plan-PE with concrete instances for `pre-planned` groups, `dispatched` groups left open |
| **Behaviour** | 1. compose branch · 2. rank · 3. check commitment · 4. answer per response mode · 5. commit and confirm downward, or discard and cancel downward |
| **State** | writes local schedule (booking) · `NegotiationProgress` · branch tree |
| **Config** | proposals per request (1 vs. N) · reservation policy · binding scope |
| **Decision** | branch ranking, offer and price: Rule (FIFO, SPT, EDD) · Preference · ML (expected completion time) |
| **Failure** | commitment not possible → counter-offer, the OA decides (in mode `none`: refuse) · reject or timeout → discard branch, cancel all sub-requests (a retry is up to the OA) |

---

### As built — Block 4 award, reject, cancel (E-015 T-0106, validated 2026-10-31)

```mermaid
sequenceDiagram
    autonumber
    participant OA as OrderAgent (Order O)
    participant RA as ResourceAgent (printer 2)
    participant OA2 as OrderAgent (part supplier)
    participant AGV as ResourceAgent (AGV)

    Note over RA: offered print_p (window reserved)<br/>and already awarded the PartRequest for t-shirt S
    alt OrderAgent chooses another printer
        OA->>RA: reject-proposal print_p
        Note over RA: handle_rejected:<br/>release reservation (CANCELLED)<br/>forget parked branch, chain, window
        RA->>OA2: cancel PartRequest t-shirt S
        Note over OA2: handle_cancelled:<br/>support process CANCELLED
        OA2->>AGV: cancel transport
        Note over AGV: handle_cancelled: free the chain's window
    else OrderAgent withdraws an award
        OA->>RA: cancel print_p
        Note over RA: handle_cancelled: free the booking,<br/>cancel sub-requests downward (as above)
    else award
        OA->>RA: accept-proposal print_p
        Note over RA: booking binding (PENDING)<br/>sub-requests already awarded (binding)
    end
    Note over RA: independently: reservations without award<br/>expire after reservation_hold_time (release_expired)
```

- Code: `behaviours/participant.py` (`handle_rejected`, `handle_cancelled`),
  `states/participant.ProcessProposalDecisions`, `behaviours/resource.py`
  (`ResourceProposalReaction._discard`), `behaviours/order.py`
  (`OrderProposalReaction._cancel_supply`), message `Cancellation` (`cancel`).
- Confirmation mode: sub-requests are binding when awarded; only cancellations
  propagate downward later.

## Block 5 — Execution

| Element | Content |
|---|---|
| **Trigger** | start of a committed plan-PE reached |
| **Input** | plan-PE |
| **Output** | plan-PE to the environment · actual-PE to the OA |
| **Behaviour** | 1. forward plan-PE (the execution determines and assigns `dispatched` entities at start) · 2. monitor execution · 3. report actual-PE |
| **State** | writes local schedule (actual times) |
| **Config** | exclusive binding scope (only AGV / all resources) |
| **Decision** | — |
| **Failure** | deviation (delay, breakdown) → report actual-PE with deviation, optional re-commit in Block 4 · slipping estimate → open point |


### As built — Block 5 execution (E-015 T-0107, awaiting validation)

```mermaid
flowchart TD
    A[OA accepts the offer<br/>accept-proposal] --> B[RA: commit the booking<br/>RESERVED → PENDING]
    B --> C{Transport chain?}
    C -- no --> D[one plan-PE<br/>e.g. print_p at the printer]
    C -- yes --> E[one plan-PE per chain step<br/>pick up: warehouse → AGV<br/>transport: warehouse → printer, the AGV moves, the part rides on it<br/>drop off: AGV → printer]
    D --> F[ChangeHandlerSimulationV2.submit<br/>plan-PE into StateModel + Simulation Execution<br/>dispatched parts such as ink stay open]
    E --> F
    F --> G((Simulation Execution<br/>gates: predecessor, resource, part, pool, storage))
    G -- on_started first step --> H[booking EXECUTING<br/>ExecutionResult STARTED → OA]
    G -- on_finished last step --> I[booking DONE<br/>actual-PE in the StateModel<br/>ExecutionResult FINISHED → OA]
    G -- on_failed with BlockingReason --> J[cancel the other chain steps<br/>booking failed<br/>ExecutionResult FAILED + reason → OA]
    K[OA withdraws the award<br/>cancel] --> L[cancel the plan-PEs not yet started<br/>free the booking]
```

- Origin and destination of each step follow its transition model.
- Without `ChangeHandlerSimulationV2` (agent-only runs) DISPATCH still finishes
  bookings after their planned duration.
- Deviation feedback (delay beyond tolerance before a failure) is not built yet.

---

## Open points

- **Commitment downgrade:** resolved as counter-offer, the OA decides. Open: the OA's policy for accepting counter-offers.
- **Hold time of provisional selections:** how long a supplier keeps capacity for a provisional selection (`reservation_until`).
- **Slipping estimate:** who notifies whom when an estimate is no longer met?
- **Feedback channel:** how actual-PEs travel from the environment to the RA.