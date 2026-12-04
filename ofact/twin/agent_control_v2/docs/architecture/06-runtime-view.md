---
status: as-is
verified: 2026-11-01
---

<!-- This file was developed with AI assistance. -->

# 6. Runtime view

## 6.1 Order Agent — planning cycle

```python
while True:
    wait_for(new_order or next_planning_trigger)
    target = determine_next_required_part_destination_time()

    if part_available_in_known_buffer(target):
        plan_and_reserve_delivery(target)  # via resource agents
    elif derivable_from_product_features(target):
        vaps = derive_value_added_processes(target)
        chart = generate_assembly_priority_chart(vaps)
        while chart.has_unfinished():
            plan_and_coordinate_next_step(chart)  # via resource agents
    else:
        report_order_as_unfulfillable(target)
```

Only **one step is planned ahead** deliberately → room for re-planning and
real-time feedback. `⚠️ _open_` only push planning implemented; pull planning
(upstream exploration) is out of scope.

## 6.2 Resource Agent — execution cycle

```python
while True:
    wait_for(new_execution_request)

    if feasible_in_schedule(request):
        deps = check_material_and_resource_dependencies(request)
        if deps.require_external_support():
            resolve_dependencies(deps)  # via order agents
        if validate_feasibility(request, deps):
            send_proposal(request)

    if acceptance_received():
        reserve_schedule_slots()
        report_plan_pe()
        monitor_execution()
        report_actual_pe()
        inform_sub_dependencies_on_acceptance()
```

## 6.3 Recursive negotiation (core scenario)

![CFP Chain](../assets/CFP-Chain.png)

The recursive interaction flow alternates between _PE Requests_ and _Supply
Requests_ for supporting materials or dependencies. Order agents act as
initiators for PE Requests, issuing CFPs to resource agents for specific
operations. Resource agents evaluate feasibility and, if additional support is
needed, issue nested Supply Requests to order agents and wait for their
responses before proceeding.

| Step | Actor | Action |
|------|-------|--------|
| 1 | `FactoryAgent` | Supply-CFP: `(part_id, deadline, shipping_location)` for `Citybike_WD25f` |
| 2 | `OrderAgent` | Checks availability; otherwise derives VAPs + priority chart |
| 3 | `OrderAgent` | PE-CFPs to suitable resource agents (filtered via DF) |
| 4 | `Resource_Agent` | Feasibility check; if needed a **nested supply-CFP** downwards |
| 5 | — | Recursion creates a **speculative planning tree**; proposal only for a fully satisfiable branch |
| 6 | Initiator | Accept propagates **top-down** → all sub-proposals of the branch become plan-PEs |

**CFP metadata:** order context, CFP-branch information (groups related
sub-requests, prevents over-reservation for exclusive alternatives), response
deadline, desired execution window.

**Negotiation freedoms of the agents:** reject immediately · accept early on a
good match · strategically delay the answer (wait for better offers).

The recursive resolution yields a **speculative planning tree** in which each
branch represents a consistent plan that could be executed if accepted.
Proposals are only issued if all sub-requirements in that branch can be
satisfied. Final acceptance decisions travel **top-down**: once an upstream
request is accepted, all dependent sub-proposals in that branch are confirmed
and instantiated as plan-PEs. This ensures consistency across the entire
execution chain while preserving decentralised control.

Multiple alternative branches may be evaluated concurrently when the assembly
priority graph offers alternatives, allowing **competitive resolution** and
fallback planning without tight coupling. CFP-branch metadata groups related
sub-requests (e.g. multiple transports for the same part) and lets resource
agents recognise exclusive alternatives, preventing over-reservation. Only one
branch is eventually accepted.

All CFPs include a **response deadline** (bounded responsiveness, fairness
across competing agents, avoidance of starvation in multi-agent environments)
and a **desired execution window** (temporal coordination). This design grants
agents operational flexibility while keeping each agent's interaction loop
simple and deterministic. What would require complex reasoning in a centralised
solver emerges from repeated application of simple local rules, allowing the
system to scale without increasing individual agent complexity.

### CFP interaction example: "handlebar assembly"

```mermaid
sequenceDiagram
    participant OA  as Order Agent (OA)
    participant LS  as LookUp Service
    participant ASA as Assembly Station Agent (ASA)
    participant WHA as Warehouse Agent (WHA)
    participant AGV as AGV A1..A4

    OA  ->> LS  : ProcessRequest("Handlebar assembly")
    LS  -->> OA : [ASA]

    OA  ->> ASA : CFP ProcessRequest("Handlebar assembly")

    ASA ->> LS  : MaterialRequest("Handlebar")
    LS  -->> ASA: [WHA]
    ASA ->> LS  : ProcessRequest("Main transport")
    LS  -->> ASA: [WHA, ...]

    ASA ->> WHA : CFP MaterialRequest("Handlebar")

    WHA ->> LS  : ProcessRequest("Part transport")
    LS  -->> WHA: [AGV_A1, AGV_A2, AGV_A3, AGV_A4]

    WHA ->> AGV : CFP Part transport
    AGV -->> WHA: Proposals

    WHA ->> WHA : Select best proposal
    WHA -->> ASA: Proposal (Material + Transport)

    ASA ->> ASA : Evaluate proposals
    ASA -->> OA : Proposal (ProcessExecution)

    OA  ->> ASA : Accept
    ASA ->> WHA : Accept
    WHA ->> AGV : Accept (best) / Cancel (others)
```

## 6.4 Behaviour state machines

### OrderRelease (v2 — `OrderPoolAgent`)

The v1 monolithic `OrderRelease` cyclic behaviour is split into two FSM
behaviours that reuse the v2 negotiation infrastructure (ADR 0008). An
env-interface shim feeds new Orders into `OrderPoolContext.order_queue`; the
one-shot CFP-dispatch FSM pops the next Order and sends a CFP; the cyclic
proposal-evaluation FSM collects and rates `OrderAgent` proposals.

#### `OrderReleaseSendCFP` — one-shot FSM

```mermaid
flowchart TD
    S([Start]) --> STORE[Pop next Order<br/>from OrderPoolContext.order_queue]
    STORE -->|Queue empty| FINAL([Final])
    STORE -->|Order available| LU[LookUp<br/>OrderFulfillment provider<br/>via DF]
    LU -->|0 Candidates| FINAL
    LU -->|">0 Candidates"| SEND[Send CFP<br/>to OrderAgents]
    SEND --> FINAL
```

#### `OrderReleaseEvaluateProposals` — cyclic FSM

```mermaid
flowchart TD
    IDLE([Idle]) --> LISTEN[Listen for proposals<br/>until deadline]
    LISTEN --> COLLECT[Collect proposals]
    COLLECT --> EVALUATE[Evaluate proposals<br/>via release strategy]
    EVALUATE -->|No feasible proposal| REJ[Send rejects<br/>+ re-queue Order]
    EVALUATE -->|Feasible| ACC[Accept best<br/>Cancel others]
    REJ --> IDLE
    ACC --> IDLE
```

The two FSMs coordinate exclusively through `OrderPoolContext`: the one-shot
FSM pops an Order atomically before dispatch (no double-release); the cyclic
FSM only evaluates proposals for dispatched Orders.

### ProcessExecution

```mermaid
flowchart TD
    S([Start]) --> Exec[Execute process]
    Exec -->|Successful| Notify[Report result<br/>to OA + Digital Twin]
    Exec -->|failed| NotifyFail[Report failure<br/>to OA + Digital Twin]
    Notify    --> Done([Done])
    NotifyFail --> Done
```

> Open question: how exactly do execution results get back to the Order Agent
> and the Digital Twin?

### OrderManagement

```mermaid
flowchart TD
    S([Start]) --> W[Wait for<br/>new order]

    W -->|New order| MS{MainSupport<br/>present?}

    MS -->|No| LU1[LookUp<br/>MainTransport provider]
    LU1 -->|0 candidates| W
    LU1 -->|">0 candidates"| CFP1[CFP MainTransport]
    CFP1 -->|0 Proposals| W
    CFP1 -->|">0 Proposals"| E1[Evaluate proposals]
    E1  -->|No usable offer| W
    E1  -->|Offer chosen| MS

    MS -->|Yes| LU2[LookUp<br/>VAP provider]
    LU2 -->|0 candidates| W
    LU2 -->|">0 candidates"| CFP2[CFP VAP]
    CFP2 -->|0 Proposals| W
    CFP2 -->|">0 Proposals"| E2[Evaluate proposals]
    E2  -->|No usable offer| W
    E2  -->|0 feasible VAP candidates| W
    E2  -->|">0 feasible VAP candidates"| T{Transport<br/>needed?}

    T -->|No transport needed| Book[Reserve resource /<br/>plan assembly]
    T -->|Transport needed| LU3[LookUp<br/>Transport provider]
    LU3 -->|0 candidates| W
    LU3 -->|">0 candidates"| CFP3[CFP Transport]
    CFP3 -->|0 Proposals| W
    CFP3 -->|">0 Proposals"| E3[Evaluate proposals]
    E3  -->|Transport not possible| W
    E3  -->|Transport possible| Book

    Book --> Done([Commission execution])
```

### ProcessPlanning

```mermaid
flowchart TD
    S([Start]) --> Leased{Leased Service<br/>exists?}
    Leased -->|Yes| Done([Planning complete])
    Leased -->|No| NoReq{Requirements<br/>present?}
    NoReq -->|No requirements| Done

    NoReq -->|Requirements present| LU[LookUp<br/>Requirement provider]

    LU -->|0 REQ candidates| R1{Max retry<br/>reached?}
    R1 -->|No - retry| LU
    R1 -->|Yes| EM1([GOTO 90:<br/>MAX_RETRY])

    LU -->|">0 candidates"| CFP[Send CFP]
    CFP -->|CFP irrelevant - ignore| CFP
    CFP -->|0 Proposals received| R2{Max retry<br/>reached?}
    R2 -->|No - retry| LU
    R2 -->|Yes| EM2([GOTO 90:<br/>MAX_RETRY])

    CFP -->|">0 Proposals"| Eval[Evaluate proposals]
    Eval -->|No feasible combination| ENF([GOTO 90:<br/>No feasible combination])
    Eval -->|Feasible combination| Accept[Accept / Cancel send]

    Accept -->|Solution canceled| ESC([GOTO 90:<br/>Solution canceled])
    Accept -->|Confirmed| Done
```

> Note on the transport detail from slide 9 of the thesis: the detail path
> described there
> (`NO_MAIN_TRANSPORT → NO_MAIN_TRANSPORT_POSSIBLE → NO_INTEREST →
> NO_MATERIAL_PROVIDER → … → NO_SUPPLYTRANSPORT_POSSIBLE`) is a refinement of
> the diagram above, specific to the SubOrderAgent/WHA context, and can be
> modelled separately if needed.

## 6.5 Time progress (Time Management Service)

```text
1. All agents with wake_time == current_tick are released
2. Accept incoming wait-requests (optionally with a trigger list)
3. Were peers triggered for the current tick? → wake immediately, back to (2)
4. Otherwise: jump to the smallest registered future tick → back to (1)
```

| Wake-up type | Meaning for the agent |
|--------------|-----------------------|
| **Scheduled** | Own deadline reached (e.g. an unanswered CFP must be decided) |
| **Triggered** | Message received / upstream coordination in the same tick |

**Start sequence:** all agents place a wait-request in advance from the idle
state (recommended `tick = 1`) → `POST /start` releases all of them
simultaneously ("starting line"). Passive waits do not block tick progress; if
_all_ agents are passive, the simulation ends (tick `-1`).

In simulation the in-process `SimulationClock` plays this role (ADR 0019): it
advances when every registered agent waits, jumps to the next wake tick or
engine event, and wakes an agent immediately when a message arrives.

## 6.6 Behaviour lifecycle

| Method | Purpose |
|--------|---------|
| `add_tick_request()` | Collects TickRequests from any state; records earliest self-wake + trigger set |
| `restart_tick_request_collection()` | On reaching Idle: consolidates, resets, returns **one** TickRequest |

Every behaviour must emit a TickRequest in every cycle — even if it did
nothing.

## 6.7 As built — one order in simulation (E-013 … E-017)

```mermaid
sequenceDiagram
    autonumber
    participant OPA as OrderPoolAgent
    participant OA as OrderAgent
    participant RA as ResourceAgent (station)
    participant CP as ResourceAgent (carrier)
    participant CH as ChangeHandlerSimulationV2
    participant SE as Simulation Execution
    OPA->>OA: release (EntityRequest) — OA created per order
    Note over OA: Block 2 Priority Chart · Block 3a main part selection
    OA->>RA: ProcessExecutionRequest (VAP, window, main part, carrier)
    RA->>OA: EntityRequest (main part to the station, keep on carrier)
    OA->>CP: transport request (carrier binding on first need)
    CP-->>OA: offer (window, carrier)
    OA-->>RA: supply offer (delivery, carrier)
    RA-->>OA: offer → award
    RA->>CH: plan-PE(s) · CP->>CH: plan-PE(s) of the chain
    CH->>SE: execute_process_execution
    SE-->>RA: started / finished / failed (BlockingReason)
    RA-->>OA: ExecutionResult STARTED / FINISHED / FAILED
    Note over OA: STARTED anchors the next request · FAILED → retry budget
    OA-->>OPA: CompletionReport DONE / FAILED (+ reason)
```

Details per agent: `docs/concepts/order_agent.md`, `resource_agent.md`
("As built" sections); engine: `ofact/env/simulation/v2/README.md`.

