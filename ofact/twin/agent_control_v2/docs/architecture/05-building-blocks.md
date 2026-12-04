---
status: as-is
verified: 2026-11-01
---

<!-- This file was developed with AI assistance. -->

# 5. Building block view

## 5.1 Level 1 — Whitebox overall system

| Block | Responsibility |
|-------|----------------|
| **Agent Control V2** | Agents, behaviours, FSM states, context objects — the solution core |
| **Service Provider (REST)** | Directory Facilitator: register/search capabilities |
| **Time Management (REST)** | Tick progress, wake-up coordination |
| **Custom Logger** | Dual-channel logging (console + rotating files), call-path resolution |

## 5.2 Level 2 — Whitebox "Agent Control V2"

Order agents and resource agents are the two main actor types. Both build on
the same infrastructure and operate on the shared digital twin, but their
responsibilities and planning strategies differ fundamentally:

> An order agent asks: _"How can I get part P to location L by time T?"_
> A resource agent asks: _"Which task should I schedule on resource R at time T?"_

**Order agents** orchestrate end-to-end fulfilment of a single production order.
They are cognitive agents (no physical shop-floor counterpart) that decompose
product requirements into executable steps and coordinate their fulfilment
across multiple resources.

**Resource agents** represent functional units on the shop floor (assembly
stations, AGVs, warehouses). They autonomously maintain and optimise the local
schedule of their resource, including dependency resolution and execution
monitoring.

Vertical layering (control flow on top, domain logic injected below):

| Layer | Module(s) | Content |
|-------|-----------|---------|
| **States (generic)** | `states/basic.py` | `LinearState`, `BranchingState` — protocol- and domain-neutral |
| **States (semantic)** | `common_states.py`, `participant_states.py`, `initiator_states.py` | `Idle`, `EvaluateCFP`, `SendProposal`, … domain logic via callbacks |
| **Behaviours (generic)** | `behaviours/basic.py` | `DigitalTwinFSMBehaviour`: setup, teardown, time synchronisation |
| **Behaviours (roles)** | `participant_behaviours.py`, `initiator_behaviours.py` | two behaviours per role → concurrency of multiple negotiations |
| **Behaviours (domain)** | `order_behaviours.py`, `resource_behaviours.py` | e.g. `OrderCFPResponder`, `ResourceCFPResponder` |
| **Agents** | `agents/` | `DigitalTwinAgent` → `Order_Agent` / `Resource_Agent` → concrete agents |

### Role split of behaviours

| Role | Behaviour 1 | Behaviour 2 |
|------|-------------|-------------|
| Participant | Receive + evaluate CFP | Process Accept/Reject |
| Initiator | Send CFP | Collect + evaluate proposals |

The split into two behaviours per role enables **concurrency**: an agent can
handle multiple negotiations at different stages simultaneously — e.g. evaluate
one CFP while waiting for proposals on another. Each behaviour is a
self-contained FSM that operates independently within the same agent.

The domain behaviours specialise these abstract negotiation behaviours:

- `OrderCFPResponder` handles upstream supply requests, possibly triggering
  recursive **downstream PE-CFPs** to resolve process-execution dependencies
  before replying.
- `ResourceCFPResponder` handles upstream PE-requests, possibly triggering
  recursive **downstream Supply-CFPs** to resolve entity dependencies before
  replying.

![FSM Architecture](../assets/FSMArchitecture.png)

### Concrete agents

| Agent | Base | Responsibility |
|-------|------|----------------|
| `OrderAgent` | `Order_Agent` | End-to-end fulfilment of an order |
| `FactoryAgent` | `Order_Agent` | Factory level, e.g. delivery of the end product |
| `AssemblyAgent` | `Resource_Agent` | Assembly station |
| `TransportAgent` | `Resource_Agent` | AGV (capacity: 1 part) |
| `WarehouseAgent` | `Resource_Agent` | Warehouse / supermarket, storage in and out |
| `OrderPoolAgent` | `DigitalTwinAgent` | Order-release pipeline: intake, sequencing, capacity control, CFP dispatch to `OrderAgent`s (see ADR 0008) |

The `OrderPoolAgent` (OPA) is the release-pipeline coordinator. Unlike the
concrete agents above, it does not fulfil a single order; it sequences the
order pool, applies capacity control, and dispatches OrderFulfillment CFPs to
`OrderAgent`s. Its `setup()` wires three behaviours: a one-shot CFP-dispatch
FSM, a cyclic proposal-evaluation FSM, and an env-interface shim. Per-agent
state (order queue, strategy instances, ConWIP targets) lives in
`OrderPoolContext` (`utils/agent_context.py`), not on the behaviours.

## 5.3 Level 3 — Selected black boxes

### `DigitalTwinAgent` (base class)

| Aspect | Description |
|--------|-------------|
| Purpose | Common abstract base for all agents; consolidates infrastructure-level concerns |
| Provides | `change_handler` (digital twin access), `time_provider` (time abstraction), `agent_context` (structured data storage), `contact_provider` (agent discovery) |
| Effect | Specialised agents focus on domain logic without replicating common functionality |

![Agent Generalisation](../assets/generalisation.png)

### `ContactProvider` (embedded in the agent)

| Aspect | Description |
|--------|-------------|
| Purpose | Discovery abstraction, decouples agent logic from the DF backend |
| Essential ops | `setup()`, `update_capabilities()`, `find_candidates(capability_name, filters)` |
| Extensibility | Adapter pattern → federated/replicated registries possible |

### `TimeProvider`

| Aspect | Description |
|--------|-------------|
| Purpose | Aggregates all wake-up wishes of the behaviours → **one** request per agent and tick |
| Internal API | `await_tick(...)` |
| Special case | Response tick `-1` = global fixpoint reached, simulation ends |
| Implementations | `RESTTickProvider` (external tick service), `InProcessTimeProvider` on the `SimulationClock` (simulation default, ADR 0019) |

### `NegotiationProgress` (part of the `agent_context`)

| Aspect | Description |
|--------|-------------|
| Purpose | Encapsulates all negotiation data for both roles (initiator/participant) |
| Structure | Append-only store, negotiation identified by a unique ID |
| Invariants | Only initiators accept proposals; only participants accept CFPs |
| Effect | Behaviours stay stateless and lightweight |

`⚠️ _open_`: `OrderProgress`, `LocalSchedule` — therefore currently only
stateless decision logic.

### As built — MVP building blocks (E-012 … E-017)

| Block | Module | Responsibility |
|-------|--------|----------------|
| Simulation clock | `utils/simulation_clock.py` | Only time master in simulation; advances when all agents wait; engine as event source (ADR 0019) |
| Work Order Resolution | `services/work_order_resolver.py` | OA Block 2: Priority Chart from the order's features |
| Process organisation / availability | `services/process_organisation.py`, `services/availability_check.py` | RA Blocks 1 + 2: capabilities, durations, part demand, carrier type; window by time preference / commitment / allocation mode |
| Stock provider | `services/stock_provider.py` | OA Block 4 + main part selection: parts, locations, transport processes, part reservation |
| Transport chain | `utils/transport_chain.py` | access → pick up → transport → drop off from the transition models |
| Execution planning | `services/execution_planning.py` | RA Block 5: plan-PEs per booking / chain step |
| Scenario configuration | `config/scenario_config.py`, `simulate.py` (`ScenarioSimulation`) | Scenario YAML, validation, in-process starter without v1 (ADR 0021) |
| Change handler v2 | `ofact/twin/change_handler/change_handler_v2.py` | Submits plan-PEs, stores actual-PEs, routes the execution feedback |
| Simulation Execution v2 | `ofact/env/simulation/v2/` | Ledgers, gates, claim, event heap, policy, completion (ADR 0020, 0022) |

## 5.4 Agent architecture diagrams

### Agent architecture V1

```mermaid
graph TD
    OPA["OrderPool Agent (OPA)<br/>Organises OrderRelease<br/>Commissions OA with OrderFulfillment"]
    OA["Order Agent (OA)<br/>Order processing via VAPs + priority graph<br/>Commissions ASA · Resource leasing"]
    ASA["Assembly Station Agent (ASA)<br/>Planning &amp; execution of VAPs<br/>Part &amp; resource requirements · Resource leasing"]
    WHA["Warehouse Agent (WHA)<br/>Material provision at time &amp; location<br/>Commissions transport agents"]
    TA["Transport Agent (TA)<br/>Part delivery<br/>from buffer stations to consumption points"]

    OPA -->|"CFP / Proposal / Accept|Cancel<br/>[ServiceType: OrderFulfillment]"| OA
    OA  -->|"CFP / Proposal / Accept|Cancel<br/>[ServiceType: ProcessExecution]"| ASA
    ASA -->|"CFP / Proposal / Accept|Cancel<br/>[ServiceType: PartProvision]"| WHA
    WHA -->|"CFP / Proposal / Accept|Cancel<br/>[ServiceType: PartDelivery]"| TA
```

### Agent architecture V2 — with SubOrderAgent

```mermaid
graph TD
    OPA["OrderPool Agent (OPA)"]
    OA["Order Agent (OA)"]
    ASA["Assembly Station Agent (ASA)"]
    SOA["SubOrder Agent (SOA)<br/>Plans entity supply<br/>(WHA outsourcing + TA transport)"]
    WHA["Warehouse Agent (WHA)<br/>Provision at time"]
    TA["Transport Agent (TA)"]

    OPA -->|"CFP/Proposal/Accept<br/>[OrderFulfillment]"| OA
    OA  -->|"CFP/Proposal/Accept<br/>[ProcessExecution]"| ASA
    ASA -->|"CFP/Proposal/Accept<br/>[EntityDelivery]"| SOA
    SOA -->|"CFP/Proposal/Accept<br/>[EntityProvision]"| WHA
    SOA -->|"CFP/Proposal/Accept<br/>[EntityDelivery]"| TA
```

## 5.5 Data model

### ServiceRequest hierarchy

```mermaid
classDiagram
    class ServiceType {
        <<enumeration>>
        PartProvision
        PartDelivery
        ProcessExecution
        OrderFulfillment
        Resource
    }

    class ServiceRequest {
        +service_type : ServiceType
        +time_window : Tuple~int, int~
        +bound_resources : List
        +cost : int
    }

    class EntityRequest {
        +type : EntityType
    }

    class MaterialRequest {
        +cont : int
    }

    class ResourceRequest {
    }

    class ProcessRequest {
        +process_type : Process
    }

    class OrderFulfillmentRequest {
    }

    ServiceRequest      <|-- EntityRequest
    ServiceRequest      <|-- ProcessRequest
    ServiceRequest      <|-- OrderFulfillmentRequest
    EntityRequest       <|-- MaterialRequest
    EntityRequest       <|-- ResourceRequest
```

### WorkOrder

```mermaid
classDiagram
    class WorkOrder {
        <<DT model>>
        dynamically generated
        not persisted
    }

    class WorkOrderCurrentProgress {
        +preconditions
        +main_entity
        +support_resource
        +resource_binding
        +end_time_previous_process
        +getProcessProgress()
        +getStatus()
    }

    WorkOrder <|-- WorkOrderCurrentProgress : extends
```
