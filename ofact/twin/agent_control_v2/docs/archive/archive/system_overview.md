<!-- This file was developed with AI assistance. -->

# System Overview — `agent_control_v2`

This file consolidates the v2 system overview into two views:

- the **FSM and layer-split architecture** — how the code is layered
  (states → behaviours → agents) over shared infrastructure; and
- the **Level-1 agent architecture** — the push-based system with three
  concurrent Contract-Net (CNET) loops (L1/L2/L3) and persistent
  `OrderAgent`s.

The per-agent building-block and detail levels live in the concept docs
(`order-agent-v2-push-concept.md`, `resource-agent-v2-push-concept.md`).

## FSM and layer-split architecture

All FSM behaviours in the proposed architecture build upon a common infrastructure and are organized across multiple abstraction layers to ensure reusability, clarity, and adaptability. The system exhibits clear vertical separation of concerns: from reusable state primitives to role-specific behaviours and finally agent-level specialization. The architecture is visualized in Figure \ref{fig:fsmArch} and detailed in the following paragraphs.

```mermaid
flowchart TB
    subgraph STATES["📁 ./states"]
        direction LR
        S_BASIC["basic.py<br/>• LinearState<br/>• BranchingState"]
        S_COMMON["common_states.py<br/>• Idle<br/>• ListenAndStore"]
        S_PART["participant_states.py<br/>• EvaluateCFP<br/>• SendProposal"]
        S_INIT["initiator_states.py<br/>• SendCFP<br/>• EvaluateProposals"]
    end

    subgraph BEHAV["📁 ./behaviours"]
        direction LR
        B_BASIC["basic.py<br/>• DigitalTwinFSM<br/>• OneShotDigitalTwinFSM"]
        B_PART["participant_behaviours.py<br/>• CFPResponseBehaviour<br/>• ProposalResponseBehaviour"]
        B_INIT["initiator_behaviours.py<br/>• SendCFPBehaviour<br/>• EvaluateProposalsBehaviour"]
        B_ORDER["order_behaviours.py<br/>Participant and initiator behaviours<br/>implementing order-agent specific functionality"]
        B_RES["resource_behaviours.py<br/>Participant and initiator behaviours<br/>implementing resource-agent specific functionality"]
    end

    subgraph AGENTS["📁 ./agents"]
        direction LR
        A_BASIC["basic.py<br/>• DigitalTwinAgent"]
        A_ORDER["order_agent.py<br/>Specialized infrastructure<br/>for order handling"]
        A_RES["resource_agent.py<br/>Specialized infrastructure<br/>for resource handling"]
        A_ORDER_INST["Order Agent<br/>Sub-order Agent"]
        A_RES_INST["Assembly Agent<br/>Transport Agent<br/>Warehouse Agent"]
    end

    subgraph AGENT_CONTEXT["📁 ./agent_context"]
        direction LR
        U_CTX["per-agent state (dataclasses)<br/>resource.py · shared.py · order.py"]
    end

    subgraph UTILS["📁 ./utils"]
        direction LR
        U_TIME["time_provider.py"]
        U_MSG["messaging_models.py"]
        U_TMPL["template_store.py"]
        U_CONTACT["contact_provider.py"]
        U_REL["release_strategies.py<br/>get_order_pool · sequencing"]
    end

    subgraph SERVICES["📁 ./services"]
        direction LR
        S_CFG["configuration_provider.py"]
    end

    %% Specialize within the state layer
    S_BASIC -.->|Specialize| S_COMMON
    S_BASIC -.->|Specialize| S_PART
    S_BASIC -.->|Specialize| S_INIT

    %% Compose: states are composed to FSM-Behaviours
    S_COMMON ==>|Compose| B_PART
    S_COMMON ==>|Compose| B_INIT
    S_PART   ==>|Compose| B_PART
    S_INIT   ==>|Compose| B_INIT

    %% Specialize within the behaviour layer
    B_BASIC -.->|Specialize| B_PART
    B_BASIC -.->|Specialize| B_INIT
    B_PART  -.->|Specialize| B_ORDER
    B_INIT  -.->|Specialize| B_ORDER
    B_PART  -.->|Specialize| B_RES
    B_INIT  -.->|Specialize| B_RES

    %% Use: Agents use Behaviours
    B_ORDER ==>|Use| A_ORDER
    B_RES   ==>|Use| A_RES

    %% Specialize / Represent in the agents layer
    A_BASIC -.->|Specialize| A_ORDER
    A_BASIC -.->|Specialize| A_RES
    A_ORDER -->|Represent| A_ORDER_INST
    A_RES   -->|Represent| A_RES_INST

    %% Consume: FSM layers consume utils + services infrastructure
    S_INIT  -.->|Consume| U_MSG
    B_BASIC -.->|Consume| U_TIME
    B_INIT  -.->|Consume| U_TMPL
    A_BASIC -.->|Consume| U_CTX
    A_BASIC -.->|Consume| S_CFG

    classDef states fill:#dbeafe,stroke:#1e40af,color:#1e3a8a
    classDef behav fill:#fee2e2,stroke:#991b1b,color:#7f1d1d
    classDef agents fill:#dcfce7,stroke:#166534,color:#14532d
    classDef agent_context fill:#ede9fe,stroke:#6d28d9,color:#4c1d95
    classDef utils fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    classDef services fill:#fef9c3,stroke:#a16207,color:#713f12
    class S_BASIC,S_COMMON,S_PART,S_INIT states
    class B_BASIC,B_PART,B_INIT,B_ORDER,B_RES behav
    class A_BASIC,A_ORDER,A_RES,A_ORDER_INST,A_RES_INST agents
    class U_CTX agent_context
    class U_TIME,U_MSG,U_TMPL,U_CONTACT,U_REL utils
    class S_CFG services
```

> **Caveat — superseded labels.** The layer split itself is unaffected by the
> push redesign, but two labels in the diagram above reflect earlier decisions
> and are superseded by later ones:
> - `Sub-order Agent` — dropped; branches are in-memory sub-contexts of the
>   persistent OA via `branch_id` + Branch-GC (see § Notes below and
>   `order-agent-v2-push-concept.md` §7).
> - `sequencing` (in `release_strategies.py`) — renamed `priority` + `init`
>   per ADR 0010 revision 2.
>
> They are kept here for fidelity to the as-is diagram.

**States:**
At the lowest level, _states/basic.py_ defines generic FSM state types such as _LinearState_ and _BranchingState_. These classes encode structural execution patterns like sequencing and branching. They are independent of any communication protocol or application semantics. As Domain-agnostic by design, they serve as building blocks for semantically meaningful states defined in _common_states.py_ (shared between Participants and Initiators), _participant_states.py_ (used exclusively by participants), and _initiator_states.py_ (used exclusively by initiators). These Modules implement concrete workflow steps such as _Idle_, _EvaluateCFP_,  or _SendProposal_. Each state encapsulates logic required to support FIPA-CNET interactions and lifecycle management. Domain-specific behaviour is injected via callbacks, ensuring a strict separation between control flow and business logic.

**Composed Behaviour Modules:**
Generic base classes, defined in _behaviours/basic.py_, extend SPADE’s _FSMBehaviour_ to standardize setup, teardown, and time synchronization for all derived behaviours. To implement the FIPA roles _Participant_ and _Initiator_, the reusable workflow states are composed into dedicated FSM behaviours, defined in _participant_behaviours.py_ and _initiator_behaviours.py_. The participant role uses two behaviours: one for receiving and evaluating CFPs and another for responding to accept/reject decisions. The initiator role also splits into two behaviours: one for sending CFPs and another for evaluating proposals. This subdivision enables concurrency, allowing agents to handle multiple negotiations at different stages simultaneously. To maintain decoupling of domain-specific logic, these behaviours expose abstract methods (e.g., _eval_cfp_fn_, _evaluate_proposals_fn_) which populate callback hooks of the underlying states. This design allows the workflow to remain protocol-driven while the semantic logic is injected from the next layer.

**Specialized Behaviour Modules:**
As explained in chapter \ref{sec:int_des} the implemented agent-based architecture follows a strict separation of concerns: Order agents coordinate the fulfillment of production requirements, while resource agents manage the execution capabilities of physical resource. Therefore concrete agent logic is introduced in _order_behaviours.py_ and _resource_behaviours.py_. Each of these modules implements all behaviours from the previous layer, specializing the abstract negotiation behaviours for domain-specific purposes.

For example: On the one hand _OrderCFPResponder_-Behaviour handles upstream supply requests, possibly triggering recursive downstream PE-CFPs to resolve process execution dependencies before replying. On the other hand _ResourceCFPResponder_-Behaviour handles upstream PE-requests, possibly triggering recursive downstream Supply-CFPs to resolve entity dependencies before replying

**Agents:**
The _agents/_ module defines actual agent classes. A shared base class, _DigitalTwinAgent_, provides runtime context, including access to time synchronization, configuration, and negotiation tracking, which is used troughout the states of the behaviours. Based on the _DigitalTwinAgent_ now the two final kinds of Agents are defined: _Resource_Agent_ (using the resource behaviours) and _Order_Agent_ (using the oder behaviours) are defined. They are the basis for concrete agents such as _OrderAgent_, _FactoryAgent_, _AssemblyAgent_, _TransportAgent_, or _WarehouseAgent_. For example, while an _AssemblyAgent_ may coordinate production workflows, and a _WarehouseAgent_ handles storage and dispatching, both are resource agents sharing the same underlying logic.

**Infrastructure layers:**
Beneath the FSM hierarchy, three infrastructure layers are consumed (not
subclassed) by the layers above. _agent_context/_ holds per-agent state (one
dataclass per agent, instantiated in `setup()`; `resource.py` / `shared.py` /
`order.py`). _utils/_ holds stateless helpers and domain-strategy modules —
_time_provider.py_, _messaging_models.py_, _template_store.py_,
_contact_provider.py_, _release_strategies.py_ (e.g. `get_order_pool`,
`delivery_date_based_sequence`). _services/_ holds cross-agent providers
consumed at runtime, currently _configuration_provider.py_. A fourth first-class
layer, _config/_ (the frozen `ReleaseConfig` schema + sections, ADR 0010), is
validated once and consumed by `setup()`; it is shown in the release-config
diagram in _order_pool_release.md_. These layers carry no FSM control flow;
they are pure infrastructure the states, behaviours, and agents depend on.

**OPA release configuration (E-008):**
The release trigger, criterion, sequencing, execution, and termination behaviour of the _OrderPool Agent_ is currently hardcoded in _release_strategies.py_ and _order_pool.py_. Epic E-008 (OPA configurability) introduces a frozen `ReleaseConfig` dataclass (in _config/release_config.py_) as the single source of truth for these parameters, validated once before `setup()` consumes it; the release gate then derives a `ReleaseDecision` (`quota`, `is_eligible`, `next_review_time`). See ADR 0010 and the dedicated _order_pool_release.md_ for the full config-system architecture. The to-be release FSM (ADR 0011: 10-state `OrderPoolReleaseFSMBehaviour` + `OrderAgentFactory`, supersedes ADR 0008 in part) is described in _order_pool_release.md_ and ADR 0011.

## Agent roles and the three CNET loops (Level 1)

The system is **push-based** with **persistent** `OrderAgent`s. One
`OrderAgent` owns one customer `Order` for its whole lifetime and runs three
concurrent, event-driven Contract-Net (CNET) loops. There is no
`SubOrderAgent`; recursion is handled in-memory via `branch_id` + Branch-GC
(see the Order Agent concept, §7).

### Agent roles

| Agent | Role | Owns | Drives |
|-------|------|------|--------|
| `OrderPoolAgent` (OPA) | Initiator | release strategies, `OrderPoolContext` | L0 release: broadcasts `OrderFulfillment` CFPs to `OrderAgent`s (ADR 0008 / 0011) |
| `OrderAgent` (OA) | Participant **and** Initiator | one `Order`, `OrderAgentContext` | L1 (participant) + L3 (initiator) + L2 (participant, concurrent) |
| `ResourceAgent` (RA) | Participant **and** Initiator | `ResourceState`, schedule | L3 participant (PeCFP) + L2 initiator (SupplyCFP) |

Only two agent roles talk to each other (ADR-01: no lateral OA↔OA / RA↔RA
communication). All coordination runs over OA↔RA pairs.

### The three CNET levels

```mermaid
flowchart TD
    OPA["OrderPoolAgent (OPA)<br/>release strategies"] -->|"L1 — OrderFulfillment CFP"| OA
    OA["OrderAgent (persistent)<br/>one Order"] -->|"bid / refuse"| OPA
    OPA -->|"award (accept-proposal)"| OA

    OA -->|"L3 — ProcessExecution CFP (PeCFP)"| RA["ResourceAgent(s)"]
    RA -->|"proposal / refuse"| OA
    RA -.->|"actual-PE (INFORM_RESULT)"| OA

    RA -->|"L2 — EntitySupply CFP"| OA
    OA -->|"supply proposal / refuse"| RA

    OA -.-> SM["StateModel"]
    RA -.-> SM
    OA -.-> SVC["Services:<br/>TimeProvider · ContactProvider · ConfigurationProvider"]
    RA -.-> SVC

    classDef opa fill:#e6e0f8,stroke:#5b3fa0,color:#3b1e6b
    classDef oa fill:#dce9f7,stroke:#2b5d8a,color:#1e3a5f
    classDef ra fill:#fdf6e6,stroke:#b07d2b,color:#5c3e16
    classDef shared fill:#f4f4f4,stroke:#555,color:#222
    class OPA opa
    class OA oa
    class RA ra
    class SM,SVC shared
```

| Loop | Trigger | Runs | Ends with |
|------|---------|------|-----------|
| **L1 — Order Allocation** (OA participant) | `OrderFulfillment` CFP from the OPA | always, even at full load | bid / refuse; on award → commit + trigger L3, on reject → release the reserved slot |
| **L3 — Planning per VAP** (OA initiator) | award (L1) or actual-PE feedback (B9) | while `open_vaps` is not empty | `A4` completion (`OrderOutcome`) when `is_complete()` or persistent failure |
| **L2 — Supply** (OA participant, concurrent with L3) | `EntitySupply` CFP from a ResourceAgent | parallel to L3 | branch commit or discard |

### Notes

- **L1 ↔ ADR 0008 / 0011:** the OA's L1 behaviour is the *participant* side of
  the OPA's existing `OrderFulfillment` CFP. No new ADR is required; this
  diagram just makes the OA side explicit. (The earlier `order-agent-v2-concept.md`
  left the OPA→OA hand-off as open question §8.1; this design picks the CFP
  option, consistent with ADR 0008.)
- **L2/L3 recursion:** L2 and L3 run in the same `OrderAgent` and can call
  each other recursively. Termination depends on `reply_deadline` + Branch-GC
  — the critical design point, detailed in the Order Agent concept §7.
- **No `SubOrderAgent`:** earlier design drafts (`v2-design-overview-diagrams.md`
  §1/§3/§5/§6) proposed one spawned `SubOrderAgent` per `WorkOrder`. This
  architecture drops that layer; branches are in-memory sub-contexts of the
  persistent OA. See the scoped note on `v2-design-overview-diagrams.md`.
- **Deadline-based coordination** (ADR-08): every CFP carries a
  `reply_deadline`; `reservation_until` is a CFP field owned by the RA.
- **Shared infrastructure** (consumed, not subclassed): `StateModel`
  (structure) + `TimeProvider`, `ContactProvider`, `ConfigurationProvider`
  (services). Control logic lives in agents, never in the `StateModel`.
