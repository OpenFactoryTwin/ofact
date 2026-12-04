<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Agents Layer (`agents/`)

Top layer of `agent_control_v2`: which agents exist, what each one is
responsible for, what it owns and how it is created. The layers below
(behaviours, context, services) are only named here and are detailed later.

Block concepts: `order_pool_agent.md` · `order_agent.md` · `resource_agent.md`.

---

## 1. Hierarchy

```mermaid
classDiagram
    direction TB
    class DigitalTwinAgent {
        <<abstract>>
        change_handler
        time_provider
        contact_provider
        negotiation_progress
        config
        capabilities
    }
    class OrderPoolAgent {
        order_pool_context
    }
    class OrderAgent {
        order_progress
    }
    class ResourceAgent {
        local_schedule
    }
    DigitalTwinAgent <|-- OrderPoolAgent
    DigitalTwinAgent <|-- OrderAgent
    DigitalTwinAgent <|-- ResourceAgent
```

- **Three agent classes, no more.** Assembly, transport and warehouse agents
  are `ResourceAgent` instances with different config and capabilities, not
  subclasses (the thesis: "both are resource agents sharing the same
  underlying logic"). A subclass is only justified if the *behaviour* differs,
  not the data.
- **No `SubOrderAgent`.** Recursion runs in-memory in the OA via `branch_id`
  (`system_overview.md`).

---

## 2. Base agent — `DigitalTwinAgent`

Owns the infrastructure every agent needs; holds no domain logic.

| Owns | Purpose |
|---|---|
| `change_handler` | access to the digital twin (sim or real) |
| `time_provider` | time synchronisation (TickRequests) |
| `contact_provider` | discovery via the Directory Facilitator |
| `negotiation_progress` | context of all negotiations (every agent negotiates) |
| `config` | agent-specific, frozen, injected by the starter |
| `capabilities` | what the agent offers at the DF |

**Lifecycle (same order for all agents):**

1. `__init__`: store config and references, create context objects.
2. `setup()`: register capabilities (`contact_provider.setup()`), then add behaviours with their message templates.
3. `stop()`: withdraw capabilities (`withdraw_all_offerings()`), end the time provider.

**Change:** remove the vestigial `work_order` attribute.

---

## 3. The three agents

| | OrderPoolAgent (OPA) | OrderAgent (OA) | ResourceAgent (RA) |
|---|---|---|---|
| **Guiding question** | Which order should I release into factory F at time T? | How do I get part P to location L by time T? | Which task should I schedule on resource R at time T? |
| **Represents** | the factory (order release) | demand: an order or a supply request (no physical entity) | a functional unit: station, AGV, warehouse, worker |
| **Instances** | 1 per factory | see decision D1 | 1 per resource (or resource group) |
| **Created by** | starter | OPA via `OrderAgentFactory` (on first release) | starter, from the State Model |
| **Lifetime** | whole run | while it holds open orders, then idle (decommission: open point) | whole run |
| **DF capabilities** | — | `ENTITY_SUPPLY` (only in pool mode, D1) | `PROCESS_EXECUTION` per process it can run (derived from the State Model, not hardcoded) |
| **Context** | `NegotiationProgress` · `OrderPoolContext` | `NegotiationProgress` · `OrderProgress` | `NegotiationProgress` · `LocalSchedule` |
| **Config** | `ReleaseConfig` (exists) | `OrderAgentConfig` | `ResourceAgentConfig` |

### Behaviours per agent (block → behaviour)

| Agent | Block | Behaviour | Role |
|---|---|---|---|
| OPA | 0 Pool Initialisation | `OrderPoolInitBehaviour` | one-shot |
| | 1–4 Trigger → Release Negotiation | `OrderPoolReleaseFSMBehaviour` + `OrderReleaseEvaluateProposals` | initiator |
| | 5 Completion Handling | `OrderPoolCompletionBehaviour` (new) | listener |
| OA | 1 Order Fulfillment Evaluation · 4 Entity Supply Fulfillment Evaluation | `OrderCFPResponder` + `OrderProposalReaction` | participant |
| | 3 Work Order Execution | `OrderInitiateCFP` + `OrderEvaluateProposals` + `OrderTrackExecution` (new) | initiator |
| | 5 Order Completion | `OrderCompletionBehaviour` (new) | one-shot per order |
| RA | 1 Process Organisation · 2 Availability Check · 4 Offer and Commitment | `ResourceCFPResponder` + `ResourceProposalReaction` | participant |
| | 3 Entity Request | `ResourceInitiateCFP` + `ResourceEvaluateProposals` | initiator |
| | 5 Execution | `ResourceExecutionBehaviour` (new) | cyclic |

Block 2 of the OA (Work Order Resolution) is no behaviour but a service call
(`work_order_resolver`).

### Who talks to whom

| From → To | Ontology (`TemplateStore`) | Content |
|---|---|---|
| OPA → OA | `PLAN` | PartRequest list (order release) |
| OA → RA | `PLAN` | ProcessExecutionRequest |
| RA → OA | `PLAN` | EntityRequest (PartRequest list · ResourceRequest) |
| RA → OA | `EXECUTE` | actual-PE (`inform`) |
| OA → OPA / RA | `EXECUTE` | completion report / delivery notice (`inform`) |

No OA↔OA and no RA↔RA messages (ADR-01).

---

## 4. Decisions on this layer

**D1 — How many OAs? (open, needs your decision)**

The code already allows both: `OrderAgentFactory` creates one OA per order,
while `OrderProgress` can hold several orders per OA.

| | `per_order` | `pool` |
|---|---|---|
| Instances | 1 OA per order, created at release | N OAs, each holds several orders |
| Release (OPA → OA) | direct to the order's OA | tender to all OAs; they bid (marketplace) |
| Supply (RA → OA) | direct to the OA of the related order (`related_order_id`), no DF search | DF search for `ENTITY_SUPPLY`, OAs compete |
| Fits | fast profile | market profile (bids, ML estimate) |

Recommendation: make it a starter config `oa_mode: per_order | pool(n)`.
Release in marketplace mode only makes sense with `pool`: with one OA per
order there is only one bidder.

**D2 — One ResourceAgent class.** Types (assembly, transport, warehouse)
differ in config and capabilities only.

**D3 — Config per agent, injected by the starter.** Every agent gets one
frozen config object (like `ReleaseConfig` today); fast and market profile are
two presets of these configs.

---

## 5. Open points

- **OA decommissioning:** when an idle OA is stopped (per_order) or how the pool size adapts (pool).
- **Capability derivation:** how the RA builds its `PROCESS_EXECUTION` capabilities from the State Model (TODO in `RESTContactProvider.setup()`).
