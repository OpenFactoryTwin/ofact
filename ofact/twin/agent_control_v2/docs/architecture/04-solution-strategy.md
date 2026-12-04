---
status: as-is
verified: 2026-09-23
---

<!-- This file was developed with AI assistance. -->

# 4. Solution strategy

| Problem (baseline) | Solution approach |
|--------------------|------------------|
| Global `Agents` organisation object | Replaced by a **REST Directory Facilitator** + agent-local `ContactProvider` |
| Central scheduler | **Recursive Contract Net negotiation** between Order and Resource agents |
| Round-based central control | **Deadline-based coordination** (response deadline in the CFP) |
| Scattered agent state | **`agent_context`** objects, including `NegotiationProgress` |
| Overloaded behaviours | **FSM behaviours** with single responsibility, domain logic injected via callbacks |
| Simulation vs. real-time operation | Unified abstraction **"tick = second"** + central time service |
| Boilerplate per agent | Common base class `DigitalTwinAgent`, two role classes |

## Core idea

Two roles, one interaction axis:

```
Order Agent  : "How can I get part P to location L by time T?"
Resource Agent: "Which task should I schedule on resource R at time T?"
```

No lateral communication (Order↔Order, Resource↔Resource) → prevents deadlocks
and bounds coordination complexity.

> **Order Pool Agent (OPA) as pre-step.** Before the two-role negotiation
> above can start, the OPA decides *which* Orders are released into the system
> and in which sequence. It is a `DigitalTwinAgent` subclass (not an `Order_Agent`)
> that applies release strategies (stateless sequencing functions) and
> capacity control (stateful classes held in an `OrderPoolContext`) and then
> dispatches an `OrderFulfillment` CFP to one `OrderAgent` per released Order.
> The OPA's two FSM behaviours reuse the v2 negotiation infrastructure
> (`InitiatorSendCFPBehaviour` / `InitiatorEvaluateProposalsBehaviour`); see
> §6.4 and ADR-11 / framework ADR 0008.
