<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# The agents

There are exactly **three agent classes**. A station, an AGV and a warehouse are all Resource Agents: they differ in
configuration and in the Processes they offer, not in code.

Figure 1 shows the three agent classes and the infrastructure they share.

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
    }
    class OrderPoolAgent {
        context: OrderPoolContext
    }
    class OrderAgent {
        order_progress: OrderProgress
    }
    class ResourceAgent {
        local_schedules: one per resource
    }
    DigitalTwinAgent <|-- OrderPoolAgent
    DigitalTwinAgent <|-- OrderAgent
    DigitalTwinAgent <|-- ResourceAgent
```

<p class="ofact-caption">Figure 1: Three agent classes on one infrastructure base.</p>

The base class `DigitalTwinAgent` (`agents/basic.py`) holds only infrastructure: access to the Digital Twin
(`change_handler`), time (`time_provider`), finding partners (`contact_provider`) and the record of all running
negotiations (`negotiation_progress`). The domain logic lives in the three subclasses.

## What each agent decides

Table 1 compares the three agents side by side.

| | Order Pool Agent | Order Agent | Resource Agent |
|---|---|---|---|
| **Question it answers** | Which Order do I release into the factory now? | How does my Order get done in time? | Which Process do I run on my resource, and when? |
| **Represents** | the factory's order release | one Order (no physical thing) | a station, AGV, warehouse or worker |
| **How many** | 1 | 1 per released Order | 1 per resource (or resource group) |
| **Created by** | the starter | the Order Pool Agent, on release | the starter, from the StateModel |
| **Keeps** | the pool of waiting Orders (`OrderPoolContext`) | the progress of its Order's Processes (`OrderProgress`) | a local schedule per resource (`LocalSchedule`) |
| **Code** | `agents/order_pool.py` | `agents/order.py` | `agents/resource.py` |

<p class="ofact-caption">Table 1: The three agents compared.</p>

## Who talks to whom

Figure 2 shows which messages the agents of one Order exchange.

```mermaid
sequenceDiagram
    participant OPA as Order Pool Agent
    participant OA as Order Agent
    participant RA as Resource Agent
    OPA->>OA: release the Order
    OA->>RA: request a Process (CFP)
    RA->>OA: request parts or a transport (CFP)
    OA-->>RA: offer and confirm
    RA-->>OA: offer, confirm, plan it
    RA->>OA: started / finished
    OA->>OPA: Order completed
```

<p class="ofact-caption">Figure 2: Message flow between the agents of one Order.</p>

- Agents of the same kind send each other no messages directly: every request passes through an Order Agent. That
  keeps each agent's view small.
- A request follows FIPA Contract Net: *call for proposals → proposals → accept / reject*.
- Partners are found by capability: every agent registers its capabilities in a directory (in the simulation an
  in-memory one, `InProcessContactProvider`); an Order Agent searches it for resources that offer the Process it needs.

??? vision "Vision: Processes with several resources"
    A Process can need several resources at the same time, e.g. a station and a worker. If the further resource
    belongs to another Resource Agent, the station's Resource Agent asks for it with a **ResourceRequest**; the Order
    Agent forwards it to the owning Resource Agent. The resources ask each other, with the Order Agent in between.
    Not built yet: today such a further resource is only assigned by the execution at start (`dispatched`), see
    [Resource Agent](resource_agent.md#3-entity-request).

## The three agents in detail

*Agent architecture* comes first: it shows the building blocks every agent shares. Then each agent has its own page:
first its tasks at a glance, then each task in detail, always with the same t_shirt Order as example. Table 2 lists
these pages.

| Page | Question |
|---|---|
| [Agent architecture](agent_architecture.md) | What is every agent built from, whatever it decides? |
| [Order Pool Agent](order_pool_agent.md) | Which Order do I release into the production and/or logistics system now? |
| [Order Agent](order_agent.md) | How does my Order get done in time? |
| [Resource Agent](resource_agent.md) | Which Process do I run on my resource, and when? |

<p class="ofact-caption">Table 2: The agent pages and the question each one answers.</p>

How the three work together on one Order: [Order walkthrough](../order_walkthrough.md).
