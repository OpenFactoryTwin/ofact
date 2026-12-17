<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Agent Control v2

Agent Control v2 is the **control layer** of the Digital Twin: a multi-agent system that decides which Order is
released when, which resource runs which Process, and how parts get to the right place in time. It plans; the
simulation execution (or, later, the real shop floor) executes what was planned and reports back.

It replaces the first agent control (`ofact/twin/agent_control/`, see [Agent Control](../agent_control.md)) with a
cleaner structure: three agent types, behaviours built as finite state machines, and plain configuration files.

## Overview

Figure 1 shows where Agent Control v2 sits in the Digital Twin.

```mermaid
flowchart TB
    subgraph twin["Digital Twin"]
        direction LR
        SM["StateModel<br/><small>resources, Processes, Orders</small>"]
        AC["Agent Control v2<br/><small>plans: who does what, when</small>"]
        CH["Change handler v2<br/><small>one interface to simulation or real world</small>"]
        SM -- "what exists" --> AC
        AC -- "planned ProcessExecutions" --> CH
        CH -- "feedback" --> AC
    end
    ENV["Simulation execution v2 or the real world<br/><small>executes the plans</small>"]
    CH -- "planned ProcessExecutions" --> ENV
    ENV -- "started / finished / failed" --> CH
```

<p class="ofact-caption">Figure 1: Agent Control v2 in the Digital Twin: plans go out, feedback comes back.</p>

1. The **StateModel** describes the production and/or logistics system: resources, Processes, Orders.
2. **Agent Control v2** negotiates a plan: planned ProcessExecutions with a resource and a time window.
3. The **[change handler](../change_handler.md)** is the one interface between the Digital Twin and the execution, whether that is the
   **simulation execution** or the real world: it validates and stores the planned ProcessExecutions, hands them
   over, writes the executed ones back into the StateModel and reports every start, finish or failure to the agent
   that planned it. Behind the same interface there is one change handler per execution side (simulation v2, v1,
   physical world).
4. A simulation run ends with KPIs and an event log.

??? vision "Vision: the same agents on the shop floor"
    The same agents and the same configuration plan, whether the execution is the simulation or the real shop
    floor; only the change handler behind them changes. Today only the simulation execution runs. For the shop floor
    the agents first need robust negotiation, delay feedback and a time service in real time (see the Vision boxes on
    [Agent architecture](agents/agent_architecture.md) and [Resource Agent](agents/resource_agent.md)).

## Three agents in one picture

Figure 2 shows the agents at work on the shop floor; the numbers give the reading order of the story below.

<figure markdown>
![Agents above the shop floor: the Order Pool Agent releases Order 747, its Order Agent awards AGV 0 and the screen printer, the Resource Agents of warehouse, AGV and printers plan their part](../../assets/imgs/agent_control_v2/agents_on_the_shop_floor.svg){ width="880" }
</figure>

<p class="ofact-caption">Figure 2: The agents decide, the shop floor executes: Order 747 in tick 1.</p>

Read the picture in the order of the numbers:

1. The **Order Pool Agent** sees room for one more Order and releases Order 747.
2. **Order Agent 747** plans its first VAP and asks the screen printer for *produce black t shirt*.
3. The **screen printer** misses the t-shirt and asks the Order Agent to supply it.
4. The Order Agent requests a transport from the AGVs and awards AGV 0.
5. **AGV 0** brings the t-shirt to the printer by tick 124.
6. Now the screen printer offers its window from tick 124 and is awarded.
7. Later (tick 964) the **warehouse** plans the customer delivery for `[1030, 1040)`.

Every physical resource on the shop floor has a Resource Agent; Orders have Order Agents, and one Order Pool Agent
decides about the release. The agents only plan and decide; the resources below execute. Figure 3 shows the three agent types and the question each one answers.

<figure markdown>
![The three agent types: the Order Pool Agent releases an Order, Order Agents request Processes, Resource Agents request parts and transport and report started and finished](../../assets/imgs/agent_control_v2/three_agent_types.svg){ width="640" }
</figure>

<p class="ofact-caption">Figure 3: The three agent types and what each one asks.</p>

## How this documentation is organised

It starts at the top and goes down step by step. Read the pages in order the first time. Table 1 lists the pages.

| Page | You learn |
|------|-----------|
| [The agents](agents/index.md) | The three agent types, what each one decides, who talks to whom |
| ├ [Agent architecture](agents/agent_architecture.md) | The three levels of an agent: agent; behaviours and context; states and services, and where your own logic goes |
| ├ [Order Pool Agent](agents/order_pool_agent.md), [Order Agent](agents/order_agent.md), [Resource Agent](agents/resource_agent.md) | Each agent's tasks, first at a glance, then in detail |
| [Order walkthrough](order_walkthrough.md) | A real t_shirt Order from release to completion, message by message |
| [Configuration](configuration.md) | The scenario file, agent settings and presets, with examples |
| [Running a scenario](running.md) | From Python, from a project script or from the UI; what comes out |

<p class="ofact-caption">Table 1: The pages of this documentation and what you learn on each.</p>

What is not built yet is marked on each page where it belongs:

??? vision "Vision"
    Boxes like this one describe what is prepared, planned or still open. Everything outside them works today.

## Terms used here

Table 2 explains the terms used on these pages.

| Term | Meaning |
|------|---------|
| Order | A customer order for a product; it needs several Processes |
| VAP | Value-added Process: a step of an Order that changes the product (e.g. "print t-shirt") |
| ProcessExecution (PE) | One execution of a Process by concrete resources; `planned` before, `executed` after |
| CFP | Call for proposals: a request an agent sends to others (FIPA Contract Net) |
| Tick | The time step of the run (usually 1 s) |

<p class="ofact-caption">Table 2: Terms used in Agent Control v2.</p>

The deeper design notes of the package live next to the code in `ofact/twin/agent_control_v2/docs/` (its own arc42,
one concept per agent). These pages are the guided entry; they name the detailed source where it helps.
