<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Order walkthrough

This page follows **one Order through all three agents**, message by message. It is the same Order as on the agent
pages: Order 747 of the t_shirt scenario (`projects/t_shirt/models/agents/t_shirt_v2.yaml`, 10 Orders, 1 tick = 1 s),
a **black t-shirt with a basic screen print** that is delivered to the customer.

The messages and ticks were recorded from a run on 2026-12-17: every message between the agents and every start and
finish of the simulation execution. Order 747 needs 69 of the run's 666 messages; 29 of them fall into tick 1. Table 1 names the agents that take part.

| Who takes part | Agent |
|---|---|
| Order release | Order Pool Agent |
| The Order | Order Agent 747 |
| Screen printing | Resource Agent of the screen printer |
| Main part transport | one Resource Agent per AGV (AGV 0 to AGV 5) |
| Storage and delivery | Resource Agent of the main warehouse |

<p class="ofact-caption">Table 1: The agents that take part in Order 747.</p>

## Overview

Figure 1 shows the phases Order 747 goes through.

```mermaid
flowchart LR
    A["Tick 1<br/>release and plan VAP 1"] --> B["Tick 1–124<br/>transport to the printer"] --> C["Tick 124<br/>plan VAP 2"] --> D["Tick 124–964<br/>printing"] --> E["Tick 964<br/>plan unloading and delivery"] --> F["Tick 1040<br/>Order done"]
```

<p class="ofact-caption">Figure 1: The phases of Order 747.</p>

Table 2 lists what was executed and by which resource.

| Tick | Executed | Resource |
|---|---|---|
| 1 → 58 → 60 → 124 | transport access → black t shirt loading → main part transport | AGV 0 |
| 124 → 364 | **produce black t shirt** | screen printer |
| 604 → 964 | **screen printing (basic)** | screen printer |
| 964 → 1028 → 1030 | main part transport → **main part unloading** | AGV 0 |
| 1030 → 1040 | **customer delivery** | main warehouse |

<p class="ofact-caption">Table 2: Executed ProcessExecutions of Order 747.</p>

VAPs in bold. Planned and executed windows are the same in this run, because the transport times are planned from the
distance between origin and destination. Windows are half-open: `[124, 364)` means from tick 124 up to, not including,
tick 364.

## Step 1 — release and the first VAP (tick 1)

Figure 2 shows the messages of the release and the first VAP, as recorded in the run.

```mermaid
sequenceDiagram
    autonumber
    participant OPA as Order Pool Agent
    participant OA as Order Agent 747
    participant SP as Screen printer RA
    participant AGV as AGV RAs (0–5)
    participant ENG as Simulation execution

    rect rgb(232, 243, 238)
    Note over OPA,OA: release (room for 4 Orders)
    OPA->>OA: cfp release_order
    OA-->>OPA: propose
    OPA->>OA: accept-proposal
    end

    rect rgb(240, 240, 248)
    Note over OA,AGV: plan VAP 1 "produce black t shirt"
    OA->>SP: cfp produce black t shirt
    Note over SP: the t-shirt is in the warehouse
    SP->>OA: cfp supply Black T Shirt
    OA->>AGV: cfp main part transport (to all 6)
    AGV-->>OA: 6 proposals, each [1, 124)
    OA->>AGV: accept AGV 0, reject AGV 1–5
    OA-->>SP: propose: t-shirt there at 124 on AGV 0
    SP->>OA: accept-proposal
    SP-->>OA: propose window [124, 364)
    OA->>SP: accept-proposal
    end

    rect rgb(248, 242, 230)
    Note over AGV,ENG: execution
    ENG->>AGV: started transport access (1)
    AGV-->>OA: inform STARTED
    ENG->>AGV: loading 58–60, main part transport finished (124)
    AGV-->>OA: inform FINISHED
    end
```

<p class="ofact-caption">Figure 2: Release and first VAP of Order 747, as recorded.</p>

What to notice:

- **The printer asks for its own parts.** The Order Agent only asked for "produce"; the printer found that the
  t-shirt is missing and asked the Order Agent for a supply ([Resource Agent, *Entity request*](agents/resource_agent.md#3-entity-request)).
- **The supply becomes a transport.** The Order Agent turns the supply into a transport request and lets the six AGVs
  compete; all offer `[1, 124)`, AGV 0 wins ([Order Agent, *Supply evaluation*](agents/order_agent.md#4-supply-evaluation)).
- **AGV 0 is now bound to the Order.** In the same tick Order 748 asks the AGVs for its transport, and AGV 0 refuses
  with `carrier_bound`. The Order Agent keeps AGV 0 informed how long it still needs it.
- **Everything is planned in tick 1**, before anything moves. The plans go to the simulation execution at once.

## Step 2 — the second VAP (tick 124)

Figure 3 shows the messages of the second VAP.

```mermaid
sequenceDiagram
    participant OA as Order Agent 747
    participant SP as Screen printer RA
    participant ENG as Simulation execution
    ENG->>SP: started produce black t shirt (124)
    SP-->>OA: inform STARTED
    Note over OA: VAP 1 started: request VAP 2
    OA->>SP: cfp screen printing (basic)
    SP->>OA: cfp supply Black T Shirt
    OA-->>SP: propose: already there (124)
    SP->>OA: accept-proposal
    SP-->>OA: propose window [604, 964)
    OA->>SP: accept-proposal
    ENG->>SP: finished produce (364)
    SP-->>OA: inform FINISHED
    ENG->>SP: started screen printing (604), finished (964)
    SP-->>OA: inform STARTED, FINISHED
```

<p class="ofact-caption">Figure 3: The second VAP of Order 747.</p>

What to notice:

- **The next VAP is requested when the current one starts** (default request timing, see
  [Order Agent, *Work Order execution*](agents/order_agent.md#3-work-order-execution)).
- **The printer is not free at 364.** Order 749 asked for *produce black t shirt* in tick 1 and got `[364, 604)`; so
  Order 747 waits on its carrier at the printer and is printed from 604.

## Step 3 — unloading, delivery and completion (tick 964 to 1040)

Figure 4 shows the messages of the unloading, the delivery and the completion.

```mermaid
sequenceDiagram
    participant OPA as Order Pool Agent
    participant OA as Order Agent 747
    participant AGV as AGV RAs (0–5)
    participant WH as Warehouse RA
    participant ENG as Simulation execution
    Note over OA: VAP 2 finished (964)
    OA->>AGV: cfp main part unloading (to all 6)
    AGV-->>OA: AGV 1–5 refuse (not_capable)
    AGV-->>OA: AGV 0 proposes [964, 1030): drive back and unload
    OA->>AGV: accept AGV 0
    OA->>WH: cfp customer delivery
    WH->>OA: cfp supply T Shirt
    OA-->>WH: propose
    WH->>OA: accept-proposal
    WH-->>OA: propose window [1030, 1040)
    OA->>WH: accept-proposal
    ENG->>AGV: transport 964–1028, unloading 1028–1030
    AGV-->>OA: inform FINISHED
    ENG->>WH: customer delivery 1030–1040
    WH-->>OA: inform FINISHED
    OA->>OPA: inform DONE
```

<p class="ofact-caption">Figure 4: Unloading, delivery and completion of Order 747.</p>

What to notice:

- **Only the bound AGV can unload.** The other AGVs refuse; AGV 0 offers the drive back and the unloading as one
  window. Unloading ends the binding.
- **The completion report goes to the Order Pool Agent** at tick 1040; it releases the next Order in the same tick
  ([Order Pool Agent, *Completion handling*](agents/order_pool_agent.md#5-completion-handling)).

Order 747 is done after 1039 s; of these, 240 s it waited for the printer.
