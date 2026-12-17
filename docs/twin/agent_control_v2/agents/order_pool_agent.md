<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Order Pool Agent

The Order Pool Agent decides **which Order is released into the production and/or logistics system, and when**. There
is one per run. It keeps the waiting Orders in a pool; for every Order it releases it makes sure an Order Agent exists,
hands the Order over and waits for the completion report.

**Example used on all agent pages:** the t_shirt scenario (`projects/t_shirt/models/agents/t_shirt_v2.yaml`) with its 10
Orders. We follow the first released Order (identification 747), a black t-shirt with a basic screen print that is
delivered to the customer. The numbers come from a run of this scenario (2026-12-17).

## The tasks at a glance

Figure 1 shows the tasks of the Order Pool Agent and how they follow each other.

```mermaid
flowchart LR
    P0["0. Order pool initialisation"] --> P1["1. Release trigger"] --> P2["2. Prioritise"] --> P3["3. Release gates"] --> P4["4. Release negotiation"]
    P5["5. Completion handling"] -. "frees capacity" .-> P1
```

<p class="ofact-caption">Figure 1: The tasks of the Order Pool Agent.</p>

*Order pool initialisation* runs once at the start, *Completion handling* whenever an Order is done. The tasks from
*Release trigger* to *Release negotiation* run again and again as one **release cycle**. Figure 2 zooms into this
cycle: each task of Figure 1 becomes a frame, and the boxes inside are the states the agent goes through.

```mermaid
flowchart TB
    subgraph B1["1. Release trigger"]
        WAIT["Wait for a trigger<br/><small>WAIT</small>"]
        E1["e.g. tick 1: the run starts, the pool holds<br/>10 Orders and nothing is released yet.<br/>Later: tick 1040, Order 747 is done"]:::example
    end
    subgraph B2["2. Prioritise"]
        direction LR
        UPDATE["Take in new Orders<br/><small>UPDATE</small>"] --> PRIORITISE["Sort the pool<br/><small>PRIORITISE</small>"]
        E2["e.g. the StateModel has no new Orders, so the<br/>pool stays at 10. Strategy urgency: none of them<br/>is urgent, so the order is kept and Order 747 is first"]:::example
    end
    subgraph B3["3. Release gates"]
        direction LR
        NEXT_CANDIDATE["Pick the next Order<br/><small>NEXT_CANDIDATE</small>"] -- "found one" --> GATE_WIP["Room in the system?<br/><small>GATE_WIP</small>"]
        GATE_WIP -- "yes" --> GATE_DUEDATE["Planned start reached?<br/><small>GATE_DUEDATE</small>"]
        E3["e.g. Order 747 is picked. CONWIP limit 4:<br/>0 Orders are active, so there is room.<br/>It has no planned start, so it may go now"]:::example
    end
    subgraph B4["4. Release negotiation"]
        direction LR
        ENSURE_ORDER_AGENT["Start its Order Agent<br/><small>ENSURE_ORDER_AGENT</small>"] --> DISPATCH["Offer the Order<br/><small>DISPATCH</small>"] --> AWAIT_PROPOSAL["Wait for the answer<br/><small>AWAIT_PROPOSAL</small>"] --> RELEASE_OR_DEFER["Release or keep waiting<br/><small>RELEASE_OR_DEFER</small>"]
        E4["e.g. Order Agent 747 is started and gets the offer.<br/>It accepts, Order 747 is released in tick 1.<br/>Only 1 release per cycle: back to Wait, the next<br/>cycle starts at once and releases Order 748"]:::example
    end
    B0["0. Order pool initialisation<br/><small><i>e.g. at start the agent reads the StateModel:<br/>10 open Orders enter the pool</i></small>"] -. "once at the start" .-> WAIT
    B5["5. Completion handling<br/><small><i>e.g. tick 1040: Order 747 is delivered,<br/>one of 4 places is free again,<br/>Order 751 is released next</i></small>"] -. "an Order is done" .-> WAIT
    WAIT -- "trigger" --> UPDATE
    PRIORITISE --> NEXT_CANDIDATE
    GATE_DUEDATE -- "yes" --> ENSURE_ORDER_AGENT
    GATE_DUEDATE -- "not yet: skip it" --> NEXT_CANDIDATE
    RELEASE_OR_DEFER -- "may release more" --> NEXT_CANDIDATE
    NEXT_CANDIDATE -- "none left" --> WAIT
    GATE_WIP -- "no: full" --> WAIT
    RELEASE_OR_DEFER -- "enough for this cycle" --> WAIT
    classDef example fill:#FFF4E0,stroke:#FDA621,stroke-dasharray:4 3,color:#7A4A00,font-style:italic
```

<p class="ofact-caption">Figure 2: One release cycle: the states of the agent, framed by the tasks of Figure 1; tasks 0 and 5 start it. Orange: the t_shirt example.</p>

What each state does, in plain words (Table 1):

| State | What it does | In the example (tick 1) |
|---|---|---|
| **Wait for a trigger** (`WAIT`) | sleeps until something may change the release decision: an Order is done, a new Order appears in the StateModel, a held-back Order reaches its planned start, or the run starts; a cycle that stopped at its release limit goes on at once | the start of the run wakes it |
| **Take in new Orders** (`UPDATE`) | reads the Orders from the StateModel again and adds those that are neither delivered, nor released, nor already in the pool; Orders that enter the StateModel during the run are picked up here | nothing new: the 10 Orders are already in the pool |
| **Sort the pool** (`PRIORITISE`) | sorts the waiting Orders by the priority rule into the release sequence | by urgency; none is urgent, Order 747 stays first |
| **Pick the next Order** (`NEXT_CANDIDATE`) | takes the next Order of the sequence that is not released and not being offered right now | Order 747 |
| **Room in the system?** (`GATE_WIP`) | compares the Orders released and not yet done with the limit (work in process) | 0 of 4 places taken: yes |
| **Planned start reached?** (`GATE_DUEDATE`) | an Order with a planned start waits until that time; it is skipped for now, not dropped | no planned start set: yes |
| **Start its Order Agent** (`ENSURE_ORDER_AGENT`) | makes sure the Order has its own Order Agent, and starts one if not | Order Agent 747 is started |
| **Offer the Order** (`DISPATCH`) | sends the Order to its Order Agent and asks whether it can be fulfilled | call for proposal to Order Agent 747 |
| **Wait for the answer** (`AWAIT_PROPOSAL`) | waits for the Order Agent's answer, at most a set time | Order Agent 747 accepts |
| **Release or keep waiting** (`RELEASE_OR_DEFER`) | accepted: writes the release date into the Order and counts it as work in process; refused or no answer: the Order stays in the pool for a later cycle | Order 747 is released; only one release per cycle is set (`max_simultaneously_released: 1`), so the cycle ends and starts again at once |

<p class="ofact-caption">Table 1: The states of a release cycle with the example of tick 1.</p>

Still in tick 1, three more cycles release Orders 748, 749 and 750 the same way. In the fifth cycle 4 of 4 places are
taken, *Room in the system?* answers no, and the agent waits for a real trigger.

In tick 1040 Order 747 is done; *Completion handling* frees one place and wakes *Wait for a trigger*, and the next
cycle releases Order 751.

Code: `agents/order_pool.py`, `behaviours/order_pool.py`, `states/release.py`; settings: the `release` section of the
scenario file (`config/release_config.py`).

## 0. Order pool initialisation

**What happens.** At the start of the run the agent reads the Orders from the StateModel and puts every Order that is
not delivered yet into its pool. Orders that were already released before the start (e.g. when a run continues from a
recorded state) are counted as work in process again, so the release does not overfill the system.

**Example.** The 10 t_shirt Orders of the StateModel enter the pool; none is released yet, the work in process is 0.

Table 2 lists the settings of this task.

| Setting (`release.init`) | Meaning |
|---|---|
| `seed_orders` | take the Orders from the StateModel into the pool (default `true`) |
| `reconstruct_wip` | count Orders released before the start as work in process |

<p class="ofact-caption">Table 2: Settings of the order pool initialisation.</p>

## 1. Release trigger

**What happens.** The agent sleeps until something may change the release decision, then starts a release cycle.

- `mode: event` (default in the projects): it wakes on a completion report (*Completion handling*), on new Orders in the StateModel,
  on an answer of an Order Agent, and when the next planned start date of an Order is reached.
- `mode: periodic`: it checks every `interval` ticks.

A new Order only enters the pool here; whether it is released is decided by the gates (*Release gates*).

**Example.** The start of the run is the first impulse: the agent runs its first release cycle in tick 1.

Table 3 lists the settings of this task.

| Setting (`release.trigger`) | Meaning |
|---|---|
| `mode` | `event` or `periodic` |
| `interval` | ticks between two checks (`periodic` only) |

<p class="ofact-caption">Table 3: Settings of the release trigger.</p>

The run's end bounds are checked here as well (`release.termination`): `max_simulation_time` and
`max_released_orders` stop the releasing.

## 2. Prioritise

**What happens.** The agent takes new Orders from the StateModel into the pool and sorts the pool by a priority rule.
The sorted pool is the release sequence for this cycle.

**Where urgency comes from.** The agent does not compute urgency; it reads the attribute `urgent` of each Order in the
StateModel (`None` or 0: not urgent, 1: urgent, >1: more urgent). It is set when the Order is modelled or comes in
with the data (e.g. the column *Urgent* of the event log).

Table 4 lists the rules to choose from.

| Rule (`release.priority.strategy`) | Sorts by |
|---|---|
| `urgency` | the Order's `urgent` attribute (`None` counts as 0) |
| `due_date` | the planned delivery date |
| `fifo` | the order in which the Orders entered the pool |

<p class="ofact-caption">Table 4: Priority rules of the Order Pool Agent.</p>

`descending` turns the order around (ignored by `fifo`).

**Example.** `strategy: urgency, descending: true`: urgent Orders would come first. None of the 10 Orders is urgent,
so the sequence keeps the order of the StateModel and Order 747 is first.

??? vision "Vision: learned priority"
    The priority could also come from a learned score instead of a rule; only rules exist today.

## 3. Release gates

**What happens.** The agent walks along the sequence. For each candidate it asks two gates:

1. **Work in process gate** (for the whole system): is there room for one more Order? With `CONWIP` the answer is yes
   while the work in process is below `target_con_wip`. If not, the cycle ends and the agent waits for the next
   impulse.
2. **Due date gate** (for this Order): may it start already? With `PLANNED_START_DATE` an Order waits until its
   planned start date; with `IMMEDIATE` it may go at once. If not, only this candidate is skipped.

How the work in process is counted (`wip_measure`) (Table 5):

| `wip_measure` | Counts |
|---|---|
| `RELEASED_ORDERS_IN_PROGRESS` | Orders released but not completed (default) |
| `ACTIVE_ORDER_AGENTS` | Order Agents that hold a released Order |
| `OPEN_OPERATIONS` | VAPs of all released Orders that are still planned |

<p class="ofact-caption">Table 5: Ways to count the work in process.</p>

**Example.** `criterion: {type: CONWIP, target_con_wip: 4, wip_measure: ACTIVE_ORDER_AGENTS}`. In tick 1 the work in
process is 0, so Order 747 passes the gate. The cycle goes on in the same tick until 4 Orders are in
(747 to 750); the fifth waits.

??? vision "Vision: gates from a forecast"
    A gate could decide from a predicted load instead of a threshold; only thresholds exist today.

## 4. Release negotiation

**What happens.** For the candidate that passed the gates the agent

1. makes sure an Order Agent exists for it (one is created on the first release),
2. sends it a request to take the Order (`release_order`),
3. waits for the answer, at most `max_await_ticks`,
4. on acceptance releases the Order: it writes the release date into the Order (`release_date_actual`) and notes
   which Order Agent holds it; on refusal or without an answer it defers the Order, which stays in the pool.

`max_simultaneously_released` caps how many Orders one cycle releases; the next cycle follows in the same tick.

**Example.** Order 747 gets its Order Agent, which answers with a proposal; the Order Pool Agent accepts, the
Order is released in tick 1 and its Order Agent starts planning (see [Order Agent](order_agent.md)). Figure 3 shows the messages of this release.

```mermaid
sequenceDiagram
    participant OPA as Order Pool Agent
    participant OA as Order Agent
    OPA->>OA: cfp release_order (Order 747)
    OA-->>OPA: propose
    OPA->>OA: accept-proposal
    Note over OPA: release date written, Order counted as work in process
```

<p class="ofact-caption">Figure 3: Release of the example Order in tick 1.</p>

Table 6 lists the settings of this task.

| Setting (`release.execution`) | Meaning |
|---|---|
| `max_simultaneously_released` | Orders released per cycle |
| `max_await_ticks` | how long to wait for the Order Agent's answer |

<p class="ofact-caption">Table 6: Settings of the release negotiation.</p>

??? vision "Vision: a pool of competing Order Agents"
    With `oa_mode: pool` several Order Agents compete for the released Orders instead of one Order Agent per Order.
    It is wired in the Order Pool Agent and the Order Agent, but not run in a project yet. Open: when is an idle
    Order Agent stopped, and how does the pool grow or shrink?

## 5. Completion handling

**What happens.** When an Order Agent reports its Order as done, the Order leaves the pool and the work in process
drops by one. That is an impulse for *Release trigger*: a new release cycle starts. A failed Order is handled like a done one;
it does not go back into the pool.

**Example.** At tick 1040 Order 747 is delivered, the first of the four, and its Order Agent sends the completion report;
the work in process falls from 4 to 3 and the fifth Order (751) is released in the same tick. The run ends when all 10
Orders are done (mean lead time 1244 s).

??? vision "Vision: the delivery date in the Order"
    The release date is written into the Order (*Release negotiation*); the delivery date is not written by the agents yet. With
    it, KPIs and the work in process could be read from the StateModel instead of from the agents.

Detailed design: `ofact/twin/agent_control_v2/docs/concepts/order_pool_agent.md`.
