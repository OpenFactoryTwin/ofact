<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Order Agent

The Order Agent represents **one Order** and makes sure it gets done in time. It turns the Order's features into
value-added Processes (VAPs), asks Resource Agents to run them one after the other, and answers Resource Agents that
need parts or a transport for its Order. It plans; it never executes anything itself.

**Example:** Order 747 of the t_shirt scenario (`t_shirt_v2.yaml`, run 2026-12-17), released by the
[Order Pool Agent](order_pool_agent.md) in tick 1: a **black t-shirt with a basic screen print**, delivered to the
customer. Its features are *basic printed t shirt* and *customer delivery*.

## The tasks at a glance

Figure 1 shows the tasks of the Order Agent and how they follow each other.

```mermaid
flowchart LR
    O1["1. Fulfilment evaluation"] --> O2["2. Work Order resolution"] --> O3["3. Work Order execution"] --> O5["5. Order completion"]
    O4["4. Supply evaluation"] -. "parts, transport" .- O3
```

<p class="ofact-caption">Figure 1: The tasks of the Order Agent.</p>

Table 1 summarises each task with the example of Order 747.

| Task | What the agent does | In the example |
|---|---|---|
| 1 Fulfilment evaluation | checks whether it can take the Order | accepts Order 747 in tick 1 |
| 2 Work Order resolution | turns the features into a priority chart of VAPs | four VAPs, from producing the t-shirt to the delivery |
| 3 Work Order execution | requests the VAPs one after the other | screen printer, then AGV 0 and the warehouse |
| 4 Supply evaluation | answers a Resource Agent that needs a part or a transport | the t-shirt is brought from the warehouse by AGV 0 |
| 5 Order completion | reports the finished Order | completion report at tick 1040 |

<p class="ofact-caption">Table 1: The tasks of the Order Agent with the example.</p>

*Fulfilment evaluation* answers the Order Pool Agent, *Supply evaluation* answers Resource Agents; the other tasks are the agent's own work on its
Order. What the agent knows about its Order is kept in the `OrderProgress` (VAP states, main part, carrier).

Code: `agents/order.py`, `behaviours/order.py`, `agent_context/order.py`, `services/work_order_resolver.py`,
`services/stock_provider.py`; settings: the `order_agent` section of the scenario file (`config/agent_config.py`).

## 1. Fulfilment evaluation

**What happens.** The Order Pool Agent asks the Order Agent to take an Order (`release_order`). The agent checks
whether it can do it and answers with a proposal or a refusal. Today the check is a rule: the Order is always
accepted. After the Order Pool Agent's acceptance the agent goes on with *Work Order resolution*.

**Example.** In tick 1 the Order Agent of Order 747 receives the request, proposes, and the Order Pool Agent accepts.

Table 2 shows the setting of this task.

| Setting (`order_agent`) | Meaning |
|---|---|
| `feasibility_strategy` | how the check is made; `rule` (default) |

<p class="ofact-caption">Table 2: Setting of the fulfilment evaluation.</p>

??? vision "Vision: other decision strategies"
    The feasibility check can be set to `rule`, `preference` or `ml`; only `rule` is implemented, any other value
    raises `NotImplementedError`. Planned is a check that estimates the completion time before accepting. Open:
    should the two fulfilment evaluations (*Fulfilment evaluation* and *Supply evaluation*) be merged?

## 2. Work Order resolution

**What happens.** The agent turns the Order's features into the work to do:

1. Features that are an option not chosen (e.g. "no gift wrap") need no Process and are marked done.
2. Every chosen feature is mapped to its VAPs.
3. The VAPs are put into a **priority chart**: which VAP must come before which. The chart is the same for all Orders
   with the same features, so it is built once and reused.
4. In the `OrderProgress` the first VAPs become *eligible*, the others *pending*.

If a chosen feature has no VAP, the Order fails at once and is reported in *Order completion*.

**Example.** The two features of Order 747 give four VAPs in this order (Figure 2):

```mermaid
flowchart LR
    V1["produce black t shirt"] --> V2["screen printing (basic)"] --> V3["main part unloading"] --> V4["customer delivery"]
```

<p class="ofact-caption">Figure 2: Priority chart of Order 747.</p>

Table 3 shows the setting of this task.

| Setting (`order_agent`) | Meaning |
|---|---|
| `plan_depth` | how far the agent plans; `processes_only` (default): VAP by VAP |

<p class="ofact-caption">Table 3: Setting of the Work Order resolution.</p>

## 3. Work Order execution

**What happens.** The agent works through the priority chart:

1. **Prepare the Order once.** It reserves the **main part** (the workpiece, here a black t-shirt from the warehouse);
   every later request names it. If a carrier is needed, the first transport binds it to the Order (see *Supply evaluation*).
2. **Request a VAP.** For an eligible VAP it finds the Resource Agents that offer the Process and sends them a
   request with a time window.
3. **Award.** It takes the best answer (the earliest start) and rejects the others. The Resource Agent plans the
   ProcessExecution.
4. **Track.** Start and finish come back from the Resource Agent. When a VAP starts, the next one may be requested;
   when it finishes, its successors become eligible.
5. **Retry.** If no Resource Agent can take the VAP, the agent asks again later (`retry_shift`), at most `retry_budget`
   times; then the VAP and the Order fail.

**When is the next VAP requested?** By default when the current VAP **starts** (`depth_n: 1`, `anchor: start`), with a
window from the expected end of the current VAP. `parallelism` (default 1) allows at most one VAP that is planned but
not started, so the main part does not get two stations at the same time.

**Example.** Figure 3 shows the messages for the first two VAPs, Table 4 the ticks of the whole Order.

```mermaid
sequenceDiagram
    participant OA as Order Agent 747
    participant SP as Screen printer RA
    participant AGV as AGV RAs
    OA->>SP: request "produce black t shirt"
    SP->>OA: the t-shirt is not here: supply it (*Supply evaluation*)
    OA->>AGV: request transport warehouse → screen printer
    AGV-->>OA: AGV 0 offers, is awarded
    OA-->>SP: t-shirt arrives at 124 on AGV 0
    SP-->>OA: window [124, 364), awarded
    Note over SP: tick 124: produce starts
    OA->>SP: request "screen printing (basic)" from 364
    SP-->>OA: window [604, 964): [364, 604) is taken by Order 749
```

<p class="ofact-caption">Figure 3: The first two VAPs of Order 747.</p>

| Tick | What happens to Order 747 |
|---|---|
| 1–124 | AGV 0 drives to the warehouse, loads the t-shirt and brings it to the screen printer |
| 124–364 | VAP *produce black t shirt* on the screen printer |
| 364–604 | waits: the printer runs the first VAP of Order 749, which had asked earlier |
| 604–964 | VAP *screen printing (basic)* |
| 964–1028 | AGV 0 brings the t-shirt back to the warehouse |
| 1028–1030 | VAP *main part unloading* |
| 1030–1040 | VAP *customer delivery* at the warehouse |

<p class="ofact-caption">Table 4: Order 747 tick by tick.</p>

Table 5 lists the settings of this task.

| Setting (`order_agent`) | Default | Meaning |
|---|---|---|
| `request_timing.depth_n` | `1` | VAPs requested ahead; `null` = all at once |
| `request_timing.anchor` | `start` | event of the current VAP that triggers the next request: `commit`, `start`, `end_minus_lead_time` |
| `parallelism` | `1` | VAPs planned but not started at the same time |
| `retry_budget` | `1` | tries per VAP (t_shirt: 2) |
| `retry_shift` | `1min` | how much later a retry asks |
| `vap_selection_rule` | `id` | which eligible VAP first; `least_utilized` asks the least planned resource first |

<p class="ofact-caption">Table 5: Settings of the Work Order execution.</p>

??? vision "Vision: offers instead of accept / refuse (market profile)"
    With `negotiation.response_mode: proposal` the Resource Agents answer with offers, and the Order Agent awards the
    best one. The setting exists but is not read yet; today a Resource Agent accepts or refuses. Planning all VAPs up
    front (`plan_depth: full_network_plan`) is prepared as well. Open: when does the Order Agent accept a weaker offer,
    e.g. a later slot or an estimate instead of a fixed promise?

    Figure 4 shows how such a negotiation between one Order Agent and two Resource Agents would run.

    ```mermaid
    sequenceDiagram
        participant OA as Order Agent
        participant RA1 as Resource Agent 1
        participant RA2 as Resource Agent 2
        OA->>RA1: CFP
        OA->>RA2: CFP
        RA1-->>OA: offer, estimate [100, 400)
        RA2-->>OA: offer, estimate [80, 450)
        Note over OA: rate the offers (rule, preference or a learned model)
        OA->>RA2: award
        OA->>RA1: reject
    ```

    <p class="ofact-caption">Figure 4: Target negotiation of the market profile.</p>

## 4. Supply evaluation

**What happens.** A Resource Agent that is asked for a VAP may find that something is missing, e.g. the part is not at
the station. It asks the Order Agent for a supply. The agent

1. looks up where the part is (stock provider),
2. if it is elsewhere, requests a **transport** from the Resource Agents that can move it (e.g. AGVs) and awards the
   best one,
3. answers the asking Resource Agent with the time the part will arrive.

If the part has to stay on its carrier (`keep_on_carrier`), the first transport also **binds the carrier** to the
Order: every later request names it, so the t-shirt stays on the same AGV until it is unloaded.

**Example.** The screen printer asks for the black t-shirt. It is in the main warehouse, so the agent requests a
transport; AGV 0 wins and the t-shirt arrives at tick 124. AGV 0 is bound to Order 747 until *main part unloading*.

Table 6 lists the settings of this task.

| Setting (`order_agent`) | Meaning |
|---|---|
| `max_recursion_depth` | how deep a missing part may be produced by further Orders (default 5) |
| `source_selection_strategy` | which stock or resource is chosen; `rule` |

<p class="ofact-caption">Table 6: Settings of the supply evaluation.</p>

??? vision "Vision: supply rules"
    `kit_policy: partial` (deliver part of a kit), `shift_window_on_late_supply` and `try_alternative_on_no_supplier`
    can be set, but the agents do not read them yet. Open: who bundles several parts into one request, the Order Pool
    Agent or the Order Agent?

## 5. Order completion

**What happens.** When all VAPs are done, or one has failed for good, the agent sets the outcome (`DONE` or `FAILED`)
and sends a completion report to the Order Pool Agent. A failure names the VAP and its reason. Then the agent goes
idle.

**Example.** *Customer delivery* finishes at tick 1040: Order 747 is done after 1039 s. The completion report frees a
place for the next Order (see the [Order Pool Agent](order_pool_agent.md#5-completion-handling)).

Detailed design: `ofact/twin/agent_control_v2/docs/concepts/order_agent.md`.
