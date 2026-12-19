<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Order Agent

The Order Agent represents **one Order (sales)** and makes sure it gets done in time. It turns the Order's features into
value-added Processes (VAPs), asks Resource Agents to run them one after the other, and answers Resource Agents that
need parts or a transport for its Order. It plans; it never executes anything itself.

**Example:** Order 747 of the t_shirt scenario (`t_shirt_v2.yaml`, run 2026-12-17), released by the
[Order Pool Agent](order_pool_agent.md) in tick 1: a **black t-shirt with a basic screen print**, delivered to the
customer. Its features are *basic printed t shirt* and *customer delivery*.

## One fulfilment path

The Order Agent answers two kinds of request: the **release** of its Order by the Order Pool Agent and the **supply**
of parts for a Resource Agent. Both arrive as the same *entity request* (`EntityRequestCFP`, ADR 0064):

- **items**: what is requested, each an entity type with an amount; an item can be bound to a concrete part (e.g. the
  main part) or to the Order;
- **destination**: the resources the items must reach, i.e. the last resource of the Processes;
- **due tick**: by when the items are needed.

The release is the Order with one item; its destination are the resources where the Order's last VAP can end. A
Resource Agent sends one request per VAP with all parts it misses there. Figure 1 shows the one path of the Order
Agent in the middle; on the left only what differs for an Order, on the right what differs for a supply, and the
messages to the Order Pool Agent and the Resource Agents.

<figure markdown>
![The fulfilment path of the Order Agent for an Order and a part supply](../../../assets/imgs/agent_control_v2/order_agent_fulfilment_path.svg){ width="1000" }
</figure>

<p class="ofact-caption">Figure 1: One fulfilment path; left what differs for an Order (sales), right for a part
supply. Orange italics: the example of Order 747; dashed lines: messages; grey: not built yet.</p>

The release is answered at step 1, steps 2 to 5 follow after the Order Pool Agent accepts. The supply starts inside
step 4 of the Order, while one VAP is negotiated:

- **a** The Order Agent asks a Resource Agent for the VAP.
- **b** The Resource Agent misses parts for it. It parks the VAP request and sends one supply request with all missing
  parts back to this Order Agent.
- **c** The Order Agent runs the supply through the steps: it finds the parts, orders their transports from other
  Resource Agents and answers with the arrival of the last part.
- **d** The Resource Agent continues the parked request and proposes a window after the delivery; the Order Agent
  accepts and moves on to the next VAP.

A set is all or nothing: if one part cannot be supplied, the whole request is refused, and the delivery time is the
arrival of the latest part.

**What is fixed when.** The Work Order fixes only which VAPs the Order needs and which come before others;
alternatives stay open. Everything else is decided as late as possible, during execution:

- **the order of the VAPs:** the next VAP is chosen among the eligible ones, by planned utilization (ADR 0037);
- **the station of a VAP** that can end at several stations: when it is requested; the station where the main part is
  planned to be, else one with free storage from which the next VAP can start, the least utilized;
- **the transports of the main part:** only when the Resource Agent of the next VAP misses it; it then sends a supply
  request (steps on the right of Figure 1).

What has no alternative needs no decision: a VAP with only one possible station runs there, its transport follows
from where the main part is. The steps that decide the answer are a service with one strategy per kind
(`services/fulfilment.py`: `SalesOrderFulfilment`, `PartSupplyFulfilment`); the behaviours only call it and send the
messages. What the agent knows about its Order is kept in the `OrderProgress` (VAP states, main part, carrier).

Code: `agents/order.py`, `behaviours/order.py`, `agent_context/order.py`, `services/fulfilment.py`,
`services/work_order_resolver.py`, `services/stock_provider.py`; settings: the `order_agent` section of the scenario
file (`config/agent_config.py`).

??? vision "Vision: the steps not built yet"
    - **Produce a part (2.0):** a missing part could get its own small Work Order, with the same steps again; this
      needs a bounded recursion (`max_recursion_depth`, `source_selection_strategy` exist in the configuration, but
      no agent reads them).
    - **Batch or split (3):** several requests for the same part type could be combined into one transport (e.g. a
      tugger train serving several stations), or one request split into parallel ones. Open: who combines, the Order
      Agent, the Order Pool Agent or the Resource Agent of the transport?
    - **Partial sets:** `kit_policy: partial` would deliver what is there and wait for the rest; today only
      `ALL_OR_NOTHING` is built.
    - **A set of Orders:** the release could carry several Orders as one set; an Order with several products would
      change the StateModel.
    - **Execution (4, 5):** the Work Order execution of the Order still lives in the behaviours, not in the service.

## 1. Fulfilment evaluation

**What happens.** The Order Pool Agent asks the Order Agent to take an Order (`release_order`). The agent checks
whether it can do it and answers with a proposal or a refusal. Today the check is a rule: the Order is always
accepted. After the Order Pool Agent's acceptance the agent goes on with *Work Order resolution*.

**Example.** In tick 1 the Order Agent of Order 747 receives the request, proposes, and the Order Pool Agent accepts.

Table 1 shows the setting of this step.

| Setting (`order_agent`) | Meaning |
|---|---|
| `feasibility_strategy` | how the check is made; `rule` (default) |

<p class="ofact-caption">Table 1: Setting of the fulfilment evaluation.</p>

??? vision "Vision: other decision strategies"
    The feasibility check can be set to `rule`, `preference` or `ml`; only `rule` is implemented, any other value
    raises `NotImplementedError`. Planned is a check that estimates the completion time before accepting.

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

Table 2 shows the setting of this step.

| Setting (`order_agent`) | Meaning |
|---|---|
| `plan_depth` | how far the agent plans; `processes_only` (default): VAP by VAP |

<p class="ofact-caption">Table 2: Setting of the Work Order resolution.</p>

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

**Example.** Figure 3 shows the messages for the first two VAPs, Table 3 the ticks of the whole Order.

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

<p class="ofact-caption">Table 3: Order 747 tick by tick.</p>

Table 4 lists the settings of this step.

| Setting (`order_agent`) | Default | Meaning |
|---|---|---|
| `request_timing.depth_n` | `1` | VAPs requested ahead; `null` = all at once |
| `request_timing.anchor` | `start` | event of the current VAP that triggers the next request: `commit`, `start`, `end_minus_lead_time` |
| `parallelism` | `1` | VAPs planned but not started at the same time |
| `retry_budget` | `1` | tries per VAP (t_shirt: 2) |
| `retry_shift` | `1min` | how much later a retry asks |
| `vap_selection_rule` | `id` | which eligible VAP first; `least_utilized` asks the least planned resource first |

<p class="ofact-caption">Table 4: Settings of the Work Order execution.</p>

### Your own offer rating

The Order Agent rates offers by their start: the earliest window gets rating 1, the others 0, an offer it cannot use
−1. Suppose you want the **earliest end** instead. You override one hook
(see [Agent architecture](agent_architecture.md#changing-a-decision)) and leave everything else as it is:

```python
from ofact.twin.agent_control_v2.behaviours.order import OrderEvaluateProposals


class EarliestEndEvaluation(OrderEvaluateProposals):
    """Rates the offer that finishes first highest."""

    def evaluate_proposals_fn(self, cfp, proposal_statuses) -> None:
        for status in proposal_statuses:
            status.rating = 0
        best = min(
            proposal_statuses,
            key=lambda status: status.proposal.proposed_tick_window[1],
        )
        best.rating = 1
```

The state machine still listens, collects, sends accept / reject and records everything in the
`NegotiationProgress`; only the decision changed. Your class replaces `OrderEvaluateProposals` where the Order Agent
adds its behaviours (`agents/order.py`).

This is a sketch to show where the decision sits. The real `OrderEvaluateProposals` also filters offers it cannot use;
keep that part when you build on it.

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

**What happens.** A Resource Agent that is asked for a VAP (step 4 of the Order) may find that parts are missing, e.g. the main
part is not at the station. It parks the VAP request and asks the Order Agent for all missing parts in one supply
request. The Order Agent runs it through the steps of the [fulfilment path](#one-fulfilment-path); Table 5 lists them
for the supply.

| Step | What the agent does | In the code |
|---|---|---|
| **1 In stock?** | finds where each part is, or will be after the Order's committed transports; a part already at the destination needs nothing | `PartSupplyFulfilment.in_stock` |
| **2.0 Produce** | a part that is nowhere would have to be produced: not built, the request is refused | refusal `NOT_IN_STOCK` |
| **2.1 Transport** | the transport Process from where the part is to the destination | `StockProvider.transport_process`; none: refusal `NO_TRANSPORT` |
| **3 Resolve** | one transport per part, no batching | `PartSupplyFulfilment.resolve` |
| **4 Execute** | requests each transport from the Resource Agents that can move the part (e.g. AGVs), awards the best and answers with the arrival of the latest part; the transports become binding when the supply is awarded | transport requests as children of the supply request |
| **5 Complete** | notes the result of each transport when it is executed | `SupportProcess` state `COMPLETED` or `FAILED` |

<p class="ofact-caption">Table 5: The steps of a supply request.</p>

All parts are checked before any transport is requested: if one cannot be supplied, the request is refused without
transports. If the part has to stay on its carrier (`keep_on_carrier`), the first transport also **binds the carrier**
to the Order: every later request names it, so the t-shirt stays on the same AGV until it is unloaded.

**Example.** The screen printer asks for the black t-shirt (1: it is in the main warehouse). The transport Process
leads from the warehouse to the screen printer by AGV (2.1, 3). AGV 0 wins the transport, the t-shirt arrives at tick
124, and the screen printer can propose its window (4). When the transport is executed, its result is recorded (5).
AGV 0 is bound to Order 747 until *main part unloading*.

??? vision "Vision: supply as a full cycle"
    - **Completion report (5):** today the result is only recorded; the asking Resource Agent learns of the arrival
      through the execution. A report to it would close the step like *Order completion* does.
    - **Same building blocks:** the supply could reuse the states of the Order steps (Work Order resolution, execution, completion) instead of its own code.
    - **Supply rules:** `shift_window_on_late_supply` and `try_alternative_on_no_supplier` can be set, but the
      agents do not read them yet.
    - Producing parts, batching and partial sets: see the vision of the [fulfilment path](#one-fulfilment-path).

## 5. Order completion

**What happens.** When all VAPs are done, or one has failed for good, the agent sets the outcome (`DONE` or `FAILED`)
and sends a completion report to the Order Pool Agent. A failure names the VAP and its reason. Then the agent goes
idle.

**Example.** *Customer delivery* finishes at tick 1040: Order 747 is done after 1039 s. The completion report frees a
place for the next Order (see the [Order Pool Agent](order_pool_agent.md#5-completion-handling)).

Detailed design: `ofact/twin/agent_control_v2/docs/concepts/order_agent.md`.
