<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Resource Agent

A Resource Agent stands for **a station, an AGV, a warehouse or a worker**, or a group of them. It answers requests
for Processes its resources can run, plans them into its **local schedule** and reports when they start and finish.
All Resource Agents are the same class; they differ only in their resources and the Processes these offer.

**Example:** Order 747 of the t_shirt scenario (`t_shirt_v2.yaml`, run 2026-12-17), a black t-shirt with a basic
screen print (see [Order Agent](order_agent.md)). Three Resource Agents take part: the **screen printer**, the
**AGVs** that carry the main part (one agent per AGV) and the **main warehouse**.

## The tasks at a glance

Figure 1 shows the tasks of the Resource Agent in their order: in the middle each task with its question, on the left
what the agent does, on the right the example of Order 747. If the availability check finds everything, the entity
request is skipped.

<figure markdown>
![The tasks of the Resource Agent with what it does and the example of Order 747](../../../assets/imgs/agent_control_v2/resource_agent_tasks.svg){ width="1000" }
<p class="ofact-caption">Figure 1: The tasks of the Resource Agent. Orange italics: the example of Order 747.</p>
</figure>

Code: `agents/resource.py`, `behaviours/resource.py`, `agent_context/resource.py` (local schedule),
`services/process_organisation.py`, `services/availability_check.py`, `utils/transport_chain.py`; settings: the
`resource_agent` section of the scenario file (`config/agent_config.py`).

## 1. Process organisation

**What happens.** A request from an Order Agent names a Process, the main part and a time window. The agent checks

1. **Capability:** can one of its resources run the Process as main resource? If not, it refuses (`NOT_CAPABLE`).
2. **Resource group:** which resources are needed at the same time (e.g. station and carrier).
3. **Duration:** the estimate of the Process time model.
4. **Part demand:** which parts go in (from the transformation model) and whether the main part must stay on its
   carrier.

What a resource can do is worked out once when the agent starts, not for every request.

**A transport is a chain.** For a transport the agent builds a chain from the transition models: drive empty to the
origin (*access*), *loading*, the *transport* itself and, where needed, *unloading*. The chain is offered as one
window; the AGV refuses if the whole chain does not fit.

**Example.** The screen printer can run *produce black t shirt*; it takes 240 s and needs the black t-shirt as main
part on its carrier. For the transport, AGV 0 builds the chain *transport access* → *loading* → *main part transport*.

Table 1 shows the setting of this task.

| Setting (`resource_agent`) | Meaning |
|---|---|
| `max_branches_per_request` | alternative ways (resource models) offered per request (default 1) |

<p class="ofact-caption">Table 1: Setting of the process organisation.</p>

## 2. Availability check

**What happens.** The agent searches its local schedule for a free window of the needed duration:

- `time_preference`: `asap` takes the earliest window, `alap` the latest inside the request, `none` any.
- `commitment`: with `fix` the window must lie inside the requested one; with `estimate` it may also lie after it.

Then it checks the parts: is the main part at its resource, are the other parts that are to be planned in stock?
Parts with allocation mode `dispatched` are not checked; the simulation execution picks them at start.

If no window fits, the agent refuses (`NO_SLOT`). If something is missing, the request is **parked** and *Entity request*
asks for it.

**Example.** The screen printer is still free in tick 1, but the black t-shirt is in the main warehouse: the request
is parked.

Table 2 lists the settings of this task.

| Setting (`resource_agent`) | Default | Meaning |
|---|---|---|
| `negotiation.time_preference` | `asap` | which free window is taken |
| `negotiation.commitment` | `fix` | fixed window or estimate |
| `allocation_mode` | standard parts `dispatched`, rest `pre-planned` | who picks the concrete part or resource: the agent now, or the execution at start |

<p class="ofact-caption">Table 2: Settings of the availability check.</p>

## 3. Entity request

**What happens.** For what is missing the agent asks the Order Agent of the Order with one entity request per VAP
request: its items are all missing parts (equal types without a bound part merged with an amount), its destination
the station, its due tick the latest start of the Process (ADR 0064). The Order Agent organises the supply, e.g. as
transports (see [Order Agent](order_agent.md#4-supply-evaluation)), and answers with the time the last part arrives.
The agent accepts the best answer and resumes the parked request with a window from that time. If the parts cannot
all be supplied, it refuses the original request (`NO_SUPPLY`).

**Example.** The screen printer asks for the black t-shirt. The Order Agent lets the AGVs compete; AGV 0 wins and
promises the t-shirt at the printer by tick 124. The printer resumes its request with a window from 124.

??? vision "Vision: ResourceRequests for further resources"
    A Process can need several resources at the same time, e.g. a station and a worker. A further resource of
    another Resource Agent will be requested with a **ResourceRequest** that the Order Agent forwards to the owning
    Resource Agent. Not built yet: today such a resource must be `dispatched` (the execution assigns it at start);
    with `pre-planned` the Resource Agent refuses with a warning. A dispatched AGV also "jumps" to its box today;
    the travel to it is planned as a later measure. Two optional reactions exist as settings but are not read yet:
    shift the window when the supply comes late (`shift_window_on_late_supply`), try another way when nobody can
    supply (`try_alternative_on_no_supplier`).

## 4. Offer and commitment

**What happens.** The agent answers the Order Agent with the window it found. In the default mode (`confirmation`)
its answer is an acceptance; the Order Agent awards the earliest one. On the award the agent **books** the window in
its local schedule and creates the planned ProcessExecution. A reservation that is not awarded is released after
`reservation_hold_time`. If the Order Agent rejects or withdraws, the agent frees the window and cancels its own
sub-requests (e.g. the transport).

**Carrier binding.** An AGV agent that is awarded the first transport of an Order binds the AGV to that Order. Later
requests of the Order name it; other Orders get a refusal for that AGV until the main part is unloaded.

**Example.** The screen printer offers `[124, 364)` and is awarded. AGV 0 was awarded `[1, 124)` for its chain and is
now bound to Order 747: in the same tick it refuses Order 748 with `carrier_bound`. At tick 964 it offers the drive
back and *main part unloading* as one window `[964, 1030)`; the other AGVs refuse, they are not the bound carrier. The main
warehouse plans *customer delivery* (`[1030, 1040)`).

Table 3 lists the settings of this task.

| Setting (`resource_agent`) | Default | Meaning |
|---|---|---|
| `negotiation.response_mode` | `confirmation` | answer with accept / refuse |
| `proposals_per_request` | `1` | answers per request |
| `reservation_hold_time` | `5min` | how long a window is held without award |

<p class="ofact-caption">Table 3: Settings of the offer and commitment.</p>

??? vision "Vision: estimates and several offers"
    The market profile lets a Resource Agent send up to three offers and promise an estimate instead of a fixed
    reservation (`commitment: estimate`). Today only the availability check treats an estimate differently. Open:
    how long does a supplier keep capacity for a provisional selection, and who tells whom when an estimate will no
    longer be met?

## 5. Execution

**What happens.** The agent hands every planned ProcessExecution to the [change handler](../../change_handler.md); a
transport chain becomes one planned ProcessExecution per step. The simulation execution starts them when their
conditions hold (predecessor done, resource free, part present). The agent hears *started*, *finished* or *failed*
from the change handler, updates its local schedule and tells the Order Agent. If a step of a chain fails, the
agent cancels the other steps and reports the failure with its reason.

**Example.** Table 4 lists the ProcessExecutions of Order 747 and when they were executed.

| Resource Agent | ProcessExecution | Executed |
|---|---|---|
| AGV 0 | transport access → loading → main part transport | 1 → 58 → 60 → 124 |
| Screen printer | produce black t shirt | 124 → 364 |
| Screen printer | screen printing (basic) | 604 → 964 |
| AGV 0 | main part transport → main part unloading | 964 → 1028 → 1030 |
| Main warehouse | customer delivery | 1030 → 1040 |

<p class="ofact-caption">Table 4: Executed ProcessExecutions of Order 747.</p>

Figure 2 shows how the execution reports start and finish back to the agents.

```mermaid
sequenceDiagram
    participant SP as Screen printer RA
    participant CH as Change handler
    participant ENG as Simulation execution
    participant OA as Order Agent 747
    SP->>CH: planned "produce black t shirt" [124, 364)
    CH->>ENG: admit
    ENG-->>CH: started (124)
    CH-->>SP: started
    SP-->>OA: STARTED
    ENG-->>CH: finished (364)
    CH-->>SP: finished
    SP-->>OA: FINISHED
```

<p class="ofact-caption">Figure 2: Execution feedback of the first VAP of Order 747.</p>

??? vision "Vision: delay feedback"
    Agents learn about a delay only when a ProcessExecution fails. Planned: report delays early so that the agents
    can re-plan before something breaks (`recommit_on_deviation` exists but is not read yet).

Detailed design: `ofact/twin/agent_control_v2/docs/concepts/resource_agent.md`.
