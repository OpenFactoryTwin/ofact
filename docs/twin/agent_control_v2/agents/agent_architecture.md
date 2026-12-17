<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Agent architecture

The goal of the architecture is **modularity**: an agent is not written in one piece but assembled from building blocks.
The blocks sit on three levels, and each level is built from the one below:

1. **Agent**: wires everything together. It registers its behaviours and holds its context.
2. **Behaviours and context**: a behaviour is one task of the agent, e.g. answering requests; the context is what the
   agent knows, e.g. its negotiations and its schedule.
3. **States and services**: the smallest reusable blocks. A state is one step of a behaviour (listen, evaluate, send),
   a service one calculation (duration, availability, plan).

A new decision or a new kind of agent therefore means adding or exchanging a block, not rewriting the agent. And you
can change a decision without touching the message handling, or test a service without starting an agent.

**Example.** The Resource Agent registers four behaviours in its setup (`agents/resource.py`), among them
`ResourceCFPResponder`, which answers requests, and `ResourceExecutionBehaviour`, which hands the plan to the
execution and reports start and finish. The release cycle of the Order Pool Agent is one behaviour built from ten
states such as `WaitState` and `GateWipState` (`states/release.py`).

Figure 1 shows the three levels and how the blocks use each other.

<figure markdown>
![The three levels of an agent: the agent registers behaviours and holds the context; behaviours consist of states, call services and read and write the context; states read and write the context](../../../assets/imgs/agent_control_v2/agent_levels.svg){ width="720" }
</figure>

<p class="ofact-caption">Figure 1: The three levels of an agent: each level is assembled from the one below.</p>

Only the context holds state. The agent creates it in its setup and holds it, e.g. one `LocalSchedule` per resource;
behaviours and their states read and write it through the agent (e.g. `self.agent.negotiation_progress` in
`states/common.py`). Services only calculate and hold nothing. Behaviours call them; the agent calls them only in its
setup, e.g. the Resource Agent derives the process capabilities of its resources before any behaviour runs.

!!! warning "Known deviation (R-35)"
    The Resource Agent still calls services outside its setup. `submit_plan_process_executions` builds the planned
    ProcessExecutions and is used by one behaviour only (`ResourceProposalReaction`); `stock_count` is passed as a
    function into the availability check. Both are recorded as technical debt
    [R-35](../../../architecture/11-risks-technical-debt.md); moving the plan building out of the agent class is task
    T-0357.

Table 1 names the folder of each block with an example.

| Level | Block | Folder | Example |
|---|---|---|---|
| 1 | Agent | `agents/` | `ResourceAgent` |
| 2 | Behaviour | `behaviours/` | `ResourceCFPResponder` |
| 2 | Context | `agent_context/` | `NegotiationProgress`, `OrderProgress`, `LocalSchedule` |
| 3 | State | `states/` | `LinearState`, `BranchingState` |
| 3 | Service | `services/` | `availability_check.py`, `execution_planning.py` |

<p class="ofact-caption">Table 1: The building blocks of an agent in the code.</p>

## Behaviours and states (levels 2 and 3)

A negotiation has two sides. The side that asks is the **initiator**, the side that answers the **participant**. Each
side is split into two behaviours, so an agent can run many negotiations at the same time. Table 2 names the two behaviours of each side.

| Role | Behaviour 1 | Behaviour 2 |
|---|---|---|
| Initiator | send a CFP (`InitiatorSendCFPBehaviour`) | collect and rate the proposals (`InitiatorEvaluateProposalsBehaviour`) |
| Participant | answer a CFP (`ParticipantCFPResponseBehaviour`) | react to accept / reject (`ParticipantProposalResponseBehaviour`) |

<p class="ofact-caption">Table 2: The behaviours of initiator and participant.</p>

Figures 2 and 3 show the two most important behaviours, with the transitions as they are in the code.

```mermaid
stateDiagram-v2
    direction LR
    state "Participant: answer a CFP" as P {
        [*] --> IDLE
        IDLE --> LISTEN: woken
        LISTEN --> EVALUATE: CFP received
        EVALUATE --> BUILD: eval_cfp_fn = True
        EVALUATE --> IDLE: refuse or defer
        BUILD --> SEND: build_proposal_fn
        SEND --> IDLE
        IDLE --> [*]: run ends
    }
```

<p class="ofact-caption">Figure 2: Participant: answering a call for proposals.</p>

```mermaid
stateDiagram-v2
    direction LR
    state "Initiator: rate the proposals" as I {
        [*] --> IDLE
        IDLE --> LISTEN: woken
        LISTEN --> COLLECT: proposal received
        COLLECT --> IDLE: still waiting for answers
        COLLECT --> EVALUATE: all answers in
        EVALUATE --> SEND: evaluate_proposals_fn
        EVALUATE --> IDLE: nothing to decide
        SEND --> IDLE: accept / reject sent
        IDLE --> [*]: run ends
    }
```

<p class="ofact-caption">Figure 3: Initiator: rating the proposals.</p>

The generic behaviours know nothing about Orders or resources. The domain logic is plugged in through a few
**hook methods** (Table 3):

| Generic behaviour | Hook you implement | Resource Agent uses it for | Order Agent uses it for |
|---|---|---|---|
| `ParticipantCFPResponseBehaviour` | `eval_cfp_fn(cfp)` → `True` offer, `False` refuse, `None` defer | *Process organisation* to *Entity request*: can I run this Process, do I need parts? | block 4: can I supply this part? |
| | `build_proposal_fn(cfp)` | the offered time window | the delivery time |
| `ParticipantProposalResponseBehaviour` | `handle_accepted(cfp, proposal)` | plan the ProcessExecution | commit the supply |
| `InitiatorEvaluateProposalsBehaviour` | `evaluate_proposals_fn(cfp, proposal_statuses)` | rate supply offers | rate resource offers |

<p class="ofact-caption">Table 3: Hook methods and what the agents use them for.</p>

## Example: your own offer rating

The Order Agent rates offers by their start: the earliest window gets rating 1, the others 0, an offer it cannot use
−1. Suppose you want the **earliest end** instead. You override one hook and leave everything else as it is:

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

??? vision "Vision: learning and robust negotiation"
    - **Learning and hybrid agents:** decisions are rule-based today; the hooks above are where a learned model
      (e.g. reinforcement learning) or a hybrid would plug in, to compare them with heuristics on the same scenarios.
    - **Robust negotiation:** agents assume that partners always answer; there is no timeout for a missing answer.
      This is needed for distributed or real operation.

## Context (level 2): what the agent remembers

Figure 4 shows what Order Agents and Resource Agents keep in their context.

```mermaid
flowchart LR
    subgraph OA["Order Agent context"]
        NP1["NegotiationProgress<br/><small>every CFP and proposal, append only</small>"]
        OP["OrderProgress<br/><small>VAP states of the Order</small>"]
    end
    subgraph RA["Resource Agent context"]
        NP2["NegotiationProgress"]
        LS["LocalSchedule<br/><small>booked windows per resource</small>"]
    end
```

<p class="ofact-caption">Figure 4: What Order Agents and Resource Agents remember.</p>

A VAP of an Order moves through the states of Figure 5 (`OrderProgress`).

```mermaid
stateDiagram-v2
    direction LR
    PENDING --> ELIGIBLE: predecessors done
    ELIGIBLE --> REQUESTED: CFP sent
    REQUESTED --> EXECUTING: offer accepted
    EXECUTING --> COMPLETED: finished
    REQUESTED --> ELIGIBLE: no offer, retry
    EXECUTING --> ELIGIBLE: failed, retry
    REQUESTED --> FAILED: retry budget used up
    EXECUTING --> FAILED: retry budget used up
```

<p class="ofact-caption">Figure 5: Life cycle of a VAP in the OrderProgress.</p>

The behaviours stay stateless: when a behaviour wakes up, it reads the context, decides, and writes the result back.

## Services (level 3): the calculations

Table 4 lists the services, what they calculate and who uses them.

| Service | What it calculates | Used by |
|---|---|---|
| `work_order_resolver.py` | the priority chart of VAPs from the Order's features | Order Agent, *Work Order resolution* |
| `process_organisation.py` | duration, required parts, carrier of a Process | Resource Agent, *Process organisation* |
| `availability_check.py` | the earliest free window on the resource | Resource Agent, *Availability check* |
| `stock_provider.py` | where parts are, which transport brings them | Order Agent, *Supply evaluation* |
| `execution_planning.py` | the planned ProcessExecutions of a booking | Resource Agent, *Offer and commitment* |
| `planned_utilization.py` | how busy a resource is planned to be | Order Agent, VAP order (option) |

<p class="ofact-caption">Table 4: The services of the agents.</p>

Services are plain functions and classes. They can be tested without an agent, which is why most of the test suite
(`ofact/twin/agent_control_v2/tests/`) runs fast.

## Time

No agent reads a clock directly. Each behaviour tells the **time provider** when it wants to be woken; the time
provider collects these wishes and asks the simulation clock once per agent and tick. The clock moves on only when all
agents wait, so the simulation never skips a decision.
