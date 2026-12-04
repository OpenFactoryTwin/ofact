<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Configurations — little vs. much planning

The same order under three configurations. Example order: two VAPs in
sequence (VAP 1 → VAP 2). VAP 1 needs a part that is not at the station.

Config fields: `config/agent_config.py`. Request attributes: `request_types.md`.
Behaviours and their FSM states: `behaviours.md`. Context states: `context.md`.

## Comparison

| | **A · Minimal communication** | **C · Default** | **B · Maximal planning** |
|---|---|---|---|
| `oa_mode` | `per_order` | `per_order` | `pool` (2 OAs compete) |
| `response_mode` | `none` (binding, no answer) | `confirmation` (accept / refuse) | `proposal` (offer → award / reject) |
| `commitment` | `fix` | `fix` | `estimate` (ML-capable) |
| Request timing | depth 0 (next VAP after completion) | depth 1 (one VAP ahead) | full plan (all VAPs up front) |
| Allocation (parts, further resources) | all `dispatched` (execution picks) | standard parts `dispatched`, rest `pre-planned` | all `pre-planned` |
| Candidates per request | 1 | 1 | 2 (`proposals_per_request`) |
| Backflows | off | off | on |
| Decisions | Rule | Rule | ML |
| **Messages for the example** | **6** | **≈ 15** | **≈ 60** |
| Where the risk lies | execution (waits, `PeFailed`) | balanced | planning effort |
| Preset | — (more extreme than `fast_profile`) | ≈ `fast_profile()` | ≈ `market_profile()` |

The growth in B is multiplicative: every request goes to N candidates
(N offers, 1 award, N−1 rejects), and every nested sub-request repeats this
per candidate. With N = 2 and one supply level, VAP 1 alone needs about 40
messages.

## How to read the notes

Each note shows `Behaviour · FSM states` and, after `|`, the context state change:

| Context object | States |
|---|---|
| VAP instance (`OrderProgress`) | `ELIGIBLE → REQUESTED → EXECUTING → COMPLETED` |
| Job (`ResourceState`) | `RESERVED → PENDING → EXECUTING → DONE` |
| Process execution (engine) | `ADMITTED → READY → (RELOCATING) → RUNNING → DONE` |

States marked **(new)** do not exist yet; see "What the states need" at the end.

---

## A · Minimal communication (little planning)

No negotiation, no reservations. The OA sends each process once, the RA
executes it, the execution picks parts and further resources (`dispatched`).

```mermaid
sequenceDiagram
    participant OPA as OrderPoolAgent
    participant OA as OrderAgent
    participant RA as ResourceAgent (station)
    participant ENV as Execution

    Note over OPA: ReleaseFSM · WAIT → UPDATE → PRIORITISE → NEXT_CANDIDATE → GATE_WIP → GATE_DUEDATE → ENSURE_ORDER_AGENT → DISPATCH
    OPA->>OA: PartRequest list (none: binding)
    Note over OPA: ReleaseFSM · RELEASE_OR_DEFER (AWAIT_PROPOSAL skipped) → WAIT
    Note over OA: CFPResponder · LISTEN → EVALUATE → COMMIT (new) | order record created, VAP 1 ELIGIBLE

    Note over OA: WorkOrderExecution · REQUEST | VAP 1 REQUESTED → EXECUTING (none: no award round)
    OA->>RA: ProcessExecutionRequest VAP 1 (none)
    Note over RA: CFPResponder · LISTEN → EVALUATE → COMMIT (new) | Job PENDING
    Note over RA: ExecutionBehaviour · DISPATCH | Job EXECUTING
    RA->>ENV: plan-PE VAP 1 (part left open)
    Note over ENV: ADMITTED → READY → RELOCATING → RUNNING · Dispatcher picks and relocates the part
    ENV-->>RA: actual-PE
    Note over RA: ExecutionBehaviour · REPORT | Job DONE
    RA-->>OA: ExecutionResult VAP 1
    Note over OA: WorkOrderExecution · TRACK | VAP 1 COMPLETED, VAP 2 ELIGIBLE

    Note over OA: WorkOrderExecution · REQUEST | VAP 2 REQUESTED → EXECUTING
    OA->>RA: ProcessExecutionRequest VAP 2 (none)
    Note over RA: CFPResponder · COMMIT (new) → ExecutionBehaviour · DISPATCH
    RA->>ENV: plan-PE VAP 2
    ENV-->>RA: actual-PE
    RA-->>OA: ExecutionResult VAP 2
    Note over OA: WorkOrderExecution · TRACK → CLOSE | VAP 2 COMPLETED, outcome DONE
    OA-->>OPA: CompletionReport (DONE)
    Note over OPA: CompletionBehaviour · HANDLE | release_requested → ReleaseFSM · WAIT
```

---

## B · Maximal planning

Everything is negotiated before execution starts. Planning travels upward
(an offer only once all sub-requests are covered), commitment travels downward
(award → confirm sub-requests). Drawn with **one** candidate per request; each
request actually goes to two candidates (×2: one award, one reject).

```mermaid
sequenceDiagram
    participant OPA as OrderPoolAgent
    participant OA as OrderAgent (pool)
    participant RA as ResourceAgent (station)
    participant AGV as ResourceAgent (AGV)
    participant ENV as Execution

    rect rgb(230, 224, 248)
    Note over OPA,OA: Release (×2 OAs)
    Note over OPA: ReleaseFSM · … → DISPATCH (spawns OrderReleaseSendCFP · STORE → LOOKUP → SEND)
    OPA->>OA: PartRequest list (proposal)
    Note over OA: CFPResponder · LISTEN → EVALUATE (ML estimate) → BUILD → SEND
    OA-->>OPA: offer: done by t, 90 %
    Note over OPA: ReleaseEvaluateProposals · LISTEN → COLLECT → EVALUATE → SEND · ReleaseFSM · AWAIT_PROPOSAL → RELEASE_OR_DEFER
    OPA->>OA: award
    Note over OA: ProposalReaction · LISTEN → REACT | order record created, VAP 1 + VAP 2 planned
    end

    rect rgb(220, 233, 247)
    Note over OA,AGV: Full plan: VAP 1 (×2 RAs)
    Note over OA: WorkOrderExecution · REQUEST (spawns OrderInitiateCFP) | VAP 1 REQUESTED
    OA->>RA: ProcessExecutionRequest VAP 1
    Note over RA: CFPResponder · EVALUATE → None (defer): part missing → spawns ResourceInitiateCFP
    RA->>OA: PartRequest (×2 OAs)
    Note over OA: CFPResponder · EVALUATE → None (defer): transport needed → spawns OrderInitiateCFP
    OA->>AGV: ProcessExecutionRequest transport (×2 AGVs)
    Note over AGV: CFPResponder · EVALUATE → BUILD → SEND | Job RESERVED
    AGV-->>OA: offer: transport 9:40–9:50
    Note over OA: EvaluateProposals · COLLECT → EVALUATE · CFPResponder · EVALUATE (children covered) → BUILD → SEND
    OA-->>RA: offer: part at station by 9:50
    Note over RA: EvaluateProposals · EVALUATE · CFPResponder · EVALUATE (children covered) → BUILD → SEND | Job RESERVED
    RA-->>OA: offer: VAP 1 10:00–10:20
    Note over OA: EvaluateProposals · COLLECT → EVALUATE → SEND · WorkOrderExecution · DECIDE | VAP 1 EXECUTING
    OA->>RA: award VAP 1
    Note over RA: ProposalReaction · REACT | Job PENDING · commitment travels downward
    RA->>OA: award supply
    Note over OA: ProposalReaction · REACT | supply branch committed
    OA->>AGV: award transport
    Note over AGV: ProposalReaction · REACT | Job PENDING
    end

    rect rgb(220, 233, 247)
    Note over OA,RA: Full plan: VAP 2 (×2 RAs)
    OA->>RA: ProcessExecutionRequest VAP 2
    Note over RA: CFPResponder · EVALUATE → BUILD → SEND | Job RESERVED
    RA-->>OA: offer: VAP 2 10:30–10:50
    OA->>RA: award VAP 2
    Note over RA: ProposalReaction · REACT | Job PENDING
    end

    rect rgb(244, 244, 244)
    Note over AGV,ENV: Execution (all plan-PEs fixed)
    Note over AGV: ExecutionBehaviour · DISPATCH | Job EXECUTING
    AGV->>ENV: plan-PE transport
    ENV-->>AGV: actual-PE
    Note over AGV: ExecutionBehaviour · REPORT | Job DONE
    AGV-->>OA: ExecutionResult transport
    OA-->>RA: delivery notice (supply done)
    Note over RA: ExecutionBehaviour · DISPATCH → REPORT | Jobs EXECUTING → DONE
    RA->>ENV: plan-PE VAP 1 · VAP 2
    ENV-->>RA: actual-PEs
    RA-->>OA: ExecutionResult VAP 1 · VAP 2
    Note over OA: WorkOrderExecution · TRACK → CLOSE | VAPs COMPLETED, outcome DONE
    OA-->>OPA: CompletionReport (DONE)
    Note over OPA: CompletionBehaviour · HANDLE | release_requested
    end
```

---

## C · Default (in between)

Like B, but one candidate, `confirmation` instead of `proposal` (one round
instead of two), one VAP requested ahead, and standard parts dispatched. The
missing order-specific part is still supplied by the OA (supply request +
transport), which accounts for most of the ≈ 15 messages. FSM path of the
participant: `LISTEN → EVALUATE → ACCEPT (new: send accept + commit) → IDLE`;
no `ProposalReaction` round.

---

## What the states need

Today's generic FSM states implement only the `proposal` flow (Contract Net).
A and C need short paths:

| Response mode | Participant (`participant.py`) | Initiator (`initiator.py`) | OPA release FSM |
|---|---|---|---|
| `proposal` (B) | `EVALUATE → BUILD → SEND`, later `REACT` | `SEND`, `COLLECT → EVALUATE → SEND` | `DISPATCH → AWAIT_PROPOSAL → RELEASE_OR_DEFER` ✅ exists |
| `confirmation` (C) | **new** `ACCEPT`: send accept and commit in one step, no `REACT` | `SEND`, then `COLLECT` only reads accept / refuse (no `EVALUATE`, no award) | `AWAIT_PROPOSAL` reads accept / refuse |
| `none` (A) | **new** `COMMIT`: commit directly, send nothing | `SEND` only; record counts as awarded at once | `AWAIT_PROPOSAL` skipped |

Proposal: one branching state after `EVALUATE` that routes by
`cfp.response_mode` (`BUILD` / `ACCEPT` / `COMMIT`), and the commit logic as a
callback (`commit_fn`) next to `handle_accepted`, so the behaviours fill it
once for all three modes. This needs `response_mode` on the CFP
(`messaging_models.py`).
