<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Behaviours Layer (`behaviours/`)

Second layer below `agents.md`: which behaviour implements which block, which
callback it fills and which context it touches. Services and context are only
named here.

## 1. Layering (unchanged from the thesis)

| Module | Content | Role |
|---|---|---|
| `basic.py` | `DigitalTwinFSMBehaviour`, `OneShotDigitalTwinFSMBehaviour` | time sync (TickRequests), lifecycle |
| `initiator.py` | `InitiatorSendCFPBehaviour` (one-shot), `InitiatorEvaluateProposalsBehaviour` (cyclic) | FIPA initiator, callback `evaluate_proposals_fn` |
| `participant.py` | `ParticipantCFPResponseBehaviour`, `ParticipantProposalResponseBehaviour` | FIPA participant, callbacks `eval_cfp_fn`, `build_proposal_fn`, `handle_accepted` |
| `order_pool.py` · `order.py` · `resource.py` | agent-specific behaviours | fill the callbacks; new execution behaviours |

Rule: a behaviour fills callbacks and moves control flow; decisions go to
services (Rule / ML), state goes to the context. Until the services exist, the
callbacks contain a **Rule MVP** marked `→ services/`.

---

## 2. Behaviours per agent

### OrderPoolAgent

| Behaviour | Base | Block | Fills / does | Context |
|---|---|---|---|---|
| `OrderPoolInitBehaviour` | one-shot FSM | 0 | seed pool, reconstruct WIP | `OrderPoolContext` |
| `OrderPoolReleaseFSMBehaviour` | cyclic FSM (10 states) | 1–4 | release cycle (ADR 0011) | `OrderPoolContext` |
| `OrderReleaseSendCFP` | initiator, one-shot | 4 | sends one release CFP (spawned by DISPATCH) | `NegotiationProgress` |
| `OrderReleaseEvaluateProposals` | initiator, cyclic | 4 | `evaluate_proposals_fn`: earliest promised delivery | `NegotiationProgress` |
| **`OrderPoolCompletionBehaviour`** (new) | cyclic FSM | 5 | receives `CompletionReport` → WIP drop, requests a release cycle | `OrderPoolContext` |

### OrderAgent

| Behaviour | Base | Block | Fills / does | Context |
|---|---|---|---|---|
| `OrderCFPResponder` | participant | 1 · 4 | `eval_cfp_fn`: release CFP → Block 1 (feasibility), else → Block 4 (supply) · `build_proposal_fn` | `NegotiationProgress` |
| `OrderProposalReaction` | participant | 1 · 4 → 2 | `handle_accepted`: release → Work Order Resolution → `OrderProgress.add_record` · supply → commit branch | `OrderProgress` |
| `OrderInitiateCFP` | initiator, one-shot | 3b | sends one ProcessExecution CFP (spawned) | `NegotiationProgress` |
| `OrderEvaluateProposals` | initiator, cyclic | 3b | `evaluate_proposals_fn`: earliest proposed start | `NegotiationProgress` |
| **`OrderWorkOrderExecution`** (new) | cyclic FSM | 3 · 5 | track → decide → request → close (see §3) | `OrderProgress` |

### ResourceAgent

| Behaviour | Base | Block | Fills / does | Context |
|---|---|---|---|---|
| `ResourceCFPResponder` | participant | 1 · 2 · (3) · 4 | `eval_cfp_fn`: capability → time window → part demand (missing → spawn supply CFPs, defer) · `build_proposal_fn`: earliest free window | `LocalSchedule` |
| `ResourceInitiateCFP` | initiator, one-shot | 3 | sends one EntitySupply CFP (spawned) | `NegotiationProgress` |
| `ResourceEvaluateProposals` | initiator, cyclic | 3 | `evaluate_proposals_fn`: earliest delivery that meets the need | `NegotiationProgress` |
| `ResourceProposalReaction` | participant | 4 | `handle_accepted`: book the window (commit) | `LocalSchedule` |
| **`ResourceExecutionBehaviour`** (new) | cyclic FSM | 5 | dispatch due jobs → report results to the OA (see §3) | `LocalSchedule` |

---

## 3. New FSM behaviours

All three are linear cycles: robust, no branching state machine to maintain.
They wake on their own TickRequest or when a message sender wakes them.

```mermaid
flowchart LR
    subgraph OA["OrderWorkOrderExecution (OA, Blocks 3 + 5)"]
        direction LR
        I1["IDLE"] --> T1["TRACK<br/>actual-PE → set_vap_result"] --> D1["DECIDE<br/>awarded → set_vap_executing"] --> R1["REQUEST<br/>next VAPs → spawn OrderInitiateCFP"] --> C1["CLOSE<br/>order done → CompletionReport"] --> I1
    end
```

```mermaid
flowchart LR
    subgraph RA["ResourceExecutionBehaviour (RA, Block 5)"]
        direction LR
        I2["IDLE<br/>wake at next job start / end"] --> D2["DISPATCH<br/>due jobs → plan-PE → EXECUTING"] --> R2["REPORT<br/>done jobs → ExecutionResult to OA"] --> I2
    end
```

```mermaid
flowchart LR
    subgraph OPA["OrderPoolCompletionBehaviour (OPA, Block 5)"]
        direction LR
        I3["IDLE"] --> H3["HANDLE<br/>CompletionReport → WIP drop"] --> I3
    end
```

New message models (`utils/messaging_models.py`, ontology `EXECUTE`,
performative `inform`): `ExecutionResult` (RA → OA) and `CompletionReport`
(OA → OPA / requesting RA).

---

## 4. Gaps found while writing

| Where | Gap | Status |
|---|---|---|
| **Context** | requester lost after accept (`OrderRecord` / `ScheduledProcessExecution` had no `requester_id`) | ✅ fixed (`context.md`) |
| **Context** | `OrderProgress` allowed one executing VAP only | ✅ fixed: `in_flight`, request depth N works; anchor "start" still needs a start event (PeStarted) |
| **Context** | no provisional reservation in `LocalSchedule` | ✅ fixed: `RESERVED` with hold time, committed on award |
| **participant.py** | `ParticipantProposalResponseBehaviour` has no `handle_rejected` | open — until then reservations expire via their hold time |
| **basic.py** | `add_tick_request`: list put into a set (`TypeError`); `min(-1, t)` lost planned wake-ups | ✅ fixed |
| **states/release.py** | WAIT does not yet react to a completion | open: WAIT has to check `context.release_requested` (single swap point, ADR 0011) |
| **order.py (old)** | `build_proposal_fn` read `cfp.preferred_tick_window` (not on `EntityRequestCFP`) | ✅ fixed (`preferred_tick`) |
