<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Agent Context Layer (`agent_context/`)

Third layer below `agents.md` and `behaviours.md`: the state containers the
behaviours read and write. Only what changed against the thesis code is
listed; everything else stays as it was.

| Module | Main class | Used by | Changed for |
|---|---|---|---|
| `shared.py` | `NegotiationProgress` | all agents | branch tree (sub-requests) |
| `order.py` | `OrderProgress` | OA | requester, parallel VAPs, finish detection, retry budget |
| `resource.py` | `LocalSchedule` | RA | provisional reservation, requester |
| `order_pool.py` (new) | `OrderPoolContext` | OPA | moved out of `resource.py`, completion handling |

---

## `shared.py` — NegotiationProgress

| New | Purpose | Used by |
|---|---|---|
| `NegotiationRecord.parent_id` / `child_ids` | links a sub-request (e.g. RA supply CFP) to the request it serves | RA Block 3 |
| `add_record(..., parent_id=)` | links both ways | RA Block 3 |
| `children_open(id)` · `children_covered(id)` | "still waiting?" · "all sub-requests accepted?" (a dropped child = not covered) | `eval_cfp_fn` deferral |
| `NegotiationRecord.has_accepted_proposal()` | award check | OA DECIDE |

Fix: `accept_cfp()` now sets `record.accepted` (it wrote a non-existent `cfp_accepted`).

## `order.py` — OrderProgress

| New / changed | Purpose | Used by |
|---|---|---|
| `OrderRecord.requester_id`, `request_id`, `kind`, `parent_order_id`, `branch_id`, `outcome` | the requester survives the dropped negotiation record | OA CLOSE (completion report) |
| `OrderRecord.in_flight` (replaces `executing_instance`, kept as read-only property) | several awarded instances at once | parallelism, request depth N |
| `get_possible_vaps()` | `[]` now means "nothing to request right now", not "order done" | OA REQUEST |
| `is_finished(id)` → `DONE` / `FAILED` / `None` | explicit finish detection (incl. deadlock) | OA CLOSE |
| `end_planning_cycle(id, awarded_ids)` | award several (or none); rest back to ELIGIBLE. `set_vap_executing` stays as v1 wrapper | OA DECIDE |
| `set_vap_result(..., retry_budget=)` + state `FAILED` | stop retrying after the budget | OA TRACK |
| `iter_records()` · `find_in_flight(cfp_id)` | public lookups (behaviours no longer touch `_records`) | OA TRACK / REQUEST / CLOSE |

Fixes: candidates whose VAP is already in flight no longer crash `get_possible_vaps`
(`StopIteration`); candidates not requested leave the planning cycle (before,
`set_vap_executing` raised on them); each instance gets its own predecessor set;
candidate order is deterministic.

## `resource.py` — LocalSchedule

| New / changed | Purpose | Used by |
|---|---|---|
| `ScheduledProcessExecutionState.RESERVED` / `CANCELLED` | provisional hold at offer time / rejected or expired | RA Block 4 |
| `reserve_time_window(..., valid_until, requester_id)` | hold the offered window (blocks the schedule) | `build_proposal_fn` |
| `commit_process_execution(cfp_id)` · `cancel_process_execution(cfp_id)` · `release_expired(now)` | award · reject · hold time over | `handle_accepted`, RA DISPATCH |
| `ScheduledProcessExecution.requester_id`, `ScheduledProcessExecution.valid_until` | address of the execution result · hold time | RA REPORT |
| `find_process_execution_by_cfp(cfp_id)` | lookup | RA |

`PENDING` keeps its meaning "committed, not yet due", so `get_due_process_executions` is unchanged.
`OrderPoolContext` is re-exported from here for compatibility.

## `order_pool.py` — OrderPoolContext (moved)

| New | Purpose |
|---|---|
| `released: dict` | order identification → JID of the OA that holds it |
| `release_requested: bool` | set by `OrderPoolCompletionBehaviour`; WAIT starts a cycle and clears it |

---

## Deliberately not changed yet

- **Ticks → `datetime`:** messages (`deadline_tick`, `preferred_tick_window`), the time provider and the release states all work in integer ticks. Switching only the context would mix units. Better in one dedicated step across messaging, time provider and context.
- **`support_processes`** (transports, relocations outside the VAP graph): comes with Block 4 (Part Supply).
- **`EntityType` in `resource.py`:** still to be replaced by the State Model's entity type.

Tests: `tests/agent_context/test_context_v2.py` (21 tests, all passing).
