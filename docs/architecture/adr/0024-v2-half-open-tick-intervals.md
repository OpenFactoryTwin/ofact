# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0024. Tick intervals are half-open in agent_control_v2

- Status: accepted
- Date: 2026-11-02
- Affects (T-0129):
    - `ofact/twin/agent_control_v2/agent_context/resource.py` — `TimeWindow`,
      `ScheduledProcessExecution`, `LocalSchedule` (gap search, conflicts)
    - `ofact/twin/agent_control_v2/services/availability_check.py` — window
      selection (asap / alap / estimate)
    - `ofact/twin/agent_control_v2/behaviours/resource.py`,
      `behaviours/order.py`, `agent_context/order.py` — supply timing, successor
      start, proposal windows
    - `ofact/twin/agent_control_v2/utils/messaging_models.py` — meaning of
      `preferred_tick_window` and `proposed_tick_window`
- Related:
    - ADR 0020 (Simulation Execution v2) — engine works with process start and
      end instants, zero duration allowed
    - `ofact/twin/agent_control_v2/docs/concepts/cross-cutting/tick_interval_convention.md`
      — options A–D and the inventory this decision is based on

## Context

The agent layer described time spans inclusively (`[start, end]`, `end` = last
occupied tick); the engine, the plan-PEs and `ExecutionResult` use the process
start and end instants. Every boundary needed a manual `+ 1`, two were missing
(one tick per supply hop), `ScheduledProcessExecution` mixed both conventions,
and a 1-tick process could not be booked. Real process data (start and end
timestamps of a `ProcessExecution`) and continuous time are half-open.

## Decision

1. A tick interval is **half-open** `[start, end)`: `start` is the first
   occupied tick, `end` is the process end (the first free tick). Duration =
   `end - start`; `start == end` is a zero-duration interval.
2. Two intervals overlap iff `a.start < b.end and b.start < a.end`; back-to-back
   intervals (`a.end == b.start`) do not overlap.
3. Messages use the same meaning: `preferred_tick_window = (earliest start,
   latest end)`, `proposed_tick_window = (start, end)`. A supplied part is
   there at the transport's `end`; a successor may start at its predecessor's
   `end`.
4. No conversions (`+ 1` / `- 1`) between agent windows and execution times.

## Consequences

- Option B of the convention document; one convention from the agent schedule
  to the engine.
- 1-tick and zero-duration processes can be booked.
- All agents switch together (message semantics); tests with hard-coded
  inclusive windows are updated in the same change set.
