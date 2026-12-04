# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0030. The OrderAgent takes the process sequence from the StateModel WorkOrder (v2)

- Status: accepted
- Date: 2026-11-05
- Affects (T-0149):
    - `ofact/twin/agent_control_v2/agent_context/order.py` — `OrderProgress` asks the
      WorkOrder which ValueAddedProcesses are possible instead of keeping own
      predecessor / successor sets
    - `ofact/twin/agent_control_v2/behaviours/order.py` — WorkOrder per customer Order
      (release), `complete_value_added_process` with the actual ProcessExecutions
    - `ofact/twin/agent_control_v2/services/work_order_resolver.py` — builds the
      WorkOrder input (VAPs requested per Feature) instead of the predecessor graph
- Related:
    - ADR 0029 — remaining duration estimate (longest path of the open VAPs)
    - T-0140 — Order completion at close (features, products, dates)

## Context

v2 re-implements the process sequence of an Order: the WorkOrderResolver
flattens `ValueAddedProcess.predecessors` into a plain list and takes the
successors from `ValueAddedProcess.successors`; `OrderProgress` releases a
successor through that list. Two defects follow (E-018 T-0147):

1. Models whose successor lists do not match the predecessors (bicycle: 79
   links) never release a successor; the OrderAgent hits a deadlock and the
   simulation stalls.
2. A predecessor tuple lists alternatives (one of them suffices); flattened, all
   of them become mandatory.

The StateModel `WorkOrder` already holds this domain logic
(`get_possible_value_added_processes`: predecessors only, alternatives per
tuple, predecessors not chosen by the Features skipped transitively;
`complete_value_added_process`: completes the Feature with its
ProcessExecutions). v1 uses it; v2 uses only its static helper. This
contradicts "the StateModel is the single source" (AGENTS.md).

## Decision

1. **One WorkOrder per customer Order.** The OrderAgent creates it at release
   from the VAPs requested per Feature; supply records (Block 4) keep their
   own, VAP-free handling.
2. **The WorkOrder decides what is possible.** `OrderProgress` keeps the
   execution state per VAP instance (requested, executing, retries, quantities,
   request ahead), but which VAPs are eligible comes from
   `WorkOrder.possible_value_added_processes`. Requests ahead use the
   hypothetical completion `get_possible_value_added_processes(value_added_process_completed=...)`
   without changing the WorkOrder.
3. **Completion with ProcessExecutions.** For each finished VAP the OrderAgent
   calls `WorkOrder.complete_value_added_process(vap, [actual ProcessExecution])`
   (actual = the StateModel execution connected to the plan-PE of the
   ExecutionResult). Feature completion moves from the close step (T-0140) to
   here; products and dates stay at the close step.
4. **No own sequence graph.** The predecessor / successor lists of the
   PriorityChart are no longer used for eligibility; the chart keeps names,
   quantities and ids for messages and the ADR 0029 estimate (edges derived
   from the WorkOrder).

## Consequences

- One sequence logic for v1 and v2; alternatives and inconsistent successor
  lists are handled as the model intends; the bicycle factory runs.
- `WorkOrder` (legacy, tested only partly) becomes a dependency of v2:
  characterisation tests first.
- `get_possible_value_added_processes` scans the requested VAPs per call;
  acceptable for the Order sizes in use, to be measured on bicycle.
- Behaviour of existing v2 scenarios (t_shirt) must stay unchanged (KPIs
  compared before / after).
