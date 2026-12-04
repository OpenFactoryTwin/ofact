# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0037. The OrderAgent may request the least utilized possible VAP first (v2)

- Status: accepted
- Date: 2026-11-09
- Amends: ADR 0030 (order in which the possible ValueAddedProcesses are requested)
- Affects (E-019 M4):
    - `ofact/twin/agent_control_v2/config/agent_config.py`, `config/scenario_config.py`
      (T-0160) — `vap_selection_rule`, `utilization_horizon`
    - `ofact/twin/agent_control_v2/services/planned_utilization.py` (new, T-0159)
    - `ofact/twin/agent_control_v2/agent_context/order.py`, `behaviours/order.py` (T-0160)
- Related:
    - ADR 0030 — the WorkOrder decides which VAPs are possible
    - ADR 0036 — resource failures (failure entries in the AvailabilityPlan)
    - ADR 0027 — the pool choice of a ResourceAgent stays unchanged

## Context

The WorkOrder (ADR 0030) gives an Order the set of ValueAddedProcesses that are possible
now — alternative paths through the predecessor graph. `OrderProgress.get_possible_vaps`
requests them in VAP id order and cuts the list at `parallelism` (default 1), so the id
decides the path. Users want to steer Orders to the path whose resources are less loaded
(E-019, user 2026-11-09). v2 keeps the planned occupancy in two places: every committed
plan-PE is stored in the StateModel by `ChangeHandlerSimulationV2.submit` (Event Type PLAN),
and occurred failures are entries in the resources' AvailabilityPlans (ADR 0036). The v2
simulation does not write ProcessExecutions into the AvailabilityPlan. `OrderAgentConfig`
has a `vap_selection_strategy` (kind of decision: rule / preference / ml) that is unused.

## Decision

1. **Rule.** New `OrderAgentConfig.vap_selection_rule`: `id` (default, today's order) or
   `least_utilized`. It orders the eligible candidates of `get_possible_vaps` before the
   `parallelism` cut; candidates requested ahead keep their place behind them. The
   WorkOrder still decides what is possible. `vap_selection_strategy` stays the kind of
   decision (`rule`); the new field names the rule.
2. **Horizon.** New `OrderAgentConfig.utilization_horizon`, a fixed duration, default
   1 h; scenario YAML `order_agent.vap_selection_rule` / `order_agent.utilization_horizon`.
3. **Planned Utilization of a resource** in the window `[now, now + horizon)`: the share of
   the window covered by the union of
   - the planned intervals of its plan-PEs in the StateModel (Event Type PLAN) whose actual
     ProcessExecution is not finished, and
   - its `ResourceFailure` entries in the AvailabilityPlan (occurred failures count until
     their expected, later actual repair end; ADR 0036).
   Overlaps count once (union, T-0163 `_merge_periods`).
4. **Planned Utilization of a VAP** = the minimum over its capable resources: the
   StateModel resources whose Entity Type matches one of the VAP's possible main resource
   Entity Types (`Process.get_possible_main_resource_entity_types`). The minimum is the best
   option the Order can get for that VAP.
5. **Order.** `least_utilized` sorts the eligible candidates by Planned Utilization,
   ascending; ties keep the VAP id order (stable sort).
6. **Knowledge.** The OrderAgent reads the StateModel only (no new messages); it observes
   failures through their entries (ADR 0036).
7. **Performance.** Rule `id` runs the existing code path, no utilization is computed. With
   `least_utilized`, the Planned Utilization of all resources is computed at most once per
   tick and shared by all VAPs and Orders of that tick: one vectorised window query of the
   StateModel's process execution array, a loop only over the plan-PEs inside the window,
   and the failure rows per resource; the capable resources of a VAP are cached.

## Consequences

- Positive: Orders can be steered away from loaded or failed paths without changing the
  ResourceAgents; default runs are unchanged.
- Positive: one source for planned occupancy (StateModel), consistent with ADR 0036.
- Negative: plan-PEs of other Orders that are only negotiated, not yet submitted, are not
  seen; the utilization lags behind the negotiation by up to one cycle.
- Negative: the planned interval of a delayed plan-PE stays at its planned times until the
  actual ProcessExecution finishes.
- Follow-up: T-0159 (`planned_utilization.py`, glossary term "Planned Utilization"),
  T-0160 (config, ordering in `get_possible_vaps`), T-0161 (UI, comparison run with the
  Q7 packaging variant, which also proves Q14).

## Alternatives considered

| Option | Rejected because |
|---|---|
| Write plan-PEs into the AvailabilityPlan and use `get_utilization` | Extra writes on every run (also with rule `id`), clash checks of `block_period` refuse overlaps caused by delays; a second copy of the plans |
| Ask the ResourceAgents for their schedules | Extra messages per decision; slower; agents already publish their plans as plan-PEs |
| Mean over the capable resources | A VAP with one free and one busy resource would look half loaded, although the Order gets the free one |
| Past utilization of the run | User decision 2026-11-09: planned occupancy in a look-ahead horizon |
| Reuse `vap_selection_strategy` for the rule | It names the kind of decision (rule / preference / ml), not a concrete rule |
