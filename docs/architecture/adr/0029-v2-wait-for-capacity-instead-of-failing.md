# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0029. Orders wait for capacity; refusals say when to retry (v2)

- Status: accepted
- Date: 2026-11-05
- Amends: ADR 0022 (carrier binding gets an expected release tick)
- Affects (T-0148):
    - `ofact/twin/agent_control_v2/utils/messaging_models.py` — `Refusal.retry_after_tick`,
      `ProcessExecutionCFP.binding_release_tick`, message `BindingEstimate`
    - `ofact/twin/agent_control_v2/agent_context/shared.py`, `states/common.py`,
      `states/participant.py` — refusal ticks are stored and sent with the refusal
    - `ofact/twin/agent_control_v2/agents/resource.py`, `behaviours/resource.py` —
      expected release tick per carrier binding, retry tick of capacity refusals
    - `ofact/twin/agent_control_v2/agent_context/order.py`, `behaviours/order.py` —
      capacity refusals do not use the retry budget; the OrderAgent sleeps until the
      retry tick; binding estimate sent and updated
- Related:
    - ADR 0022 — carrier binding
    - ADR 0023 — ResourceAgent resource pool

## Context

Every released Order binds a carrier until its main part is unloaded (ADR
0022). With more released Orders than carriers (t_shirt: 6 main part AGVs, 12
Orders) the supply transport of the further Orders finds no free carrier, the
station refuses `no_supply`, and after `retry_budget` (1) re-requests every
`retry_shift` (1 min) the Order fails, although capacity becomes free later
(E-018 T-0148: 6 of 12 Orders FAILED). A refusal carries only a reason, and the
binding has no expected end.

## Decision

1. **Capacity refusals are not failures.** A refusal with a `retry_after_tick`
   (capacity that becomes free: `no_slot`, `carrier_bound`, and `no_supply` /
   `no_transport` caused by them) does not use the retry budget of a
   ValueAddedProcess; the OrderAgent re-requests until capacity is free or the
   scenario ends. Refusals without a tick (`not_capable`, `not_in_stock`, ...)
   and failed executions use the budget as before, so a real shortage still
   fails the Order.
2. **A refusal says when to retry.** `Refusal.retry_after_tick` (optional) is
   the earliest tick the refused capacity can be free:
   - `carrier_bound`: minimum over the agent's bound carriers of
     `max(end of the carrier's last booking, expected release tick of its binding)`;
   - `no_slot`: earliest end of a booking of the candidate resources;
   - `no_supply` and every refusal that follows from refused sub-requests: the
     minimum `retry_after_tick` of the refused sub-requests.
   Without a tick the OrderAgent falls back to `retry_shift`.
3. **The OrderAgent sleeps until then.** Next request tick =
   `max(now + retry_shift, min retry_after_tick of the refusals)`, woken by a
   tick request; no polling in between.
4. **Optimal estimate of the binding.** The OrderAgent knows its remaining
   ValueAddedProcesses. The estimate is `now + longest path of the remaining
   VAPs`, each weighted with its estimated process lead time (transports not
   included, so it is optimistic). The durations are computed once per record;
   after each finished process execution only the remaining longest path is
   recomputed (small graph, O(V + E)). The estimate travels with the carrier
   request (`ProcessExecutionCFP.binding_release_tick`) and as `BindingEstimate`
   to the carrier's ResourceAgent after each finished process execution; the
   ResourceAgent stores it with the binding.

## Consequences

- Orders beyond the carrier capacity wait in the plant instead of failing; the
  analytics count them once they are finished.
- An Order that never gets capacity stays open until the scenario end (no
  FAILED); its last refusal reason stays visible in the logs.
- One more message per finished process execution of an Order with a carrier.
- Limiting the WIP by release (ADR 0010/0011) stays possible and avoids the
  waiting altogether; it is not changed here.
