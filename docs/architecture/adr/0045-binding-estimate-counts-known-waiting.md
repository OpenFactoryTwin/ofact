<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0045. The release estimate of a carrier binding counts the waiting the Order knows (v2)

- Status: accepted
- Date: 2026-11-26
- Amends: ADR 0029 rule 4 (optimal estimate of the binding)
- Affects:
    - `ofact/twin/agent_control_v2/agent_context/order.py` — `OrderProgress.remaining_duration_ticks`
    - `ofact/twin/agent_control_v2/behaviours/order.py` — `_binding_release_tick`,
      estimate sent after every planning cycle

## Context

ADR 0029 lets Orders that wait for a bound carrier sleep until the carrier can be free:
the refusal `carrier_bound` names `max(end of the carrier's last booking, expected release
tick of its binding)`. The expected release is the bound Order's optimal estimate
`now + longest path of the remaining VAPs`, sent with the carrier request and after each
finished process execution.

Measured in E-026 (t_shirt, 80 Orders released at once, 6 carriers): in 19 375 of
20 733 `carrier_bound` refusals the named tick was `now + 1`. The bound Order itself
waited (e.g. for a free printer); its estimate counted the remaining steps from `now`
as if they could start at once, and it was only updated after the next finished process
execution. The estimate lay in the past, the waiting Orders fell back to `retry_shift`
(60 s) and polled — 97 % of all messages of the run. The bound Orders were rarely
refused; they were awarded later windows (e.g. at a busy printer), so their own estimate
was right after the award — but it only reached the carrier's agent after the next
finished process execution.

## Decision

1. **Steps without an award start no earlier than the Order's next request tick.** A
   refused Order knows when it requests again (`next_request_tick`, ADR 0029 rule 3).
   The estimate is the longest path of the remaining VAPs where an awarded step (state
   `EXECUTING`) counts until its expected end and a path starting with a step without an
   award starts at `max(now, next_request_tick)`. Without waiting (`next_request_tick`
   ≤ now) the estimate equals the one of ADR 0029.
2. **Every planning cycle updates the estimate.** When a planning cycle of an Order that
   holds a carrier ends — awarded (later windows) or refused (next request tick) — the
   Order sends the new estimate as `BindingEstimate` to the carrier's ResourceAgent, as
   after a finished process execution.
3. **Generic.** The rule uses only the Order's own progress (VAP graph, awards, next
   request tick) and holds for every carrier binding, every carrier type and every model.

## Consequences

- Waiting Orders sleep until the bound Order can plausibly release its carrier instead of
  polling every `retry_shift`; the estimate stays optimistic (transports and future
  waiting are not counted), so a carrier is never kept idle by the estimate itself.
- One more message per planning cycle of an Order with a carrier; far fewer messages in
  total when Orders wait for carriers (E-026: 127 598 → about 38 700 for 80 Orders
  released at once).
- Retry timing changes, so seeded results of scenarios with more released Orders than
  carriers can shift; scenarios without such waiting are unchanged.

## Alternatives considered

- A later fallback tick in the carrier's agent when the estimate lies in the past —
  local, but a guess without the Order's knowledge.
- Back-off of the retry interval per consecutive refusal — generic, but delays Orders
  arbitrarily after the carrier is free.
- A waiting list at the carrier's agent (notify instead of polling) — least churn, a new
  mechanism; kept for later.
