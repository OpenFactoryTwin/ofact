# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0034. A carrier is bound to an Order that needs it throughout its VAP chain (v2)

- Status: accepted
- Date: 2026-11-05
- Amends: ADR 0022 (carrier binding also from ValueAddedProcesses, by Order id)
- Affects:
    - `ofact/twin/agent_control_v2/behaviours/order.py` — the OrderAgent decides the
      binding (`keep_on_carrier`), follows the offered carrier (`carrier_id`) and
      drops it when the VAP chain leaves the carrier
    - `ofact/twin/agent_control_v2/agents/resource.py` — a single process that
      starts on the bound carrier and ends elsewhere ends the binding
- Related:
    - ADR 0032 — process locations from the TransitionModel and the route

## Context

A model can describe loading, transports and unloading as ValueAddedProcesses
executed by an AGV, without main entity in the TransformationModel (t_shirt
pipeline result). The carrier binding of ADR 0022 only started from a supply
transport of the main part (`keep_on_carrier`), so such Orders got no binding:
every transport took the first free AGV of the pool, although the work of the
Order sat on the AGV that had loaded it.

## Decision

1. **Binding only for continuous need.** When a VAP of the Order ends on a
   moving resource (a possible destination of its TransitionModel), the
   OrderAgent requests it with `keep_on_carrier` if every following VAP of the
   chain needs that resource's Entity Type (in a Resource Group) until a VAP
   starts from it again (a possible origin) or the chain ends. A gap means no
   binding.
2. **The binding names the Order.** The ResourceAgent binds the chosen carrier
   to the Order id (ADR 0022); other Orders get it no longer (`carrier_bound`,
   ADR 0029 retry tick).
3. **The Order follows its carrier.** The offer names the carrier; the
   OrderAgent sends it as `carrier_id` with every following request, and the
   pool restricts to it.
4. **The binding ends when the chain leaves the carrier.** A single process of
   the bound Order whose origin is the carrier and whose destination is another
   resource ends the binding after it finished; the OrderAgent drops the
   carrier when such a VAP finished. Order close without such a VAP: open limit
   (no release message yet).

## Consequences

- Orders that need an AGV throughout their VAP chain keep one AGV from loading
  to unloading, with or without main entity.
- Models whose carrier processes are transports with `keep_on_carrier` (hand
  built t_shirt) keep their behaviour.
- An Order that fails while bound keeps its carrier bound (open limit, as in
  ADR 0022).
