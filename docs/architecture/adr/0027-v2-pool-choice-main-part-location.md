# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0027. The pool choice prefers the resource that holds the main part (v2)

- Status: accepted
- Date: 2026-11-05
- Amends: ADR 0023 rule 2 (choice per request)
- Affects (T-0144):
    - `ofact/twin/agent_control_v2/behaviours/resource.py` — `_choose` ranks
      the feasible options by main part location first
- Related:
    - ADR 0023 — ResourceAgent resource pool
    - ADR 0026 — frontend twin workflow (duplicate resource as variant)

## Context

With a duplicated station in the pool of its source (E-018, t_shirt variant)
the "earliest window" rule of ADR 0023 moves an Order mid-way to the copy,
although its main part is already at the source station. The main part then
has to change the station on its carrier, which the execution does not
support yet (E-018 Q12 (a), T-0145), and a station change costs a transport
that the window comparison does not see.

## Decision

The choice per request (ADR 0023 rule 2) ranks the feasible options in this
order:

1. **Main part location.** An option whose resource holds the request's main
   part — directly, in one of its storages, or on a carrier situated in it —
   wins over options that do not.
2. **Window** as before: earliest start; with time preference `alap` the
   latest start.
3. **Ties** as before: fewer supply needs, then resource order.

A request without a main part, or whose main part is at none of the
candidates, is decided by rules 2 and 3 alone (unchanged behaviour).

## Consequences

- An Order stays at the station that already holds its main part, even if
  another resource of the pool could start earlier.
- A pool of carriers keeps the carrier that already holds the main part.
- Still no load balancing beyond this order; a station change of a main part
  remains possible when the holding resource is not feasible (T-0145).
