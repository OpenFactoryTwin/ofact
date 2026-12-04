# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0023. A ResourceAgent plans with all of its resources (resource pool, v2)

- Status: accepted (rule 2 amended by ADR 0027)
- Date: 2026-11-02
- Affects (T-0123):
    - `ofact/twin/agent_control_v2/agents/resource.py` — one local schedule,
      capability set and carrier binding per resource; chosen resource per request
    - `ofact/twin/agent_control_v2/behaviours/resource.py` — Blocks 1 + 2 per
      resource, choice of the earliest window, commit / cancel / Block 5 on the
      chosen resource
    - `ofact/twin/agent_control_v2/config/scenario_config.py` — the
      "several resources" warning is removed
- Related:
    - ADR 0022 — carrier binding (now per carrier, not per agent)
    - ADR 0021 — scenario YAML (an agent entry may list several resources)

## Context

A ResourceAgent derived its capabilities from "the first own resource" and held
one `LocalSchedule`. With several resources (e.g. six Main Part AGVs, a carrier
pool) only the first was ever planned, so scenarios needed one agent per
resource (E-017, t_shirt).

## Decision

1. **One local schedule and one capability set per resource.**
   `local_schedules` and `capabilities_by_resource` are keyed by resource;
   `process_capabilities` stays the union for the DF (first resource wins).
2. **Choice per request.** The agent runs Blocks 1 and 2 for every own
   resource that can perform the process (a named `carrier_id` restricts to
   that carrier), without side effects, and keeps the feasible option with the
   earliest window start; with time preference `alap` the latest start wins.
   Ties: fewer supply needs, then resource order. No other load balancing.
3. **The chosen resource is remembered per request** (`cfp_resources`).
   Reservation, commit, cancel / reject, plan-PEs and the execution feedback
   address the booking on that resource's schedule.
4. **Carrier binding per carrier.** A bound carrier refuses other orders
   (`carrier_bound`); another free carrier of the same agent can still offer.
   The offer names the chosen carrier (`carrier_id`).
5. **Compatibility.** `local_schedule`, `carrier`, `bound_order` remain as
   views on the first resource for single-resource agents.

## Consequences

- One agent can represent a pool; the DF holds one entry per process instead
  of one per resource, and fewer agents run per scenario.
- Refusal reason with all resources refused: the first reason other than
  `not_capable`, else `not_capable`.
- Not done: load balancing beyond "earliest window"; the t_shirt scenario YAML
  keeps one agent per AGV (switching it is a separate scenario change).
