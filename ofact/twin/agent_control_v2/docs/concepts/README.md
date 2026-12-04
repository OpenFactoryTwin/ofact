# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# Concepts

`ofact/twin/agent_control_v2/docs/concepts/` holds the canonical concept-level
deep dives for `agent_control_v2/` — design records too detailed for arc42 but
valuable as references (flow views, per-agent business-logic docs,
cross-cutting config systems).

## Convention

Docs here are the **canonical source**; they are updated in place. Selected
docs get a *discoverability copy* in the repository-level `docs/concepts/`
(only `agent_flow.md` today) so they are reachable from the main docs site.
Updates go to the canonical source here, then the copy is refreshed. Each copy
carries a header note pointing to its canonical source, so a reader always
knows where the authoritative version lives.

See `docs/architecture/09-architecture-decisions.md` and the v2 arc42
(`ofact/twin/agent_control_v2/docs/architecture/`) for the architectural
source of truth; `docs/concepts/` complements those, it does not supersede
them.

## Entries

- [Order Pool Release / `ReleaseConfig`](cross-cutting/order_pool_release.md) —
  OPA release-config architecture across epic E-008 (canonical source:
  `ofact/twin/agent_control_v2/docs/concepts/cross-cutting/order_pool_release.md`;
  no discoverability copy — the doc is reachable from the v2 arc42).
- [`agent_flow.md`](agent_flow.md) — Agent flow / business logic of all agents
  (`OrderPoolAgent`, `OrderAgent`, `ResourceAgent`) across the v2 layer split,
  with all CNET loops (L0/L1/L2/L3) and every configuration injection point
  marked (canonical source; discoverability copy:
  `docs/concepts/agent_flow.md`).
- [Tick interval convention](cross-cutting/tick_interval_convention.md) —
  inclusive vs. half-open tick windows: where each is used, options A–D,
  recommendation (proposal, decision open).
- [`t_shirt_order_run.md`](t_shirt_order_run.md) — one order of the t_shirt
  scenario as actually run on v2 (trace 2026-11-02): message sequence up to the
  first completed Process and on to the completion report, offered vs. executed
  times.
