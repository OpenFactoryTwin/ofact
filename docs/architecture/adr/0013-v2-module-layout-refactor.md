# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0013. v2 module-layout refactor — config/ + agent_context/ promoted to first-class layers

- Status: accepted
- Date: 2026-10-03
- Affects:
    - `ofact/twin/agent_control_v2/config/` (new package, T-0059) — moved from
      `utils/release_config.py`; the frozen `ReleaseConfig` value object +
      sections + adapters (ADR 0010) now live here
    - `ofact/twin/agent_control_v2/agent_context/` (new package, T-0059) —
      lifted one level up from `utils/agent_context/`; per-agent state modules
      `resource.py`, `shared.py`, `order.py`
    - `ofact/twin/agent_control_v2/config/__init__.py` (new, T-0059) — marks the
      package; docstring only (no re-exports; callers use submodule paths)
    - `ofact/twin/agent_control_v2/agent_context/__init__.py` (new, T-0059) —
      re-exports the submodules (`from . import order, resource, shared`)
    - 27 files (15 source + 12 test) — import-path update:
      `agent_control_v2.utils.release_config` → `agent_control_v2.config.release_config`
      and `agent_control_v2.utils.agent_context` → `agent_control_v2.agent_context`
    - `ofact/twin/agent_control_v2/utils/release_strategies.py` — import path
      only; the file stays in `utils/` (stateless sequencing + `WipState` dispatch)
    - `ofact/twin/agent_control_v2/AGENTS.md` — layer-split table: `config/` +
      `agent_context/` rows added, `utils/` row corrected
    - `ofact/twin/agent_control_v2/docs/order_pool_release.md` — subgraph `UTILS`
      label corrected + diagram-evolution row T-0059
- Related:
    - ADR 0010 (OPA release-config system — `release_config.py` now lives in
      `config/`; the schema, sections and adapters are unchanged)
    - ADR 0008 (OPA v2 layer split — `agent_context` becomes a first-class layer
      alongside `agents/` / `behaviours/` / `states/`)
    - ADR 0012 (v2 SimulationStarter — imports the new `config.release_config`
      paths; behaviour unchanged)

## Context

The OPA config system (ADR 0010) and the per-agent context grew inside
`agent_control_v2/utils/`: `utils/release_config.py` and `utils/agent_context/`.
As the config schema became the central OPA configuration entry point —
consumed by the v2 `SimulationStarter` (ADR 0012), by behaviours, states and
agents, and by tests — and as `agent_context/` accrued three per-agent modules
(`resource.py`, `shared.py`, `order.py`) holding state for the Resource, Order
and OPA agents, keeping both under `utils/` blurred the v2 layer split:

- `utils/` is for **stateless** helpers, but `release_config` is a frozen
  value-object schema (a configuration model, not a helper) and
  `agent_context` is **per-agent state** (a distinct concern from stateless
  helpers).
- The `agent_control_v2/AGENTS.md` layer-split table listed `utils/` as holding
  `agent_context.py` (singular, already stale — the package had three modules)
  and had no `config/` row at all.

## Decision

We promote both to first-class layers in `agent_control_v2/`:

1. Move `utils/release_config.py` → `config/release_config.py` (new `config/`
   package, sibling to `agents/`, `behaviours/`, `states/`, `utils/`, `services/`).
2. Lift `utils/agent_context/` → `agent_control_v2/agent_context/` (one level
   up, first-class package).
3. `utils/release_strategies.py` **stays** in `utils/` — it is genuinely
   stateless (pure sequencing functions + `WipState` dispatch) and fits `utils/`.
4. Update all 27 referencing files (15 source + 12 test) from
   `agent_control_v2.utils.release_config` → `agent_control_v2.config.release_config`
   and `agent_control_v2.utils.agent_context` → `agent_control_v2.agent_context`.
5. `config/__init__.py` marks the package (docstring only; no re-exports —
   callers already use submodule paths `from ...config.release_config import X`).
6. `agent_context/__init__.py` re-exports the submodules
   (`from . import order, resource, shared`) so `from ...agent_context import
   resource` works. Re-export is **submodule-only**; individual classes are not
   re-exported, which preserves the test-time attribute injection of
   `WorkOrder` / `NegotiationProgress` stubs onto the package namespace in
   `tests/test_order_pool_agent.py` (submodule re-exports do not shadow
   injected top-level names).

This change is a pure refactor — no behaviour change. Per the user-approved
override, the ADR is recorded **after** the code change (ADR-first waived for
this change set only).

## Consequences

- Positive: The v2 layer split (AGENTS.md table) now matches the code —
  `config/` (configuration schema) and `agent_context/` (per-agent state) are
  visible first-class layers; `utils/` is again purely stateless helpers +
  `release_strategies.py`.
- Positive: `from ...config.release_config import ReleaseConfig` reads as the
  configuration entry point; `from ...agent_context.resource import
  OrderPoolContext` reads as per-agent state.
- Negative: 27 files changed (broad import churn); any open branches touching
  v2 must rebase onto the new paths.
- Negative: `agent_context/__init__.py` eagerly imports the three submodules
  (previously lazy via the namespace package). The cost is marginal: all three
  modules are light (no heavy `state_model` imports at module level).
- Follow-up: T-0060 syncs the remaining prose in `order_pool_release.md`,
  `system_overview.md`, `agent_control_v2/AGENTS.md` ("Per-agent state vs.
  stateless helpers") and `v2-design-overview-diagrams.md` to the new layout;
  the layer-split table itself is updated in this change set.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep `release_config` and `agent_context` under `utils/` | Continues to blur the layer split; `utils/` would hold a config schema + per-agent state alongside stateless helpers, contradicting the AGENTS.md layer table. |
| Move `release_config` to `config/` but keep `agent_context` under `utils/` | Half-measure; `agent_context` is per-agent state for three agents and deserves first-class visibility alongside `agents/` / `behaviours/` / `states/`. |
| Move `release_strategies.py` to `config/` too | It is genuinely stateless (pure sequencing + `WipState` dispatch); it fits `utils/` and has no config-schema role. |
| Re-export individual classes in `agent_context/__init__.py` (`from .resource import OrderPoolContext`) | Would shadow the test-time injected top-level names (`WorkOrder`, `NegotiationProgress`) and break the stub-injection mechanism in `tests/test_order_pool_agent.py`. Submodule re-exports avoid this. |
