# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0039. Extract the agent model adaption into its own module `agent_model_adaption`

- Status: accepted (2026-11-16)
- Date: 2026-11-16
- Revisions:
    - 2026-11-19 — presentation amendment (user request): the adaption mounts
      render one bordered parameter box per form section instead of section
      tabs (`build_forms(..., stacked=True)` on the editor core — the uniform
      box design of the Scenario Creation card); the standalone scenario
      configurator page keeps tabs. Ids, sections, collect() and the save
      flows are unchanged (they read the path ids, not the structure).
    - 2026-11-30 — ADR 0048 (T-0269): on the stacked mounts the agent boxes show
      15 parameter areas with layers and gate conditions, and a header with the
      Agent Template (`profile`) and Agent Variants replaces the Profile box in C.3;
      ids, `collect()` and the save flows are unchanged; the tab page keeps its tabs.
- Affects:
    - `ofact_ui/modules/agent_model_adaption/` — new ADR 0003 plugin module
    - `ofact_ui/modules/scenario_configurator/` — loses the adaption surface factories
      (`control_panel`, `register_control_panels`, `CONTROL_SECTIONS`, `CONTROL_PREFIX`)
      and gains the public generic registrar `register_editors`
    - `ofact_ui/modules/data_driven_model_generation/` — Control tab mount and registration
    - `ofact_ui/modules/scenario_analytics/` — `register.py` and `layouts/builder.py` import
      the panel from the new module
    - `ofact_ui/app.py` — registration path
    - `ofact_ui/README.md`, `ofact_ui/AGENTS.md`, `ofact_ui/modules/README.md`,
      `docs/architecture/05-building-blocks.md` — structure documentation
- Related:
    - ADR 0003 (plugin interface)
    - ADR 0021 (v2 scenario YAML)
    - ADR 0035 (base model split; §4 Control tab) — unchanged in its data semantics
    - ADR 0038 (Scenario Analytics use case templates; `agent-control` panel placement)

## Context

The editing surface for the Agent Model's adaption exists threefold: the standalone
scenario configurator page (T-0115), the Control tab of Data-Driven Model Generation
(`mg-ctl`, ADR 0035 §4) and — since the Scenario Analytics rework — the `agent-control`
panel of every scenario column (Agents Model Adaption area, `<sa-sN>-ctl`, ADR 0038).
All three mounts render the same section forms built by `scenario_configurator`; the
latter two were mounted through factory functions that live inside `scenario_configurator`.

The underlying user model (2026-11-16): there are two base models — the State Model and
the Agent Model. A Scenario consists of both base models, their adaptions and the
simulation configuration. What is edited "under Agents Model Adaption" therefore belongs
to the *agent model adaption* — an own concept and an own module, embedded in Model
Generation and in Scenario Analytics. Until now that concept had no module boundary in
the code: it hid as a prefix convention inside the scenario configurator.

## Decision

1. `ofact_ui/modules/agent_model_adaption/` is a new ADR 0003 plugin module. It owns the
   adaption surface: the mounted sections (`CONTROL_SECTIONS` — every scenario form
   section except `scenario`, plus the ResourceAgent table), the Control-tab prefix
   `mg-ctl`, the Scenario Analytics panel suffix `ctl`, and the factories
   `control_panel(prefix)` / `register_control_panels(prefixes)`.
2. The generic editor core (forms, field options, infoboxes, callbacks, collect /
   validate / save) stays in `scenario_configurator` and is imported by the new module —
   one set of edit forms, no duplication. `scenario_configurator` exposes
   `register_editors(app, prefixes, sections=None, save_to_scenario=True)` as the public
   generic registrar; its own `register_callbacks` wires only its scenario editors.
3. Mounts and component IDs stay unchanged: the Control tab keeps `mg-ctl-sc-*`, every
   scenario column keeps `<sa-sN>-ctl-sc-*`. No layout, use case template (ADR 0038) or
   project config breaks; the catalog panel id stays `agent-control`.
4. Save semantics (Option A — ADR 0035 unchanged): adaption edits are scenario-file
   sections or thin agent-model variants; base models are never mutated. The panel's
   "Save" downloads the YAML; the scenario file is written by the column's
   "Save scenario" button (`analytics.callbacks.simulation`).
5. Removed with the move: the "Save to scenario" button on the DD-MG Control tab
   (`mg-ctl-sc-save`). It was rendered but never wired in either runtime — the Control
   tab is adaption editing; scenario files are written by the Scenario Analytics columns.
6. The module has no standalone entry point (no own page/port); it only runs embedded.

## Option B — deferred, possible next step

Move the default behaviour sections (`order_agent`, `resource_agent`, possibly
`runtime`/`profile`/`system`/`release`/`engine`) into the base Agent Model, so a
scenario carries only the adaption deltas plus the simulation configuration. This would
supersede parts of ADR 0035 §1/§3 — the variant semantics ("changing CONWIP creates
only a new scenario file") would flip for these values — and requires domain changes in
`ofact/twin/agent_control_v2` (loader, variant helpers, simulate). Only together with its
own ADR and once the current domain work in `ofact/` has settled. The module boundary of
this ADR stays valid for Option B.

## Consequences

- Model Generation and Scenario Analytics import the adaption surface from one module
  with one public API; `scenario_configurator` shrinks to the generic editor plus its
  standalone page.
- Registration paths change once: `ofact_ui/app.py`, the DD-MG standalone entry and
  `scenario_analytics.register` register the Control-tab/senario-column editors through
  `agent_model_adaption`.
- Tests for the panel move to `ofact_ui/tests/modules/agent_model_adaption/`.
- Removed behaviour (see Decision 5) is covered by an updated Control-tab test that now
  asserts the button's absence.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Keep the factories inside `scenario_configurator` | no visible module boundary for the adaption concept; the user model asks for an own module embedded in MG and SA |
| Move the editor core into `agent_model_adaption` too | churn without gain: the core is shared with the standalone scenario editor (which keeps the `scenario` section) |
| Re-wire the Control tab's "Save to scenario" button instead of removing it | out of scope: the button writes whole scenario files, which ADR 0035 §4 assigns to the SA columns' save flow; re-activating it would need its own concept first |
