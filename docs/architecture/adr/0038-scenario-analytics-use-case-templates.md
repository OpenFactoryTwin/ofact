# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0038. Scenario Analytics screens are built from project-configured Use Case Templates

- Status: accepted (user, 2026-11-10)
- Date: 2026-11-10
- Supersedes: the version-1 project config of Scenario Analytics
  (`models/scenario_analytics/*.yaml` with flat `inputs` / `kpis` / `charts`)
- Affects (E-021):
    - `ofact_ui/modules/scenario_analytics/dashboard_config.yaml` (element catalog, areas,
      global Use Case Templates)
    - `ofact_ui/modules/scenario_analytics/config/` (project config v2)
    - `ofact_ui/modules/scenario_analytics/layouts/builder.py`, `config_apply.py`,
      `config_form.py`, `config_picker.py`
    - `ofact_ui/modules/scenario_management/callbacks/scenarios.py`
    - `ofact_ui/index.py`, `ofact_ui/layout.py` (sidebar)
- Related:
    - ADR 0003 — plugin interface (unchanged)
    - ADR 0007 — scenario_analytics split into scenario_management + analytics
    - ADR 0035 — scenario parameters in `models/scenarios/` ("Save scenario")

## Context

The Scenario Analytics screen is assembled from hard-wired rules spread over the code:
the lifecycle phases Design / Optimization / Planning / Control are sidebar sub-areas
(`SA_AREA_BTNS`) with a fixed filter of the allowed scenario types (`design` → Simulation
only); the scenario types and their steps live in `utils/templates.py`; the areas of the
Scenario Creation card in `builder.py` (`CONFIG_SECTIONS`); the editing panels
(resource duplication, resource failures, process model) hang below the card in every
mode. The project config (v1) only selects flat lists of inputs, KPIs and charts.

Users want to describe *use cases* per project and have the screen follow them
(user, 2026-11-10): a use case names its lifecycle phases, the scenario types it offers,
which elements appear in which area of the Scenario Creation card and which results
(KPIs, charts, process visualization) it shows. The lifecycle phases leave the navigation;
the project's use cases take their place.

## Decision

1. **Term.** A *Use Case Template* describes one kind of analysis on the Scenario
   Analytics screen. It replaces "use case" as forbidden synonym of Scenario in the
   glossary; *Lifecycle Phase* (Design, Optimization, Planning, Control) and *Scenario
   Type* (Replay, Simulation, Plan Validation) become glossary terms.
2. **Building blocks** (module catalog, `dashboard_config.yaml`), shipped with the code:
   - the elements: input fields, editing panels (`resource-duplication`,
     `resource-failures`, `process-model`, `vap-selection`), KPIs, charts;
   - the fixed set of areas, in display order: `base_models`, `sales`, `resource`,
     `process`, `simulation_parameters`. New areas are a code change; none are planned
     for now (user, 2026-11-10).
   No Use Case Template ships with the module (user, 2026-11-10).
3. **Use Case Template** — one shape, used in two places: `id`, `label`,
   `lifecycle_phases` (one or more), `scenario_types` (one or more), `scenario_creation`
   (area → element ids; every element at most once per Use Case Template; `base_models` is
   not assignable), `results` (`kpis`, `charts`, `process_visualization`). Element ids are
   validated against the catalog.
   - **Global** Use Case Templates are created by the user in the editor and stored one
     file per template in `ofact_ui/modules/scenario_analytics/use_case_templates/<id>.yaml`;
     they are available to every project.
   - **Project config v2** (`<scenario>/models/scenario_analytics/*.yaml`, `version: 2`):
     a list `use_cases` plus the project-wide `run` block. A project adds a global Use Case
     Template as a copy that records its origin (`based_on: <global id>`) and may then be
     adapted freely; later changes of the global template do not propagate. A project may
     also create a Use Case Template from scratch.
   - Version 1 is no longer read; loading it reports an error that names the file.
4. **Not configurable** (fixed in code):
   - base models per scenario type: Replay and Plan Validation — Factory Model from
     `data/` (`.pkl`); Simulation — Factory Model from `models/state/` and Agents Model
     from `models/agents/` / `models/scenarios/`;
   - Replay and Plan Validation show only the base models in the Scenario Creation card;
   - the "Save scenario" button and the execute button (label and action per scenario type).
5. **Binding.** A scenario column is bound to the Use Case Template and Scenario Type
   chosen when it is created (stored in `sa-scenarios-state-store` next to `mode`). A
   later change of that Use Case Template (user, 2026-11-10, option C):
   - show / hide changes (an element, KPI or chart added or removed, process
     visualization switched) apply at once to the open columns bound to it, by toggling
     visibility as `config_apply.py` does today — inputs and results are kept;
   - structural changes (an element moved to another area, order within an area) apply
     to new columns only; open columns keep their layout.
6. **Rendering.** The column renders every catalog element of its scenario type; elements
   not assigned by the Use Case Template stay in the DOM, hidden, because callbacks write
   to them (Dash skips callbacks with missing outputs or states). Areas without a visible
   element are not shown.
7. **Navigation.** The sidebar sub-items and the area card of Scenario Analytics list the
   Use Case Templates of the active project config instead of the lifecycle phases;
   lifecycle phases are shown as labels of a Use Case Template. The fixed phase filter is
   removed.

## Consequences

- Positive: one place (the project config) decides what a project's screen shows; new
  use cases need no code change.
- Positive: the hard-wired phase filter and area lists disappear from the code.
- Negative: existing v1 project configs must be recreated (user decision 2026-11-10: no
  migration).
- Negative: a project copy drifts from its global Use Case Template; `based_on` keeps the
  origin visible, re-adopting a changed template is a manual step.
- Negative: the sidebar becomes project-dependent; it must react to project and config
  changes.
- Negative: the DOM holds all catalog elements per column; acceptable for at most 15
  columns.
- Follow-up: E-021 (T-0168 … T-0177); `ofact_ui/README.md` and `ofact_ui/AGENTS.md`
  are updated with the navigation change (T-0177).

## Note (2026-12-01, ADR 0052)

The columns built from the Use Case Templates are chosen, opened, copied and deleted in
one header per slot above the columns (ADR 0052); a column opened from a saved scenario is
bound to the Use Case Template of the column shown in that slot, else to the chosen one,
else to the first template offering its Scenario Type. The Scenario Creation card has no
scenario row of its own any more.
