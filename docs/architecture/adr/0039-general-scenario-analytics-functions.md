# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0039. General Scenario Analytics functions in ofact, project specifics as configuration

- Status: accepted (user, 2026-11-10)
- Date: 2026-11-10
- Supersedes: the project function module `show_case_code.py` as required file of a
  Scenario Analytics project (`dashboard_config.yaml` → `project.functions`,
  `project_structure.required_files`)
- Affects (E-022):
    - `ofact/planning_services/scenario_analytics/scenario_kpis.py` (new module of general
      functions)
    - `ofact_ui/modules/scenario_analytics/` (function loading, project config v2)
    - `ofact_ui/modules/analytics/callbacks/simulation.py`
    - `projects/bicycle_world/scenarios/{t_shirt,current}/show_case_code.py`
- Related:
    - ADR 0038 — project config v2 (Use Case Templates)
    - ADR 0035 — scenario parameters in `models/scenarios/`

## Context

Scenario Analytics loads its schedule and KPI functions from the `show_case_code.py` of
the selected project (`dashboard_config.yaml` → `project.functions`) and requires the
file. The t_shirt file (≈ 500 lines) mixes functions that work on any StateModel —
schedule, actual / planned hours, delivery reliability, finished Orders, utilization —
with project specifics: the reference resource types of the schedule (`WorkStation`),
the shown resources, the v1 run parameters (`update_simulation_input_parameters`) and
Excel helpers. `bicycle_world/scenarios/current/show_case_code.py` only re-exports the
t_shirt functions. A data-driven generated model needed a project-code change to get a
schedule (T-0178), although nothing about it is project-specific.

## Decision

1. **General functions in ofact.** The schedule and KPI functions move to
   `ofact/planning_services/scenario_analytics/scenario_kpis.py`, parameterised instead
   of hard-wired: `reference_resource_types`, `shown_resources`, `relevant_processes`,
   `event_type`. Defaults: reference resource types `WorkStation` if the model has any,
   otherwise `StationaryResource` (T-0178); all resources; all value-added processes;
   `ACTUAL`.
2. **Project specifics as configuration.** The Scenario Analytics project config v2
   (ADR 0038) gets an optional `analytics` block (`reference_resource_types`,
   `shown_resources`, `relevant_processes`; user, 2026-11-10); the run passes it to the
   general functions. Missing values take the defaults of §1. A configured entry list
   that matches nothing in the loaded model (e.g. a data-driven generated model of the
   same project with other resource names) falls back to the default for that model and
   is logged (user, 2026-11-10).
3. **No required project module.** Scenario Analytics calls the general functions
   directly; `show_case_code.py` is no longer a required file and no longer loaded. The
   v1 run hook `update_params` is removed (user, 2026-11-10): it only wrote the
   command-line defaults `config.yaml` of a manual `main.py` start.
4. **t_shirt.** The t_shirt `show_case_code.py` and the re-export in
   `bicycle_world/scenarios/current` are removed once nothing imports them (user
   confirmation per file).

## Consequences

- Positive: new projects and generated models get schedule and KPIs without code;
  project differences are visible in one config file.
- Positive: KPI logic lives in the framework (`ofact_ui` stays a view, `ofact_ui/AGENTS.md`).
- Negative: the `project.functions` indirection disappears; a project that needs
  different KPI logic needs a framework extension or a new config option.
- Follow-up: E-022 (T-0179 … T-0188).
