# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0026. Run the twin workflow in the frontend on agent_control_v2

- Status: accepted
- Date: 2026-11-04
- Affects (E-018):
    - `ofact_ui/modules/data_driven_model_generation/utils/pipeline_runner.py` —
      the pipeline result is stored as a scenario StateModel (static + dynamic file)
    - `ofact/twin/agent_control_v2/config/default_scenario.py` (new) — default
      v2 scenario YAML derived from a StateModel
    - `ofact/planning_services/scenario_generation/state_model_adaption.py` —
      duplicate an existing resource and bind it into selected Processes
    - `ofact_ui/modules/analytics/callbacks/` — run mode "simulation (v2)"
    - `ofact_ui/modules/shared/current_state_model.py` (new) — current
      StateModel shared across pages; next-step actions in the existing modules
- Related:
    - ADR 0003 — plugin interface; ADR 0016 — replay singleton
    - ADR 0019, 0020 — v2 in-process runtime and simulation execution
    - ADR 0021 — v2 scenario YAML; ADR 0023 — ResourceAgent resource pool

## Context

The pieces of the twin workflow exist but are not connected: the "From Data"
page runs the data integration pipeline and stores the StateModel as
`models/state/<name>.xlsx` without ProcessExecutions (`dynamics=False`); the
analytics replay mode reads `data/<name>.pkl` with ProcessExecutions; the
analytics simulation mode imports a scenario `main.py` with the v1 signature;
`ScenarioSimulation(config, state_model).run()` already runs v2 without
`main.py`; a v2 scenario YAML must be written by hand or in the scenario
configurator; `StateModelAdaption.duplicate_stationary_resource` binds a copy
only into Transition Models. Users must switch between pages and files to get
from data to a simulated variant.

## Decision

We will connect the existing pages into one workflow on `agent_control_v2`,
carried by a current StateModel, with these rules:

1. **Hand-off of the pipeline result.** After a pipeline run the StateModel
   becomes the *current StateModel* (rule 7) and can be used on the other pages
   without saving. Saving is a user decision: the save dialog asks for `<name>`
   and which models to save, named by glossary term, not by file format —
   **Static State Model** ("structure and Orders, no history — input of the
   simulation") and/or **Dynamic State Model** ("incl. executed
   ProcessExecutions — input of the replay"); both are preselected. Storage is
   an implementation detail: today `models/state/<name>.xlsx` (static,
   unchanged behaviour) and `data/<name>.pkl` (dynamic). Saved models are
   listed by scenario management as today.
2. **Default agent model.** `derive_scenario_config(state_model, name,
   state_model_path) -> ScenarioConfig` builds a v2 scenario (ADR 0021): fast
   profile, in-process runtime, default release / OrderAgent / engine sections,
   `start` = earliest order date in the StateModel, and **one ResourceAgent per
   Entity Type** holding all resources of that Entity Type as a resource pool
   (ADR 0023). Covered are resources whose Entity Type (or super Entity Type)
   occurs in a Resource Group of any Process; agent name
   `<entity_type_name>_agent`. The result is stored as
   `models/agents/<name>_v2.yaml` and edited in the scenario configurator; all
   checks stay in `ScenarioConfig` (rules 1–5).
3. **v2 simulation without `main.py`.** The UI loads the static StateModel and
   the `<name>_v2.yaml` and calls `ScenarioSimulation(config, state_model).run()`
   in its worker thread; no new runner class. v2 runs are serialised (one at a
   time per process) because the in-process runtime resets process-wide state in
   its tear-down. The v1 `main.py` mode stays unchanged. The user chooses the
   Order source per run: **integrated Orders** (the Orders of the StateModel,
   a what-if on the same Orders as the replay) or **generated Orders** (the
   StateModel is loaded with `state_model_generation_settings`
   `order_generation_from_excel: False` and an `order_amount`, as in the t_shirt
   `main_v2.py`).
4. **Add resource = duplicate an existing resource.** The user picks an
   existing resource of the StateModel (the *source resource*, e.g. the
   workstation `screen_printer_ws`) and a name for the copy.
   `StateModelAdaption` gets `duplicate_resource(source_resource, new_name,
   processes=None)`: the copy keeps the source resource's Entity Type and
   attributes, so the Resource Groups (which list Entity Types) already accept
   it; it is added as possible origin / destination to the Transition Models of
   the given Processes (default: every Process whose Transition Model lists the
   source resource). Unknown names or a name clash raise `ValueError` before the
   StateModel changes. Position and other attributes are edited afterwards.
5. **Agent model follows.** `add_resource_to_scenario(config, source_resource,
   new_name) -> ScenarioConfig` appends the new resource to the ResourceAgent
   that holds the source resource (the Entity Type pool); all other entries and
   overrides stay unchanged.
6. **Variant, not overwrite.** Adding a resource saves StateModel and YAML as a
   new scenario variant (`<name>_<variant>`); the baseline stays untouched so
   both can be simulated and compared in analytics.
7. **Workflow inside the existing pages via a current StateModel.** No new
   workflow page. The model loaded or generated last is the *current
   StateModel*, carried across pages: the existing session store
   `shared-state-model-ref` (today only set by manual model generation) holds
   its reference, and a server-side registry
   `ofact_ui/modules/shared/current_state_model.py` holds the object (same
   singleton import rule as ADR 0016). "From Data", "Manually" and scenario
   analytics set it; each page offers the next step on it, e.g. scenario
   analytics shows "Replay current model", the scenario configurator "Derive
   agent model from current model", manual model generation "Duplicate
   resource". A header badge shows which StateModel is current and whether it
   is saved.

## Consequences

- Positive: the user gets from data to a compared variant without code or
  hand-written YAML; v2 is reachable from the UI; existing modules are reused.
- Positive: replay and simulation share one `<name>`, so baseline replay,
  baseline simulation and variant simulation are comparable.
- Positive: no new page; the user keeps working in the pages they know, the
  current StateModel connects them.
- Negative: Static and Dynamic State Model of one `<name>` can drift apart if
  the user saves only one of them.
- Negative: the current StateModel lives in server memory per process; it is
  lost on restart unless saved.
- Negative: one v2 simulation at a time in the UI process.
- Negative: the default agent model is a starting point only (e.g. no per-agent
  Process filter); data gaps of the pipeline (Process Time Models, capacities,
  positions) surface as `ScenarioConfig` warnings.
- Follow-up: E-018 T-0135 shrinks to tests for the worker-thread run and the
  sequential runs (no new API); T-0140 replaces the workflow page by the
  current StateModel and the per-page next-step actions; chapter 05 lists
  `current_state_model`, chapter 06 gets the workflow scenario.

## Alternatives considered

| Option | Rejected because |
|---|---|
| One ResourceAgent per resource | Many agents for pools of equal resources; the user chose per Entity Type (2026-11-04). |
| Store only `.pkl` with dynamics, simulate from it | The simulation would start with the executed ProcessExecutions of the past in its StateModel. |
| New v2 runner class for the UI | `ScenarioSimulation.run()` already is that runner. |
| A generated `main_v2.py` per scenario | Code generation; the v1 `main.py` signature does not fit v2. |
| Create a resource from scratch (type, capacity, Process Time Model) | Larger form and more validation; duplicating an existing resource is enough for the MVP (user, 2026-11-04). |
| Separate guided workflow page (stepper, `/workflow`) | Second entry point next to the existing pages; the user wants the workflow inside the existing pages (2026-11-04). |
| Always save the pipeline result as both files | Saving and its format are a user decision (2026-11-04). |

## Revision 2026-11-07 (ADR 0035)

Rules 2, 5 and 6 change their **save targets** to the ADR 0035 file split —
the behaviour stays, the files become thin:

- **Rule 2:** "Derive agent model" now separates the base models: the agent
  model is written to `models/agents/<name>_agents_v2.yaml`, the scenario to
  `models/scenarios/<name>.yaml` (referencing both). The scenario configurator
  saves this split pair; the Control tab of the model generation page edits
  the agent model only (the scenario sections live in the Scenario Analytics
  Run Simulation card).
- **Rule 5:** unchanged mechanics — `add_resource_to_scenario` still appends
  the copy to the source's ResourceAgent pool — but the result lands in the
  agent model file named above when the variant is saved.
- **Rule 6:** a variant writes only what changed: a new Static State Model
  when the model was adapted, a new agent model file when the pool structure
  changed, and always a thin scenario in `models/scenarios/<name>_<variant>.yaml`.
  Unchanged parts are referenced, not copied; version-1 monolith baselines keep
  the old full-copy behaviour (fallback). See
  [0035-decouple-agent-model-from-scenario.md](0035-decouple-agent-model-from-scenario.md).
