# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# AGENTS.md — ofact_ui/

This file supplements the repository-root `AGENTS.md`. Global rules (commands,
style, guardrails, DoD, read-order) live there and apply unchanged here.
Only the rules below are specific to the `ofact_ui` package.

## Scope
`ofact_ui` is the operator dashboard: a Dash-based frontend for monitoring
and interacting with a digital twin. No code under `ofact_ui` imports the
legacy `operator_view` package (ADR 0016).

## Structure

| Path         | Responsibility                                                                        |
|--------------|---------------------------------------------------------------------------------------|
| `app.py`     | Combined-app entry point (Port 8050): sys.path setup, favicon sanity check, starts Dash. |
| `index.py`   | Combined-app shell: URL routing, sidebar, shared-state callbacks.                     |
| `layout.py`  | Root layout and the nav-ID constants (single source of truth for sidebar targets).   |
| `styles.py`  | Shared CSS-in-Python style dictionaries and brand palette.                            |
| `pages/`     | Thin page layer, one package per page (`factory_visualization`, `general`, `manually`, `model_generation`, `scenario_analytics`). Composition only, no business logic. |
| `modules/`   | Reusable Dash modules (ADR 0003 plugins; exceptions `factotum`, `shared`). See `modules/README.md`. |
| `tests/`      | Central test tree for the whole package: `tests/modules/<module>/`, `tests/pages/<page>/`; root `tests/conftest.py` bootstraps the test sys.path (repo root + `ofact_ui` on it). |
| `assets/`    | Single point of truth for all served assets: brand assets (logo, favicons), the global stylesheet (`base.css`, `components.css`), the agent illustrations. Every entry point serves exactly this folder — nothing is copied. |
| `docs/`      | Package-local docs: `c4-model.md`, `dash-structure-guideline.md`, `design-guideline.md`, `migration-plan.md`. |
| `logs/`      | Runtime logs (`*.log`, gitignored). Never commit.                                    |
| `README.md`  | Architecture overview: entry points, page layer, module layer, control/state, page→module mapping. |

## Commands
- Combined app: `python ofact_ui/app.py` (Port 8050, opens the browser).
- Standalone: `python -m ofact_ui.modules.scenario_analytics.run_standalone` (8051),
  `python -m ofact_ui.modules.data_driven_model_generation.run_standalone` (8052),
  `python -m ofact_ui.modules.factory_visualization.run_standalone` (8053),
  `python -m ofact_ui.modules.scenario_configurator.run_standalone` (8054).
- FV React bundle: `python -m ofact_ui.modules.factory_visualization.react_build`
  (npm via the `[fv-build]` extra or system PATH; `--force` rebuilds)
  → served by Dash under `/fv/react/` (missing bundle answers 404 with a build hint);
  `FV_REACT_DEV=1` points the iframe at the Vite dev server (Port 3000).
- Tests: `pytest ofact_ui -q`.

## Module invariants
- Texts on the pages are for non-technical users: every parameter carries a short info icon
  (`shared/info_icon.py`) right next to it instead of an explanatory text block; visible
  texts name no design documents, task ids, code or file formats.
- This package is a view on the digital twin, not a second source of truth. Do
  not duplicate domain logic or state-model classes here; consume the state from
  `ofact/` (or its serialized form). The `StateModel` stays authoritative.
- Pages are thin; modules are ADR 0003 plugins: each exports `create_layout(standalone=True)`,
  `register_callbacks(app, standalone=True)`, `get_stores()`. Exceptions: `factotum`
  (widget, `register(app)`) and `shared` (no layout).
- Every module prefixes its component IDs (`mg-`, `sa-`, `fv-`, `sc-`, `factotum-`, `shared-`)
  to avoid collisions in the combined app. `manual_model_generation` lives inside the
  `mg-` namespace: its panel/stores use `mg-ma-*` IDs, and the nav grid it owns
  but renders inside `data_driven_model_generation` keeps the rendering view's `mg-nav-*` IDs
  for its cards, subpanels and selection line. The shared `manually_header`
  component of `manual_model_generation` keeps its `mg-ma-*` IDs when the nav grid
  mounts it inside the MG view — the two routes that mount it
  (`/model-generation` and `/model-generation/manually`) are exclusive, so no
  id exists twice in one layout.
- `scenario_configurator` is the generic v2 scenario YAML editor (ADR 0003 plugin, ADR 0035):
  it owns the `sc-` id namespace and the form/callback core, mounted standalone (page, plain
  `sc-*`, Port 8054) or prefixed per scenario. The Agent Model *adaption surface* lives in
  `agent_model_adaption` (ADR 0039), embedded only, built on that core: the Control tab of
  Data-Driven Model Generation (`mg-ctl-sc-*`) and one `agent-control` panel per Scenario
  Analytics scenario column in the Agents Model Adaption area of the Scenario Creation card
  (`<sa-sN>-ctl-sc-*`, ADR 0038 building block, placed by the Use Case Templates). The SA
  panels register via `register_control_panels` inside the SA module's `register_callbacks`;
  the column's "Save scenario" button keeps its plain `<sa-sN>-sc-*` IDs.
- The Control-tab "Save" writes the base Agent Model to `models/agents/<name>_agents_v2.yaml`
  (T-0146 Part A) and registers it in `shared/current_agent_model.py`; "Derive from current
  model" registers it in-memory. The SA Agents Model dropdown offers that entry via
  `current_agent_model.CURRENT_AGENT_MODEL_OPTION` (`__current_agent_model__`) — the run builds
  the `ScenarioConfig` from the registered mapping, no file needed. The SA `agent-control`
  panels keep the YAML download (their files are written by the column's "Save scenario").
- Store ownership: shared stores live in `modules/shared/state/store.py`; module-local
  stores are owned by each module (`get_stores()`). Never write into another module's stores.
- Unsaved-changes guard (ADR 0049): every save surface registers in the shared
  `shared-dirty` store keyed by its save-button id — a watchdog callback marks its key dirty
  on any edit, its save callback accepts the shared `shared-save-request` store as an
  additional input (popup "Save") and acknowledges by marking its key clean plus consuming its
  request entry. Payload shapes live in `modules/shared/unsaved.py`; the guard, popup
  (app-level `shared-unsaved-modal`, Save / Ignore / Cancel) and replay callbacks live in
  `index.py`. A new save surface wires all three parts in its owning module.
- The MG automatic decisions review modal (`ui/panels/decisions_review_modal.py`, app-level,
  `mg-adr-*` ids) is the single entry point for the pipeline's review pause points. Four
  tabs: "Classification" (subtype proposals of the families Process and Resource, content
  ids `mg-str-*`), "Entities" (read-only lists of the recognized Resources, Parts,
  Processes and Orders once the State Model is created, content ids `mg-dto-*`, no
  Approve), "Process Models" (section "Process Time Models": proposed process time
  models per Process incl. fitted parameters and evidence, content ids `mg-ptm-*`;
  section "Transition Models": proposed origins / destinations per Process, corrected via
  multi-select of the Resources, content ids `mg-tmr-*`; section "Resource Models": Resource
  Groups per Process as Entity Types plus main resource Entity Types, editable, addable and
  removable, content ids `mg-rmr-*`; both hidden unless the spec enables their review) and
  "Resource Models" (section "Resource Availability", content ids `mg-avr-*`, incl. the
  blocks Gantt fed only by the serialized artifact). Every section is a collapsed
  `mg-adr-sec-<key>`; only the section of the pending review opens, explanations sit in
  info icons beside the section titles. It is a view on the review artifacts
  beside the pipeline spec, not a second classifier or derivation: when the
  `SubtypeReview` (ADR 0041), `AvailabilityReview` (ADR 0045, opt-in via the pipeline
  spec's `general: Availability Review: interactive` key) or `ProcessTimeModelReview`
  (ADR 0048, opt-in via `general: Process Time Model Review: interactive`) or
  `TransitionModelReview` / `ResourceModelReview` (ADR 0058, opt-in via `general:
  Transition Model Review: interactive` / `Resource Model Review: interactive`) step
  reports review-pending,
  the modal opens automatically — on the tab of the pending review — or via the pipeline
  panel's "Automatic Decisions Review" button. Approvals stay per review (the pipeline
  pauses at different points): each tab keeps its own Approve that persists corrections
  only through `PipelineRun.approve_subtype_review` /
  `PipelineRun.approve_availability_review` /
  `PipelineRun.approve_process_time_model_review` /
  `PipelineRun.approve_transition_model_review` /
  `PipelineRun.approve_resource_model_review` — never by recomputing classification,
  blocks, modes or model parameters in the UI. Reviewed availability modes apply through
  the existing update and the exported schedule file
  (`schedule_derived_from_executions.xlsx`); reviewed process time models (model type
  and/or parameters) apply through the next process time model update
  (`process_time_model_review/process_time_model_overrides.yml`); reviewed origins /
  destinations apply through the next transition model update
  (`transition_model_review/transition_model_overrides.yml`); reviewed Resource Groups
  through the next resource model update
  (`resource_model_review/resource_model_overrides.yml`).
- Control/state is per-pipeline (ADR 0006): shared base in `modules/shared/` plus variants
  `control_generation`/`state_generation` (MG) and `control_adaption`/`state_adaption` (MAD).
  `factory_visualization` has none — it is not a pipeline.
- `modules/shared/replay_instance.py` must always be imported fully-qualified so the
  per-scenario `Replay` registry stays a singleton.
- Scenario Analytics is built from Use Case Templates (ADR 0038): the screen (dialog,
  Scenario Creation card, results) and the SA sidebar sub-items follow the active
  project config. Do not hard-wire areas, Lifecycle Phases or Scenario Types per
  screen in code; extend the building blocks in `dashboard_config.yaml` instead.
  `modules/scenario_analytics/use_case_templates/` holds user-created global
  templates (versioned data, not code).
- The combined app mounts both the repo root and `ofact_ui` on `sys.path`, so both
  `ofact_ui.modules...` and bare `modules...`/`pages...` import spellings exist. Match the
  importing file's surroundings; no opportunistic import rewrites.
- Install extra: `[frontend]` (dash, dash-bootstrap-components, dash-vtk, plotly, pydantic, pyyaml).
- Naming: where domain terms appear, use only terms from `12-glossary.md`.

## Documentation update policy (structural changes)
- `ofact_ui/README.md` and `ofact_ui/AGENTS.md` must always reflect the actual structure of
  this package. They are contract documents, not nice-to-have docs.
- "Structural" means: new/removed/renamed module or page, moved files, new entry point
  or port, changed plugin interface (ADR 0003), changed store IDs, prefixes or ownership,
  changed layering (pages vs. modules).
- On any such change: first ask the user which sections of the two files should be updated
  (propose the affected sections), then update both files mandatorily in the same
  change-set. Never leave them drifting from the code.
- If the change also affects the root `AGENTS.md` or `docs/architecture/`, propose those
  updates separately instead of editing them unasked.

## Testing policy
- Tests are welcome but do not block small focused changes (per root policy).
- Nearest tests: `ofact_ui/tests/modules/<module>/` and `ofact_ui/tests/pages/<page>/`
  (central test tree, mirroring the module/page layer). Reuse
  before inventing.
- One behaviour per test. Do not mock our own domain code.

## What does NOT belong here
- Domain rules, state-model changes, or agent control: those go to `ofact/`.
- Do not add production dependencies without proposing first (see root
  read-order); frontend deps are pinned in `pyproject.toml` under `[frontend]`.
  The npm toolchain is FV build tooling only, not a Python dependency.
- Do not commit build or runtime artifacts: `react/dist`, `logs/`.

## Key references
- `ofact_ui/README.md` — overall architecture (entry points, pages vs. modules).
- `ofact_ui/modules/README.md` — module library, plugin interface, standalone ports.
- `ofact_ui/docs/c4-model.md` — C4 model for this package.
- ADRs 0003, 0005, 0006, 0007, 0016, 0017 in `docs/architecture/adr/`.
