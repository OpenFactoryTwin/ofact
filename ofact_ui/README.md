<!-- This file was developed with AI assistance. -->

# Digital Twin & Scenario Simulation — Architecture Overview

`ofact_ui` is the operator dashboard of OFacT, extracted as its own top-level
package ([ADR 0005](../docs/architecture/adr/0005-operator-view-extract-ofact_ui-package.md)).
It separates **pages** (UI) from **modules** (domain-specific
building blocks). Pages contain no business logic — they only compose modules.
Each module implements the [ADR 0003](../docs/architecture/adr/0003-operator-view-plugin-interface.md)
plugin interface (`create_layout`, `register_callbacks`, `get_stores`), so it
runs standalone and inside the combined app (`ofact_ui/app.py`, Port 8050). Two
modules are exceptions and are documented as such below: `factotum`
(non-plugin widget) and `shared` (no layout, cross-module infrastructure).

The full C4 model (system context, containers, components) lives in
[`docs/c4-model.md`](docs/c4-model.md); the UI styling standard (DBC theme,
design tokens in `styles.py`, CSS assets) lives in
[`docs/design-guideline.md`](docs/design-guideline.md); the structural template
reference (dash-app-structure mapping, adopted rules for new code) lives in
[`docs/dash-structure-guideline.md`](docs/dash-structure-guideline.md); this file
is the shorter
architecture overview. No code under `ofact_ui` imports the legacy `operator_view`
package any
more ([ADR 0016](../docs/architecture/adr/0016-remove-operator-view-physical-model-from-ofact_ui.md)).

## 1. Entry points

| Entry point | Command (from repo root) | Port | Serves |
|---|---|---|---|
| Combined app | `python ofact_ui/app.py` | 8050 | Production target: all modules plus sidebar and route navigation (`index.py`, `layout.py`); opens the browser |
| SA standalone | `python -m ofact_ui.modules.scenario_analytics.run_standalone` | 8051 | SM layout + SM/AN callbacks + the FV callbacks behind the shared physical-model popup |
| MG standalone | `python -m ofact_ui.modules.data_driven_model_generation.run_standalone` | 8052 | MG callbacks (bound at import time) and `factotum`; no sidebar |
| FV standalone | `python -m ofact_ui.modules.factory_visualization.run_standalone` | 8053 | FV alone on a fresh Dash instance with a minimal sidebar; bundle routes and bridge included |
| SC standalone | `python -m ofact_ui.modules.scenario_configurator.run_standalone` | 8054 | Scenario configurator alone (v2 scenario YAML editor) |

Notes:

- All five entry points set up their own `sys.path`, so the commands work from
  the repo root as written; `python app.py` inside `ofact_ui` works as well. The
  combined app and the SA/MG standalones mount both package roots (repo root
  and `ofact_ui`); the FV and SC standalones mount only the repo root (both use
  fully-qualified `ofact_ui.*` imports, so they need no bare `modules.*`).
- `modules/scenario_analytics/app.py` is an engine-level entry (also Port 8051)
  that drives `DashboardEngine` directly from `dashboard_config.yaml` with the
  project picked in the in-dashboard settings panel. It is not the ADR 0003
  wrapper — for plugin-correct behaviour use the SA standalone entry.
- The React bundle is served by the Dash server itself under `/fv/react/`; see
  Section 3.2 for the build.
- All five entry points serve the same assets folder: `ofact_ui/assets` — the
  single point of truth for the brand assets (logo, favicons), the global
  stylesheet (`base.css`, `components.css`) and the agent illustrations. No
  entry point copies asset files at startup, so URLs like `/assets/<file>` work
  on every mount.

## 2. Page layer

| Page | URL | Purpose | Module composition |
|---|---|---|---|
| `Model Generation` | `/model-generation`, `/model-generation/from-data` | Creating the plant State Model (pipeline panel) | `data_driven_model_generation` + `manual_model_generation` (embedded, `standalone=False`); the `factory_visualization` microfrontend sits inside the Step Results modal's "Layout" tab of the pipeline panel |
| `Manually` | `/model-generation/manually` | Level 3 process model view: inspect and edit a loaded model's processes (Sugiyama graph, right-click editing, save back to the source file) | `manual_model_generation` (`standalone=True`, full level 3 panel; project from the sidebar's shared store); no `factory_visualization` |
| `Scenario Analytics` | `/scenario-analytics` | Defining, executing and evaluating simulation scenarios | `scenario_management` + `analytics`; `factory_visualization` only via the shared physical-model popup of the SM layout |
| `Factory Visualization` | `/factory-visualization` | Bare deep link to the 2D/3D view; no sidebar leaf by design | `factory_visualization` alone; shows a waiting placeholder until a pipeline has run in the same session |

**Layer structure:**

- **Top level:** `Model Generation`, `Manually`, `Scenario Analytics`,
  `Factory Visualization` (deep link only).
- **`Model Generation` is mode-driven, not URL-driven:** `Manually` and
  `Data-Driven` are two modes of the same dashboard, switched by buttons on the
  page. The sidebar sub-items navigate to `/model-generation` with
  `?mode=manual` / `?mode=from_data`, which pre-selects the creation mode and
  skips the module's "how should the model be created?" popup; the
  `/model-generation/from-data` route is an alias rendering the same layout
  fragment.
- **`Scenario Analytics` sub-items are Use Case Templates** (ADR 0038): the
  sidebar lists the Use Case Templates of the active project config of the
  sidebar project, with their Lifecycle Phases as labels. A click opens the page
  and preselects the template in the new-scenario dialog, whose Scenario Types
  follow the template. Nothing is carried in the URL; an old `?mode=<phase>`
  link selects nothing. The in-view card lists the same templates.
- **`Manually` is a distinct page:** it composes the full level 3 process
  model panel of `manual_model_generation` (standalone mode), unlike the embedded MAD
  inside `Model Generation`. The panel header is the shared `manually_header`
  component; the project comes from the sidebar's shared project store —
  there is no in-panel project picker. Its nav id (`nav-manually`) is declared but has no
  sidebar element — the page is reachable as a deep link and via the
  *Processes / Process Model* tile of the manual-mode nav grid, which
  redirects here. The nav grid carries the same shared header
  (`title="Manually"`, picker + create but no save/back): picking a file
  loads it and publishes it in the shared `shared-state-model-ref` store
  ("load only, the tile navigates"), so the Manually page starts with the
  file picked last.

## 3. Module layer

All modules live under `ofact_ui/modules/`. The core modules implement ADR 0003.

| Module | Responsibility | ADR 0003 |
|---|---|---|
| `data_driven_model_generation` | Deriving a model from data sources (parsing, mapping, validation, pipeline orchestration); includes the automatic decisions review modal (app-level, `mg-adr-*` ids, tabs "Classification" / "Process Models" / "Resource Models") that opens when a review step reports review-pending — subtype classifications (ADR 0041), proposed process time models per Process incl. fitted parameters (ADR 0048, `ProcessTimeModelReview` step gated by the pipeline spec's `Process Time Model Review` general key) and proposed availability modes incl. blocks Gantt (ADR 0045, `AvailabilityReview` step gated by the `Availability Review` general key); corrections are persisted per tab via the `subtype_overrides.yml` / `process_time_model_overrides.yml` / `availability_overrides.yml` artifacts beside the pipeline spec and applied through the existing updates (process time models through the next process time model update, availability through the exported schedule file); manual-creation mode renders the nav grid owned by `manual_model_generation` (`components/nav_grid.py`) | yes |
| `manual_model_generation` | Adapting/calibrating an existing model synchronously (load → edit → save); hosts the level 3 process model view on the `Manually` page (Sugiyama process network + overview graph, predecessor-group info, six right-click operations, save back to the source file, `mg-ma-store-*` stores); owns the manual-creation nav grid (`components/nav_grid.py`, styled purely with dbc + Bootstrap utility classes) rendered by `data_driven_model_generation` in manual mode, whose *Process Model* tile redirects to `/model-generation/manually`; owns the shared Manually header (`components/manually_header.py`, `mg-ma-*` ids, mounted by the nav grid and the level 3 panel) whose StateModel picker pre-loads the picked file via the shared `shared-state-model-ref` store | yes |
| `factory_visualization` | 2D/3D representation of the factory: React microfrontend in an iframe, typed `postMessage` bridge, replay playback (ADR 0004, ADR 0015) | yes |
| `scenario_management` | Managing scenarios, variants, files, project; owns the placeholder containers; builds its layout with SA's `LayoutBuilder` (remaining SM→SA coupling until T-0031) | yes |
| `analytics` | Simulation→results→KPI/visualization pipeline; content callback-rendered into SM placeholders | yes |
| `scenario_analytics` | Compatibility wrapper composing SM + AN; owns the engine-era parts (`DashboardEngine`, `LayoutBuilder`, engine callbacks, components, config, utils; retained for standalone Port 8051) and the Use Case Templates (ADR 0038): building blocks in `dashboard_config.yaml` + `config/catalog.py`, project config v2 in `config/use_case_config.py`, global templates in `use_case_templates/`, editor behind the config pen button | yes (wrapper) |
| `agent_model_adaption` | Agent Model adaption surface (ADR 0039): every scenario form section except `scenario` plus the ResourceAgent table, built on the `scenario_configurator` editor core (no duplicated forms); embedded only — the Control tab of Data-Driven Model Generation (`mg-ctl-sc-*`, whose "Save" writes `models/agents/<name>_agents_v2.yaml` and registers the `shared/current_agent_model` registry, T-0146) and one `agent-control` panel per Scenario Analytics scenario column (Agents Model Adaption area, `<sa-sN>-ctl-sc-*`, ADR 0038 building block placed by the Use Case Templates) | yes |
| `scenario_configurator` | Generic editor core for the v2 scenario YAML and its two base models (ADR 0035): section forms with infoboxes and dropdowns (fixed value lists from the domain enums, locked concept options), order pool agent + ResourceAgent table; standalone page (Port 8054, `sc-*`); the adaption module (ADR 0039) and prefixed scenario editors reuse its core via `create_layout` / `register_editors` | yes |
| `factotum` | Encapsulated LLM agent widget (button, speech bubble, chat window) | no — exposes `register`, `agent_widget`, `chat_window`, `message_bubble` |
| `shared` | Cross-module infrastructure — see Section 3.3 | n/a (no layout) |

### 3.1 `scenario_management` + `analytics` (split from `scenario_analytics`)

Per **ADR 0007**, the former `scenario_analytics` was split by responsibility
boundary:

- **`scenario_management`** owns scenario CRUD, file selection, project handling
  and the placeholder containers that analytics content is rendered into. In
  the current tree it builds its layout with SA's `LayoutBuilder` and the
  cached shared engine — the remaining SM→SA coupling until T-0031.
- **`analytics`** owns the full simulation→results→KPI pipeline (run
  orchestration, store write, chart/compare/data-viewer/physical-model
  rendering). Its `create_layout()` returns an empty `html.Div()` — content is
  callback-rendered into SM's placeholder containers.
- **`scenario_analytics`** remains as a thin compatibility wrapper composing
  SM + AN, so the standalone entry point (Port 8051) and any external consumers
  keep working unchanged. It owns the engine-era parts: `DashboardEngine`,
  `LayoutBuilder` (`layouts/builder.py`), engine callbacks, `components/`,
  `config` and `utils`.

SM and AN share the `sa-s{i}` prefix scheme; neither writes into the other's
stores — AN's `simulation.py` reads SM-owned file selection stores, but the IDs
are known at registration time (ADR 0007).

**Slot header and column summary (ADR 0052, E-029).** Above the columns, each of
the two slots has one header (`sa-slot<n>-*`, built by `LayoutBuilder`,
`slot_header_controls`): a dropdown with the open columns (unsaved ones marked "●"),
the saved scenarios (`models/scenarios/*.yaml`) and stored models (`data/*.pkl`,
replay) to open, and "+ New scenario"; "Duplicate" with its name field; "Delete"
behind a confirm dialog. Its options and value parsing live in
`scenario_management/slot_header.py`, its callbacks in
`scenario_management/callbacks/scenarios.py` (`_register_slot_header`). A column
opened from a file fills itself once its Base Models dropdowns have options. The
Scenario Creation card has no scenario row of its own. Each column starts with one
summary line (`<sa-sN>-summary-line`): mode, name, saved / "● unsaved", the number
of model changes (list as tooltip) and, after a run, its result figures
(`<sa-sN>-scenario-intro`). "Save scenario" sits before "Start Simulation"; a column
with unsaved changes cannot start (ADR 0050, T-0280). The slot header, the save flow
and the run button read the shared `shared-dirty` store, which the combined app
mounts.

### 3.2 `factory_visualization` — React microfrontend

`factory_visualization` embeds a React microfrontend (Vite + TypeScript SPA in
`react/`) via an `<iframe>` and bridges state through a typed `postMessage`
protocol (`state:init`, `state:update`, `selection:change`, `position:change`,
`navigation:request`, `resize`, `simulation:frame`). A `dcc.Store(id="fv-react-state-mirror")`
holds the latest state mirrored from React.

The bundle is served **production-first by the Dash server itself** (ADR 0015):
`register_callbacks` registers Flask routes under `/fv/react/` that serve the
built bundle from `react/dist`. Build it once with the helper — npm comes from
the `[fv-build]` extra (`nodejs-wheel`, part of `[all]`) or the system PATH:

```bash
python -m ofact_ui.modules.factory_visualization.react_build          # npm ci + build
python -m ofact_ui.modules.factory_visualization.react_build --force  # rebuild
python -m ofact_ui.modules.factory_visualization.react_build          # skip: dist/ exists
```

For frontend development use the Vite dev server directly:

```bash
cd ofact_ui/modules/factory_visualization/react
npm run dev                      # optional: Vite dev server on Port 3000
```

With `FV_REACT_DEV=1` the iframe points back to the Vite dev server
(`http://localhost:3000`) for frontend development. If the bundle is missing,
the `/fv/react/` routes answer 404 with a build hint.

Per **ADR 0004** the time-dependent representation is implemented: a
three.js-based 3D view with a 2D toggle (`FactoryView3D.tsx` / `FactoryView2D.tsx`)
and replay playback (Start/Stop/Reset plus speed slider, `fl_tick`) fed by the
per-scenario `Replay` registry (`shared/replay_instance.py`, ADR 0016).
Interactive editing of model elements inside the visualization is not
implemented.

### 3.3 `shared` — cross-module infrastructure

`shared` is not a plugin module (no layout, not ADR 0003). It provides the
cross-module building blocks used by `data_driven_model_generation`, `manual_model_generation`,
`scenario_management`, `analytics` and `factory_visualization` (the replay
registry):

- `context.py` — the `Ctx` dataclass (app, config, logger, project root,
  projects base, engine, prefixes, standalone flag)
- `callback_factory.py` — the `CallbackFactory` orchestrator
- `replay_instance.py` — the per-scenario `Replay` registry (ADR 0016): one
  `Replay` per scenario prefix plus the shared instance used by the combined
  app's factory_visualization playback. It must always be imported under its
  fully-qualified spelling so the registry stays a singleton.
- `helpers.py` — shared utility functions
- `current_state_model.py` / `current_agent_model.py` — the server-side
  "current model" registries: the current StateModel and the current Agent
  Model (registered by the Control tab of Data-Driven Model Generation,
  T-0146). The dropdown sentinels `CURRENT_MODEL_OPTION`
  (`__current_state_model__`) and `CURRENT_AGENT_MODEL_OPTION`
  (`__current_agent_model__`) run them instead of a file in Scenario
  Analytics.
- `unsaved.py` — the payload helpers of the unsaved-changes guard (ADR 0049):
  a popup (Save / Ignore / Cancel) asks before a switch destroys unsaved
  edits. The dirty state lives in the shared `shared-dirty` store keyed by a
  surface's save-button id; the guard, popup and replay callbacks live in
  `index.py` (combined-app shell), the per-surface watchdog / save-request
  wiring in the owning module.
- `control/` + `state/` — the shared control/state base (see Section 4)
- `header.py`, `project_discovery.py`, `project_url.py`, `favicon.py` — shared UI
  and project plumbing

## 4. Submodules — control/state pattern (ADR 0006)

Per **ADR 0006**, the control/state pattern is **per-pipeline**: a shared base
plus pipeline-specific variants.

| Submodule | Belongs to | Responsibility |
|---|---|---|
| `control` (shared base) | `modules/shared/control/` | Abstract `PipelineControl` protocol (`init`, `get_status`, `reset`, `store_results`, `get_params`/`set_params`, `run_step`/`run_all`) |
| `state` (shared base) | `modules/shared/state/` | `PipelineState` base TypedDict + the ADR 0003 store IDs (`STORE_PROJECT`, `STORE_STATE_MODEL_REF`) + the ADR 0049 guard stores (`shared-dirty`, `shared-unsaved-pending`, `shared-save-request`) |
| `control_generation` / `state_generation` | `data_driven_model_generation` | MG pipeline orchestration (multi-step, threaded, interval poller, DAG figure) |
| `control_adaption` / `state_adaption` | `manual_model_generation` | MAD synchronous single-operation editing (load/edit/apply/save — no multi-step, no polling) |

The shared base in `modules/shared/control/` + `modules/shared/state/` defines
the common contract; each pipeline extends it with its own state fields and
orchestration behaviour. Pages and callbacks interact with the pipeline through
these variants, not the shared base directly.

`factory_visualization` has no control/state variant — it is not a pipeline. Its
time-dependent animation is implemented in the FV callbacks and the React app
(ADR 0004), driven by the per-scenario `Replay` registry in
`shared/replay_instance.py`. Interactive editing of model elements directly in
the visualization is not implemented.

## 5. Page -> Module -> Submodule mapping

```mermaid
graph TD
  subgraph PAGES["Page layer"]
    MG[Model Generation]
    MA[Manually]
    SA[Scenario Analytics]
    FVV[Factory Visualization - deep link]
  end

  subgraph MODULES["Module layer"]
    MGE[data_driven_model_generation]
    MAD[manual_model_generation]
    FV[factory_visualization]
    SM[scenario_management]
    AN[analytics]
    SA_W[scenario_analytics - wrapper]
    AMA[agent_model_adaption]
    SC[scenario_configurator]
  end

  subgraph SUBS["control/state (ADR 0006)"]
    CTRL[control_generation / state_generation]
    CTRLA[control_adaption / state_adaption]
  end

  %% Page -> Module
  MG --> MGE
  MG --> MAD
  MA --> MAD
  SA --> SM
  SA --> AN
  FVV --> FV

  %% Module embeds FV
  MGE -->|"Layout sub-tab"| FV
  SA_W -->|"shared physical-model popup"| FV

  %% Module embeds the scenario configurator
  MGE -->|"Control tab"| AMA
  SA_W -->|"agent-control panel per scenario column"| AMA
  AMA -->|"editor core"| SC

  %% Wrapper -> real modules
  SA_W --> SM
  SA_W --> AN

  %% Module -> Submodule (composition)
  MGE --- CTRL
  MAD --- CTRLA
```

**Note:** `Manually` and the `Scenario Analytics` page do not compose
`factory_visualization` directly — the FV instance the user sees lives inside
the `data_driven_model_generation` "Layout" sub-tab and the shared physical-model popup.
The `factory_visualization` page is a bare deep link (no sidebar leaf) for
tests and E2E checks. `scenario_analytics` (wrapper) is omitted from the
submodule edges for clarity.

## 6. Architecture principles

- **Pages are thin:** Layout, routing, composition — no domain logic.
- **Modules are plugins (ADR 0003):** each exposes
  `create_layout(standalone=True)`, `register_callbacks(app, standalone=True)`,
  `get_stores()`, so it runs standalone and inside the combined app. The
  `standalone` flag suppresses the in-module project picker when the combined
  app's sidebar owns selection.
- **`factotum` and `shared` are exceptions:** `factotum` is a non-plugin widget
  (`register`/`agent_widget`/`chat_window`/`message_bubble`); `shared` is
  cross-module infrastructure with no layout.
- **Control/state is per-pipeline (ADR 0006):** a shared base in
  `modules/shared/` + pipeline-specific variants in `data_driven_model_generation` and
  `manual_model_generation` — the base does not know the concrete pipeline.
- **`scenario_management`/`analytics` are split by boundary (ADR 0007):**
  SM owns CRUD, file selection and project handling; AN owns the
  sim→KPI→visualization pipeline. They share the `sa-s{i}` prefix scheme and
  neither writes into the other's stores.
- **Separation of model and scenario:** The digital twin (`model_*`) is
  independent of scenarios (`scenario_management`), which only reference it.
- **`factory_visualization` is served production-first (ADR 0015):** the React
  bundle is a build artifact (`react/dist`) served by the Dash server under
  `/fv/react/`; the Vite dev server is a development-only fallback
  (`FV_REACT_DEV=1`).
- **`factory_visualization` as central view building block:** used by the
  `data_driven_model_generation` "Layout" sub-tab, the shared physical-model popup and its
  own deep-link route; not used by `Manually` — changes to its interface have
  the largest impact.
- **`From Data` spans both generation and adaption:** data-driven model creation
  feeds `data_driven_model_generation`, and `manual_model_generation` is embedded to adapt/re-instantiate
  models from new data. The manual-creation mode's navigation grid is owned by
  `manual_model_generation` but rendered inside `data_driven_model_generation`'s pipeline panel; its
  component IDs keep the `mg-` prefix to match the rendering view.
