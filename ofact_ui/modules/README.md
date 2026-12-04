<!-- This file was developed with AI assistance. -->

# ofact_ui/modules – Module Library

The `modules/` library bundles the reusable Dash modules of the Operator View.
Each module is either an **ADR 0003 plugin** (layout + callbacks + stores) or
an **exception** (non-plugin infrastructure such as `shared/` or the widget
`factotum/`).

A module can run standalone (`run_standalone.py`, own port) or be embedded in
the combined app (`..`, Port 8050). The routes that map modules to
pages live in `..`; the page→module composition lives in
`..`.

## ADR 0003 Plugin Interface

Every plugin module exports exactly these three functions (contract from
ADR 0003, T-0007):

| Function                | Meaning                                                                  |
|-------------------------|--------------------------------------------------------------------------|
| `create_layout(standalone: bool = True) -> Component` | Root layout of the module. `standalone=False` hides the in-module project picker (the sidebar takes over the selection). |
| `register_callbacks(app, standalone: bool = True) -> None` | Registers all callbacks of the module on `app`. |
| `get_stores() -> list`  | Returns the module-owned `dcc.Store` instances.                          |

Conventions:

- **Callback-ID prefix**: All component IDs of a module carry a unique prefix
  (`mg-`, `sa-`, `fv-`, `sc-`, `factotum-`, `shared-`) to avoid collisions in
  the combined app.
- **Store ownership**: Shared stores (project, state-model-ref) live in
  `modules/shared/state/store.py`; module-local stores are owned by each
  module itself (`get_stores()`).
- **Standalone**: `run_standalone.py` uses the same plugin interface with
  `standalone=True` (default).

## Module Overview

| Module                    | Type            | Role                                                                 |
|---------------------------|-----------------|----------------------------------------------------------------------|
| `analytics`               | ADR 0003 Plugin | Simulation→results→KPI/visualization pipeline (ADR 0007).            |
| `agent_model_adaption`    | ADR 0003 Plugin | Agent Model adaption surface: Control tab (MG) + SA `agent-control` panels (ADR 0039). |
| `factory_visualization`   | ADR 0003 Plugin | React microfrontend via iframe + postMessage (E-003). |
| `factotum`                | Non-Plugin      | Chat widget of the Factotum Assistant (`register(app)`).             |
| `manual_model_generation`          | ADR 0003 Plugin | Manual State Model adaption: level 3 process model view (`Manually` page) + nav grid (`From Data`). |
| `data_driven_model_generation`        | ADR 0003 Plugin | DSM pipeline configuration from data (`From Data` page).             |
| `scenario_analytics`      | ADR 0003 Plugin | Thin wrapper: composes `scenario_management` + `analytics` (ADR 0007). |
| `scenario_configurator`   | ADR 0003 Plugin | Generic v2 scenario YAML editor core: section forms, dropdowns, infoboxes (ADR 0035); standalone page. |
| `scenario_management`     | ADR 0003 Plugin | Scenario CRUD, variants, file selection; owns the visible LayoutBuilder. |
| `shared`                  | Non-Plugin      | Shared infrastructure: context, helpers, control/state base.         |

## Modules in Detail

### `data_driven_model_generation`

DSM pipeline configuration: creates and edits pipeline configuration files
(`.yml`) without manual YAML. Multi-step orchestration via `pipeline_runner`
(threaded execution, DAG-status polling).

- `create_layout` → root `Div` from `ui/layout.py`
- `register_callbacks` → imports `data_driven_model_generation.callbacks` (module-level
  `@app.callback` bind to `data_driven_model_generation.dash_app.app`); sets
  `file_callbacks.STANDALONE`
- `get_stores` → the 24 `mg-store-*` stores (tree-walk over the layout)
- Standalone: Port 8052; registers the embedded `manual_model_generation` callbacks
  (`register_mad(app, standalone=False)`) so the manual-mode nav grid works
  there too
- Detailed structure: see `data_driven_model_generation`

### `manual_model_generation`

Manual State Model adaption. Dual mode (OQ-3, Option B):
`standalone=True` renders the module's own page (`Manually` page) with the
full level 3 process model panel, `standalone=False` the embedding in
`From Data` (MG `pipeline_panel.py`). The panel shows the process network
(Sugiyama layout, crossing-minimised) plus an overview graph, an info area
for predecessor groups, a right-click context menu with six editing
operations (add/delete successor, add/delete predecessor group, add/remove
predecessor in a group) and a save button that writes the model back to its
source file (`.pkl`/`.xlsx`).

- `create_layout(standalone=True)` → `model_adaption_panel()`; `standalone=False` → empty `html.Div()`
- `register_callbacks` → imports `.callbacks` (binds to `data_driven_model_generation.dash_app.app`)
- `get_stores` → the 3 panel-local `mg-ma-store-*` stores (right-click
  payload, selected process, pending edit) — created with factory
  semantics in `stores.py`; the 4th store `mg-ma-store-refresh` travels
  with the shared `manually_header` component instead of the panel
- Project ownership: the panel has no project picker — it reads the project
  from the shared `shared-project` store (sidebar); it only picks the
  StateModel file itself
- Graphs additionally read the MG-owned `mg-store-exec-state` (embedded mode
  only; the Manually page never mounts that store, so the input stays inert)
- Control/state via `control_adaption` + `state_adaption` (ADR 0006)
- Component ownership: the manual-creation nav grid
  (`components/nav_grid.py` — domain-area cards with second-level button lists,
  exclusive accordion callback in `callbacks.py`) lives here, but is rendered
  by `data_driven_model_generation`'s `pipeline_panel.py` in manual creation mode; its
  component IDs keep the `mg-nav-*` prefix
  (cards/subpanels/selection line) to match the rendering view; the grid
  is styled purely with dbc and Bootstrap utility classes; the
  *Processes / Process Model* tile redirects to the Manually page via the
  shell's `url.pathname` (combined app only)
- Shared Manually header (`components/manually_header.py`): one header
  component for both Manually views — mounted by the nav grid
  (`title="Manually"`) and by the level 3 panel
  (`title="Process Model"`, plus the save and back buttons). The route pair
  `/model-generation` ↔ `/model-generation/manually` is exclusive, so the
  `mg-ma-*` ids of the header (picker dropdown, hidden create row, message
  line, refresh store) exist at most once per layout. The StateModel picker
  loads a picked file into the pipeline state and publishes it in the shared
  `shared-state-model-ref` store — whichever mount the pick happens on, both
  views preselect the deliberately picked file; the create row works on both
  mounts too. In the MG standalone app (Port 8052) the picker stays empty
  because the shared stores are not mounted
- Assets: none — the nav grid is styled purely with dbc and Bootstrap
  utility classes; since `data_driven_model_generation` is the only served
  assets folder, nothing needs to be copied anymore

### `scenario_analytics`

Thin **compatibility wrapper** after the ADR 0007 split: delegates to the two
plugins `scenario_management` (layout + lifecycle) and `analytics`
(simulation→KPI). Callers only need `register_callbacks(app)` — SM and AN are
wired up internally. `factotum` is registered exactly once by `analytics`.

### `agent_model_adaption`

The adaption surface of the Agent Model (ADR 0039): every scenario form
section except `scenario` plus the ResourceAgent table — built on the
editor core of `scenario_configurator` (imported via `create_layout` /
`register_editors`, no duplicated forms). What is edited here belongs to
the agent model adaption of the scenario at hand; base models are never
mutated (ADR 0035 — sections land in the scenario file, agents-table
edits become thin agent-model variants).

Embedded only, no own page or port:

- Control tab of `data_driven_model_generation` → `mg-ctl-sc-*` IDs
  (`create_layout` defaults; registered by the combined app and the
  DD-MG standalone via `register_callbacks`)
- One `agent-control` panel per Scenario Analytics scenario column
  (Agents Model Adaption area, ADR 0038 building block placed by the
  Use Case Templates) → `<sa-sN>-ctl-sc-*` via `control_panel` /
  `register_control_panels`; registered inside
  `scenario_analytics.register_callbacks`. The column's "Save
  scenario" button keeps its plain `<sa-sN>-sc-*` IDs (written by
  `analytics.callbacks.simulation`).

- `get_stores` → `[]` (every editor mount owns its `sc-store-loaded`)

### `scenario_configurator`

Generic editor core for the v2 scenario YAML (ADR 0021) and the two base
models it references (ADR 0035): one form per section (fields with
infoboxes, dropdowns where the domain defines a fixed value list), the
order pool agent and the ResourceAgent table; load / derive / validate /
save run through `ScenarioConfig` only. Mounted standalone (page, plain
`sc-*` IDs, `register_callbacks` with `prefixes=None`) or prefixed per
scenario via the generic `register_editors`.

- `get_stores` → the module-local `sc-store-loaded` (also mounted per editor
  instance)
- Standalone: Port 8054

### `scenario_management`

Scenario CRUD, variants and file selection. Owns the visible `LayoutBuilder`;
`analytics` renders its content callback-based into SM's placeholder
containers (ADR 0007).

- `get_stores` → SM-owned stores (`sa-settings-state-store` etc.), factory `-fl-` stores filtered

### `analytics`

The simulation→results→KPI/visualization pipeline (ADR 0007):
run orchestration (`simulation.py`), results, KPI calculation, charts and
viewers.

- `create_layout` → empty `html.Div()` — the visible layout belongs to `scenario_management`; AN content is rendered callback-based into SM placeholders (pattern like `manual_model_generation`, E-004 T-0027)
- `register_callbacks` → `CallbackFactory` + the 6 AN callback modules + `factotum` (AN owns the factotum registration)
- `get_stores` → 2 AN-owned static stores (`sa-data-viewer-current-prefix`, `sa-order-pool-viewer-current-prefix`)

### `factory_visualization`

React microfrontend (T-0015/T-0016) embedded via `<iframe>`; a `postMessage`
bridge (clientside callbacks + thin Python validator) exchanges state in both
directions.

- `create_layout` → `html.Iframe(id="fv-iframe", src="http://localhost:3000")` + `_create_stores()`
- `register_callbacks` → **from `.callbacks`** (no `register.py`): clientside install of the `window.message` listener, clientside forward `fv-react-state-mirror` → `postMessage`, Python validator `validate_fv_message` (confirms the `FvMessage` contract from `react/src/types.ts`)
- `get_stores` → 5 `fv-` stores
- Standalone: Port 8053; React dev server Port 3000
- Messages: `state:init`, `state:update` (Dash→React); `selection:change`, `navigation:request`, `resize` (React→Dash)

### `factotum` (Non-Plugin)

Chat shell of the Factotum Assistant, not an ADR 0003 plugin. Uses `register(app)` and
is registered by MG and SA (via AN). Details: `factotum/README.md`.

### `shared` (Non-Plugin)

Cross-cutting infrastructure without its own layout:

| File/Folder         | Content                                   |
|---------------------|-------------------------------------------|
| `context.py`        | `Ctx` dataclass                            |
| `replay_instance.py` | Per-scenario `Replay` registry (ADR 0016) |
| `callback_factory.py` | `CallbackFactory` (creates `Ctx`)         |
| `control/base.py`   | Abstract `PipelineControl` base (ADR 0006) |
| `state/base.py`     | `PipelineState` base (ADR 0006)            |
| `state/store.py`    | Shared store-ID constants (E-002)          |
| `helpers.py`        | Utility functions                          |
| `header.py`, `favicon.py` | Header & favicon                     |
| `project_discovery.py`, `project_url.py` | Project discovery & URL sync |

## ADR 0006 Control/State

Shared base + per-pipeline specialized variants:

- `shared/control/base.py` → `PipelineControl(ABC)`: `init`, `get_status`,
  `reset`, `store_results`, `get_params`/`set_params` (+ `run_step`/`run_all`
  with `NotImplementedError` default)
- `shared/state/base.py` → `PipelineState(TypedDict)`: `step_status`,
  `pipeline_ready`, `executor_ref`, `results`
- `data_driven_model_generation` + `state_generation.py` (multi-step orchestration)
- `manual_model_generation` + `state_adaption.py` (synchronous, single operation)

## Standalone Ports

| Module                   | Port |
|--------------------------|------|
| `data_driven_model_generation`       | 8052 |
| `scenario_analytics`     | 8051 |
| `scenario_configurator`  | 8054 |
| `factory_visualization`  | 8053 |

## References

- ADR 0003 – Plugin interface, callback-ID prefixing, store ownership
- ADR 0006 – Shared control/state submodule pattern (per-pipeline)
- ADR 0007 – Scenario-analytics split boundary (SM vs. AN)
- `..` – Overall architecture (pages vs. modules)
