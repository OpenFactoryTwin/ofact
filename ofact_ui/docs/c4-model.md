<!-- This file was developed with AI assistance. -->

# C4 model — ofact_ui

This document describes the `..` package (the OFacT operator dashboard) with the
[C4 model](https://c4model.com) at three levels: system context (L1), container view (L2)
and component view (L3). It complements — and does not replace — the arc42 building-block
view in [`05-building-blocks`](../../docs/architecture/05-building-blocks.md), which places
`ofact_ui` among the top-level OFacT blocks.

**Scope:** the `..` package only, extracted as a parent-repo package per
[ADR 0005](../../docs/architecture/adr/0005-operator-view-extract-ofact_ui-package.md). The
diagrams reflect the implemented working tree as of 2026-10-13: after
[ADR 0016](../../docs/architecture/adr/0016-remove-operator-view-physical-model-from-ofact_ui.md)
no legacy `operator_view` reference remains in `..` code. Terminology follows the arc42
[glossary](../../docs/architecture/12-glossary.md); "State Model" always means the OFacT
`StateModel`.

`ofact_ui` is a view on the digital twin, never a second source of truth: the `StateModel` and
all domain logic stay in `ofact/` (see `..`).

## Level 1 — System context

The operator dashboard is a Dash frontend used by a planner / operator through the browser.
All domain knowledge comes from the `ofact` framework, imported in-process — including the
authoritative `StateModel` (`ofact.twin.state_model`) and the `Replay` used for animation
(`ofact.env.replay`).

The 2D/3D factory view is a React microfrontend that belongs to `ofact_ui` itself
([ADR 0004](../../docs/architecture/adr/0004-react-3d-animation-architecture.md)): the Dash
server serves the built bundle under `/fv/react/`
([ADR 0015](../../docs/architecture/adr/0015-fv-react-bundle-serving.md)) and the browser
loads it inside an `iframe`. A Vite dev server (Port 3000) exists only for frontend
development with `FV_REACT_DEV=1` and is therefore not part of the production context.

```mermaid
C4Context
title C4 Level 1 - System context - ofact_ui

Person(planner, "Planner / Operator", "Monitors and controls the digital twin via the browser")
System(ofact_ui, "ofact_ui", "Operator dashboard, Dash frontend; parent-repo package per ADR 0005")
System_Ext(ofact, "ofact framework", "Authoritative StateModel, Replay, planning services")
System_Ext(projects, "Project workspaces", "Projects, pipeline source files and scenario files on disk")

Rel(planner, ofact_ui, "Uses", "HTTP / browser")
Rel(ofact_ui, ofact, "Imports StateModel and Replay", "Python in-process")
Rel(ofact_ui, projects, "Discovers projects, reads sources, manages scenario files", "File system")
```

| Actor / system | Type | Relationship to ofact_ui |
|---|---|---|
| Planner / Operator | Human | Uses the dashboard in the browser (HTTP) |
| ofact framework | External system | In-process Python import; owns the `StateModel`, `Replay` and planning services — all domain logic |
| Project workspaces | External system | Files on disk: project directories, pipeline sources, scenario files, reached via the shared project discovery |

## Level 2 — Container view

`ofact_ui` is one Python codebase with four separately runnable Dash entry points. The
**combined Dash app** (Port 8050) is the production target; the three **standalone** entry
points (SA 8051, MG 8052, FV 8053) are thin ADR 0003 wrappers that start one module as its
own Dash app, for development and debugging. All share the module codebase under
`..`. The React microfrontend is a browser-side container served by the Dash
apps themselves (ADR 0015).

```mermaid
C4Container
title C4 Level 2 - Container view - ofact_ui

Person(planner, "Planner / Operator", "Opens any entry point in the browser")

System_Boundary(ofact_ui_b, "ofact_ui") {
    Container(combined, "Combined Dash app", "Dash / Python", "app.py, Port 8050. Production target: one Dash instance with all modules, sidebar and route navigation")
    Container(sa_sa, "SA standalone", "Dash / Python", "modules/scenario_analytics/run_standalone.py, Port 8051. SM layout, SM+AN callbacks, FV bridge for the shared modal")
    Container(mg_sa, "MG standalone", "Dash / Python", "modules/data_driven_model_generation/run_standalone.py, Port 8052. Module-global Dash instance, MG callbacks, factotum")
    Container(fv_sa, "FV standalone", "Dash / Python", "modules/factory_visualization/run_standalone.py, Port 8053. Fresh Dash instance, minimal sidebar")
    Container(fv_spa, "FV React microfrontend", "React 18 + three.js, Vite build", "Browser-side 2D/3D factory view, loaded in an iframe, typed postMessage bridge (ADR 0004)")
}

System_Ext(ofact, "ofact framework", "StateModel, Replay, planning services")
System_Ext(projects, "Project workspaces", "Projects, sources, scenario files")
System_Ext(vite, "Vite dev server", "Port 3000, used only with FV_REACT_DEV=1, frontend development")

Rel(planner, combined, "Opens", "HTTP / browser, Port 8050")
Rel(planner, sa_sa, "Opens", "HTTP / browser, Port 8051")
Rel(planner, mg_sa, "Opens", "HTTP / browser, Port 8052")
Rel(planner, fv_sa, "Opens", "HTTP / browser, Port 8053")

Rel(combined, fv_spa, "Serves bundle and bridges state", "/fv/react/ + iframe + typed postMessage (ADR 0015)")
Rel(sa_sa, fv_spa, "Serves bundle and bridges state", "/fv/react/ + iframe + typed postMessage")
Rel(fv_sa, fv_spa, "Serves bundle and bridges state", "/fv/react/ + iframe + typed postMessage")
Rel(mg_sa, fv_spa, "Embeds the iframe element but serves no bundle", "FV callbacks are not registered on 8052")

Rel(vite, fv_spa, "Serves dev bundle", "HTTP + HMR")

Rel(combined, ofact, "Imports StateModel and Replay", "Python in-process")
Rel(sa_sa, ofact, "Imports StateModel and Replay", "Python in-process")
Rel(mg_sa, ofact, "Imports StateModel and Replay", "Python in-process")
Rel(fv_sa, ofact, "Imports StateModel and Replay", "Python in-process")

Rel(combined, projects, "Discovers projects, reads sources, manages scenario files", "File system")
Rel(sa_sa, projects, "Reads and writes scenario files", "File system")
```

| Container | Path | Port | Purpose |
|---|---|---|---|
| Combined Dash app | `..` | 8050 | Production target. Reuses the module-global Dash instance from `modules/model_generation/dash_app.py` and registers MG, MAD, SA (SM+AN), FV and the shell (`index.py`, `layout.py`) |
| SA standalone | `..` | 8051 | ADR 0003 wrapper: SM layout on the engine's app, SM+AN callbacks, plus the FV callbacks behind the shared physical-model modal |
| MG standalone | `..` | 8052 | ADR 0003 wrapper: MG callbacks (bound at import time) and factotum; no sidebar |
| FV standalone | `..` | 8053 | FV alone on a fresh `dash.Dash` instance with a minimal sidebar; bundle routes and bridge included |
| SA engine entry | `..` | 8051 | Drives `DashboardEngine` directly from `dashboard_config.yaml`; the project is picked in the in-dashboard settings panel. Not the ADR 0003 wrapper — for plugin-correct behaviour use the SA standalone |

Notes:

- The combined app is the only entry point that wires the page route layer
  (`..`), the sidebar and the shell URL sync (`?project=`, `?mode=`).
- Dash serves exactly one assets folder: `SERVED_ASSETS` in `..` points to
  `modules/model_generation/assets` and the logo/favicon are copied there. The
  scenario_analytics CSS is not served (accepted risk R2, see E-002 progress).
- The MG standalone embeds the FV layout fragment (MG "Layout" sub-tab) but registers
  neither the FV callbacks nor the `/fv/react/` routes — the microfrontend is only fully
  functional in the combined, SA and FV apps.
- The Vite dev server never runs in production; with `FV_REACT_DEV=1` the iframe points to
  `http://localhost:3000` instead of `/fv/react/index.html`.

## Level 3 — Component view

Inside the combined app the architecture is three tiers — **pages** (composition only, no
domain logic), **modules** (ADR 0003 plugins: `create_layout` / `register_callbacks` /
`get_stores`) and the **shared** infrastructure — plus the per-pipeline control/state pair
(ADR 0006) and the browser-side React app (ADR 0004). The standalone entry points reuse the
same modules. `factotum` is a non-plugin widget; `..` is a package
marker only.

```mermaid
C4Component
title C4 Level 3 - Component view - Combined Dash app (Port 8050)

Container_Boundary(app, "Combined Dash app") {
    Component(mg_v, "Model generation page", "Page", "Default route. Composes MG plus embedded MAD")
    Component(manually_v, "Manually page", "Page", "MAD editor as its own page, deep-link route")
    Component(sa_view, "Scenario analytics page", "Page", "SM skeleton plus AN content")
    Component(fv_v, "Factory visualization page", "Page", "Bare FV deep link, no sidebar leaf")

    Component(shared, "shared", "Infrastructure", "Replay registry, control/state bases, Ctx, callback factory, helpers, header, project discovery and URL plumbing")
    Component(mg, "data_driven_model_generation", "ADR 0003 plugin", "Pipeline panel, source and column mapping, DAG pipeline, executor bridge")
    Component(mad, "manual_model_generation", "ADR 0003 plugin", "Synchronous load / edit / save of an existing StateModel")
    Component(fv, "factory_visualization", "ADR 0003 plugin", "React iframe bridge, playback controls, bundle routes")
    Component(sm, "scenario_management", "ADR 0003 plugin", "SA page skeleton, scenario CRUD, files, project")
    Component(an, "analytics", "ADR 0003 plugin", "Simulation, results and KPI/charts callbacks into SM placeholders; registers factotum")
    Component(sa_w, "scenario_analytics", "ADR 0007 wrapper", "Delegates to SM+AN; owns DashboardEngine, LayoutBuilder, engine callbacks and components")
    Component(factotum, "factotum", "Widget", "LLM agent widget, non-plugin")
    Component(ctrl_gen, "control_generation / state_generation", "ADR 0006", "MG pipeline orchestration")
    Component(ctrl_adp, "control_adaption / state_adaption", "ADR 0006", "MAD synchronous editing")
    Component(react_app, "FV React app", "React 18 + three.js", "Browser side: App.tsx bridge, 2D/3D toggle, FactoryView2D/3D")
}

Rel(mg_v, mg, "Composes", "")
Rel(mg_v, mad, "Composes", "MAD embedded, standalone=False")
Rel(manually_v, mad, "Composes", "MAD standalone=True, own project picker")
Rel(sa_view, sm, "Composes", "")
Rel(sa_view, an, "Composes", "")
Rel(fv_v, fv, "Composes", "")

Rel(mg, ctrl_gen, "Orchestrates through", "")
Rel(mad, ctrl_adp, "Orchestrates through", "")
Rel(mg, fv, "Embeds", "Layout tab of the Step Results modal (mg-step-result-layout-section)")
Rel(sa_w, fv, "Hosts", "One shared sa-physical-model-modal at the SA/SM page root")
Rel(sa_w, sm, "Delegates registration to", "")
Rel(sa_w, an, "Delegates registration to", "")
Rel(sm, sa_w, "Builds its layout with SA LayoutBuilder and cached engine", "Remaining SM-SA coupling until T-0031")

Rel(fv, react_app, "Bridges state both ways", "iframe plus typed postMessage")
Rel(an, fv, "Re-sends state:init when the modal opens", "share_scenario, duplicate fv-react-state-mirror write")

Rel(mg, shared, "Uses", "")
Rel(mad, shared, "Uses", "")
Rel(sm, shared, "Uses", "")
Rel(an, shared, "Uses", "")
Rel(fv, shared, "Uses", "Replay singleton get_replay")
Rel(factotum, shared, "Uses", "")
```

### Page layer

| Page | Route(s) | Navigation id | Composes |
|---|---|---|---|
| Model generation page | `/` (default), `/model-generation`, `/model-generation/from-data` | `nav-model-gen` (group header) | MG pipeline panel + MAD embedded (`standalone=False`, renders into the pipeline-panel placeholder); FV lives in the MG "Layout" sub-tab |
| Manually page | `/model-generation/manually` | `nav-manually` (declared id, no sidebar element) | MAD alone (`standalone=True`, own project picker) |
| Scenario analytics page | `/scenario-analytics` | `nav-scenario` (group header) | SM skeleton + AN content; FV appears only inside the shared physical-model modal |
| Factory visualization page | `/factory-visualization` | `nav-factory-visualization` (deep link, no sidebar leaf by design) | FV alone; shows the waiting status until a pipeline has run in the same session |

Notes:

- The sidebar "Manually" sub-item (`nav-mg-manual`) navigates to
  `/model-generation?mode=manual` — the same MG page with a preselected creation mode; the
  `/model-generation/manually` deep link renders the standalone MAD page. The SA sidebar
  sub-items are the Use Case Templates of the active project config (ADR 0038); a click
  preselects the template in the new-scenario dialog, nothing is carried in the URL.
- `..` is a package marker only: it declares no routes and
  `..` does not import it.
- The route registry in `..` is built from the page declarations (`ROUTES`,
  `NAV_ID`, `IS_DEFAULT`); unknown paths fall back to the default page.

### Module layer

| Component | Path | ADR 0003 | Responsibility |
|---|---|---|---|
| model_generation | `..` | yes | Build a `StateModel` from data: source and column mapping, DAG pipeline ("Run All"), executor bridge into Dash stores |
| model_adaption | `..` | yes | Synchronous manual editing of an existing `StateModel` (load / edit / apply / save) |
| factory_visualization | `..` | yes | 2D/3D factory view: React microfrontend in an iframe, typed `postMessage` bridge, replay playback |
| scenario_management | `..` | yes | SA page skeleton, scenario CRUD and lifecycle, files, project handling |
| analytics | `..` | yes | Simulation → results → KPI/charts callbacks rendered into SM placeholders; opens the shared physical-model modal; registers factotum exactly once |
| scenario_analytics | `..` | wrapper | ADR 0007 compatibility wrapper; owns the engine-era parts (DashboardEngine, LayoutBuilder, engine callbacks, components, config, utils) |
| factotum | `..` | no | LLM agent widget (`agent.py`, `panel.py`, `callbacks.py`) |
| shared | `..` | — | Replay registry (`replay_instance.py`), control/state bases (ADR 0006), `Ctx`, callback factory, helpers, header, favicon, project discovery and URL plumbing |

### `factory_visualization` module

| Part | Path | Responsibility |
|---|---|---|
| Layout | `modules/factory_visualization/layout.py` | Control bar (status line, Start/Stop/Reset, speed slider), the `fv-iframe`, `fv-*` stores, `fv-anim-interval`; iframe source is `/fv/react/index.html`, or `http://localhost:3000` with `FV_REACT_DEV=1` |
| Bridge callbacks | `…/callbacks.py` | Typed `postMessage` bridge: `validate_fv_message` checks `state:init`, `selection:change`, `position:change`, `navigation:request`, `simulation:frame`; Dash pushes `state:init` and `simulation:frame` into the iframe while the SPA reports selection and position changes back (`navigation:request` is read but dropped so far). Playback: Start/Stop/Reset; `fl_tick` advances the animation clock by the slider step and pushes the current frame as `simulation:frame` |
| Extraction | `…/bridge.py` | `extract_resources` turns a `StateModel` into the `state:init` snapshot — stationary resources with grid fallback positions, moving resources with route offsets (moved verbatim from the removed legacy package, ADR 0016) |
| Bundle routes | `…/static.py` | Flask routes `fv-serve-react` / `fv-serve-react-index` serving `react/dist` under `/fv/react/`; installed by `register_callbacks` (ADR 0015) |
| Stores | `…/stores.py` | `get_stores` — the module-owned `fv-*` `dcc.Store` components |
| React app | `…/react/` | Vite + TypeScript SPA (ADR 0004): `src/App.tsx` bridge and 2D/3D toggle, `src/FactoryView2D.tsx` / `FactoryView3D.tsx`, types/geometry/theme helpers; `npm run build` produces `react/dist` |

Data flow from a "Run All" in the combined app:

1. The pipeline reports `done` for `StateModelCreation`, `StateModelRefinement` or
   `StateModelUpdate` into `mg-store-exec-state`.
2. The MG bridge callbacks (`callbacks/state_model_bridge_callbacks.py`) call
   `extract_resources` and write the snapshot into `mg-store-state-model-resources`; in
   parallel they initialise the shared `Replay` singleton (`get_replay("")`) with the
   model's `ProcessExecution` list.
3. FV's `send_state_init` callback reads `mg-store-state-model-resources` (cross-module
   read) and forwards the snapshot as `state:init` into `fv-react-state-mirror`, which the
   clientside script pushes into the iframe.
4. `Start` enables `fv-anim-interval`; each `fl_tick` advances the clock by the slider step
   (default `SIM_STEP`) and pushes the frame as `simulation:frame`.

The `Replay` registry is a singleton with one canonical import spelling
(`ofact_ui.modules.shared.replay_instance`, ADR 0016): the entry points mount two package
roots (repo root and `..`), and any second spelling would silently duplicate the
registry.

### `data_driven_model_generation` module

- `dash_app.py` — the module-global `dash.Dash` instance; the combined app reuses it instead
  of creating its own (assets folder `modules/model_generation/assets`,
  `suppress_callback_exceptions=True`).
- `register.py` — keeps the ADR 0003 contract; importing `callbacks/` binds its ten callback
  modules to the module-global app at import time.
- `ui/` — `layout.py` (tabs, `mg-store-view`, the `mg-view-*` containers,
  `mg-store-state-model-resources`), `panels/` (pipeline panel with "Run All" and the
  Step Results modal incl. the Layout tab that embeds `factory_visualization`,
  column mapping, navigation grid), `components.py`,
  `tables.py`.
- `dag/`, `file_io/`, `utils/`, `stores.py` — DAG model, source file access, helpers,
  module stores.
- `control_generation.py` / `state_generation.py` — the ADR 0006 pair for the generation
  pipeline.

### Scenario analytics split (ADR 0007)

- `scenario_analytics` is a thin compatibility wrapper today: `register.py` delegates to SM
  and then AN callbacks (factotum is registered exactly once, by AN) and `layout.py`
  delegates to SM's `create_layout`.
- The wrapper still owns the engine-era parts: `engine.py` (`DashboardEngine`, built once via
  the cached `_engine()`), `layouts/builder.py` (`LayoutBuilder` with the one shared
  `sa-physical-model-modal`), engine callbacks, `components/` (kpis, tables, charts, inputs,
  upload), `config/`, `utils/`.
- `scenario_management` owns the SA page skeleton but builds it with SA's `LayoutBuilder`
  and cached `_engine()` — the remaining SM→SA coupling, to be removed in T-0031.
- `analytics` contributes no layout (`create_layout` returns an empty `Div`); its callbacks
  render simulation, results and KPI/charts content into SM placeholders. One "Physical
  Model" launcher per scenario opens the single shared modal, whose body hosts the full FV
  fragment; the open callback swaps in the scenario's title, calls `share_scenario` and
  re-sends that scenario's resources as a fresh `state:init` (duplicate write into
  `fv-react-state-mirror`, `analytics/callbacks/physical_model.py`).

### Control and state submodules (ADR 0006)

The control/state pattern is per-pipeline: a shared base plus pipeline-specific variants.

| Component | Path | Responsibility |
|---|---|---|
| control / state base | `..`, `…/state/` | `PipelineControl` ABC (signatures, not logic) and `PipelineState` TypedDict (JSON-serialisable dict for `dcc.Store`) |
| control_generation / state_generation | `..` | MG multi-step orchestration (init / run_step / run_all, threaded executor, DAG order) |
| control_adaption / state_adaption | `..` | MAD synchronous single-operation editing (load / edit / apply / save) |

`control` reads and writes the pipeline `state`; `state` is passive. Dash callbacks call
`control` methods — they never implement orchestration logic themselves.

## Notation and references

- The diagrams use Mermaid's native C4 types (`C4Context`, `C4Container`, `C4Component`).
  Element aliases are stable identifiers; the optional fourth `Rel` argument names the
  technology / protocol.
- This model is a view on `..`, not a second source of truth. The `StateModel` and all
  domain logic stay in `ofact/`; `ofact_ui` only consumes them (per `..`).
- ADRs referenced:
  - [ADR 0003](../../docs/architecture/adr/0003-operator-view-plugin-interface.md) — plugin
    interface (`create_layout` / `register_callbacks` / `get_stores`)
  - [ADR 0004](../../docs/architecture/adr/0004-react-3d-animation-architecture.md) — React
    3D rendering and animation architecture for factory_visualization
  - [ADR 0005](../../docs/architecture/adr/0005-operator-view-extract-ofact_ui-package.md) —
    extract non-legacy code into the parent-repo `..` package
  - [ADR 0006](../../docs/architecture/adr/0006-shared-control-state-submodule-pattern.md) —
    shared control/state submodule pattern
  - [ADR 0007](../../docs/architecture/adr/0007-scenario-analytics-split-boundary.md) —
    scenario analytics split boundary
  - [ADR 0015](../../docs/architecture/adr/0015-fv-react-bundle-serving.md) — serve the FV
    React bundle from the Dash server (production first)
  - [ADR 0016](../../docs/architecture/adr/0016-remove-operator-view-physical-model-from-ofact_ui.md)
    — remove the legacy package references from ofact_ui
  - [ADR 0017](../../docs/architecture/adr/0017-rename-ofact_ui-views-to-pages.md) — rename
    `..` to `..` (the page layer)
- Related arc42 chapters: `docs/architecture/05-building-blocks.md` (lists `ofact_ui` as a
  top-level block) and `docs/architecture/12-glossary.md` (terms).
