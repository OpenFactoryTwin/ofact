<!-- This file was developed with AI assistance. -->

# 0007. Scenario analytics split boundary

- Status: accepted
- Date: 2026-09-16
- Affects: `../../../ofact_ui` (new),
  `../../../ofact_ui` (new),
  `../../../ofact_ui` (new, moved from `scenario_analytics/callbacks/context.py`),
  `../../../ofact_ui` (new, moved from `scenario_analytics/callbacks/helpers.py`),
  `../../../ofact_ui` (new, moved from `scenario_analytics/callbacks/factory.py`)
- Related: ADR 0003 (plugin interface), ADR 0005 (webui package extraction),
  ADR 0006 (shared control/state submodule pattern), `../../../ofact_ui`,
  Epic E-005

## Context

`../../../ofact_ui` describes a module split that was never implemented:
`scenario_management` and `analytics` exist only as concerns inside the single
`scenario_analytics` module. Today `scenario_analytics/callbacks/` contains 15
Python files — scenario CRUD, file selection, simulation orchestration, KPI
display, charts, comparison, and visualization — all registered by a single
`CallbackFactory.register_all()` call. The README calls for two distinct
modules; OQ-2 of Epic E-005 is resolved: `simulation.py` belongs to `analytics`
(analytics owns the full sim→results→KPI pipeline).

This ADR defines the boundary before T-0030 + T-0031 implement the split. It
classifies every callback file, decides `LayoutBuilder` ownership, and records
where the shared infrastructure (`Ctx`, `CallbackFactory`, `helpers`) lands
(OQ-4 resolved: `modules/shared/`).

### Current structure

`scenario_analytics/` is a single ADR 0003 plugin with:

- `engine.py` — `DashboardEngine`: loads `dashboard_config.yaml`, creates the
  Dash app, registers callbacks.
- `layouts/builder.py` — `LayoutBuilder`: builds the full page (header, pills,
  15 scenario column containers, mode-specific section scaffold). Column
  children are built on demand by `scenarios.py`'s `update_mode_layout`
  callback (lazy loading, Dash 4.4.1 per-prefix split pattern).
- `callbacks/factory.py` — `CallbackFactory`: creates a `Ctx`, calls
  `register(ctx)` on 9 feature modules in a fixed order.
- `callbacks/context.py` — `Ctx` dataclass: shared callback context (app,
  config, logger, project paths, engine, prefixes, standalone).
- `callbacks/helpers.py` — pure utility functions (`find_projects_base`).
- `callbacks/runtime.py` — module-global simulation state dicts
  (`SIMULATION_RESULTS`, `SIMULATION_RUNNING`, `SIMULATION_QUEUE`,
  `PHYSICAL_RESOURCES`, `STATE_MODELS`).
- 9 feature callback modules (`scenarios`, `files`, `project`, `order_pool`,
  `data_viewer`, `comparison`, `simulation`, `physical_model`, `charts`), each
  exposing a single `register(ctx: Ctx)` function.
- `register.py` — `register_callbacks(app, standalone)`: creates the
  `CallbackFactory`, calls `register_all()`, then `factotum.register(app)`.
- `stores.py` — `get_stores()`: filters factory-owned stores, returns SA-local
  stores.

The per-prefix Dash 4.4.1 split pattern (E-002) means each feature module
registers 15 per-prefix callbacks (one per scenario column `sa-s1`–`sa-s15`).
The split must preserve this pattern in both new modules.

## Decision

Split `scenario_analytics/` into two ADR 0003 plugins — `scenario_management`
(SM) and `analytics` (AN) — with shared infrastructure in `modules/shared/`.

### Callback file classification

All 15 `callbacks/*.py` files classified:

| File | Module | Rationale |
|------|--------|----------|
| `scenarios.py` | scenario_management | Scenario lifecycle (create/delete) + mode-specific column layout (`update_mode_layout`). Owns the scenario column scaffold. |
| `files.py` | scenario_management | File dropdowns (factory model, agents, schedule) + schedule upload. Scenario input data selection. |
| `project.py` | scenario_management | Project selection + settings store. Scenario-level configuration. |
| `simulation.py` | analytics | Run orchestration + `{prefix}-results-store` write + KPI display. AN owns the full sim→results→KPI pipeline (OQ-2). |
| `runtime.py` | analytics | Module-global simulation state dicts (`SIMULATION_RESULTS`, `SIMULATION_RUNNING`, `SIMULATION_QUEUE`, `PHYSICAL_RESOURCES`, `STATE_MODELS`). Written by `simulation.py`, read by `charts.py`/`physical_model.py` — AN-internal. |
| `charts.py` | analytics | KPI cards + chart figures + resize. Reads `{prefix}-results-store` (AN-local). |
| `comparison.py` | analytics | Compare All modal — cross-scenario KPI comparison. |
| `order_pool.py` | analytics | Avisierungen viewer modal — order pool inspection. |
| `data_viewer.py` | analytics | Schedule table viewer — simulation data inspection. |
| `physical_model.py` | analytics | 3D/2D factory view per scenario (post-simulation visualization). |
| `state_model_bridge.py` | analytics | Bridge to `physical_model.replay_instance` — state model replay for visualization. |
| `context.py` | shared | `Ctx` dataclass — cross-module callback context (OQ-4). Moves to `modules/shared/context.py`. |
| `helpers.py` | shared | Pure utility functions (`find_projects_base`) — cross-module (OQ-4). Moves to `modules/shared/helpers.py`. |
| `factory.py` | shared | `CallbackFactory` orchestrator — creates `Ctx`, calls `register(ctx)` on all feature modules. Moves to `modules/shared/callback_factory.py` (OQ-4). |
| `__init__.py` | shared | Package init, exports `CallbackFactory`. Replaced by `modules/shared/__init__.py` re-export. |

**Totals**: scenario_management 3 files, analytics 8 files, shared 4 files.

### Shared infrastructure → `modules/shared/`

Per OQ-4, `context.py` (`Ctx`), `helpers.py`, and `factory.py`
(`CallbackFactory`) move to `modules/shared/`:

- **`modules/shared/context.py`** — `Ctx` dataclass. Both SM and AN create
  `Ctx` instances from their own `register_callbacks(app)`. The `Ctx` fields
  (`app`, `config`, `logger`, `project_root`, `projects_base`, `engine`,
  `prefixes`, `standalone`) are shared; both modules need the same fields.
- **`modules/shared/helpers.py`** — `find_projects_base()` and other pure
  utilities. Imported by both SM and AN.
- **`modules/shared/callback_factory.py`** — `CallbackFactory` class. After the
  split, the single `register_all()` call is replaced by per-module
  registration: SM's `register_callbacks(app)` creates a `Ctx` and calls
  `register(ctx)` on SM's 3 callback modules; AN's `register_callbacks(app)`
  creates a `Ctx` and calls `register(ctx)` on AN's 8 callback modules. The
  `CallbackFactory` class itself stays shared (both modules instantiate it or
  use the `Ctx` directly); the `register_all()` method is split into per-module
  registration lists.

The `register(ctx: Ctx)` convention (each feature module exposes a single
`register(ctx)` function) is preserved — both SM and AN callback modules keep
this signature. The `Ctx` type is imported from `modules.shared.context`.

### `LayoutBuilder` ownership: SM-owned, AN callback-rendered

The `LayoutBuilder` is **SM-owned**. SM's `create_layout()` calls the builder
to produce the full scenario analytics page: header, pills, 15 scenario column
containers (empty, as today), and mode-specific section scaffolds. The builder
reads the shared config (`dashboard_config.yaml`) to create placeholder
containers for ALL sections — both SM-owned (file dropdowns, scenario type) and
AN-owned (KPI cards, charts, simulation button, physical model wrapper).

AN's content is **callback-rendered** into SM's placeholder containers:

- AN's `create_layout()` returns an empty `html.Div()` — its content lives
  inside SM's scenario columns, not in a separate layout. This mirrors the
  `manual_model_generation` pattern (E-004 T-0027): `create_layout()` returns empty Div
  when the module's UI is embedded in another module's layout.
- AN's `register_callbacks(app)` registers the KPI/chart/simulation callbacks
  that populate SM's placeholder containers with content.
- AN's `get_stores()` returns AN-local stores (`{prefix}-results-store`,
  `{prefix}-running-store`, etc.).

The config (`dashboard_config.yaml`) stays **shared** — it defines all
sections for both modules. The `DashboardEngine` (or a shared config loader)
reads it and passes it to both SM and AN. Splitting the config into SM/AN
halves is unnecessary; the section definitions are tightly coupled to the
column layout order.

Rationale: splitting the `LayoutBuilder` into two builders (SM scaffold + AN
sections) would require coordinating section ordering across two builders and
risk the Dash 4.4.1 multi-output timing issues already encountered in E-002
(callbacks dropping all outputs when a target component is absent). A single
builder that creates all placeholder containers in one pass avoids this.

### Store ownership

| Store | Owner | Rationale |
|-------|-------|----------|
| `{prefix}-results-store` | analytics | Written by `simulation.py`, read by `charts.py`/`physical_model.py` — all AN-internal. Declared in AN's `get_stores()`. |
| `{prefix}-running-store` | analytics | Written/read by `simulation.py` — AN-internal. |
| `{prefix}-schedule-dropdown`, `{prefix}-avisierungen-dropdown`, `{prefix}-factory-file`, `{prefix}-agents-file` | scenario_management | File selection stores, populated by `files.py`. SM provides the selection; AN's simulation reads from them. |
| `sa-settings-state-store` | scenario_management | Project/settings state, owned by `project.py`. |
| `sa-data-viewer-current-prefix`, `sa-order-pool-viewer-current-prefix` | analytics | Viewer state for AN-owned viewers. |
| `sa-globally-running-store`, `sa-simulation-queue-store` | analytics | Global simulation queue, owned by `simulation.py`. |
| `fl-*` factory stores | factory_visualization | Excluded from both SM and AN `get_stores()` (owned by FV). |

No cross-module store dependency: AN's `simulation.py` reads SM-owned dropdown
stores to get file paths, but the store IDs are known at registration time
(SM and AN share the `sa-s{i}` prefix scheme). AN does not write to SM-owned
stores; SM does not write to AN-owned stores.

### Relationship to ADR 0003 + ADR 0006

Both SM and AN implement the ADR 0003 plugin interface
(`create_layout`/`register_callbacks`/`get_stores`). The `control`/`state`
submodule pattern (ADR 0006) applies to SM and AN as it does to MG and MAD:
each may get per-pipeline `control`/`state` variants if orchestration logic
warrants it. AN's `simulation.py` orchestration (run/poll/thread) is a candidate
for a `control_analytics` variant; SM's scenario CRUD is simpler and may not
need a `control` layer. This is decided in T-0032/T-0034, not here.

## Consequences

**Positive:**

- The 15-file callback bag is split into two focused modules with a clear
  boundary: SM manages scenario lifecycle + input data, AN owns the
  simulation→KPI→visualization pipeline.
- `Ctx`/`CallbackFactory`/`helpers` as shared infrastructure (OQ-4) makes them
  reusable by MG, MAD, and future modules — not locked into SA.
- AN's `create_layout()` returning empty Div follows the established
  `manual_model_generation` pattern (E-004 T-0027), keeping the ADR 0003 contract
  consistent across embedded-layout modules.
- Single `LayoutBuilder` (SM-owned) avoids Dash 4.4.1 multi-output timing
  issues by building all placeholder containers in one pass.
- No cross-module store writes — SM and AN communicate only through shared
  prefix-scheme store IDs (read-only access across the boundary).

**Negative:**

- The `LayoutBuilder` stays monolithic — SM owns it but must know about AN's
  section placeholders (KPI cards, charts, sim button). The config defines
  them; the builder creates empty containers; AN fills them. If a new AN
  section type is added, the builder must be updated to create its placeholder.
- `runtime.py` module globals (`SIMULATION_RESULTS` etc.) stay as
  module-scope dicts in AN. They are AN-internal but are mutable global state
  (Dash single-process assumption). A future `control_analytics` variant
  (ADR 0006) could encapsulate them, but that is T-0032/T-0034 scope.
- The `CallbackFactory.register_all()` single call point is gone — two
  `register_callbacks(app)` functions (SM + AN) must be called by the view.
  Registration order matters: SM before AN (AN's callbacks read SM-populated
  dropdown stores; `project.py` must initialise `sa-settings-state-store`
  first, as today).
- The shared config (`dashboard_config.yaml`) is a coupling point — both
  modules read it. A config schema change affects both.

**Follow-up:**

- T-0030 extracts `scenario_management` (moves SM callbacks + LayoutBuilder +
  config loader; moves `context.py`/`helpers.py`/`factory.py` to
  `modules/shared/`).
- T-0031 extracts `analytics` (moves AN callbacks; imports `Ctx` from
  `modules.shared.context`).
- T-0032/T-0034 may add `control_analytics`/`state_analytics` if AN's
  simulation orchestration warrants a `control`/`state` layer (ADR 0006).

## Alternatives considered

| Option | Rejected because |
|--------|------------------|
| **Split `LayoutBuilder` into SM scaffold + AN section builder** | Two builders must coordinate section ordering within a single Dash column. The column is one component tree; splitting the builder risks Dash 4.4.1 multi-output timing issues (outputs dropped when target components are absent — the exact bug class fixed in E-002 by per-prefix splitting). One builder creating all placeholders in one pass is safer. |
| **AN owns its own `create_layout()` with real content** | AN's content (KPIs, charts, sim button) lives inside SM's scenario columns — it is not a separate page. AN's `create_layout()` returning empty Div (callback-rendered content) mirrors `manual_model_generation` (E-004 T-0027) and avoids a second layout tree that must be merged into SM's columns. |
| **`Ctx`/`CallbackFactory` stay SA-local (now SM+AN-local)** | OQ-4 resolved: `Ctx`/`CallbackFactory` is cross-module infrastructure. MG and MAD (and future modules) need the same callback-context pattern. Keeping it SA-local forces duplication or cross-module imports into SA. `modules/shared/` makes it available to all. |
| **`runtime.py` → scenario_management (per task spec draft)** | `runtime.py` holds simulation execution state (`SIMULATION_RESULTS`, `SIMULATION_RUNNING`, `PHYSICAL_RESOURCES`) — all written by `simulation.py` (AN) and read by `charts.py`/`physical_model.py` (AN). It is AN-internal; classifying it as SM would create a cross-module state dependency where none exists. |
| **`factory.py` → analytics (per task spec draft)** | `factory.py` is the `CallbackFactory` class — the orchestrator that creates `Ctx` and registers ALL 9 feature modules (both SM and AN). It is shared infrastructure per OQ-4, not analytics-specific. Classifying it as analytics would couple SM's registration to an AN-owned file. |
| **Split `dashboard_config.yaml` into SM config + AN config** | The config defines section ordering within a single column — splitting it requires coordinating order across two files. The column is one composed unit; one config file matches one builder. |
