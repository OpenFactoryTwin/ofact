<!-- This file was developed with AI assistance. -->

# 0003. Introduce a plugin interface for operator_view modules

- Status: accepted
- Date: 2026-09-08
- Affects: operator_view (app.py, layout.py, callbacks.py, model_generation/,
  dashboard/, physical_model/, model_adaption/, factotum/)
- Epic: E-002 (operator_view restructure)

## Context

`operator_view/` currently runs as three independent Dash processes: the root
landing app on port 8050 embeds `data_driven_model_generation` (8052) and `dashboard`
(8051) via iframes. Each sub-app starts its own Dash server, duplicates
bootstrapping (path setup, engine construction, config loading), and cannot
share state without brittle cross-window `postMessage`. This makes a single
combined app impossible and duplicates `dcc.Store` ownership. Before writing
any restructure code, we need a stable contract for how a Dash module is
packaged so it can run both standalone and inside the combined app.

The modules already converge on a de-facto shape: `data_driven_model_generation` exposes
`ui.layout.create_layout()` and imports `callbacks` for registration;
`physical_model` exposes `register(app)` plus `factory_shared_stores()`;
`dashboard` builds everything through a `DashboardEngine`. ADR 0003 codifies
this shape into one explicit interface so T-0008–T-0014 can rely on it.

## Decision

We will standardise every Dash module on a three-part plugin interface
`create_layout()`, `register_callbacks(app)`, and `get_stores()`, exposed from
the module's `__init__.py`, and prefix all component IDs per module
(`mg-`, `sa-`, `fv-`, `shared-`) to make the modules composable into one app.

### Plugin interface

Each module exposes exactly these three callables from its `__init__.py`:

```python
# operator_view/modules/<module>/__init__.py
from dash import dcc
from dash.development.base_component import Component


def create_layout(standalone: bool = True) -> Component:
    """Return the module's top-level layout fragment (no <body> wrapper).

    When *standalone* is False the module is rendered inside the combined
    app: in-module project pickers start hidden and their show-callbacks
    never un-hide them (the sidebar owns project selection).
    """


def register_callbacks(app: dash.Dash, standalone: bool = True) -> None:
    """Register all module callbacks on *app*.

    When *standalone* is False, callbacks that would show the in-module
    project picker always keep it hidden (the sidebar owns project
    selection).
    """


def get_stores() -> list[dcc.Store]:
    """Return the dcc.Store components this module owns."""
```

A thin standalone wrapper (`run_standalone.py` per module) reuses this
interface: it builds a `dash.Dash`, sets `app.layout = create_layout()`,
calls `register_callbacks(app)`, and adds `get_stores()` to the layout. The
standalone wrapper must not re-implement module logic. The combined app
calls `create_layout(standalone=False)` and
`register_callbacks(app, standalone=False)` so the sidebar is the sole
project selector and in-module pickers never flash.

### Callback-ID prefixing

Every component `id` in a module is prefixed with the module's namespace so no
two modules collide when combined:

| Namespace | Module                          |
|-----------|---------------------------------|
| `mg-`     | model_generation                |
| `sa-`     | scenario_analytics (dashboard)  |
| `fv-`     | factory_visualization (physical_model) |
| `shared-` | shared stores & cross-module state |

Example: `btn-update-dag-gen` becomes `mg-btn-update-dag-gen`;
`store-dag-gen-params` becomes `mg-store-dag-gen-params`. Pattern-matching IDs
use the same prefix, e.g. `{"type": "mg-edit-gen-param", "param": name}`.

### Store ownership

- **Shared stores** (project reference, state-model reference) live in
  `modules/shared/state/store.py` and are registered once by the combined app.
- **Module-local stores** (pipeline-state, editor-state, exec-state) are owned
  by the owning module's `get_stores()` and are not touched by other modules.

A store is module-local if only that module reads/writes it; it is shared if
two or more modules read/write it. Ownership is enforced by convention: a
module may only reference a store returned by its own `get_stores()` or the
shared store module.

## Consequences

- Positive: modules become self-describing and composable; the combined app is
  a thin composition of plugins; standalone runs stay cheap; store ownership
  is explicit and prevents cross-module write collisions.
- Negative: every existing module must be migrated to the interface and have
  its IDs prefixed (mechanical but error-prone, see risk R1); the prefix
  convention must be upheld on every new component to avoid regressions; the
  `standalone` parameter must be threaded through `create_layout` and
  `register_callbacks` so the combined app can suppress in-module project
  pickers without a visible flash.
- Follow-up: new contract in ch. 05 of the architecture docs; enforce prefix
  and store-ownership rules in code review and (optionally) an import-linter /
  AST check in CI.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep three independent Dash processes (status quo) | Cannot share state cleanly, duplicated bootstrapping, iframe+postMessage is fragile and untyped |
| A single `register(app)` with module layout passed to a central builder | Hides layout ownership and store wiring; the three-part interface keeps each concern explicit and testable |
| Dash Pages (`dash.pages` / multi-page app) | Couples routing, layout, and registration into Dash's fixed page model; our modules need to stay standalone-runable, which the plugin interface keeps decoupled |
| Web Component embedding for all modules | Web Components add build complexity for Dash-native modules; only the 3D visualization (fv-) needs React, embedded via iframe |
