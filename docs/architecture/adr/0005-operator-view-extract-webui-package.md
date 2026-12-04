# 0005. Extract non-legacy operator_view code into a parent-repo webui/ package

- Status: accepted
- Date: 2026-09-16
- Affects: `operator_view/` (submodule), `../../../ofact_ui` (new parent-repo package)
- Related: ADR 0003 (plugin interface), E-002 (operator_view restructure)

## Context

`operator_view/` is a git submodule tracked in its own repository
(`github.com/OpenFactoryTwin/operator_view`). After E-002 (restructure) and
E-004 (consistency fixes) the submodule mixes three categories of code:

1. **Active non-legacy code** — `app.py`, `index.py`, `layout.py`, `styles.py`,
   `modules/` (the three ADR 0003 plugins), `views/` (URL route composition
   layer), `shared/` (favicon, header, project discovery, project URL),
   `assets/` (shell logo/favicon), `factotum/` (shared LLM-agent widget). This
   code is the combined single-app wiring introduced by E-002 and lives
   entirely in the parent repo's history conceptually, but physically sits
   in the submodule.
2. **Legacy packages** — `model_adaption/`, `physical_model/` (deferred E-003
   React migration). These predate the restructure and are imported by the
   active code. (`model_generation/` and `factotum/` were originally in this
   category but have since been fully migrated into `../../../ofact_ui` — see below.)
3. **Dead code** — `app_legacy.py`, `callbacks.py` (the old iframe-era
   launcher), awaiting archive (E-004 T-0026, blocked on Windows
   verification).

The submodule boundary forces every change to active code (combined app,
plugin modules, shared utilities) to be committed in two places — the
submodule and the parent — and the submodule's own `AGENTS.md` still
describes the pre-restructure `dashboard/` / `physical_model/` structure.
Extracting the active code into a parent-repo `../../../ofact_ui` package lets the
parent repo own the code that only the parent repo's history should own,
while the submodule keeps the legacy packages it still maintains.

## Decision

We will move all non-legacy `operator_view/` code into a new `../../../ofact_ui`
package in the parent repository, migrate the full `model_generation/`
package into `../../../ofact_ui` (relative imports, no
`sys.path` hack), migrate `factotum/` and the shell `assets/` into
`../../../ofact_ui`, introduce a `../../../ofact_ui` composition layer that owns URL
route registries, keep the remaining legacy packages
(`model_adaption/`, `physical_model/`) in `operator_view/`, and bridge
the two with thin re-export shims plus a deterministic `sys.path` order.

### What moved to `../../../ofact_ui`

| Origin in `operator_view/`            | New location in `../../../ofact_ui`              |
|---------------------------------------|---------------------------------------|
| `app.py`                              | `app.py`                              |
| `index.py`                            | `index.py`                            |
| `layout.py`                           | `layout.py`                           |
| `styles.py`                           | `styles.py`                           |
| `modules/` (MG, SA, FV, shared)       | `modules/`                            |
| `views/` (skeleton → route registry)  | `views/`                              |
| `shared/favicon.py`, `header.py`,     | `modules/shared/favicon.py`, `header.py`,     |
| `project_discovery.py`, `project_url.py` | `project_discovery.py`, `project_url.py`   |
| `assets/` (favicon.ico, ofact-logo.png, | `assets/`                            |
| ofact-mini.ico)                        |                                       |
| `factotum/` (agent.py, callbacks.py,  | `modules/factotum/` (self-contained; relative |
| panel.py, assets/llm_agent.png)        | imports, `Path(__file__).parent/"assets"`) |
| `model_generation/` (full package:    | `modules/model_generation/`           |
| `dash_app.py`, `ui/`, `callbacks/`,   | (all internal imports rewritten to    |
| `utils/`, `file_io/`, `dag/`, assets) | relative `..` imports)                 |

The `model_generation/` migration is a full package move, not a thin
wrapper: `dash_app.py`, `ui/`, `callbacks/`, `utils/`, `file_io/`, `dag/`
and `assets/` all relocated. Every internal import was rewritten from
bare (`from dash_app import app`, `from ui import ...`) to relative
(`from ..dash_app import app`, `from .panels ...`). The empty
`operator_view/model_generation/` directory is leftover and can be
removed.

`factotum/` is also a full package move: `agent.py`, `callbacks.py`,
`panel.py`, `assets/llm_agent.png` relocated to `modules/factotum/`. It was
already self-contained (relative imports, `Path(__file__).parent / "assets"`
for its icon), so no internal import rewrites were needed — only the
seven `from operator_view import factotum` sites in `../../../ofact_ui` were
rewritten to `from modules import factotum` (bare, relying on `../../../ofact_ui`
on `sys.path`) or the qualified `from webui.modules import factotum`.
The stale duplicate `operator_view/assets/llm_agent.png` (identical sha256
to the factotum copy) was discarded. The shell `assets/` directory
(`favicon.ico`, `ofact-logo.png`, `ofact-mini.ico`) moved to
`../../../ofact_ui`; the `favicon.py` source path now points at
`../../../ofact_ui`, and the SA engine
assets folder now points at `../../../ofact_ui`.

`shared/` moved to `modules/shared/` (alongside the other module
packages), not to `../../../ofact_ui`. The active code imports it via
`from modules.shared.X import ...` (bare, relying on `../../../ofact_ui` on
`sys.path`) or the qualified `from webui.modules.shared.X import ...`.
`modules/shared/state/` holds the shared `dcc.Store` IDs
(`STORE_PROJECT`, `STORE_STATE_MODEL_REF`).

### What stays in `operator_view/` (legacy, referenced)

- `model_adaption/` — the legacy model-adaption package. Its
  `callbacks.py` now imports the Dash instance via the fully-qualified
  `from webui.modules.model_generation.dash_app import app` (no bare
  import, no `sys.path` aliasing).
- `physical_model/` — deferred (E-003 React migration); exempt from ADR
  0003; imported by SA callbacks. Its `run_standalone.py` imports
  `from webui.modules.model_generation.utils.debug_export`.
- `app_legacy.py`, `callbacks.py` — dead iframe-era code, awaiting archive
  (E-004 T-0026).

### Backward-compatibility shims

`operator_view/` keeps thin re-export shims so any external consumer that
still imports `operator_view.styles`, `operator_view.shared.X` keeps
working:

```python
# operator_view/styles.py
from webui.styles import *  # noqa: F401,F403

# operator_view/shared/<name>.py
from webui.modules.shared.<name> import *  # noqa: F401,F403
```

`operator_view/shared/__init__.py` stays as an empty file (the legacy
package is still a valid import target).

### sys.path order

The combined app (`../../../ofact_ui`) and the three standalone wrappers
(`../../../ofact_ui`) insert paths in this order at
position 0 (last inserted wins):

```
[<repo_root>, <operator_view/>, <webui/>]
```

Final effective order (front to back):

1. `../../../ofact_ui` — bare imports `from styles`, `from modules`, `from modules.shared`,
   `from modules import factotum`, `from views`, `from index`, `from layout`
   resolve to the real webui files.
2. `operator_view/` — legacy packages `physical_model`, `manual_model_generation`
   resolve here.
3. repo root — `ofact`, `projects`, etc.

The MG standalone no longer needs `operator_view/model_generation/` on
the path: after the full package migration all MG-internal imports are
relative (`from ..dash_app import app`), and the standalone wrapper
imports via the fully-qualified `from webui.modules.model_generation
import ...`. `operator_view/` stays on the path only for the remaining
legacy packages (`physical_model/`, `model_adaption/`); `factotum/`
resolves from `../../../ofact_ui` via `from modules import factotum` (and
the qualified `from webui.modules import factotum`).

### Import rewrite rules

| Pattern                                  | Action  | Reason                                  |
|------------------------------------------|---------|-----------------------------------------|
| `operator_view.styles`                   | rewrite | `webui.styles`                          |
| `operator_view.shared.X`                 | rewrite | `webui.modules.shared.X`                |
| `operator_view.modules.X`                | rewrite | `webui.modules.X`                       |
| `operator_view.factotum`                 | rewrite | `from modules import factotum` (moved to `../../../ofact_ui`) |
| `operator_view.physical_model`           | keep    | legacy package stays in `operator_view/` |
| `operator_view.model_adaption`            | keep    | legacy package stays in `operator_view/` |

`model_generation/` and `factotum/` are no longer in `operator_view/` —
the full packages migrated to `../../../ofact_ui` and
`../../../ofact_ui`. External consumers that still use
`operator_view.model_generation` (or the bare `from model_generation
import ...`) must update to `from webui.modules.model_generation import
...`; consumers that still use `from operator_view import factotum` must
update to `from modules import factotum` (or the qualified
`from webui.modules import factotum`).

### Views layer (URL route composition)

`../../../ofact_ui` is a composition layer between `index.py` routing and the
module `create_layout()` calls. Each view owns:

- `NAV_ID` — the sidebar nav id (e.g. `"nav-model-gen"`).
- `ROUTES` — tuple of URL pathnames that map to this view.
- `IS_DEFAULT` — whether this view is the fallback for unknown paths.
- `create_layout(standalone=False)` — delegates to the module's
  `create_layout(standalone)`.

`index.py` builds `ROUTE_TO_LAYOUT`, `ROUTE_TO_NAV`, `DEFAULT_LAYOUT`
and `DEFAULT_NAV` by iterating over the view declarations — no hardcoded
route tables. Adding a new view means adding one file in `views/` and one
entry in the `index.py` import block; the route tables update
automatically.

Views do **not** wrap `register_callbacks` or `get_stores` — those stay
at module level, called by `app.py`. The `standalone` flag defaults to
`False` in views (combined-app focus); standalone wrappers call the
module's `create_layout(standalone=True)` directly.

## Consequences

- Positive: the parent repo owns the active combined-app code, the
  full model_generation package, the shared factotum widget, and the
  shell assets; changes to `../../../ofact_ui` no longer require a submodule
  commit; the submodule is shrinking toward just the remaining legacy
  packages (`model_adaption/`, `physical_model/`) plus dead code
  awaiting archive; the `operator_view/AGENTS.md` description (still
  listing `dashboard/`, `physical_model/`) is now accurate for the
  legacy residue.
- Positive: the `../../../ofact_ui` layer gives each module a single
  declarative home for its URL routes. `index.py` route tables are
  data-driven, not hardcoded — adding a view is a one-file change.
- Positive: backward compatibility is preserved via the shims; external
  consumers (e.g. `projects/`) that import `operator_view.styles` or
  `operator_view.shared.X` keep working unchanged.
- Positive: MG no longer needs the `sys.modules["dash_app"]` aliasing
  hack or `operator_view/model_generation/` on `sys.path`; all MG
  imports are relative, and `model_adaption/callbacks.py` uses the
  fully-qualified `from webui.modules.model_generation.dash_app import app`.
- Negative: two import styles coexist — `from webui.X` / `from modules.X`
  (and `from modules import factotum`) for active code and
  `from operator_view.X` for the remaining legacy packages. New code must
  use `from webui.X` / `from modules.X`; the legacy style is accepted only
  for code that touches the legacy packages.
- Negative: the `sys.path` order is a runtime convention, not enforced by
  a tool. A future change that reorders the inserts could break bare
  imports silently. Mitigation: the standalone wrappers and `../../../ofact_ui`
  use the same insert-at-0 pattern; import-linter (ADR 0002, not yet
  configured) could enforce it.
- Negative: the shims add a thin indirection layer. They are intentional
  and should be removed only when no external consumer imports
  `operator_view.styles` / `operator_view.shared.X` anymore.
- Negative: `operator_view/model_generation/` is now an empty leftover
  directory; it should be removed in a follow-up cleanup. The same
  applies to `operator_view/assets/` and the empty
  `operator_view/factotum/` shell (the directory itself may still exist
  as a stale shell until the submodule's next commit).
- Follow-up: E-004 T-0026 (archive dead iframe-era code) still blocked on
  Windows verification; once done, `operator_view/` shrinks to just the
  legacy packages + shims. E-003 (physical_model React migration), if
  activated, will move `physical_model/` into `../../../ofact_ui` as a React module
  and delete the legacy package. Update `operator_view/AGENTS.md` to
  reflect the new reduced scope.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep all active code in `operator_view/` (status quo) | Every change to active code requires a submodule commit; the submodule mixes active and legacy code with different lifecycles; `operator_view/AGENTS.md` is stale. |
| Move everything (including legacy) to `../../../ofact_ui` | `model_adaption/`, `physical_model/` are still maintained in the submodule repo; moving them out would orphan the submodule's own history and break the submodule's `AGENTS.md` scope. (`model_generation/` and `factotum/` were exceptions: they were moved because they had no standalone lifecycle outside the combined app and were tightly coupled to active code.) |
| Delete the shims and force all consumers to migrate to `webui.X` | Breaking change for `projects/` and any external consumer; the shims cost nothing and can be removed later when consumers migrate. |
| Use `importlib` aliases instead of `sys.path` manipulation | Bare imports (`from styles`, `from shared`) in the moved code rely on `sys.path` order; aliasing would require rewriting every bare import in the moved files (larger blast radius, error-prone). |
| Rename the new package `ui/` | Name collision with `modules/model_generation/ui/` (the MG UI package); `../../../ofact_ui` is unambiguous. |
| Views layer: extend ADR 0003 plugin interface with `ROUTES`/`NAV_ID` | Mixes layout-rendering concerns with routing concerns; every module would carry route metadata even in standalone mode where routes are irrelevant; forces a plugin-interface change (ADR 0003) for a combined-app-only need. |
| Views layer: let `index.py` keep hardcoded route tables | Every new view requires editing `index.py` in three places (import, layout table, nav table); route metadata is duplicated between `index.py` and `layout.py` (`NAV_ROUTES`); no single declarative home per view. |
