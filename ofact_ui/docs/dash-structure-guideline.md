<!-- This file was developed with AI assistance. -->

# Dash structure guideline — template reference for app structure

This document records the structural template `..` follows as its orientation:
[bradley-erickson/dash-app-structure](https://github.com/bradley-erickson/dash-app-structure)
(community write-up:
[Structuring a large Dash application](https://community.plotly.com/t/structuring-a-large-dash-application-best-practices-to-follow/62739)).

It answers two questions: which of the template's principles apply here, and how they map
onto the implemented `..` structure — including deliberate deviations. It is a
reference standard; it intentionally does **not** prescribe a restructuring. Verified
against the working tree 2026-10-13.

## TL;DR

The template's *principles* are adopted — most of them are already satisfied by the
implemented structure (ADR 0003 plugin interface, ADR 0005 page/module split, layer
name `pages/` per ADR 0017). The template's *concrete layout* (`src/` root, central
`components/`, Dash Pages routing,
`requirements.txt`) is deliberately not copied, because the plugin autonomy requirement
(ADR 0003) is stronger than the template's single-app premise. Any later restructuring
would be its own task plus ADR, not a drive-by change.

## The template in one paragraph

The template splits a Dash app into: one `app.py` owning the Dash instance (to avoid
circular imports and to host `long_callback`s), a central `components/` directory for
reusable UI (navbar, footer, one component per file, re-exported via `__init__.py`),
a `pages/` directory with *static pages* as flat modules and *complex pages* as folders
(`layout.py` + page-specific components), `utils/` for shared functions, and `assets/`
organized by purpose (css, images, logos, scripts). Configuration and secrets live in
`.env`; dependencies in `requirements.txt`.

## Mapping: template element → ofact_ui status quo

| Template element | ofact_ui counterpart | Status |
|---|---|---|
| `src/` code root | `..` package root (`app.py`, `index.py`, `layout.py`, `styles.py`) | adopted in spirit — no extra nesting; `..` *is* the root (ADR 0005) |
| `app.py` owns the Dash instance, external stylesheets; avoids circular imports | `modules/model_generation/dash_app.py` holds the module-global Dash instance (same rationale, stated in its docstring); entry point is `app.py`; SA engine reads external stylesheets from config | adopted — instance ownership is centralized, entry points stay thin |
| `long_callbacks` live where the `app` object is reachable | `register_callbacks(app)` contract (ADR 0003): every module receives `app` at registration time, so `long_callback`s can be defined inside the module's callback files — no central file needed | adapted — the plugin contract solves the circular-import problem the template's rule works around; ofact_ui currently has no `long_callback` at all |
| Central `components/` (navbar, footer, re-exported via `__init__.py`) | shell/navbar in `layout.py` (combined shell); cross-module pieces in `modules/shared/` (`header.py`, `helpers.py`, `context.py`, `favicon.py`); module-owned components in `modules/<module>/components/` or `ui/` | deliberately different — see [Modules ≠ components](#modules--components) |
| `pages/`: static pages flat, complex pages as folders (`layout.py` + page-specific components) | `pages/`: one folder per page (`pages/model_generation/`, `pages/scenario_analytics/`, `pages/manually/`, `pages/factory_visualization/`), each a thin composer returning the module layout | adopted — pages are the "complex page" pattern, with one extra rule: pages stay thin (no callbacks, no page-specific component code; those live in the modules) |
| Dash Pages routing (`use_pages`) | own router in `index.py`: `dcc.Location` + `route_page` callback with `?mode=` carrying and sidebar coupling (`layout.py` `NAV_ROUTES`) | deliberately different — routing is explicit because mode pre-selection (`?mode=manual` etc.) and sidebar state are coupled; Dash Pages is available in the pinned dash version but was consciously not chosen |
| `utils/` common functions | `modules/shared/helpers.py`, `context.py`; module-local `utils/` where needed | adopted |
| `assets/` organized by purpose (css/, images/, logos/, scripts/) | `..` images only; CSS is module-local in `modules/<module>/assets/` | deliberately different — module assets keep plugins standalone; see the [design guideline](design-guideline.md) and ADR 0015 (FV React bundle served by the Dash server) |
| `.env` for keys | repo-root `.env` (repo-wide concern; contents are never read by agents) | out of scope here — follows repo conventions, not a ofact_ui rule |
| `requirements.txt`, venv setup | `pyproject.toml` extras + `uv pip install -e ".[frontend]"` | superseded — the template predates modern packaging; repo standard wins |
| `README.md` documents install & run | `..` entry-point table + this `docs/` folder | adopted |
| `tests/` directory | module-local `tests/` next to the code they cover | adapted — tests live nearest to the owning module, per the testing policy in `..` |

## Modules ≠ components

A template *component* is a reusable UI part of **one** application. A ofact_ui *module*
is a complete plugin (layout + callbacks + stores per ADR 0003) that runs standalone
(Ports 8051–8053) **and** inside the combined app (8050). No template page can do that.
Therefore:

- **Do not** read `modules/` as the template's `components/`. The closest equivalents
  of the template's page-specific components are the component folders *inside* the
  modules (e.g. `modules/model_adaption/components/`).
- **Do not** introduce a central `components/` directory for cross-module UI parts.
  Genuinely shared pieces belong in `modules/shared/` (which has no layout and is not a
  plugin). A central folder would break standalone bootstrapping of every entry point.
- Pages compose modules; they do not own components or callbacks. That is stricter than
  the template — a template `complex_page` may own its components, an ofact_ui page may not
  (ADR 0005; layer naming per ADR 0017).

## Adopted rules for new code

1. **One component per file**, named after the component, in the owning module's
   component folder (`components/` or `ui/`). Re-export public components via the
   package `__init__.py` where it simplifies imports.
2. **Never import `app` from a layout or component module.** The Dash instance is owned
   by the app module (`dash_app.py`) / engine; callbacks receive `app` through
   `register_callbacks(app)`. This is the template's circular-import rule, expressed in
   the plugin contract.
3. **Shared functions go to `utils`-style modules**, not into layouts: cross-module →
   `modules/shared/helpers.py`; module-local → a `utils/` package inside the module.
   UI helpers only — domain logic stays in `ofact/` (module invariant).
4. **Pages-as-folders:** a new page is a folder under `pages/` with an `__init__.py`
   composing module layouts (register it in `index.py` routing and `layout.py` sidebar).
   New *functionality* is a new module (ADR 0003), not a page file.
5. **Assets stay module-local** (`modules/<module>/assets/`); `..` stays
   images-only. Styling follows `styles.py` tokens (design guideline).
6. **Routing stays explicit** (`index.py` router). Even though the pinned dash version
   ships Dash Pages, switching is an architecture decision (ADR, then task), never an
   incremental drift.
7. **If a `long_callback` is ever introduced**, define it inside the owning module's
   `register_callbacks(app)` — not in a shell or app module — unless the module runs
   standalone, in which case it belongs in the module's standalone entry that owns a
   Dash instance.

## Unsaved-changes guard (ADR 0049)

Every surface with a "Save" button that could lose edits on a switch asks through the
one app-level popup (Save / Ignore / Cancel) before that switch happens. The meta rule
lives in `AGENTS.md` (store ownership, the three wiring parts, where payload shapes
live); this section is the content reference for wiring a new surface. Single sources:
ADR 0049 (incl. its 2026-11-28 revision) for the concept,
`modules/shared/unsaved.py` for the payload shapes.

A save surface is wired in its **owning module** — never in the shell:

1. **Dirty signal** — the cheapest reliable signal for what this save flow reads:
   - plain input events, when nothing repopulates the watched components between edits;
   - the DataTable-native `data_timestamp` for user cell edits — server-side loads and
     the save's own flush never bump it, so they cannot re-dirty the surface;
   - `unsaved.register_button_watch(app, button_id, key)` for structural server-side
     edits performed by buttons (add / delete row, modal write-backs, assistant
     proposals, annotation passes);
   - snapshot comparison (values at the last load or save, written by the load and the
     save callbacks) for field panels that a load flow populates.

   A revert that lands back on the snapshot stays dirty — the guard never errs towards
   silent loss.
2. **Save flow** — the save callback takes the shared save-request store as an extra
   input and stays idle when the popup requested another surface (request-payload
   check, no `dash.ctx`: the flow stays directly unit-callable). A successful persist
   marks its key clean (`unsaved.mark_clean`) and acknowledges
   (`unsaved.request_done`); failed or impossible saves keep the surface dirty — the
   popup stays open, the error shows on the surface.
3. **In-page switches that destroy state** defer through a pending *action* payload
   (`unsaved.pending_action`): the switch callback bounces its UI control back, a
   separate single-output opener pops the app-level modal, and a module watcher
   replays the switch once the popup resolved (Save → clean → apply, Ignore → apply,
   Cancel → stay). Navigation pendings (`unsaved.pending_for`) stay with the shell
   guard in `index.py`, which replays them as URL changes only.

**Renderer mount-fires**: every guard-writing callback has shell-level outputs (the
guard stores), so Dash 4.4.1 fires it whenever its inputs' page chunk mounts — a page
switch rebuilds `page-content` — and `prevent_initial_call=True` does **not** suppress
these (it only covers the app-start call and callbacks whose outputs enter the layout
with their inputs). Each watchdog, button watch and save flow therefore guards against
the value-less invocation itself: a click-less, request-less fire is no user action
(`unsaved.is_mount_fire`), and value watchers additionally require exactly one changed
input prop (`unsaved.single_trigger`) — a page-mount and a population write change
several props at once, a user edit exactly one.

Standalone runs have no shell popup. A module whose in-page switches carry guard
outputs mounts the guard stores in its own layout (`standalone=True` only — the
combined shell stays the single mount for the combined app): without the stores,
Dash 4.4.1 drops the whole multi-output response of a save flow whose store target is
absent. In standalone runs a dirty in-page switch silently defers instead of losing
edits.

## Deliberately out of scope (would require an ADR)

- Renaming the package or moving to a `src/` root — pure churn; breaks the ADR 0005
  package layout, all entry-point `sys.path` bootstraps and every documented path.
- Migrating `index.py` routing to Dash Pages — touches sidebar coupling and mode
  carrying; only worth revisiting if URL handling becomes a maintenance burden.
- Centralizing shared UI beyond `modules/shared/` — conflicts with ADR 0003 standalone
  bootstrapping.
- Replacing `pyproject.toml` extras with `requirements.txt` — contradicts repo tooling.

If one of these becomes necessary, propose it first (root `AGENTS.md` scope discipline),
write an ADR, then plan the move — mirroring how E-005 handled the ADR 0006/0007
decisions before restructuring.
