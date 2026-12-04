<!-- This file was developed with AI assistance. -->

# 0017. Rename webui/views/ to webui/pages/

- Status: accepted
- Date: 2026-10-13
- Affects: `../../../ofact_ui` (renamed from `../../../ofact_ui`), `../../../ofact_ui` (page imports
  and layer comments), `../../../ofact_ui`, `../../../ofact_ui`, `../../../ofact_ui`,
  `../../../ofact_ui` (`c4-model.md`, `dash-structure-guideline.md`, `migration-plan.md`),
  `docs/architecture/09-architecture-decisions.md` (index row)
- Related: ADR 0005 (webui extraction — its `views/` layer *name* is superseded here,
  the layering itself stands), ADR 0003 (plugin interface),
  `../../../ofact_ui` (template mapping)

## Context

ADR 0005 introduced `../../../ofact_ui` as the thin URL-route composition layer between
`index.py` routing and the module `create_layout()` calls. The structural template
that `../../../ofact_ui` follows as its orientation — `dash-app-structure`, recorded in
`../../../ofact_ui` — calls the same concept *pages*: a `pages/`
directory with one folder per page. The guideline's mapping table therefore has to
explain that the template's `pages/` is webui's `views/`, and every reader carries
that translation. After the template alignment, the directory name is the one
remaining difference between the two vocabularies.

## Decision

We will rename the directory `../../../ofact_ui` to `../../../ofact_ui`, call the layer the
**page layer** and its elements **pages**, and align imports and package docs
accordingly — a pure rename with zero behaviour change.

### Scope of the rename

| Item | Before | After |
|---|---|---|
| Layer directory | `../../../ofact_ui` | `../../../ofact_ui` |
| Layer terms | view, view layer | page, page layer |
| Shell imports (`../../../ofact_ui`) | `from views.X import …` | `from pages.X import …` |
| FV page test file | `views/factory_visualization/tests/test_view.py` | `pages/factory_visualization/tests/test_page.py` |
| Package docs | `../../../ofact_ui`, `../../../ofact_ui`, `../../../ofact_ui`, `../../../ofact_ui`, `../../../ofact_ui`, `../../../ofact_ui` | same files; layer wording "view" → "page" |

The five page packages (`factory_visualization`, `general`, `manually`,
`data_driven_model_generation`, `scenario_analytics`) and `pages/conftest.py` move unchanged:
page modules import `modules.*` only, so their bodies needed no import rewrite, and
C4 diagram element aliases (`mg_v`, `manually_v`, `sa_view`, `fv_v`) stay stable.

### What deliberately does not change

- No URL, route, `NAV_ID`, store ID, component ID or alias changes; the nav constants
  in `../../../ofact_ui` are untouched.
- The `sys.path` bootstrap mechanics stay: entry points mount both the repo root and
  `../../../ofact_ui`, so bare `pages…` and fully-qualified import spellings coexist exactly as
  `views…` did before (see `../../../ofact_ui`).
- Dash Pages (`use_pages`) is still **not** adopted — routing stays the explicit
  `index.py` router (guideline rule 6). "Pages" names the composition layer, not the
  dash library feature.
- MG-internal "view" vocabulary stays: `mg-store-view`, the `mg-view-*` containers and
  `view_callbacks.py` are MG's internal tab-switching terms.
- Conceptual uses of "view" stay: the "Operator View" product title, C4 level names
  ("Container view", "Component view"), "2D/3D factory view" and "webui is a view on
  the digital twin".
- ADR 0005's body and the `docs/tasks/` history are not rewritten; this ADR supersedes
  only ADR 0005's `views/` layer *name*.

## Consequences

- Positive: one vocabulary — the guideline's mapping row reads template `pages/` ↔
  webui `pages/` with no translation step, and rule 4 ("a new page is a folder under
  `pages/`") judges new code by the name the code actually uses.
- Negative: history references (ADR 0005 body, `docs/tasks/` entries, older
  discussions) still say `views/`; readers must know the layer was renamed on
  2026-10-13.
- Follow-up: `09-architecture-decisions.md` §9.2 indexes this ADR (done in the same
  change set).

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep `views/` and translate in the guideline | The double vocabulary was the trigger; every reader and every future guideline edit re-pays the translation cost. |
| Adopt Dash Pages (`use_pages`) while renaming | Scope creep plus a real behaviour change; routing is explicit because the sidebar and `?mode=` carrying are coupled (guideline rule 6) — that decision is not renegotiated here. |
| Also rename MG-internal `mg-store-view` / `mg-view-*` / `view_callbacks.py` | Those IDs are a documented runtime contract inside `data_driven_model_generation`; renaming them is churn in a module outside this change set. |
| Rewrite ADR 0005's body to say `pages/` | ADRs are historical records; superseding the name via a new ADR keeps the decision timeline honest. |
