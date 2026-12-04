<!-- This file was developed with AI assistance. -->

# Ofact_ui design guideline — UI stack, theme and design tokens

This document describes the design standard of the `..` operator dashboard: which UI
framework it uses, where the design tokens live and how new UI code is styled. It records
the status quo of the working tree (verified 2026-10-13). It is a style guideline, not an
architecture document — for structure see [`c4-model.md`](c4-model.md) and
[`../README.md`](../README.md).

## TL;DR — yes, there is a standard

New UI code uses **Dash Bootstrap Components (DBC)** for structure, the flat
**`dbc.themes.BOOTSTRAP`** theme with **Font Awesome** icons, and the central design
tokens from **`..`**. Hardcoded colour literals in components are a
documented exception (see
[Known deviations](#known-deviations-do-not-copy-do-not-fix-silently)), not the rule.

## The three styling layers

| Layer | Lives in | Purpose |
|---|---|---|
| 1. UI framework | `dash_bootstrap_components`, pinned under the `[frontend]` extra (with dash, dash-vtk, plotly) | Structural components: grid (`Row`/`Col`), `Card`, `Button`, `Modal`, `Table`, `Tooltip`, … |
| 2. Design tokens | `..` | Central colour palette plus ready-made component style dicts (CSS-in-Python), imported by layouts and callbacks |
| 3. CSS assets | `modules/<module>/assets/*.css` | Module-local CSS, auto-loaded by Dash; only for what inline styles cannot express |

All three layers are active today: DBC is imported across every module (`layout.py`,
`shared/`, `model_generation/`, `model_adaption/`, `scenario_management/`, `analytics`,
`scenario_analytics/`), and `styles.py` tokens are imported by the shell (`layout.py`,
`index.py`), `shared/header.py`, `model_generation/ui/` and `model_adaption/`.

The `factory_visualization` React microfrontend is deliberately **outside** this stack; see
[React microfrontend](#react-microfrontend-factory_visualization).

## Theme registration (where the Bootstrap theme is set)

The DBC theme is set once per Dash instance at app creation — never in a layout or
callback.

| Entry point | Dash instance | Theme |
|---|---|---|
| Combined app (8050) + MG standalone (8052) | `modules/model_generation/dash_app.py` (the combined app reuses this module-global instance) | `dbc.themes.BOOTSTRAP` + `dbc.icons.FONT_AWESOME`, hardcoded |
| SA standalone (8051, engine) | `modules/scenario_analytics/engine.py` → `_create_app()` | Config-driven: `dashboard.theme` / `dashboard.icons` from `dashboard_config.yaml` (currently `"BOOTSTRAP"` / `"FONT_AWESOME"`) |
| FV standalone (8053) | fresh `dash.Dash()` in `modules/factory_visualization/run_standalone.py` | None — intentionally minimal dev / E2E entry with inline styles |

Rule: stay on the flat `BOOTSTRAP` theme. Switching to another DBC theme flavour
(`QUARTZ`, `MATERIO`, …) changes the whole look, is a coordinated design decision and
would touch both registration sites — never a per-module choice.

## Design tokens — `..`

`styles.py` is the single source of truth for colours and shared component styles.
Token groups:

- **Brand palette** — `FHG_GREEN` (`#179C7D`, Fraunhofer-Grün, the only officially
  documented value), derived tint/shade `FHG_GREEN_DARK` / `FHG_GREEN_TINT`; HSBI colours
  `HSBI_PRIMARY`, `HSBI_ACCENT`, `HSBI_TINT`.
- **Neutrals** — `ANTHRACITE`, `TITLE_COLOR`, the grey scale, borders, `ROW_ALT`, `BG_*`.
- **Shell / sidebar** — the `SIDEBAR_*` group for the combined-app shell.
- **Semantic (status)** — `COL_DANGER`, `COL_SUCCESS`, `COL_INFO`.
- **Visualisation-specific** — `COL_ARROW`, `COL_NODE`, `BG_TBL_*` and the physical-model
  resource colours (`COL_STORAGE`, `COL_WORKSTATION`, `COL_CONVEYOR`,
  `COL_VEHICLE_ACTIVE`/`_PASSIVE`, `COL_FACTORY_DEFAULT`, `COL_ROUTE_ARROW`).
- **Component presets** — `BTN_ADD`, `BTN_SAVE`, `BTN_DEL`, `BTN_INFO`, `BTN_OPEN`,
  `BTN_NEW`, `BTN_BACK`, `INPUT_STYLE`, `LABEL_STYLE`, `DD_STYLE`, `SECTION_DIVIDER`,
  `CARD`, `TBL` + `BASE_COND` (DataTable defaults), `BTN_TAB_*`, `BTN_SUBTAB_*`.

Import pattern — bare import, because every entry point except the FV standalone mounts
`..` itself on `sys.path`:

```python
from styles import BTN_ADD, CARD, FHG_GREEN, WHITE
```

Rules:

1. Import tokens; do not re-declare equivalent inline dicts and do not copy hex values
   into components. A new colour becomes a new constant in `styles.py`, then gets
   imported.
2. Per the `styles.py` docstring: only Fraunhofer-Grün `#179C7D` is an officially
   documented value; lighter/darker variants are derived tints and shades. New official
   CD values (HSBI, extended Fraunhofer accents) must be taken from the official CD
   manuals, not guessed.
3. Buttons, inputs and tables: prefer the presets above over bespoke dicts; prefer
   `dbc.Button` with a preset `style` or a Bootstrap `color=` over a raw `html.Button`.
4. Charts: figure backgrounds use `BG_PLOT`; per-scenario chart colours of the SA engine
   come from the `scenarios.color_pool` in `dashboard_config.yaml`.

## CSS assets

Dash auto-loads every registered `assets/` folder. Current conventions:

- `..` — images only (favicon, logos); no CSS, keep it that way.
- `modules/data_driven_model_generation/assets/base.css` — mirrors the `styles.py` brand palette as
  CSS custom properties (`--fhg-green`, …, block comment “mirrors ofact_ui/styles.py”). When
  a mirrored `styles.py` colour changes, update this mirror in the same change set.
- `modules/scenario_analytics/assets/` — `base.css` + `components.css` with their own
  global styles (body font, card shadows) and `themes/default.css`; `themes/dark.css` is
  an empty placeholder.
- `modules/factotum/assets/factotum.css` — widget-local styles.
- New CSS goes into the owning module's `assets/` folder, and only for what inline styles
  cannot do (pseudo-classes, keyframes, media queries, third-party overrides).

## React microfrontend (`factory_visualization`)

The React app ([ADR 0004](../../docs/architecture/adr/0004-react-3d-animation-architecture.md),
served under `/fv/react/` per
[ADR 0015](../../docs/architecture/adr/0015-fv-react-bundle-serving.md)) is self-contained
by design: it keeps its own colour palette in `react/src/theme.ts` (TypeScript constants
mirroring the same values as the `COL_*` resource colours in `styles.py`), plain CSS in
`react/src/index.css`, no DBC, no Python import. It runs inside its own iframe and does
not inherit the Dash theme. Keep it self-contained: when a shared resource colour changes
in `styles.py`, update `react/src/theme.ts` in the same change set — but never build a
Python dependency into the React build.

## Known deviations (do not copy, do not “fix” silently)

Recorded so nobody mistakes these for the standard:

- The `scenario_analytics` engine-era components (`components/`, `layouts/builder.py`,
  the config-driven KPI cards) predate the token file and style themselves via DBC
  defaults and their own `base.css`. New code follows `styles.py`; migrating these
  components would be a separate cleanup task.
- `modules/factory_visualization/run_standalone.py` uses raw inline styles with hardcoded
  colours (`#222`, `#fff`) — acceptable for a minimal dev entry, not a pattern to copy.
- The FV standalone mounts only the repo root, so bare `import styles` is unavailable
  there; FV code does not use `styles.py` anyway (see the React section above).

## Checklist for new UI code

- Structure with DBC components (grid, cards, modals) wherever they fit.
- All colours come from `..` imports; no new hex literals in `.py` UI code.
- Reuse `BTN_*` / `INPUT_STYLE` / `TBL` presets instead of re-declaring style dicts.
- New shared colour → one new constant in `styles.py` (plus the CSS variable mirror in
  `model_generation/assets/base.css` if it is a brand colour).
- CSS only for what inline styles cannot express, placed in the module's `assets/` folder.
- No alternate DBC themes, no new icon set — `BOOTSTRAP` + `FONT_AWESOME` only.
- React/FV code stays self-contained.
