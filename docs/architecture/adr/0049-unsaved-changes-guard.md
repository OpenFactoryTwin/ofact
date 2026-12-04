# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0049. Guard unsaved changes with a popup before the switch destroys them

- Status: accepted (2026-11-28, user)
- Date: 2026-11-28
- Revisions:
    - 2026-11-28 — mount-fire safety (defect found in first browser-less end-to-end
      use): Dash 4.4.1's renderer fires every callback whose inputs are inside a
      newly mounted layout chunk — a page switch rebuilds `page-content` — whenever
      at least one output lies outside the chunk; `prevent_initial_call=True` only
      suppresses the app-start call and callbacks whose outputs enter the layout
      together with their inputs. Every guard writer has shell-level outputs (the
      guard stores), so a mere page visit fired all watchdogs, button watches and
      save flows with layout defaults and dirty-marked every surface without any
      user edit. Rule added: guard-writing callbacks must treat a click-less,
      request-less invocation (and a multi-prop trigger where a single input prop
      marks a user edit) as no user action and stay idle — codified in
      `shared/unsaved.py::is_mount_fire` / `single_trigger` and used by every
      watchdog, button watch and save flow wired in E-026.
    - 2026-11-28 — dirty-signal refinement (M4 / M5 rollout findings, user-approved):
      the purely event-based watchdog of Decision 1 loses precision wherever a load
      flow or the save flow itself rewrites the watched components (the config editor
      populates its fields on template selection; the MG saves flush the edited
      tables). Refined per-surface signals, cheapest reliable first:
      * *Tables*: a user cell edit is watched via DataTable's native
        ``data_timestamp`` input — it fires only on client-side edits, so neither
        server-side loads nor a save's flush re-marks the surface dirty. Structural
        edits performed by buttons (add / delete row, notes and special-handling
        write-backs, assistant proposals, grouping apply) share one tiny
        button-watch callback (``shared/unsaved.py::register_button_watch``).
      * *Load-populated field panels* (config editor details, MG source row editor):
        snapshot comparison against the values at the last load or save — a load is
        not an edit, and a save that rewrites its watched components must not
        re-dirty them.
      The event-only watchdog stays the default solely where nothing repopulates the
      watched components between the edits.
- Affects:
    - `ofact_ui/modules/shared/` — new shared dirty store, registration helpers
    - `ofact_ui/index.py`, `ofact_ui/layout.py` — app-level guard popup, navigation interception
    - `ofact_ui/modules/scenario_analytics/`, `scenario_configurator/`, `agent_model_adaption/`,
      `data_driven_model_generation/`, `manual_model_generation/` — dirty registration,
      save-request wiring (rollout per epic E-026, M2–M5)
- Related:
    - ADR 0003 (module plugin interface), ADR 0017 (pages layer)
    - ADR 0035 (scenario save), ADR 0039 (agent model adaption module)
    - Epic E-026 (`docs/tasks/active/E-026-unsaved-changes-guard/`)
    - `docs/architecture/08-crosscutting-concepts.md` §8.5 (validation, unchanged)

## Context

`ofact_ui` has ten save surfaces (inventory in `E-026/epic.md`): editor forms, pipeline tables
and scenario columns whose edits live in client-side component state (`dcc.Store`, tables,
forms). The combined app rebuilds the page layout per navigation (`index.py` `route_page` on
`url.pathname`); in-page switches — MG nav grid panels, the "← Pipeline" back button, dialog
selections — rebuild panels the same way. Every one of these switches destroys the source
surface's component state, and with it unsaved edits, without asking. Only the StateModel has
a persisted-ness signal today (`shared/current_state_model`, the "· saved" badge); forms and
tables have none.

The user's requirement (2026-11-28): a switch must ask first. Popup options: **Save** (run the
surface's save flow, then switch), **Ignore** (discard, switch), **Cancel** (stay). "Switch"
covers the sidebar page navigation and in-page switches (epic E-026, M1–M5).

## Decision

1. **One shared dirty store, one key per surface.** `modules/shared/state/store.py` owns a new
   shared store (`shared-dirty`): a mapping of surface key → dirty. The surface key is the id
   of the surface's save button (e.g. `sa-s1-sc-save`, `mg-btn-save-col`) — the save button is
   the single name of a surface. A surface writes only its own key (store ownership rule); helpers
   in a new `modules/shared/dirty.py` provide `mark_dirty`, `mark_clean` and "any dirty".
   Dirty detection is **event-based**: any edit event on the surface (a watchdog callback over
   its edit components) sets the key since the last save. Value comparison against a snapshot
   is an opt-in per surface later, not the default — false positives (an edit returned to its
   original value) are accepted for v1.
2. **One app-level guard popup**, mounted in the combined-app shell (`layout.py`) like other
   app-level components (`mg-adr` review modal). Button labels in English — "Save", "Ignore",
   "Cancel" — like the rest of `ofact_ui`. A pending-switch store records the deferred target
   (URL pathname or in-page switch action with its arguments).
3. **Page navigation is intercepted by aborting the pathname.** The existing `route_page`
   stays the only router. A guard callback watches `url.pathname`: if a key is dirty, it stores
   the target, writes the previous pathname back (abort, `allow_duplicate`) and opens the
   popup; otherwise it passes through. After the user's choice the guard replays the target.
   The brief pathname "bounce" on abort is accepted.
4. **In-page switches ask before executing.** Switch points that destroy client state (MG nav
   grid, "← Pipeline", dialog selections) call a guard helper first: if dirty, open the popup
   with the switch action + arguments as the pending target instead of switching; the guard
   replays the recorded action after Save / Ignore. Switch points that keep the source mounted
   and its content (e.g. section tabs inside an editor — `dbc.Tabs` hides and shows instead of
   unmounting) need **no** guard: the criterion is *state destruction*, not visibility.
5. **Save runs through the surface's existing save flow** — no second save implementation. The
   popup's "Save" writes a save request for the dirty key into a shared store; the surface's
   save callback (the one behind its save button) gains the request as one additional input,
   runs its normal flow and marks its key clean with its success message. The guard waits for
   the clean key, then performs the deferred switch. Surfaces register a save request input
   when they register dirty (one registration point per surface, called from the module's
   `register_callbacks`, extending the ADR 0003 interface by an optional registration).
6. **Ignore** marks every surface key clean without persisting — the pending switch destroys
   the edits anyway. **Cancel** only closes the popup; nothing is marked, nothing switches.
7. **The StateModel "saved" flag is not the dirty store.** `shared/current_state_model` and
   `shared/current_agent_model` keep their semantics (persisted-ness of *base models*); the
   dirty store covers *edit-form changes*. The Manually rollout (E-026, T-0248) maps onto both.

## Consequences

- Positive: one uniform guard for all surfaces; a surface opts in with one registration (dirty
  watchdog, save-request input, mark-clean on save) and keeps its save flow untouched; the
  popup behaviour is testable as plain callback logic in the central test tree.
- Negative: every new save surface must register — it becomes part of the module conventions
  (`ofact_ui/AGENTS.md`, updated in E-026 T-0243); the guard adds one round-trip before a
  blocked navigation (visible pathname bounce); in-page switch points must call the guard
  helper explicitly (a missed call silently keeps the old behaviour).
- Follow-up: rollout in E-026 — pilot "Save scenario" column (T-0244), in-page switch points
  (T-0245), remaining surfaces (T-0246–T-0248); row in `09-architecture-decisions.md` once
  accepted.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Native `window.confirm` in a clientside callback | browser text, no styled popup, and "Save" cannot run the surface's save flow from the client |
| `beforeunload` for everything | covers only tab close / reload, not the SPA-internal switches that actually lose edits here; native look (epic out of scope) |
| Keep a server-side shadow copy of every edit, restore after the switch | machinery for every surface; shadow state risks becoming a second source of truth (package invariant: `ofact_ui` is a view, the `StateModel` stays authoritative) |
| Dirty detection by value comparison as the default | every surface needs a snapshot and a comparator before the first guard fires; v1 gains more wiring than safety (opt-in per surface stays possible) |
| One guard popup per module | ten popups, inconsistent wording and duplicated test logic for one cross-cutting concern (already the lesson behind ADR 0039's module consolidation) |
