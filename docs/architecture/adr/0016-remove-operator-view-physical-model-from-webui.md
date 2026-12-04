<!-- This file was developed with AI assistance. -->

# 0016. Remove operator_view/physical_model references from webui

- Status: accepted
- Date: 2026-10-12
- Affects: `../../../ofact_ui` (`app.py`, `modules/shared/`, `modules/factory_visualization/`,
  `modules/analytics/`, `modules/scenario_management/`, `modules/model_generation/`,
  `modules/scenario_analytics/`); `operator_view/physical_model/` (frozen, unconsumed)
- Related: ADR 0004 (React migration, E-003), ADR 0005 (webui extraction),
  ADR 0007 (SA split boundary), ADR 0015 (React bundle serving), Epic E-003
  (post-epic cleanup)

## Context

After E-003 (T-0020–T-0023) the combined app renders the physical model through
the React `factory_visualization` microfrontend behind ONE shared modal; the
user-verified acceptance run (run 12) closed M6. The remaining
`operator_view/physical_model` consumers in `../../../ofact_ui` are:

1. bare `physical_model` imports in 6 callback/layout/test files (they resolve
   only because every entry point puts `operator_view/` on `sys.path`),
2. the per-scenario Replay registry (`physical_model/replay_instance.py`) —
   the runtime core of SA playback,
3. the StateModel→view-model extraction
   (`physical_model/bridge.extract_resources`) used by SA `prepare_scenario`
   and the MG bridge callbacks,
4. the legacy Plotly per-prefix modals that survive only in the SA standalone
   wrapper (8051), plus their per-prefix `fl-*` stores,
5. a dead legacy registration in the combined app
   (`physical_model.register(app, use_replay_positions=False)`) whose
   `fl-*` consumers have had no layout sources since E-003.

This is the last code-level dependency from `../../../ofact_ui` back into the
`operator_view/` submodule — exactly what ADR 0005 predicted as the end state
of E-003.

## Decision

We will make `../../../ofact_ui` fully self-contained: move the Replay registry to
`../../../ofact_ui`, move the resource extraction into
`../../../ofact_ui`, give the SA standalone the
same shared React modal as the combined app (and register the
`factory_visualization` callbacks there), delete the dead legacy registration,
and drop `operator_view/` from every `sys.path` setup in `../../../ofact_ui`.

### New homes

| Origin (`operator_view/physical_model/`)                 | New home in `../../../ofact_ui`                                   |
|----------------------------------------------------------|--------------------------------------------------------|
| `replay_instance.py` (`get_replay`, `drop_replay`)        | `modules/shared/replay_instance.py` (verbatim copy)     |
| `bridge.py`: `extract_resources` + `DEFAULT_DIMS`,        | `modules/factory_visualization/bridge.py`              |
| `_auto_grid_position`, `_extract_position`               | (code verbatim, docstrings translated to English)       |

`extract_process_executions` is **not** migrated: after E-003 no `../../../ofact_ui`
consumer calls it (the MG bridge builds its process-execution list itself);
it stays in the frozen legacy package. The `[bridge]` console output of
`extract_resources` is kept verbatim so probe baselines stay comparable.

### Canonical import root (singleton invariant)

The webui entry points mount two package roots at runtime: the fully
qualified `webui.modules.X` (repo root on `sys.path`) and the bare `modules.X`
(`../../../ofact_ui` on `sys.path`). A module imported under both spellings exists twice
at runtime. For the Replay registry that would mean two independent
`_REPLAYS` dicts whose playback state silently diverges (SA prepares a
scenario in one registry, FV ticks the other).

Every registry consumer therefore imports it under exactly one canonical
spelling:

```python
from webui.modules.shared.replay_instance import get_replay
```

The fully-qualified root is the only universally available one: the
`factory_visualization` standalone (8053) puts only the repo root on
`sys.path`, so the bare `modules.X` root is not importable there. The
lazy `try: import` fallback in `factory_visualization/callbacks.py`
(`_load_replay`) exists only for that root problem and is retired — the
helper keeps its shape but now returns the singleton directly.

### SA standalone (8051)

The standalone wrapper gets the combined app's modal semantics 1:1: launcher
buttons open the ONE shared `sa-physical-model-modal` whose body is the
factory_visualization fragment; `share_scenario` copies the opened
scenario's replay into the shared singleton — last opened scenario wins.
The legacy per-prefix Plotly modals, the per-prefix `fl-*` stores and the
per-prefix `physical_model.callbacks.register` loop are removed.

`run_standalone.py` must additionally call `register_callbacks` of
`factory_visualization` (`register_fv(app)`): the modal body is the FV
fragment, and its playback callbacks (`control_animation`, `fl_tick`,
`save_speed`, `update_status`) plus the `/fv/react/` routes (ADR 0015) come
with that registration. Without it the iframe renders but cannot play —
previously the legacy `register_view` supplied that engine.

### Removed dead registration

`../../../ofact_ui` no longer calls
`physical_model.register(app, use_replay_positions=False)`. Since E-003 the
combined layout has no `fl-*` panel components; the legacy source-sync,
editor and simulation callbacks only ever wrote stores nobody read. Removing
the call drops the last bare `import physical_model` in the combined app.

### sys.path after the cleanup

| Entry point                              | `sys.path` additions                    |
|------------------------------------------|-----------------------------------------|
| `../../../ofact_ui`                           | repo root, `../../../ofact_ui`                     |
| SA / MG `run_standalone.py`              | repo root, `../../../ofact_ui`                     |
| FV `run_standalone.py`                   | repo root (unchanged)                   |
| SA / MG test `conftest.py`               | repo root, `../../../ofact_ui`                     |
| `scenario_analytics/app.py` (engine path)| repo root, `../../../ofact_ui`, module dir         |

`operator_view/physical_model/` itself stays untouched in the repo as the
frozen rollback target of E-003. Deleting the package (and the `operator_view`
entry in the root `pyproject.toml` packages list) is a separate follow-up in
the submodule's own repository once the React modal has passed user
verification in every shell.

## Consequences

- Positive: `../../../ofact_ui` no longer imports anything from `operator_view/`; the
  submodule can be archived or deleted without a single `../../../ofact_ui` change;
  every `sys.path` setup loses one runtime-order dependency.
- Positive: ONE physical-model implementation across all shells — the SA
  standalone boots the same shared React modal as the combined app, halving
  the modal maintenance surface of E-003.
- Positive: the Replay registry has a single, review-checkable import spelling
  (see singleton invariant), and the only known dual-root split hazard is
  documented instead of implicit.
- Negative: the SA standalone loses the legacy Plotly popup and its
  per-prefix independence — playing two scenarios side by side in two popups
  is no longer possible; playback always shows the last opened scenario.
- Negative: the canonical-import rule is enforced by review only; other
  shared modules (e.g. `modules.shared.context`) still live under both roots
  and keep their pre-existing dual-instance risk (out of scope here).
- Follow-up: delete `operator_view/physical_model/` and the `operator_view`
  package entry in the root `pyproject.toml` after user E2E verification
  (run 13) — user-owned, separate commit. The pre-existing broken engine path
  (`scenario_analytics/engine.py::_register_callbacks` → `factory.register_all`,
  missing since the ADR 0007 split) is not revived by this ADR.
- Follow-up: `09-architecture-decisions.md` indexes this ADR.

## Alternatives considered

| Option                                                       | Rejected because                                                                                                                                                       |
|--------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Keep the legacy imports until the `operator_view` deletion   | Keeps the sys.path order a runtime hazard for two more milestones and delays the actual goal — webui without operator_view references; rollback safety ended with the run-12 user verification. |
| Move the Replay registry into `ofact/env/`                   | The registry is UI session state (per-scenario popups), not twin logic; `ofact/` must stay free of frontend concerns.                                                   |
| Leave a shim `physical_model/replay_instance.py` re-exporting | Keeps the bare root and the operator_view path entry alive — the shim would be the only consumer of the sys.path hack the cleanup removes.                              |
| Let the SA standalone keep the legacy Plotly panels           | Two physical-model implementations would stay alive for one shell only; the fl-* stores and per-prefix callbacks block the operator_view freeze for no user benefit.  |
| Register factory_visualization inside `register_callbacks` of analytics | Would couple analytics to FV registration and break the ADR 0007/0003 composition rule — entry points compose registration order (the combined app already registers FV separately). |
