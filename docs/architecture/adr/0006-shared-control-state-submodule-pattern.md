<!-- This file was developed with AI assistance. -->

# 0006. Shared control/state submodule pattern

- Status: accepted
- Date: 2026-09-16
- Affects: `../../../ofact_ui`, `../../../ofact_ui` (new),
  `../../../ofact_ui`,
  `../../../ofact_ui` (new),
  `../../../ofact_ui`,
  `../../../ofact_ui` (new)
- Related: ADR 0003 (plugin interface), ADR 0005 (webui package extraction),
  `../../../ofact_ui`, Epic E-005

## Context

`../../../ofact_ui` describes a `control`/`state` submodule pattern under both
`data_driven_model_generation` and `manual_model_generation`: `control` owns process orchestration
(start, step, reset, parameters), `state` owns the single source of truth for
the active pipeline. The README leaves open whether these submodules are
shared across pipelines or per-pipeline. OQ-1 of Epic E-005 is resolved:
**per-pipeline**. This ADR records that decision and the concrete contract.

Today neither `model_generation/` nor `model_adaption/` has a `control`/`state`
layer. In `model_generation/` the pipeline orchestration is scattered across
callback files: `pipeline_runner.py` (singleton `StepExecutor` wrapper) holds
the runner state as module globals, and `execution_callbacks.py` holds the
Dash-facing start/step/reset/params callbacks plus concurrency flags
(`_init_running`, `_exec_running`, `_store_running`). `model_adaption/` has no
orchestration layer at all — it is purely reactive, importing `app` and
`pipeline_runner` from `data_driven_model_generation` and reading `mg-store-exec-state` to
render graphs and forms.

Two pipelines must be supported:

1. **model_generation (MG)** — a multi-step generation pipeline (init →
   control_generation → state_generation → … → store). Steps have prerequisites
   (`_PREREQ_CHECK`), run asynchronously in a background thread, and report
   progress via an interval-poll callback that updates a DAG figure.
2. **model_adaption (MAD)** — manual model editing. There is no multi-step
   pipeline; the user loads a state model, edits parameters, applies changes,
   and saves. The operation is synchronous.

ADR 0003 defines the plugin interface (`create_layout`, `register_callbacks`,
`get_stores`) but says nothing about internal orchestration structure. This
ADR fills that gap for the `control`/`state` submodules.

## Decision

Adopt a **per-pipeline** `control`/`state` pattern: a shared base/protocol in
`modules/shared/control/` + `modules/shared/state/`, extended per-pipeline as
`control_generation`/`state_generation` (in `model_generation/`) and
`control_adaption`/`state_adaption` (in `model_adaption/`).

### Shared base contract (`modules/shared/control/`, `modules/shared/state/`)

The shared base encodes the **common protocol** that every pipeline variant
must implement. It owns signatures and shared state shape, not concrete
orchestration logic.

**`control` base** — process orchestration protocol:

| Method | Purpose | MG variant | MAD variant |
|--------|---------|------------|-------------|
| `init(config_path, project_path)` | Load/initialise the pipeline | Async init via `StepExecutor`, `_INIT_TIMEOUT_S=120` | Synchronous state-model load |
| `get_status() -> dict[step, status]` | Report step→status map | Multi-step status from `StepExecutor` | Single `"applied"`/`"idle"` entry |
| `reset()` | Reset pipeline to initial state | Clear executor, reset all step states | Discard unapplied edits |
| `store_results(file_name)` | Persist results | Serialize state model to `.pkl` | Serialize state model to `.pkl` |
| `run_step(step)` / `run_all()` | Advance the pipeline | Threaded step dispatch with prereq checks | **MG-only** — no counterpart |
| `get_params()` / `set_params(params)` | Read/write pipeline parameters | DAG-gen params from `store-dag-gen-params` | Form params from editor |

**`state` base** — single source of truth:

| Field | Purpose | MG | MAD |
|-------|---------|----|-----|
| `step_status: dict[str, str]` | Step→status (`idle`/`running`/`done`/`error`) | Multi-step map | `{"adaption": "idle"}` |
| `pipeline_ready: bool` | Whether `init` completed | Set after async init resolves | Set after load completes |
| `executor_ref: object \| None` | Active executor/runner instance | `StepExecutor` | State-model ref |
| `results: dict \| None` | Last run results | Serialized state model | Serialized state model |

The shared state shape is a plain dict (JSON-serialisable for `dcc.Store`).
Each per-pipeline `state` variant may add fields but must preserve the base
fields so shared callbacks (e.g. status display) work across pipelines.

### Per-pipeline variant ownership

**MG (`control_generation` / `state_generation`)** owns the multi-step
orchestration logic currently in `pipeline_runner.py` + `execution_callbacks.py`:

- Multi-step dispatch: `run_step`, `run_all` with `_NODE_TO_STEP` map and
  `_PREREQ_CHECK` prerequisites.
- Async execution: background thread, `_exec_running`/`_last_result`
  concurrency flags, `poll_exec_status` interval poller updating the DAG
  figure.
- Async init: `_init_running`/`_init_result` with `_INIT_TIMEOUT_S=120`.
- DAG figure rendering tied to step status.

**MAD (`control_adaption` / `state_adaption`)** owns the synchronous,
single-operation editing flow:

- Single "apply changes" operation (no multi-step, no prereqs, no polling).
- Form parameter collection (`collect_gen_form_params` — "params" in the MAD
  context are editor form values, not pipeline-step params).
- State-model load + save (reuses MG's `store_results` for serialisation).

MAD does **not** implement `run_step`/`run_all`; calling them raises
`NotImplementedError` (or the base provides a no-op default — decided in
T-0034).

### control/state contract

| Submodule | Owns | Does NOT own |
|-----------|------|--------------|
| `control` | Process orchestration: `init`, `get_status`, `reset`, `store_results`, `run_step`/`run_all`, `get_params`/`set_params` | UI layout, Dash callbacks, store IDs |
| `state` | Single source of truth: `step_status`, `pipeline_ready`, `executor_ref`, `results` | Orchestration logic, UI rendering |

`control` reads/writes `state`; `state` is passive (holds data, no logic).
Dash callbacks in each module's `callbacks/` call into `control` methods and
read `state` — they do not implement orchestration logic directly (the current
scattered pattern is what this refactor consolidates).

### Relationship to ADR 0003

The `control`/`state` submodules are **internal** to each module — they are
not part of the ADR 0003 plugin interface. A module's `register_callbacks(app)`
wires Dash callbacks to its `control` methods; `create_layout()` and
`get_stores()` are unaffected. This keeps the plugin contract stable while
introducing internal structure.

## Consequences

**Positive:**

- Orchestration logic that is today scattered across `pipeline_runner.py` +
  `execution_callbacks.py` (+ module globals) is consolidated into one
  `control` submodule per pipeline, testable in isolation.
- The shared base makes the common protocol explicit and prevents the two
  pipelines from drifting on `init`/`reset`/`store_results` semantics.
- MAD gets a real (if minimal) orchestration layer instead of importing MG's
  `pipeline_runner` and reading MG's `mg-store-exec-state` — removing a
  cross-module coupling that violates the ADR 0005 module boundary.
- `state` as a single source of truth replaces module globals (`_executor`,
  `_project_path`, `_exec_running`) with a structured, serialisable object.

**Negative:**

- Two new submodules per pipeline (4 files for MG+MAD) plus the shared base
  (2 files) = 6 new files. Net code grows, though the logic is relocated not
  duplicated.
- The shared base adds a layer of indirection: a callback that calls
  `control.run_step()` goes through the variant, which may delegate common
  parts to the base.
- MG's async init/threaded execution + interval poller does not fit the
  shared base's synchronous `init`/`run_step` signatures cleanly — the base
  returns futures/flags, variants decide synchronicity. This is the main
  reason per-pipeline was chosen over a single shared implementation.

**Follow-up:**

- T-0032 implements the shared base (`modules/shared/control/`,
  `modules/shared/state/`).
- T-0034 implements the per-pipeline variants (`control_generation`/
  `state_generation`, `control_adaption`/`state_adaption`) and migrates the
  scattered MG orchestration into them.
- MAD's `pipeline_runner` import + `mg-store-exec-state` read is removed in
  T-0034 once `control_adaption` provides its own load/edit/save flow.

## Alternatives considered

| Option | Rejected because |
|--------|------------------|
| **Single shared `control`/`state`** (one implementation for both pipelines) | MG's multi-step async pipeline (prereqs, threaded execution, interval polling, DAG figure) and MAD's synchronous single-operation flow share only `init`/`reset`/`store_results`. Forcing them into one implementation produces a lowest-common-denominator class with pipeline-specific branches — worse than two focused variants. The shared base captures the 4 common methods; the variants capture the divergent 3-4 methods each. |
| **No `control`/`state` layer** (keep scattered orchestration in callbacks) | The README explicitly calls for this layer; leaving orchestration in callback files + module globals is the status quo that E-005 was created to fix. MAD's cross-module coupling (importing MG's `pipeline_runner`) also stays, violating ADR 0005. |
| **Per-pipeline without shared base** (independent `control`/`state` per module, no protocol) | No enforced common protocol → `init`/`reset`/`store_results` drift between pipelines, shared callbacks (e.g. status display) need pipeline-specific branches. The shared base is cheap (signatures + state shape) and prevents this. |
