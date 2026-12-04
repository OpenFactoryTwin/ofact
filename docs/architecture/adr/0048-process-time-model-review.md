<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0048. Process Time Model selection is frozen into a review artifact; reviewed model types and parameters win

- Status: accepted
- Date: 2026-11-27
- Affects:
    - `ofact/env/data_integration/refinement_and_update/static_model_update/process_time_model.py`
      — the automatic selection (`select_model_type`) stays; the update freezes its
      proposal per `Process` into the artifact and applies reviewed overrides
    - `ofact/env/data_integration/refinement_and_update/static_model_update/process_time_model_review.py`
      — the artifact persistence helpers (new)
    - `ofact/env/data_integration/refinement_and_update/static_model_update/model_update.py`,
      `ofact/env/data_integration/pipeline/assembly.py`,
      `ofact/env/data_integration/pipeline/__init__.py` — path and mode wiring
    - `ofact/env/data_integration/pipeline/run.py` — the `ProcessTimeModelReview`
      pause point (ADR 0041 mechanics)
    - `ofact_ui/modules/data_driven_model_generation/` — the "Process Models" tab of
      the automatic decisions review modal (view on the artifact only)
- Related:
    - ADR 0041 — subtype review pause-and-persist (the interaction pattern copied
      here, as in ADR 0045)
    - ADR 0045 — availability review (the sibling pause point; its wiring is mirrored)
- Origin: user request 2026-11-27 (include the Process Time Model in the automatic
  decisions review); design decisions: review of model type **and** parameters,
  opt-in via pipeline spec key, 2026-11-27

## Context

`ProcessTimeModelUpdate` selects the `ProcessTimeModel` per `Process` automatically
(`n < 10` or `CV < 0.05` → SingleValue, Jarque-Bera `p > 0.05` → NormalDistribution,
else AdvancedModel), fits its parameters from the observed process execution lead
times and sets the model immediately. The automatic decisions review modal reserves
its "Process Models" tab as a placeholder for exactly this decision, and the pipeline
spec can only fix the model type globally (`process_time_distribution_type`,
`process_time_outlier_handling`) — not per `Process`, and not after the fact.

## Decision

1. **Freeze the decision per Process beside the pipeline spec.** The update writes
   its proposal into `process_time_model_review/process_time_model_overrides.yml` next
   to the pipeline spec: per `Process` the selected `model_type`, the fitted
   `parameters` and the `evidence` (executions count, mean, std, min, max, outlier
   ratio), plus `reviewed_at` and the reviewed `overrides` (ADR 0041 mechanics). The
   artifact is frozen in every model generation run — also with the review step off —
   so a later opt-in sees the last derived state.

2. **Reviewed model type and parameters win over the proposal.** A reviewed override
   entry per `Process` holds a `model_type` and/or `parameters`
   (ADR 0041 semantics: the section is replaced on approval, so an entry set back to
   the proposal disappears again; a parameters-only override keeps the proposed type).
   Parameter values are numbers; missing keys fall back to the values fitted from the
   data by the update. The spec-wide fixed `process_time_distribution_type` and
   `process_time_outlier_handling` keep precedence — they are explicit user decisions
   made before the run — but an override now scopes a correction to one `Process`.

3. **Opt-in pause point, ADR 0045 mechanics.** The pipeline spec's general key
   `Process Time Model Review` selects `interactive` (pauses the run on a pending
   review, `run_all` returns `None`, approval via
   `PipelineRun.approve_process_time_model_review`), `auto` (approves without
   pausing) or missing/null (step skipped — existing projects keep their behavior).
   Approvals persist overrides only (`save_review_state`, no recompute); unknown
   processes, unknown model types and non-numeric parameters keep the review pending.

4. **"Only when changed" applies to the model types.** After each model update the
   review step compares the proposal's model types per `Process` against the snapshot
   of the last reviewed artifact, with the reviewed overrides overlaid (ADR 0041
   precedence). Refitted parameters do not re-open the review; a changed model type
   does.

5. **Scope of execution.** The freeze happens in the ProcessModelUpdate stage where
   `StaticModelsUpdate._update_process_models` already groups the process executions
   per `Process`; the review step (`ProcessTimeModelReview`) runs after it, before
   ControlModelCreation. No domain-core class changes; the UI tab stays a read-only
   view on the artifact.

## Consequences

- Positive: every automatic process time decision is reviewable per `Process` with its
  evidence; corrections are small, persisted and survive later artifact writes
  (upsert semantics); existing projects see no change until they opt in; the review
  deletes nothing — reverting an override to the proposal restores the pipeline's
  own decision.
- Negative: model types are finer-grained than the availability modes (ADR 0045) —
  borderline data can flip a proposal between runs and re-open the review on the next
  generation; the parameters of an `AdvancedModel` remain its SingleValue fallback
  until the model exists, so an override there only pins the fallback value.
- Follow-up: the "Process Models" tab of the automatic decisions review modal is fed
  from the artifact; `docs/env/data_integration.md` describes the flow; the re-open
  on borderline data is acceptable as designed ("only when changed").

## Alternatives considered

| Option | Rejected because |
|---|---|
| Always-on review (no spec key) | changes the behavior of every existing project; ADR 0045 already established opt-in for review pause points |
| Compare the full proposal (types + parameters + evidence) in "only when changed" | parameters are refit on every run from the executions — the review would re-open on every generation |
| Only review the model type, not the parameters | user decision 2026-11-27: parameters (μ, σ, Single Value) are part of the reviewed decision |
| Only the spec-wide `process_time_distribution_type` | one global type cannot express per-Process corrections after data is seen |
