<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0041. The subtype classification is reviewable — pause, correct, persist

- Status: accepted
- Date: 2026-11-20
- Affects:
    - `ofact/env/data_integration/preprocessing/data_entry_mapping.py` —
      `get_subtype_classification_parameters` (parametrized `CLASSIFY_SUBTYPE`)
    - `ofact/env/data_integration/preprocessing/classification/subtype_classification.py` —
      reviewed overrides refine both computed proposals
    - `ofact/env/data_integration/preprocessing/classification/subtype_review.py` (new) —
      artifact helpers (`subtype_overrides.yml` beside the pipeline spec)
    - `ofact/env/data_integration/pipeline/run.py` — step `SubtypeReview`
      (`review-pending`), `approve_subtype_review`, `run_all` pause point
    - `ofact/env/data_integration/pipeline/assembly.py`, `pipeline/environment.py`,
      `generation_and_integration/table_preparation.py`,
      `generation_and_integration/object_collection.py` — artifact path threading
- Related:
    - ADR 0040 — resource mobility / ActiveMovingResource (the classified content)
    - ADR 0014 — parametrized special-handling tokens and frozen review artifacts
    - ADR 0026 — the frontend twin workflow (the review UI builds on it)

## Context

Both subtype classifications (process / resource) compute proposals that can be
wrong for real logs — renamed resources, unusual durations, ambiguous process
groups. The generated StateModel follows them silently (ADR 0040). Users asked
for a correction possibility: a pop-up with a table per family, persistence
("the second run does not need the review again unless something changed") and
a switch to turn the review off.

## Decision

1. **One pipeline step as the pause point.** `SubtypeReview` sits between
   `Aggregation` and `ObjectsCollection`. It computes the proposals on the
   aggregated event logs, compares them with the artifact and:
   - reviewed artifact + unchanged proposal → `done`, **no interaction**
     ("only when changed");
   - changed proposal + `interactive: true` → the proposal is written to the
     artifact and the step becomes `review-pending`: `run_all` pauses
     (returns `None`), `ObjectsCollection` refuses to run. Approval happens
     via `PipelineRun.approve_subtype_review(process=…, resource=…)` — the UI
     pop-up (follow-up sub-step) or a programmatic caller. `run_all` resumes.
   - changed proposal, review off (bare token or `interactive: false`) →
     auto-approved, artifact updated, pipeline runs through.
2. **Token parameter as the switch.** `CLASSIFY_SUBTYPE` is parametrizable like
   the ADR 0014 tokens: `{CLASSIFY_SUBTYPE: {interactive: true}}`. The bare
   token keeps the old behavior (classify + consume persisted overrides, no
   pause) — existing specs are unaffected. The mapper-load validation
   (`_validated_special_handling_entry`) accepts exactly the parameter
   vocabulary of the token (`interactive`, constant
   `SUBTYPE_CLASSIFICATION_PARAMETERS` in `subtype_review.py`); unknown
   parameters fail the pipeline build early.
3. **Persistence beside the spec.** `subtype_review/subtype_overrides.yml` in the pipeline
   spec directory holds `reviewed_at` (`null` while pending), the computed
   `proposal` (both families) and the reviewed `overrides`. The pipeline
   consumes the overrides read-only in `TablePreparation` — a fresh classifier
   per run, so an approval between two runs applies without a rebuild. Valid
   overrides win over the computed proposal; overrides for names that left the
   event log are warned about and ignored. Unchanged + reviewed means the step
   idles through — no pop-up, even with `interactive: true`.
4. **No blocking thread.** The pause is a step status, not a waited lock:
   a closed browser or a crashed UI cannot hang the pipeline; resume is
   idempotent (`run_all` recomputes, finds the approved proposal unchanged and
   continues).

## Consequences

- t_shirt (bare `CLASSIFY_SUBTYPE` tokens): first run writes an auto-approved
  artifact; later runs only touch it when the proposals actually change.
- The detection of "changed" compares the computed proposal, not the raw event
  data: renamed processes/resources, added events with new durations etc.
  change the proposal and trigger the review again.
- Signals (duration_cv, partner_duration_cv, group A/B) for the review tables
  are a UI follow-up; the artifact currently persists the assignment only.
- Not part of the pipeline: the review pop-up itself (ofact_ui sub-step 2).
