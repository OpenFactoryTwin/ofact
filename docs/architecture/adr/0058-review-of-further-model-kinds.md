<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0058. Transition Models, Resource Models and Resource Failure Models enter the automatic decisions review

- Status: accepted
- Date: 2026-12-14
- Affects:
    - `ofact/env/data_integration/refinement_and_update/static_model_update/transition_model.py`,
      `resource_model.py`, `resource_failure_model_update.py` — the derivation stays;
      each update freezes its proposal per `Process` / `Resource` into an artifact and
      applies reviewed overrides
    - `ofact/env/data_integration/refinement_and_update/static_model_update/transition_model_review.py`,
      `resource_model_review.py`, `resource_failure_model_review.py` — the artifact
      persistence helpers (new, pattern of `process_time_model_review.py`)
    - `ofact/env/data_integration/refinement_and_update/static_model_update/model_update.py`,
      `ofact/env/data_integration/pipeline/assembly.py`,
      `ofact/env/data_integration/pipeline/__init__.py` — path and mode wiring
    - `ofact/env/data_integration/pipeline/run.py` — the pause points
      `TransitionModelReview`, `ResourceModelReview`, `ResourceFailureModelReview`
    - `ofact_ui/modules/data_driven_model_generation/` — new sections in the tabs
      "Process Models" and "Resource Models" of the automatic decisions review modal
- Related:
    - ADR 0041 — subtype review pause-and-persist (interaction pattern)
    - ADR 0045 — availability review (opt-in spec key, `interactive` / `auto`)
    - ADR 0048 — process time model review (artifact per `Process`, overrides win)
- Origin: user request 2026-12-14 (show every derived model kind as a correctable
  proposal in the decisions review); Epic E-031

## Context

The model generation derives more than the `Process Time Model` (ADR 0048) and the
`Availability Plan` modes (ADR 0045), but only those two are reviewable:

- `TransitionModelUpdate` sets the possible origins and destinations of a `Process`
  from the origins / destinations of its `ProcessExecution`s (`Resource`s).
- `ResourceModelUpdate` sets the `Resource Group`s of a `Process` from the resources
  used per `ProcessExecution`; a `Resource Group` holds `Entity Type`s
  (`resources`, `main_resources`), derived via `get_resource_group`.
- `ResourceFailureModelUpdate` attaches a `Resource Failure Model` (MTTF, MTTR) per
  `Resource`. The derivation is off (`enabled = False`, no spec key) and still a test
  stub: it sets `SingleValueDistribution(10)` for both, `_fit_distribution` raises
  `NotImplementedError`.
- `Quality Model` and `Transformation Model` are not derived (`create_model` is empty).

A wrong origin, a missing `Resource Group` or a wrong main resource is only visible
after a simulation run fails or behaves oddly; it cannot be corrected per `Process`.

## Decision

1. **One artifact per model kind beside the pipeline spec** (ADR 0048 layout):
   `transition_model_review/transition_model_overrides.yml`,
   `resource_model_review/resource_model_overrides.yml`,
   `resource_failure_model_review/resource_failure_model_overrides.yml`, each with
   `reviewed_at` (`null` while pending), `proposal` and `overrides`. The update
   freezes its proposal in every run — also with the review step off — so a later
   opt-in sees the last derived state.

2. **Override format per model kind** (names, as the artifacts of ADR 0041 / 0048):
   - `Transition Model` per `Process`: `origins` and `destinations`, each a list of
     `Resource` names.
   - `Resource Model` per `Process`: a list of `Resource Group`s, each
     `{resources: [Entity Type names], main_resources: [Entity Type names]}`.
     The groups are built with `get_resource_group` from the entity types as today.
   - `Resource Failure Model` per `Resource`: `mean_time_to_failure` and
     `mean_time_to_repair`, each `{distribution: SingleValue | Normal, parameters}`.
   An override entry replaces the whole proposal of its `Process` / `Resource`
   (ADR 0041 section semantics; an entry set back to the proposal disappears).

3. **Opt-in pause point per model kind, ADR 0045 mechanics.** General spec keys
   `Transition Model Review`, `Resource Model Review`,
   `Resource Failure Model Review` select `interactive` (pause on a pending review,
   `run_all` returns `None`, approval via `PipelineRun.approve_<kind>_review`),
   `auto` (approve without pausing) or missing / null (step skipped — existing
   projects keep their behaviour). The steps run after `StateModelRefinement`, next
   to `AvailabilityReview` / `ProcessTimeModelReview`, before
   `ControlModelCreation`.

4. **"Only when changed" per model kind**: the derived proposal is compared with
   the proposal of the last reviewed artifact — the sets of origin / destination
   names; the set of `Resource Group`s (as sets of entity type names plus main
   resources); the distribution types of MTTF / MTTR (refitted parameters do not
   re-open the review, as in ADR 0048). Reviewed overrides do not take part: a
   correction that deviates from the data would otherwise re-open the review on
   every run (amended 2026-12-14 during T-0334; ADR 0048 overlays overrides).

5. **Validation on approval.** Unknown `Resource` / `Entity Type` names, a main
   resource that is not part of its group and non-numeric parameters keep the review
   pending with a message. Overrides for a `Process` / `Resource` that left the event
   log are warned about and ignored on apply.

6. **Resource Failure Model only with a real derivation.** Its review step is wired
   only once `ResourceFailureModelUpdate` fits MTTF / MTTR from the samples and can
   be switched on per spec; reviewing the current fixed test values would freeze a
   stub. Until then the step stays skipped and the UI section absent.

7. **Out of scope:** `Quality Model` and `Transformation Model` (no derivation, so
   no proposal); a derivation rule for them needs a domain decision of its own.

## Consequences

- Positive: every derived model of a `Process` / `Resource` is visible with its
  proposal and correctable per object; corrections persist and survive later runs;
  existing projects see no change until they opt in.
- Negative: up to five review pause points per run; a user who opts into all of
  them approves several tabs. The artifacts name `Resource`s and `Entity Type`s —
  a renamed resource in the event log orphans its override (warned, ignored).
- Follow-up: Epic E-031 tasks T-0334 … T-0338; `docs/env/data_integration.md`
  describes the flow once the first review is wired; the failure model review
  (T-0338) waits for the derivation (Decision 6).

## Alternatives considered

| Option | Rejected because |
|---|---|
| One combined artifact and one pause point for all model kinds | the kinds are derived at different places and an approval of one would block on the others; ADR 0045 / 0048 already set one pause point per decision |
| `Resource Group`s as `Resource` names | the `StateModel` holds `Entity Type`s in a `Resource Group`; names of single resources would need a second mapping on apply |
| Always-on review (no spec key) | changes the behaviour of every existing project (ADR 0045 / 0048 opt-in) |
| Review the current failure model values | they are a fixed test stub, not derived from data |
