<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0045. Availability is derived from process executions, reviewed, and exported as a schedule file

- Status: accepted
- Date: 2026-11-26
- Affects:
    - `ofact/env/data_integration/refinement_and_update/static_model_update/availability/resource_availability_model.py`
      — the write path that currently dead-ends (`# ToDo: resource.availability_periods`,
      a non-existent attribute); lives in the `availability/` subpackage together with
      `characteristics.py`, `mode.py` and `schedule_export.py` (module restructure
      2026-11-26, decision unchanged)
    - `ofact/env/data_integration/refinement_and_update/static_model_update/model_update.py`
      — wiring and thresholds, `process_model_sub_updates:` documentation in
      `ofact/env/data_integration/pipeline_building_blocks.yaml`
    - `ofact/env/data_integration/pipeline/run.py` — the review pause point (`availability_review/`
      artifact, ADR 0041 mechanics)
    - `ofact/planning_services/model_generation/resource_settings.py` — apply chain, consumed
      unchanged (`get_schedules_resource`, `update_digital_twin_schedules`)
    - `ofact_ui/modules/data_driven_model_generation/` — the review panel (view only)
- Related:
    - ADR 0041 — subtype review pause-and-persist (the interaction pattern copied here)
    - ADR 0036 — v2 resource failures as availability (the neighboring failure update coexists)
    - ADR 0040 — resource mobility classification (feeds the same per-resource grouping)
    - R-25 in `docs/architecture/11-risks-technical-debt.md` — `set_available_times` is only
      correct from midnight
- Epic: E-026 (`docs/tasks/ready/E-026-availability-derivation-from-process-executions/`),
  calibration: `Availability_Calibration.ipynb` (T-0242)

## Context

Resource availability has so far been maintained manually in a schedule file per project
(`models/state/resource/schedule_s1.xlsx`: `Settings`, `General`, weekday sheets, a 15-minute
`x`-slot grid) which the project glue applies at simulation start via
`get_schedules_resource` and `update_digital_twin_schedules` into
`Resource.availability_plan`. Executed `ProcessExecution`s carry the real working pattern,
and `ResourceAvailabilityModelUpdate` already merges them into shift-like blocks — but the
result is written nowhere (Phantom-Attribut `resource.availability_periods`), and no rule says
when executed intervals may be generalized into planning availability at all. The t_shirt
calibration (T-0242) shows a real risk: all 630 executions fall on a single day, so
generalizing to a weekday pattern would invent an availability that the data does not support.

## Decision

1. **Two derivation modes, decided per resource.** The update derives, per `Resource`:
   - **Week**: a recurring weekday pattern — `available_times` as time-of-day intervals per
     weekday, written to the `General`/weekday-sheet semantics of the schedule file layout;
   - **Single**: concrete dated availability intervals (`Single` mode of the `Settings` sheet).
   Executed intervals are *interpreted* as availability; this interpretation is a documented
   domain decision, not an implicit default.

2. **Deterministic decision rules with explicit thresholds.** The first rule that matches wins;
   resources matching no rule are **skipped entirely** (no fallback schedule, no General-sheet
   entry — user decision 2026-11-26; provenance "skipped" recorded in the artifact):

   | Rule | Thresholds (constructor parameters, defaults) | Calibration status |
   |---|---|---|
   | Week | `days_per_weekday >= 3` **and** start/end dispersion per weekday `<= 30 min` **and** week-over-week slot Jaccard `>= 0.7` | proposed; **not calibrable** on the single-day t_shirt data — must be validated with a multi-week dataset before the thresholds are trusted |
   | Single | `>= 5` observed days in total | proposed |
   | Skip | fewer than 5 observed days, or below the existing density floor (`min_process_executions = 5`, `min_operations_per_block = 2.0`) | confirmed by T-0242 (all 7 resources on one day → skip is the observed default) |

   Block merging keeps its existing parameter: `max_gap_minutes = 5` (notebook logic).

3. **Write target: a separate, data-driven schedule file (Option B).** The derivation is
   exported as a schedule file in the established layout of `schedule_s1.xlsx` into the
   project's resource-model directory (`models/state/resource/`), named
   `schedule_derived_from_executions.xlsx`. The existing apply chain stays unchanged and is the
   only path into `AvailabilityPlan.set_available_times`. The pipeline **never overwrites
   `schedule_s1.xlsx`** nor any manually maintained file; which file the project glue applies
   remains the user's configuration.

4. **Review artifact beside the pipeline spec, ADR 0041 mechanics.**
   `availability_review/availability_overrides.yml` next to the pipeline spec holds per
   resource: a characteristics summary, the proposed mode, the merged blocks (input for the
   review panel's Gantt view), `reviewed_at: null` while pending, and reviewed overrides.
   Approval persists overrides only (`PipelineRun` method, no recompute); unchanged proposals
   do not re-open the review.

5. **R-25 handling: split at midnight.** Week-mode intervals are time-of-day tuples, so blocks
   spanning midnight are split at the day boundary during derivation and the part after
   midnight is dropped until R-25 is fixed. Midnight-spanning blocks are an explicit test case
   (T-0245), and `Single` mode records dated intervals without the time-of-day restriction
   only where the apply chain already supports it.

6. **Scope of execution.** The derivation runs in the ProcessModelUpdate stage, gated on
   `PipelineType.MODEL_GENERATION`, grouped per resource exactly as
   `StaticModelsUpdate._update_resource_models` groups today. No new domain-core attribute is
   introduced; `ResourceFailureModelUpdate` (ADR 0036) coexists untouched.

## Consequences

- Positive: the derivation is simulation-effective through the established, manually reviewable
  file convention; the mode decision is auditable per resource; short-horizon datasets degrade
  to a safe skip instead of inventing patterns; the review panel needs no domain logic in the
  UI (view on the artifact, ADR 0041 contract).
- Negative: two schedule files can coexist per project (manual and derived), and the apply
  chain picks one — the user must choose knowingly; the unvalidated Week thresholds may skip
  resources that a multi-week dataset would qualify as `Week`.
- Follow-up: `process_model_sub_updates:` in `pipeline_building_blocks.yaml` must be completed
  (drift: `resource_availability_model` and `resource_failure_model` are missing); ch. 05 and
  `docs/env/data_integration.md` reference this ADR; a multi-week validation dataset is needed
  before M2 treats the Week thresholds as more than proposals.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Write directly into `Resource.availability_plan` within the pipeline (Option A) | the project glue re-applies a schedule file at simulation start and would silently overwrite the derived plan; the manual file convention would lose its single-source character |
| New domain attribute `Resource.availability_periods` | extends the domain core for data the `AvailabilityPlan` chain already represents; the commented-out visualizer in `resource_availability_model.py` is built on this phantom and will be removed |
| Keep the manual schedule files as the only source | no feedback loop from executed data; the pipeline already computes the blocks and drops them |
| Generalize executed blocks unconditionally into weekday patterns | invents availability where the data gives no evidence (T-0242: single observed day) — hence the explicit skip rule |
