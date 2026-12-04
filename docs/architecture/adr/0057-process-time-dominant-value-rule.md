<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0057. A dominant process time makes SingleValue; the other times are reported outliers

- Status: accepted (user, 2026-12-04: "gerne so machen")
- Date: 2026-12-04
- Affects:
    - `ofact/env/data_integration/refinement_and_update/static_model_update/process_time_model.py`
      — `dominant_times`, the rule in `ProcessTimeModelUpdate.create_model`, outliers in
      the review evidence
    - `ofact/env/data_integration/refinement_and_update/static_model_update/model_update.py`,
      `ofact/env/data_integration/pipeline/assembly.py`,
      `ofact/env/data_integration/mapper_initialization.py` — spec settings
- Related: ADR 0048 (Process Time Model review; the automatic selection it freezes is
  extended here)
- Task: T-0321 (epic E-030)

## Context

A failure lengthens single process executions (e.g. 1 of 72 DTG printings takes 3120 s
instead of 420 s). The selection of ADR 0048 (`n < 10` or `CV < 0.05` → SingleValue,
else Jarque-Bera → NormalDistribution / AdvancedModel) reacts to the variation
coefficient: one such execution raises it from 0 to 0.69, the Process gets an
AdvancedModel with a mean distorted by the failure (458.6 s). The IQR outlier cleaning
would help, but it removes the times silently, works only below about 25 % outliers,
and was off without a spec setting (the pipeline passed None instead of its default).
The MAD-based outlier warning fails when more than half of the times are equal (MAD 0).
User, 2026-12-04: "wenn 90 % der Prozesszeiten gleich sind, aber 10 % ausreißen, sind
die offensichtlich Ausreißer - dafür braucht es kein Advanced Model".

## Decision

1. **Dominant value rule before the selection.** If at least `dominance_share` (default
   0.9) of the process times lie within ±`dominance_band` (default 0.05) of their
   median, the Process gets SingleValue fitted on these times. The others are not
   fitted; they stay in the State Model (visible in the Replay) and are listed as
   `outliers` in the review evidence (possible failures). Otherwise the selection of
   ADR 0048 applies unchanged (incl. the IQR cleaning).
2. **An explicit `process_time_distribution_type` wins** over the rule; a reviewed
   override (ADR 0048) wins as before.
3. **Spec settings** `process_time_dominance_band` and `process_time_dominance_share`
   (general section) change the defaults; settings not given are not passed, so every
   default of `ProcessTimeModelUpdate` applies (also `outlier_handling` True).

## Consequences

- Process times with a few failures are learned as their undisturbed value; the review
  shows which executions were left out.
- Pipelines without a spec setting now clean outliers (default True) where they did not
  before; Processes without a dominant value may get other parameters than before.
- Evidence `executions`, `mean`, `std`, `min`, `max` describe the fitted times; the left
  out ones are in `outliers`.

## Alternatives considered

- **Robust variation coefficient (MAD / median)** — 0 when more than half are equal, so
  it would always say SingleValue there, without a share the user can reason about.
- **Only switch the IQR cleaning on** — removes the outliers silently and fails above
  about 25 % outliers.
