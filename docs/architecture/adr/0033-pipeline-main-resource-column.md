# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0033. The pipeline takes the main resource of an execution from a mapped column

- Status: accepted
- Date: 2026-11-05
- Affects:
    - `ofact/env/data_integration/preprocessing/standardization/event_log_standard.py` —
      `EventLogStandardAttributes.MAIN_RESOURCE`
    - `ofact/env/data_integration/generation_and_integration/table_preparation.py` —
      main resource column and ids; origin / destination / main resource columns are
      no participating resources
    - `ofact/env/data_integration/generation_and_integration/object_collection.py` —
      `_select_main_resource` prefers the mapped main resource
    - `projects/bicycle_world/scenarios/t_shirt/models/generation/pipeline_spec.yaml` —
      column "Main Resource"
- Related:
    - ADR 0032 — process locations from the TransitionModel (v2)

## Context

The pipeline chose the main resource of an execution as the first resource in
alphabetical order that may perform the process. With an AGV and a station in
one execution the AGV won for station work ("main_part_agv…" < "screen_printer…")
and the station for transports (E-018 T-0146). The event log has a "Main
Resource" column, but the standard had no attribute for it. Besides, the filter
that keeps origin / destination columns out of the participating resources
compared against "Origin" / "Destination" while the column names carry the
lower-case attribute strings, so both were counted as participating resources.

## Decision

1. `MAIN_RESOURCE` ("main_resource") is a standard attribute; a column mapped as
   `STATIONARY_RESOURCE` with attribute `MAIN_RESOURCE` (reference: the
   execution) names the main resource of the execution.
2. If mapped, it is the main resource; the alphabetical rule stays the fallback.
3. Columns with the attributes origin, destination or main resource are no
   participating resources of the execution (filter on the attribute strings).

## Consequences

- t_shirt pipeline result: station processes have their station, transports /
  loading / unloading the AGV as main resource.
- Resource groups no longer get origin / destination from the resource columns;
  `TransitionModelUpdate` still adds their entity types (open).
- Specs without the column behave as before.
