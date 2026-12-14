<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0061. Rename the event log class EXECUTION to PROCESS_EXECUTION

- Status: accepted
- Date: 2026-12-14
- Affects:
    - `ofact/env/data_integration/preprocessing/standardization/event_log_standard.py`
      — `EventLogStandardClasses.EXECUTION` becomes `PROCESS_EXECUTION`
    - every reference to `EventLogStandardClasses.EXECUTION` under
      `ofact/env/data_integration/`
    - the stored pipeline specs that hold `class: EXECUTION` (8 YAML files under
      `projects/`, incl. 3 archived) and 2 Excel specs (`dsm.xlsx` of
      `projects/bicycle_world`)
- Related: ADR 0060 — split of the event log standard attributes
- Origin: user request 2026-12-14

## Context

The event log class for a ProcessExecution is named `EXECUTION`, while its
`.string` value (`"ProcessExecution'"`), the glossary term and the attribute
class `EventLogProcessExecutionAttributes` (ADR 0060) all say ProcessExecution.
Pipeline specs store the member name, not the `.string` value.

## Decision

We will rename `EventLogStandardClasses.EXECUTION` to `PROCESS_EXECUTION`
without an alias and migrate every stored spec in this repository.

- The `.string` value `"ProcessExecution'"` stays unchanged, so standardized
  data and column names derived from it stay valid.
- `TimeExpression.EXECUTION` (a different enum) stays unchanged.

## Consequences

- Positive: one name for one domain object across classes, attributes and
  glossary.
- Negative: specs outside this repository that hold `class: EXECUTION` no
  longer load; they need the same one-word migration.
- Follow-up: a test loads every spec of `projects/` and resolves its class
  names, so a stale name fails early.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep `EXECUTION` as an enum alias | The editor dropdown lists only canonical names, so old rows would show an unknown class (user decision 2026-12-14). |
| Keep the name | Inconsistent with the glossary and ADR 0060. |
