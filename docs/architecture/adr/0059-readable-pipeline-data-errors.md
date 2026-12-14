<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0059. Readable pipeline errors for data and spec mismatches

- Status: accepted
- Date: 2026-12-14
- Affects:
    - `ofact/env/data_integration/errors.py` — `PipelineDataError` (new)
    - `ofact/env/data_integration/preprocessing/standardization/standardization.py`
      — `spec_columns_missing_in_source` (pure check, new)
    - `ofact/env/data_integration/pipeline/run.py` — Standardization reports
      missing columns; `_handle_exc` puts the readable message first
    - `ofact/env/data_integration/generation_and_integration/object_collection.py`
      — first check: a Process Execution without Process
    - `ofact/AGENTS.md` — the rule "every data / spec bug gets a readable check"
- Related:
    - ADR 0041 — pause-and-persist reviews (the UI shows the step messages)
- Origin: user request 2026-12-14 — a Model Generation on event data whose columns
  no longer matched the pipeline spec failed with
  `AttributeError: 'NoneType' object has no attribute
  'get_entity_with_entity_transformation_node'`

## Context

The pipeline passes every exception unchanged to the step result
(`PipelineRun._handle_exc`: type, text, traceback). When the event data and the
pipeline spec do not fit together, the failure surfaces deep in the domain code,
far from its cause. In the triggering case the source column `Process Name` had
been renamed to `Operation`: the Standardization silently treated the mapped but
missing column as a static value `None`, every row lost its Process, and the
ProcessExecution constructor failed on `process=None`.

A missing mapped column is not always an error: the t_shirt reference spec maps
`Part 1`, which its data do not contain. A blanket hard check would break it.

## Decision

1. **`PipelineDataError`** (new, `ofact/env/data_integration/errors.py`) is raised
   for every failure caused by the event data or the pipeline spec. Its message
   names *what* is wrong, *where* (source, column, Process Execution ID) and
   *what to do*, in one line.
2. **`PipelineRun._handle_exc`** shows that message as the first line of the step
   result, followed by the hint about missing columns (Decision 3) when there are
   any; the traceback stays behind it (the UI keeps it under "Show traceback").
   All other exceptions are reported as before.
3. **Standardization reports mapped columns missing in the source.** A column of
   the spec that is absent in the source data and has no static value is listed in
   the step message (with the source columns no mapper uses) and remembered by the
   run. It stays a warning: the step is `done`.
4. **Hard checks sit where the pipeline cannot continue.** The first one: in the
   Model Generation a Process Execution whose Process cannot be resolved raises
   `PipelineDataError` instead of building the object (behaviour change: before,
   it failed later with an `AttributeError`). The Data Integration keeps its
   warning and skip.
5. **Rule for every further bug of this kind:** a bug caused by data or spec gets
   a check at the place where it arises that raises `PipelineDataError` with a
   readable message, plus a test on that message. The collection of checks grows
   with every reported bug; it is not designed up front.

## Consequences

- Users see the cause and the fix instead of a stack trace from the domain core.
- The Model Generation stops at the first execution without Process; data that
  previously happened to pass without crashing now stop with a clear message.
- Missing mapped columns become visible in every run, also when they are harmless.
- Each check is small and local; there is no central validation layer to keep in
  step with the spec format.

## Alternatives considered

- **Central up-front validation of spec against data.** Rejected: which columns
  are needed depends on the classes, the processing tokens and the pipeline type;
  a central validator would duplicate that logic and drift.
- **Fail on every missing mapped column.** Rejected: breaks the t_shirt reference
  spec (`Part 1`) and other specs reused for several data variants.
- **Translate known exception texts after the fact (pattern table in
  `_handle_exc`).** Rejected: fragile against changed messages and blind to the
  context (source, column, row) only available where the error arises.
