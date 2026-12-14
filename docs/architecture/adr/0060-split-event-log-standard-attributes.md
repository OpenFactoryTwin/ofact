<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0060. Split the event log standard attributes by domain object

- Status: accepted
- Date: 2026-12-14
- Affects:
    - `ofact/env/data_integration/preprocessing/standardization/event_log_standard.py`
      — `EventLogStandardAttributes` is replaced by
      `EventLogProcessExecutionAttributes`, `EventLogEntityAttributes` and
      `EventLogGeneralAttributes` (new);
      `EVENT_LOG_ATTRIBUTE_CLASSES` and `attribute_from_string` (new)
    - every module that references `EventLogStandardAttributes` (14 files under
      `ofact/env/data_integration/`, incl. 2 test files)
    - the six places that iterate over the attribute classes by hand
      (`mapper_initialization.py`, `proposal.py`, `session.py` (2×),
      `agent_tools.py`, `get_all_standard_attributes`)
- Origin: user request 2026-12-14 — `EventLogStandardAttributes` is hard to
  understand because it mixes attributes of different domain objects

## Context

The event log standard groups its attributes per domain object:
`EventLogOrderAttributes` and `EventLogResourceAttributes` exist. The remaining
attributes sit in `EventLogStandardAttributes`, which mixes ProcessExecution
attributes (Process, event type, times, origin, destination, main resource,
resulting quality) with Entity attributes (entity type, situated in). The
glossary defines Entity with exactly these properties (Entity Type, situated in
another resource). The code that needs all attribute classes iterates over them
by hand at six places, and the sets differ (Resource attributes are missing at
some of them).

## Decision

We will split `EventLogStandardAttributes` into
`EventLogProcessExecutionAttributes`, `EventLogEntityAttributes` and
`EventLogGeneralAttributes` and resolve
attributes through one central registry of all attribute classes.

| Class | Members |
|---|---|
| `EventLogProcessExecutionAttributes` | `PROCESS`, `EVENT_TYPE`, `CONNECTED_PROCESS_EXECUTION`, `EVENT_TIME_SINGLE`, `EVENT_TIME_TRACE`, `EXECUTION_START_TIME`, `EXECUTION_END_TIME`, `ORIGIN`, `DESTINATION`, `MAIN_RESOURCE`, `RESULTING_QUALITY` |
| `EventLogEntityAttributes` | `ENTITY_TYPE`, `SITUATED_IN` |
| `EventLogGeneralAttributes` | `INDIVIDUAL_ATTRIBUTE` |
| `EventLogOrderAttributes`, `EventLogResourceAttributes` | unchanged |

- Member names and `.string` values stay unchanged, so stored pipeline specs
  and mapper files stay valid without migration.
- `EVENT_LOG_ATTRIBUTE_CLASSES` lists all attribute classes once;
  `attribute_from_string` resolves a member name across them. The six
  hand-written iterations use the registry; where a place deliberately excludes
  Resource attributes today, it keeps that filter explicitly.
- `INDIVIDUAL_ATTRIBUTE` describes "an individual attribute of an object" and is
  usable for every domain object (user decision 2026-12-14). It moves to
  `EventLogGeneralAttributes` (new). It cannot sit in the base class
  `EventLogStandard`: an enum with members cannot be subclassed, and every
  attribute class inherits from it. `EventLogStandardAttributes` disappears
  completely, so stale references fail clearly.

## Consequences

- Positive: each class names one domain object; a new attribute class is added
  in one place instead of six.
- Negative: about 55 references in 14 files change; code outside this
  repository that imports `EventLogStandardAttributes` breaks (no alias, since
  enum members cannot be shared across two enums without duplicating them).
- Follow-up: characterisation tests for the name and `.string` lookups first
  (green on the old structure), then the split as a separate commit.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Separate `EventLogTimeAttributes` class | The times describe the ProcessExecution (user decision 2026-12-14). |
| Keep `EventLogStandardAttributes` as an alias enum with duplicated members | Two enums with the same members compare unequal; mixed use would fail silently. |
| Only add comments / section headers | Does not make the grouping visible to callers or the UI. |
| `INDIVIDUAL_ATTRIBUTE` in the base class `EventLogStandard` | Enums with members cannot be subclassed. |
| Keep `EventLogStandardAttributes` for `INDIVIDUAL_ATTRIBUTE` only | The name suggests the whole standard; stale references would fail late (user decision 2026-12-14). |
