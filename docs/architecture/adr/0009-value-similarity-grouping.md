# SPDX-License-Identifier: Apache-2.0

<!-- This file was developed with AI assistance. -->

# 0009\. Value similarity grouping for text-heavy event-log columns

* Status: accepted
* Date: 2026-09-29
* Affects:

  * `ofact/env/data\_integration/preprocessing/preprocessing/value\_grouping.py` (new)
  * `ofact/env/data\_integration/preprocessing/preprocessing/preprocessing.py` (extended)
  * `ofact/env/data\_integration/preprocessing/data\_entry\_mapping.py` (extended)
* Related:

  * `ofact/AGENTS.md` (new module / new abstraction layer requires ADR first)
  * `ofact/env/data\_integration/copilot/capabilities/deterministic\_handler.py` (`\_normalize`, reused normalization pattern)
  * `ofact/env/data\_integration/copilot/core/source\_classification.py:259` (reused normalization pattern)

## Context

Real-world event logs contain text columns whose values are nominally distinct yet
semantically identical: `Fertigdrehen`, `Fertig Drehen`, `FERTIG DREHEN`, or
`Fertigdrehen (304-10 / 304-11)`. The `projects/tk\_uhde` dataset has 1927 unique
`Kurztext` values and 36 unique `Status` values, many of which are near-duplicates
that differ only in case, whitespace, parenthetical suffixes, or minor typos. These
variants fragment downstream process discovery (`ProcessModelUpdate.\_build\_dfg`,
`dataset\_creation`) into spurious separate activities.

The existing `DataEntryMapping` has no per-value grouping mechanism. Its
`correlated\_entry\_ids` field (line 43) correlates *columns/mappings* (other mapping
IDs), not *values within a column* — a semantic mismatch for value grouping. The
preprocessing pipeline (`EventLogPreprocessing.preprocess()`) has no similarity
step. No fuzzy-matching library is in the project dependencies; only stdlib
`difflib` is available. Existing normalization patterns
(`source\_classification.py:259`, `deterministic\_handler.py:\_normalize`) are
scattered across copilot modules and not reusable from the preprocessing layer.

A grouping step that collapses variants to a single canonical value must run
*before* standardization merges columns and before aggregation, so every
downstream stage sees clean values.

## Decision

We will add a config-driven value-grouping step to `EventLogPreprocessing`,
implemented in a new module `preprocessing/preprocessing/value\_grouping.py`
(`ValueGrouper` class), using stdlib `difflib` for similarity and existing
normalization patterns, opt-in per `DataEntryMapping` via a new
`value\_grouping: Optional\[ValueGroupingConfig]` field.

## Consequences

* Positive: near-duplicate text values collapse to a canonical representative
before standardization/aggregation, reducing spurious activity fragmentation in
process discovery; grouping is opt-in per column (no behaviour change for
columns without `value\_grouping`); no new dependency; normalization logic is
consolidated and reusable.
* Negative: `difflib.get\_close\_matches` is O(n²) in the number of unique values
per column — acceptable for \~2000 unique values, not for millions; the
similarity threshold is a heuristic that may over- or under-merge for specific
domains; `DataEntryMapping.\_\_init\_\_` gains one optional parameter.
* Follow-up: `DataEntryMapping` gains a `value\_grouping` field (public API
change, backward-compatible — default `None`); `EventLogPreprocessing.preprocess()`
gains a grouping step before column merging; `mapper\_initialization.py` may
populate `value\_grouping` from the mapping spreadsheet in a later task;
`09-architecture-decisions.md` §9.2 gains an ADR 0009 row.

> **Superseded in part (2026-10-10):** the `value_grouping` field on
> `DataEntryMapping` and the spreadsheet population path described above were
> not pursued. Pipeline integration happens via the `GROUP_VALUES_EMBEDDING`
> `special_handling` token instead — see ADR 0014, Decisions 3 and 5. The
> `ValueGrouper` itself remains valid and unchanged; it also serves as the
> near-duplicate fold step inside ADR 0014's `EmbeddingValueGrouper`.

## Alternatives considered

|Option|Rejected because|
|-|-|
|Reuse `DataEntryMapping.correlated\_entry\_ids` for value groups|Semantic mismatch: it correlates *columns/mappings* (mapping IDs), not *values within a column*. Mixing the two semantics in one field would break future column-correlation use and make the field's meaning ambiguous.|
|New dependency: `rapidfuzz` or `python-Levenshtein`|AGENTS.md guardrail: never install dependencies unprompted. `difflib` (stdlib) is sufficient for \~2000 unique values. A faster library can be added later via a separate ADR if performance becomes an issue.|
|Grouping as a `RawDataPreprocessor` step (pre-standardization)|`RawDataPreprocessor` is source-specific (Spreadsheet vs Database); value grouping is source-agnostic and operates on already-adapted DataFrames. `EventLogPreprocessing` is the correct layer.|
|Grouping in `standardization.py` (`\_merge\_columns`)|Standardization merges *columns*, not *values within a column*. Mixing value grouping into column merging would couple two distinct concerns and complicate the merge logic.|
|Standalone pipeline module (outside `EventLogPreprocessing`)|Adds a new pipeline stage to `Preprocessing.main`, requiring orchestration changes. A step inside `EventLogPreprocessing.preprocess()` is the smallest blast radius.|
|Modify DataFrame in-place vs. populate a group registry|In-place replacement (variants → canonical value) chosen: downstream code sees clean values with zero changes. A registry would require every downstream consumer to look up groups.|



