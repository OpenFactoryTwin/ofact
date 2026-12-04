# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0052. One header per slot selects, opens, duplicates and deletes scenarios

- Status: accepted (2026-12-01, user)
- Date: 2026-12-01
- Affects:
    - `ofact_ui/modules/scenario_analytics/layouts/builder.py` (slot bar, Creation card header)
    - `ofact_ui/modules/scenario_management/slot_header.py` (new: options of the header)
    - `ofact_ui/modules/scenario_management/callbacks/scenarios.py`, `files.py` (slot,
      pick, new, duplicate, delete flows)
- Related:
    - ADR 0038 (Scenario Analytics columns from Use Case Templates)
    - ADR 0049 (unsaved-changes guard)
    - ADR 0050 (a run simulates the column model; T-0280 save before run, T-0282 the copy
      replaces the original)
- Epic: E-029 (T-0283 … T-0285)

## Context

Scenario Analytics shows three layers for one choice (user, 2026-12-01: "Slot,
Zusammenfassung, Scenario — lässt sich Scenario nicht in Slot überführen?"):

- the slot cards above the columns pick an **open column** (in memory, `created`) and
  delete it;
- the "Scenario" row of the Scenario Creation card picks a **saved scenario file**
  (`models/scenarios/*.yaml`) to fill the column, and holds "Duplicate";
- the column head shows the mode banner and the scenario intro.

Open columns and saved files are two lists for the same thing, so the user chooses twice.
Replay and plan validation pick their stored model in the Base Models dropdown instead.

## Decision

1. **One header per slot, in the slot bar above the columns** (user decision 1): a
   scenario dropdown, "Duplicate" (with its name field) and "Delete". The slot cards and
   the "Scenario" row of the Creation card are removed (T-0284).
2. **The dropdown has two groups** (disabled header entries, Dash has no option groups):
   - *Open*: every column in `created`, with the mode icon; "●" marks a column whose
     surface key `<prefix>-sc-save` is dirty or that has no saved file yet (user
     decision 2). Value `open:<prefix>`.
   - *Saved*: the saved scenario files (simulation) and the stored models (replay, plan
     validation), each listed once — a file that is open appears only in *Open*. Value
     `file:<mode>:<name>`.
   - "+ New scenario", value `new`.
3. **A column knows its file**: `created[<prefix>]["file"]` (scenario file name or model
   stem); a simulation column without it counts as `<label>.yaml` (what "Save scenario"
   writes).
4. **Choosing** `open:` shows the column (a column shown in the other slot swaps); `file:`
   shows the open column of that file or opens the file in a new column in the slot, filled
   once its dropdown options are loaded; `new` opens the name field, its "Create" starts
   the Scenario Type choice for this slot. Stored models are listed once, under replay. Duplicate and Delete act on the shown column (the
   copy replaces it, T-0282).
5. **Leaving an unsaved column** in a slot loses nothing: it stays open in `created` and
   is marked "●" in the dropdown — no question on switching (T-0284, revises the first
   draft "asks Save / Ignore / Cancel"). Only "Delete" discards a column; it asks in a
   confirm dialog first. Navigating away from the page keeps the ADR 0049 guard.
6. **Summary**: mode banner and scenario intro become one compact line under the header
   (user decision 3, T-0285); details as tooltip, no explanatory text blocks.

## Consequences

- One place to choose, open, copy and delete — for all three Scenario Types.
- The Creation card starts with its parameters; "Duplicate" moves out of it.
- The pick, slot and delete callbacks merge into one flow (T-0284); their tests move.
- Saving a column sets its `file`, so the saved scenario is listed once.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Header at the top of each column | user decision 1: the slot bar stays in view, no second head per column |
| Keep two dropdowns, only move them next to each other | still two choices for one thing |
| Only open columns in the dropdown, files via a dialog | opening a saved scenario becomes a second step again |
