# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0050. A Scenario Analytics run simulates the column's edited State Model

- Status: proposed (2026-11-30)
- Date: 2026-11-30
- Affects:
    - `ofact_ui/modules/analytics/callbacks/simulation.py` (`run_v2_simulation`, the Run callback)
    - `ofact_ui/modules/scenario_analytics/layouts/resource_duplication.py` (column model registry)
    - `ofact_ui/modules/scenario_analytics/layouts/failure_model.py`, `process_model.py` (column edits)
    - `ofact_ui/modules/shared/current_state_model.py` (read only; the registered object is no longer simulated)
- Related:
    - ADR 0026 (frontend twin workflow, rule 7: the current StateModel)
    - ADR 0035 (base models stay unmutated)
    - ADR 0036 (resource failures, `engine.failures`)
    - ADR 0038 (Scenario Analytics columns from Use Case Templates)
    - ADR 0043 (StateModel adaption proposals)
- Tasks: T-0270, T-0272, T-0273, T-0278, T-0280

## Context

A Scenario Analytics column edits a State Model in memory: resource duplication, failure
models and process-model edits all change the column model (`column_model(pfx)`), and the
failures switch sets `engine.failures`. The Run button ignores all of it: it reloads
`models/state/<factory file>.xlsx` and builds `engine.failures` from the scenario YAML only.
The edits reach a run only after "Save scenario" wrote a model variant and the user selected
that variant in a column. On the "current State Model" path the run simulates the registered
object itself; a second run then starts from finished Orders.

User observation (2026-11-29 / 30): switching flexibility on, releasing the label order and
setting failures in the column changed none of the KPIs, while headless runs of the same
changes showed large differences.

## Decision

1. **What the column shows is what runs.** If a column has an edited model, the Run button
   simulates it. Without edits, the run loads the State Model file as before.
2. **A run never simulates a registered object.** Column model and current State Model are
   copied before the run (pickle round trip); the registered object stays as it was, so
   repeated runs start from the same state.
3. **The failures switch applies to runs.** When the column's `fail-enabled` is on, the
   run gets `engine.failures` enabled with `fail-seed`. When it is off, the run keeps the
   scenario's own `engine.failures` section, so a saved variant with failures still runs
   with them (the switch is not filled from a loaded scenario).
4. **Model source mismatch is a warning, not a switch** (user, 2026-11-30). If the selected
   scenario YAML names another `state_model` than the factory-file dropdown, the column warns;
   the dropdown decides.
5. **Each column lists its model changes** (user, 2026-11-30: model changes only). Entries
   come from duplication, failure models, the failures switch, process-model edits and the
   agent-model panel; simulation parameters are not listed. "Save scenario" writes the list
   as a comment block at the top of the saved scenario YAML.
6. The run parameter keys `prefix` (the column) and `failures` (`{"enabled", "seed"}`)
   carry 1 and 3 into `run_v2_simulation`; saved variants keep working unchanged.
7. **Unsaved edits run with the State Model's Orders.** A column with edits and the order
   source "generator" is refused with a message (generated Orders exist only when a file
   is deserialized), the same rule as for the current State Model.

8. **Changed agent-panel fields run too** (user, 2026-11-30; T-0272). A run applies only
   the panel fields that differ from the data the panel was loaded with (editor defaults
   when nothing was loaded), written into the run config by dotted path before the
   failures switch. An untouched panel changes nothing. The comparison data is the panel's
   own baseline store `<prefix>-sc-store-baseline`, written only by a file upload, "Derive"
   and a duplicate (T-0273); the criterion-type switch re-renders the forms through
   `store-loaded` and leaves the baseline alone. A field the baseline lacks counts as
   changed when it is set. A `release.termination` set in the
   panel wins over the order-count cap, as on save. The panel's Agents table still applies
   on save only.

## Addendum (2026-12-01, T-0278): the agent panel shows the selected agents file

The agent panel of a column (`<prefix>-ctl`) was only filled by upload, derive or
duplication; otherwise it showed the editor defaults while the run used the selected
agents file, and only fields differing from the defaults reached the run (observed: the
panel showed `release.trigger.mode: event`, the run used `periodic` from the file).
Selecting an agents file now loads it into the panel and makes it the panel baseline, so
the panel shows what runs and every panel edit is applied on top of the file. A
duplicated column keeps its copied panel. The current Agent Model (no file) leaves the
panel as it is.

## Addendum (2026-12-01, T-0280): a column runs only saved

User, 2026-12-01: "Save scenario ans Ende packen und nur Simulate erlauben, sofern keine
Änderungen offen". This revises "edits take effect on the next run without saving":

- "Save scenario" and the message line of save and run sit before "Start Simulation" in
  the Run Simulation card; "Duplicate" stays in the card header.
- "Start Simulation" is disabled ("Save scenario first") while the column's surface key
  `<prefix>-sc-save` is dirty (ADR 0049 store). Load-mode columns are not gated.
- No change: filling a column (scenario pick, copy) and loading the agent panel from the
  selected agents file (panel equals its baseline).
- A change: every field edit (as before) and every click on a model card button
  (`dup-apply`, `fail-apply`, `fail-remove`, `proc-apply`; a refused edit is a false
  positive, ADR 0049).
- The run still simulates a copy of the column model; after saving it equals the saved
  variant.
- Duplicate: the copy replaces the original where "Duplicate" was pressed — it takes the
  slot and the original leaves `created` (T-0282); an original shown in no slot stays. The copy takes the order options too
  (`reset-orders`, order notifications file), and filling a column keeps its Order Count
  (the order source toggle resets it only on a switch by the user).

## Consequences

- Edits take effect on the next run without saving; "Save scenario" stays the way to keep
  them.
- A run costs one model copy (about 1 s for the t_shirt models).
- Tests: `ofact_ui/tests/modules/scenario_analytics/test_run_uses_column_model.py`.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Keep the save-then-select flow and only document it | the silent mismatch stays; users compare runs that differ in nothing |
| Simulate the column model object directly | a run mutates it; the second run starts from finished Orders |
| Switch the factory-file dropdown to the scenario's `state_model` automatically | user chose a warning only (2026-11-30) |

## Note (2026-12-01, ADR 0052)

The column's summary line under the slot header shows its saved state ("● unsaved") and
the number of model changes, the change list as tooltip (T-0285); the run gate of the T-0280
addendum is unchanged.

## Addendum (2026-12-01, T-0290): run and save build the same scenario

The run no longer reads the selected scenario file and applies the changed panel fields
on top; run and "Save scenario" build the scenario with one function
(`column_scenario_data`) from the column: State Model reference, Agent Model reference,
column parameters, the complete agent panel and the failures switch. The run executes
exactly this configuration (a changed Agents table inline). Rules that differed before:

- The release cap of the Order Count applies only with the stopping criteria "Order Count"
  and "Time Limit or Order Count" (user, 2026-12-01); the save had written it from the
  hidden field under "Time Limit" too (origin of `max_released_orders: 10` in
  `new_scenario_flex.yaml`).
- The failures switch always decides `engine.failures`; opening a scenario sets switch and
  seed from the file.

Checked with three saved scenarios (single deterministic runs, 3 h): identical results
before and after.
