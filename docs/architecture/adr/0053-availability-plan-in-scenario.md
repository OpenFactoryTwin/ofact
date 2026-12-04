# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0053. A scenario references its Availability Plan; loading applies it to the State Model

- Status: accepted (2026-12-01, user)
- Date: 2026-12-01
- Affects:
    - `ofact/twin/agent_control_v2/config/scenario_config.py` (`ScenarioFrame.availability_plan`)
    - `ofact/twin/agent_control_v2/simulate.py` (`ScenarioSimulation.build`)
    - `ofact/twin/agent_control_v2/utils/availability_plan.py` (new)
    - `ofact_ui` Scenario Analytics column (save, open, change list)
- Related:
    - ADR 0035 (two base models referenced by a scenario; T-0290 addendum)
    - ADR 0050 (a run simulates the column model; T-0290 addendum)
- Task: T-0291

## Context

User, 2026-12-01: "Availability Plan (Referenz) wird auch nicht in scenario gespeichert"
and "Availability Plan gehört zum State Model und wäre für mich auch in Scenario". A
scenario consists of a State Model reference, an Agent Model reference, the simulation
configuration and the Availability Plan reference (ADR 0035 addendum T-0290).

Checked 2026-12-01: the Availability Plan dropdown of a column had no effect on a v2 run
and was not saved. Applying `schedule_s1.xlsx` (`update_digital_twin_schedules`) sets the
blocked times on the resources' availability plans, but the static State Model export
(`dynamics=False`) drops them: saved and reloaded, the resources carry no blocked times.
The plan is day-wise and is rolled out from a start date, so stored absolute times would
be bound to one date.

## Decision

1. `ScenarioFrame` gets the optional field `availability_plan`: a path relative to the
   scenario YAML, like `state_model` and `agent_model`
   (e.g. `../state/resource/schedule_s1.xlsx`). `ScenarioConfig.availability_plan_path()`
   resolves it. Scenarios without the field stay valid; `to_dict` omits it when unset.
2. `ScenarioSimulation.build` applies the referenced plan to the State Model before the
   scenario is resolved, starting at `scenario.start` — whether the model was loaded from
   the file or handed in. Plan entries whose resource is not in the State Model become run
   warnings.
3. The UI treats the plan as a change of the column's State Model (change list, unsaved
   mark) and saves it as this reference; the State Model file itself is not changed by the
   plan.

Until T-0292 the v2 control does not honour blocked times (checked 2026-12-01: same result
with and without plan); the plan is stored and applied to the model, but does not change
the run yet.

## Consequences

- One plan file can serve several scenarios; changing it changes all of them.
- A run without the scenario file (e.g. a bare agent model) applies no plan.
- Scenario files written before stay unchanged when saved again without a plan.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Store the blocked times in the State Model export plus the reference | larger change of the core persistence; times bound to one start date (user chose the reference, 2026-12-01) |
| Keep the plan a UI-only selection | not part of the scenario; lost on save (the reported problem) |

## Note (2026-12-01, ADR 0055)

The v2 execution now keeps the blocked times (T-0292 step 1): starts wait for the working
time, started processes run at most `engine.max_overtime` into a blocked time and pause.
The agents do not plan against working times yet (T-0292 step 2).
