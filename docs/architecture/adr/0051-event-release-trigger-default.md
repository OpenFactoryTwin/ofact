# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0051. The OPA release trigger defaults to event mode

- Status: proposed (2026-11-30)
- Date: 2026-11-30
- Affects:
    - `ofact/twin/agent_control_v2/config/release_config.py` (`TriggerConfig.mode`)
- Related:
    - ADR 0010 (OPA release-config system)
    - ADR 0011 (WAIT state as the single trigger swap point)
    - ADR 0021 (v2 scenario YAML)
- Tasks: T-0277

## Context

`TriggerConfig.mode` defaulted to `"periodic"` with `interval = 1.0`. A scenario that sets
no `release.trigger` (e.g. one created in Scenario Analytics from
`t_shirt_factory_flexibility_agents_v2.yaml`) therefore wakes the Order Pool Agent on
every tick while orders wait, and the simulation can no longer skip idle ticks.
t_shirt, 24 Orders (2026-11-30): periodic 14.5 s / 181 276 behaviour steps, event 3.2 s /
48 373 steps. All project scenarios used for demos already set `mode: event`.

## Decision

`TriggerConfig.mode` defaults to `"event"`. `"periodic"` stays available and is set
explicitly where polling is wanted; `interval` keeps its default and is only read in
periodic mode.

## Consequences

- Scenarios without `release.trigger` run event-driven and faster.
- Scenario files that were saved with `mode: periodic` keep it (the UI writes the full
  config on save).
- Tests that check periodic behaviour set `mode="periodic"` explicitly.

## Addendum (2026-12-01, T-0281): CONWIP 4 as the default release criterion

User, 2026-12-01: "CONWIP 4 auch gerne als Standard umsetzen". A scenario without its
own release criterion released every Order at once (`IMMEDIATE`): a column running a
bare agent model file with a 10 h time limit started 100 Order Agents together and ran
for minutes. `DEFAULT_RELEASE_CRITERION = {"type": "CONWIP", "target_con_wip": 4}` in
`ofact/twin/agent_control_v2/config/default_scenario.py` is now the one default of:

- `derive_scenario_config` (derived default scenario);
- `bare_agent_model_scenario_data` / `current_agent_scenario_data` (runs of a bare agent
  model file or of the current Agent Model in Scenario Analytics);
- `logic.default_scenario` (scenario editor default).

Scenario files with their own criterion keep it; `IMMEDIATE` stays selectable.
