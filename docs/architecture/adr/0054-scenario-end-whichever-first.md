# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0054. A scenario may end at its time limit or when all Orders are finished, whichever first

- Status: accepted (2026-12-01, user)
- Date: 2026-12-01
- Affects:
    - `ofact/twin/agent_control_v2/config/scenario_config.py` (`ScenarioEnd`)
    - `ofact/twin/agent_control_v2/utils/simulation_clock.py` (deadline wait)
    - `ofact/twin/agent_control_v2/simulate.py` (`ScenarioSimulation._run`)
    - `ofact_ui` stopping criterion "Time Limit or Order Count"
- Related: ADR 0019 (in-process clock), ADR 0021 (scenario file), ADR 0050 (T-0290 addendum)
- Task: T-0293

## Context

The Scenario Analytics column offers the stopping criterion "Time Limit or Order Count"
(user, 2026-12-01): at most the order count is released, and the run ends after the time
limit. `ScenarioEnd` accepted exactly one of `time_limit` and `all_orders_finished`, so the
criterion was written as a time limit plus a release cap. Checked 2026-12-01 (single run,
t_shirt, cap 5, time limit 10 h): all 5 Orders were finished at 07:45, but the run ended
at tick 36000 (10 h). The run observer waits for the time limit with a wake tick; the clock
counts it as a pending event and jumps to it although nothing else is left, so KPIs over
the run horizon cover 10 h.

## Decision

1. `ScenarioEnd` needs at least one criterion; both together mean "whichever first".
   Files with one criterion keep their meaning.
2. `SimulationClock.wait(..., deadline=True)` registers the wake tick as a deadline: it
   ends the waiting at the latest at that tick but does not keep the clock alive — when
   no other wake tick or event is left, the simulation ends at the current tick.
3. `ScenarioSimulation._run` waits for the time limit as a deadline when
   `all_orders_finished` is set too; a pure time limit keeps today's behaviour (the run
   lasts the full time window).
4. The UI writes "Time Limit or Order Count" as `end: {time_limit, all_orders_finished:
   true}` plus the release cap and opens both forms as that criterion.

## Consequences

- KPIs of a "Time Limit or Order Count" run cover the time until the last Order is
  finished, if that comes first.
- Files written before with a time limit and a release cap open as "Time Limit or Order
  Count" and are saved with both criteria: their run then ends at the last Order instead
  of the time limit (e.g. `new_scenario_flex.yaml`).
- A run with recurring wake ticks (e.g. a periodic release trigger) never runs out of
  work and ends at the time limit, as with `all_orders_finished` alone today.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| End when the released Orders are finished (count check in the run loop) | duplicates the release cap logic of the Order Pool Agent; the clock already knows when nothing is left |
| Keep exactly one criterion; shorten the time limit in the UI | the user cannot know when the last Order finishes |
