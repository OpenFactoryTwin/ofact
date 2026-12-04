# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0048. The agent panel is structured into parameter areas, layers, an Agent Template and Agent Variants

- Status: proposed (2026-11-30)
- Date: 2026-11-30
- Affects:
    - `ofact_ui/modules/scenario_configurator/logic.py` (data model: areas, layers, conditions, templates)
    - `ofact_ui/modules/scenario_configurator/view.py` (stacked rendering, T-0269 steps 2 and 3)
    - `docs/architecture/12-glossary.md` (Agent Template, Agent Variant)
- Related:
    - ADR 0035 (base models), ADR 0039 (agent model adaption module; this ADR replaces its
      flat box presentation, the module boundary stays)
    - ADR 0050 (runs use the column's panel changes)
- Task: T-0269

## Context

The agent panel (Agents Model Adaption, ADR 0039) shows 57 parameters of the Release Agent
(incl. `system`), the Order Agent and the Resource Agent in three flat boxes. Users cannot see
which parameters belong together, which ones only matter under a certain setting, and which
ones cannot be changed at all. The agent defaults are preset by `profile`, which sits in the
technical area and has no effect once a scenario was normalized (every value is explicit).

## Decision

1. **15 parameter areas** follow each agent's decision sequence (Release Agent 6, Order
   Agent 5, Resource Agent 4). `logic.PARAMETER_AREAS` is the single mapping; every agent
   field belongs to exactly one area.
2. **Four layers** per parameter: procedure (chooses the mechanism, every gate is one),
   sizing (numbers and durations), run limits (start and stop of the release), fixed (one
   possible value today: 7 strategies with only `rule`, 2 allocation fields always
   pre-planned). Counts: 25 / 19 / 4 / 9. Inside an area the order is procedure, sizing, run
   limits; fixed fields sit in one collapsed, read-only row (user, 2026-11-30).
3. **Conditions.** Five dependent fields are hidden while their gate does not match
   (`logic.FIELD_CONDITIONS`); the criterion fields keep following their type through the
   existing criterion switch. Hidden fields stay mounted, so `collect()` is unchanged.
4. **Agent Template** (user, 2026-11-30) is the UI name of `profile`; the YAML key stays.
   `logic.TEMPLATE_PRESETS` is derived from the domain `PROFILES`: every template sets the
   11 fields on which the templates differ (`fast` = the dataclass defaults). A switch
   overwrites only these fields (user, 2026-11-30).
5. **Agent Variant** (user, 2026-11-30): one dropdown per agent type, only `Default` today,
   no YAML binding.
6. No explanatory text blocks; help stays in the field tooltips (user, 2026-11-29).

## Consequences

- The panel is easier to scan; the schema (artifact "Agent Parameter Map") is the reference.
- The `market` template sets three strategies to `ml`, which is fixed (`rule` only) in the
  editor and not implemented in the agents; shown as it is, fixed in a separate task.
- Tests: `ofact_ui/tests/modules/scenario_configurator/test_parameter_areas.py`.

## Alternatives considered

| Alternative | Rejected because |
|---|---|
| Keep the three flat boxes | the user cannot see how the parameters relate (the reason for T-0269) |
| UI label "Template" | collides with the glossary term Use Case Template |
| Template overwrites all agent fields | earlier edits would be lost on every switch |
| Hide the fixed fields | users would not see what is fixed |
