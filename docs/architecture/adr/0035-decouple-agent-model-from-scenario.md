# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0035. Decouple the agent model from the scenario and store scenarios in models/scenarios

- Status: accepted (2026-11-07)
- Date: 2026-11-07
- Revisions:
    - 2026-11-19 — §2 amendment: a `scenario.agent_model` reference may
      also name a version-1 monolith; `read_agent_model` reads the
      monolith's inline `agents:` section. A scenario saved from a
      monolith selection keeps the reference instead of copying the agents.
    - 2026-12-01 — addendum (T-0290): the column works on four parts; the
      Agents Model dropdown lists `models/agents/` only; save writes no
      second variant scenario.
- Affects:
    - `ofact/twin/agent_control_v2/config/scenario_config.py` — `ScenarioConfig`,
      `ScenarioFrame`, `AgentModel`; new reference resolution
    - `ofact/twin/agent_control_v2/config/default_scenario.py` — derivation and
      variant helpers write the agent model separately
    - `ofact/twin/agent_control_v2/simulate.py` — resolution of two base models
    - `ofact_ui/modules/scenario_configurator/` — forms, derive, save targets
    - `ofact_ui/modules/analytics/callbacks/simulation.py` — `run_v2_simulation`
    - `projects/bicycle_world/scenarios/t_shirt/` — `t_shirt_v2.yaml` split,
      `main_v2.py`, `benchmark_v2.py`
    - `docs/architecture/12-glossary.md` — new terms Scenario, Agent Model
- Related:
    - ADR 0021 (v2 scenario YAML) — superseded in one point: the `agents`
      section becomes a reference; ADR 0021's own alternative note ("sections
      can later be shared with a YAML include if needed") is exactly this step
    - ADR 0026 (frontend twin workflow) — rules 2, 5 and 6 change their save
      and variant semantics
    - ADR 0023 (ResourceAgent resource pool) — the agent model file keeps that
      meaning unchanged

## Context

ADR 0021 describes a v2 scenario as one YAML file that embeds everything: the
scenario frame (`scenario`), the runtime, the profile, the system, release,
order- and resource-agent defaults, the engine — and the full agent model
(`agents:` with the order pool agent and every ResourceAgent, including
per-agent `config` overrides). The file lives in `models/agents/<name>_v2.yaml`,
next to the v1 Excel agent model. Three consumers hard-code this shape and
place: `main_v2.py` and `benchmark_v2.py` (project starter), the scenario
configurator (`save_scenario` derives the target from the StateModel path:
`siblings of state/ → agents/<name>_v2.yaml`) and the analytics runner
(`run_v2_simulation` composes `models/agents/<agents_file>`).

This coupling has grown expensive in practice (E-018 M4): a scenario variant
is a copy of the whole file (ADR 0026 rule 6), an agent model change must be
repeated into every variant, and "what makes this scenario a scenario" is
buried between agent lists. The StateModel is already a reference today
(`scenario.state_model`, relative path) — the agent model is the only base
model that is embedded rather than referenced.

## Decision

### 1. Two base models, referenced; one scenario parameter file

A scenario **references** both of its base models and owns only its own
parameters:

| Concept | File | Content |
|---|---|---|
| Static State Model | `models/state/<name>.xlsx` | resources, processes, orders (unchanged) |
| Agent Model | `models/agents/<name>_agents_v2.yaml` | `order_pool` + `resource_agents` (the former embedded `agents:` section, 1:1 schema) |
| Scenario | `models/scenarios/<name>.yaml` | scenario frame, runtime, profile, system, release, order/resource agent defaults, engine — plus the two base model references |

```yaml
# models/scenarios/t_shirt_baseline.yaml
version: 2
scenario:
  name: t_shirt_baseline
  state_model: ../state/t_shirt_factory.xlsx      # base model 1 (as today)
  agent_model: ../agents/t_shirt_agents_v2.yaml    # base model 2 (new)
  start: 2025-07-04T07:00:00
  end: {time_limit: 10h}
  tick: 1s
release: {...}
# ... runtime, profile, system, order_agent, resource_agent, engine as today
```

```yaml
# models/agents/t_shirt_agents_v2.yaml — shared by many scenarios
order_pool: {name: order_pool_agent}
resource_agents:
  - {name: screen_printer_agent, resources: [screen_printer_ws]}
  # ...
```

### 2. Loader semantics (backwards compatible)

`ScenarioConfig.from_dict` accepts **both** forms:

- `version: 2` (or an `agent_model:` key in `scenario`): the agent model is
  loaded from the referenced file, resolved relative to the scenario YAML
  (same rule as `state_model`). The reference may also name a version-1
  monolith (an old `models/agents/*_v2.yaml` file, §4); `read_agent_model`
  then reads the monolith's inline `agents:` section.
- `version: 1` with an inline `agents:` section: behaviour exactly as ADR 0021
  — existing files keep running, untouched.

A scenario may still override single agent entries on top of the reference
(thin overlay, same merge rule as `profile` overrides today): the referenced
agent model is the default; an inline `agents:` section in a version-2 file
**replaces** it entirely (explicit, no silent partial merge). Validation rule
ADR 0021 §5.3 (exactly one order pool, unique names) moves to the new
`AgentModel.from_file` and stays active for both forms.

### 3. Variant semantics (ADR 0026 rule 6 becomes cheap)

Duplicating a resource or changing CONWIP creates only a **new scenario file**
that references the same agent model and (if the StateModel changed) a new
state file. The agent model is edited once, in its own file, for all
scenarios. The "duplicate resource" flow (T-0137–T-0139) writes: the new
StateModel, an agent model only when the pool structure changed, and the
scenario YAML.

### 4. UI

The scenario configurator keeps its section tabs exactly as today (scenario,
runtime, profile, system, release, order_agent, resource_agent, engine) and
drops the inline `agents` tab in favour of two field rows in the scenario tab:
`state_model` (as today) and `agent_model` (new). The agent model becomes
editable in a small dedicated form (same table UI, its own file, loadable via
the existing upload) — one file, editable, shared. The save flow writes two
files (agent model if dirty, scenario always) and messages both paths.
`run_v2_simulation` gains an `agents_file` that may point at
`models/scenarios/<name>.yaml` directly; the old `models/agents/*_v2.yaml`
param keeps working (they are now agent models OR version-1 monoliths).

## Consequences

- Positive: variants are thin (frame + parameters + two references); agent
  model changes exist once; `models/scenarios/` makes scenarios first-class,
  reviewable and comparable; the UI tabs map 1:1 to the file split.
- Positive: ADR 0021's escape hatch ("shared later via include") is used
  without breaking existing version-1 files.
- Negative: two files to keep in sync per scenario (references must resolve);
  resolve() must report a missing agent model file as clearly as a missing
  StateModel today.
- Negative: migration of `projects/bicycle_world/scenarios/t_shirt` (one file
  and two starter scripts) and of any user-written monoliths — mitigated by
  the version-1 fallback.
- Follow-up: glossary entries **Scenario**, **Agent Model**, **Base Model**
  (12-glossary.md — neither exists today); ADR 0021 revision note; ADR 0026
  rules 2/5/6 revision note; arc42 05/06 if accepted.

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep ADR 0021 monolith, copy per variant (status quo) | the duplication cost E-018 M4 already pays; agent model changes fan out manually |
| YAML include tags (single file, shared sections) | non-standard `!include` needs a custom loader everywhere (starter, UI, tests); harder to edit than two plain files |
| Agent model stays inline, only move scenario files to `models/scenarios/` | keeps the duplication problem; the location change alone misses the point |
| Database / project-internal registry instead of files | loses reviewability and versioning, the core ADR 0021 value |

## Addendum (2026-12-01, T-0290): a scenario column works on four parts

User, 2026-12-01: a scenario consists of a State Model reference, an Agent Model reference
(each either the base model or a new model created from the column's changes), the
simulation configuration and — additionally, T-0291 — the Availability Plan reference.
For the Scenario Analytics column this means:

- The Agents Model dropdown lists the agent models of `models/agents/` only; scenarios
  are opened in the slot header (ADR 0052). Opening a scenario selects the agent model it
  references and fills the agent panel from the scenario file. Choosing another agent
  model replaces only the agents of the panel.
- "Save scenario" writes, per §3: a new State Model `models/state/<base>_<scenario>.xlsx`
  only for a changed column model, a new agent model only when the agents differ (Agents
  table or a duplicated resource joining an agent pool), and the one scenario file
  `models/scenarios/<scenario>.yaml`. It no longer writes a second variant scenario and
  never takes the agent model reference from another scenario. A name that already ends
  with `_<scenario>` is kept (an opened scenario saved again).
- The §4 search order (`models/scenarios/` first, then `models/agents/`) stays for
  callers outside the column (e.g. the variant check).
