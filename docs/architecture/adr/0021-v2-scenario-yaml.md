# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0021. Describe a v2 simulation scenario in one YAML file

- Status: accepted
- Date: 2026-11-01
- Revisions:
    - 2026-11-01 (T-0110) — the project starter needs no change: `main_v2.py`
      loads its StateModel (order generation settings) and calls the generic
      `ScenarioSimulation`; `ofact/twin/agent_control_v2/utils/order_agent_factory.py`
      gets an optional `OrderAgentConfig` (scenario defaults for the created
      OrderAgents). Status unchanged.
- Affects:
    - `ofact/twin/agent_control_v2/config/scenario_config.py` (new, T-0110) —
      `ScenarioConfig` and its sections, `from_dict` / `from_yaml`, validation
    - `ofact/twin/agent_control_v2/simulate.py` (T-0110) — v2 starter builds the
      agents, the change handler, the simulation execution and the clock from a
      `ScenarioConfig`
    - `ofact/twin/agent_control_v2/utils/order_agent_factory.py` (T-0110) —
      OrderAgents get the scenario's `order_agent` config
    - `projects/bicycle_world/scenarios/t_shirt/models/agents/t_shirt_v2.yaml`
      (new, T-0110) — the t_shirt scenario
- Related:
    - ADR 0010 (release config: frozen dataclasses + `from_dict`, unknown keys
      rejected) — the pattern reused here; the `release` section *is* a
      `ReleaseConfig` dict
    - ADR 0012 (v2 SimulationStarter) — the starter now reads this file
    - ADR 0019 (in-process runtime, configurable tick) — `runtime` section
    - ADR 0020 (Simulation Execution v2, `ExecutionPolicy`) — `engine` section
    - `models/agents/t_shirt_factory_agents.yaml` + `_yaml_proposal.md` — 1:1
      mirror of the v1 Excel, input for this schema, not the target
    - Epic E-016, user decision 2026-10-31 ("am Ende soll eine konkrete Config
      — mit anderen Dingen als in v1 — als YAML spezifizierbar sein")

## Context

A v2 simulation is configured in four places today: the v1 Excel agent model
(`t_shirt_factory_agents.xlsx`, read by v1 `Agents` / `ThreePhasedAgents`), a
`ReleaseConfig` dict hard-coded in `main_v2.py`, the code defaults of
`OrderAgentConfig` / `ResourceAgentConfig` (`fast_profile()`), and the engine
defaults of `ExecutionPolicy`. The v1 Excel describes things v2 no longer has:
agent classes per resource type (WorkStationAgent, WarehouseAgent,
TransportAgent), address books, process lists per agent, preferences with an
accepted time horizon, `to_be_defined(...)` sentinels for wiring and XMPP
passwords per agent. In v2 the capabilities of a ResourceAgent are derived from
the StateModel (resource models, E-015 T-0101), agents find each other through
the Directory Facilitator, and the starter wires StateModel, change handler and
clock. The v2 starter still needs the v1 import path to build its agents.

## Decision

### 1. One YAML file per scenario, one `ScenarioConfig` in Python

A scenario is one YAML file. It is read into a frozen dataclass tree
`ScenarioConfig` (`config/scenario_config.py`) with `from_dict` / `from_yaml`,
following ADR 0010: each top-level key is a section, missing sections take their
defaults, unknown keys are an error. The existing config dataclasses are reused
unchanged as sections (`ReleaseConfig`, `AgentSystemConfig`,
`OrderAgentConfig`, `ResourceAgentConfig`, `ExecutionPolicy`); the scenario
adds only what is new: the scenario frame, the runtime and the agent list.

### 2. Sections

| Section | Content | Python type |
|---|---|---|
| `version` | schema version, must be `1` | `int` |
| `scenario` | name, StateModel file (relative to the YAML), simulation start, end (time limit or all orders finished), tick resolution | `ScenarioFrame` (new) |
| `runtime` | time provider `in_process` / `rest`, message transport `in_process` / `xmpp` (ADR 0019) | `RuntimeConfig` (new) |
| `profile` | base defaults `fast` / `market`; the agent sections below override single fields | `str` → `fast_profile()` / `market_profile()` |
| `system` | OA mode, pool size | `AgentSystemConfig` |
| `release` | the OPA release config (ADR 0010, unchanged schema) | `ReleaseConfig` |
| `order_agent` | defaults of every OrderAgent | `OrderAgentConfig` |
| `resource_agent` | defaults of every ResourceAgent | `ResourceAgentConfig` |
| `engine` | start mode, max pull forward, max delay, failure policy, failure policy per resource | `ExecutionPolicy` |
| `agents` | the order pool agent and the ResourceAgents with their resources and optional config overrides | `AgentModel` (new) |

OrderAgents are not listed: they are created per order by the OPA
(`oa_mode: per_order`) or as a pool (`oa_mode: pool`, `oa_pool_size`).

### 3. Resources are referenced by their static model name

A ResourceAgent lists the resources it is responsible for by their StateModel
name in the `static_model` namespace (e.g. `screen_printer_ws`), matched
against the `external_identifications["static_model"]` of the StateModel
resources (one index built at load time). Internal identifications
are generated on every StateModel load and are therefore not stable. Processes
are not listed: the capabilities are derived from the resource models. An
optional `processes` list restricts them (by static model name).

### 4. Value formats

- Durations: a number = seconds, or a string `<number><unit>` with unit `ms`,
  `s`, `min`, `h` (e.g. `30min`, `1.5h`). Same format for the tick resolution.
- Calendar times: ISO 8601 (`2025-07-04T07:00:00`).
- Enums: their value in lower case (`per_order`, `pull_forward`, `advance`).
- Paths: relative to the YAML file.

### 5. Validation (all errors at load time, with the YAML path in the message)

1. `version` is `1`; unknown keys are rejected in every section.
2. Value types and enum values match; durations are >= 0; the section's own
   rules apply (e.g. `retry_budget >= 0`, main resource / main part always
   `pre_planned`, ADR 0010 release rules).
3. Exactly one order pool agent; agent names are unique and valid JID local
   parts.
4. When the StateModel is loaded (starter): every referenced resource exists;
   a resource belongs to at most one ResourceAgent; every `processes` entry
   exists and can be performed by one of the agent's resources; every
   resource named in `engine.failure_policy_overrides` exists.
5. Warning (not an error): a value added process of the StateModel that no
   ResourceAgent can perform — orders needing it will fail with a reason.
6. The file holds no credentials. XMPP / REST access data come from the
   project settings or the environment (only needed for `runtime: xmpp/rest`).

Rules 1–3 run in `ScenarioConfig.from_dict` (no StateModel needed, unit-testable);
rule 4–5 run in `ScenarioConfig.resolve(state_model)`, which returns the
resolved agent model used by the starter.

### 6. Minimal t_shirt example

```yaml
version: 1

scenario:
  name: t_shirt
  state_model: ../state/t_shirt_factory.xlsx
  start: 2025-07-04T07:00:00
  end: {time_limit: 10h}            # or: {all_orders_finished: true}
  tick: 1s

runtime:
  time_provider: in_process
  transport: in_process

profile: fast

release:
  trigger: {mode: periodic, interval: 1.0}
  criterion: {type: CONWIP, target_con_wip: 4, wip_measure: RELEASED_ORDERS_IN_PROGRESS}
  priority: {strategy: urgency, descending: true}
  execution: {max_simultaneously_released: 1}
  init: {seed_orders: true, reconstruct_wip: true}

order_agent:
  retry_budget: 2
  retry_shift: 1min

engine:
  max_delay: 30min
  failure_policy: advance

agents:
  order_pool:
    name: order_pool_agent
  resource_agents:
    - name: screen_printer_agent
      resources: [screen_printer_ws]
    - name: dtg_printer_agent
      resources: [dtg_printer_ws]
    - name: warehouse_agent
      resources: [main_warehouse_w]
    - name: main_part_agv_agent
      resources: [main_part_agv0_nsr, main_part_agv1_nsr, main_part_agv2_nsr,
                  main_part_agv3_nsr, main_part_agv4_nsr, main_part_agv5_nsr]
    - name: individual_part_agv_agent
      resources: [individual_part_agv0_nsr, individual_part_agv1_nsr,
                  individual_part_agv2_nsr, individual_part_agv3_nsr,
                  individual_part_agv4_nsr, individual_part_agv5_nsr]
      config:                        # overrides resource_agent for this agent
        reservation_hold_time: 2min
```

### 7. Differences to the v1 Excel agent model

| v1 Excel | v2 YAML | Why |
|---|---|---|
| agent class per resource type (WorkStation-, Warehouse-, TransportAgent) | one `ResourceAgent` | behaviour follows from the derived capabilities (transport chain, Block 1) |
| process lists per agent (`transport_processes`, `loading_processes`) | none (optional filter) | derived from the resource models |
| address book per agent | none | Directory Facilitator (in-process or REST) |
| `to_be_defined(...)` sentinels for StateModel, change handler, providers | none | wired by the starter |
| `preferences` with `accepted_time_horizont` | `resource_agent` settings (time preference, commitment, reservation hold time) | v2 availability check (E-015 T-0101) |
| `amount` of OrderAgents | `system.oa_mode` + release criterion | OPA creates OrderAgents (ADR 0012) |
| Coordinator- and InformationServiceAgent | none | not part of v2 |
| XMPP password / IP per agent | none in the file | credentials do not belong in scenario files |
| release, agent and engine settings in code | `release`, `order_agent`, `resource_agent`, `engine` | one place per scenario |

## Consequences

- A scenario is reviewable and versionable as one text file; a variant (WIP,
  retry budget, failure policy) is a copy with a few changed lines.
- The v2 starter path has no import from `ofact.twin.agent_control` (v1).
- New config fields of the existing dataclasses are available in YAML without
  loader changes (generic `from_dict` over dataclass fields, as in ADR 0010);
  `timedelta` and enum fields need the shared coercion of section 4.
- Resource names in the YAML must match the static model; renaming a resource
  in the static model breaks the scenario at load time with a clear error.
- The v1 Excel and the v1 YAML mirror stay for v1; they are not converted.

## Alternatives considered

- **Load the v1 Excel in the v2 starter (mapping layer).** Keeps one agent
  model for v1 and v2, but carries all v1 concepts that v2 does not have and
  keeps the v1 import path. Rejected.
- **Normalise the v1 YAML mirror (`_yaml_proposal.md`).** Same content as the
  Excel in another format. Rejected for the same reason.
- **Reference resources by internal identification.** Not stable across
  StateModel loads. Rejected.
- **One file per section (release.yaml, agents.yaml, …).** More files to keep
  consistent per scenario variant; sections can still be shared later with a
  YAML include if needed. Rejected for the MVP.

## Revision 2026-11-07 (ADR 0035)

The `agents:` section is now a **referenced base model** instead of embedded
content: a version-2 scenario sets `scenario.agent_model` to a relative path
(loaded exactly like `state_model`). The alternative note above ("sections
can still be shared later with a YAML include") is realised by ADR 0035 —
without a custom include loader, as two plain files. Inline `agents:` sections
keep working unchanged (version-1 monolith fallback); an inline section next
to a reference replaces it entirely. See
[0035-decouple-agent-model-from-scenario.md](0035-decouple-agent-model-from-scenario.md).
