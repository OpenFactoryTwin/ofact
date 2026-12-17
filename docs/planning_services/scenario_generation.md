<!-- This file was developed with AI assistance. -->
# Scenario Generation

A **Scenario** is one variant of the production and/or logistics system to simulate. It is a YAML file in `models/scenarios/`
that references its two Base Models — the Static State Model and the Agent Model — and adds the
simulation parameters. The scenario generation creates new Scenarios from an existing one by changing
one of these three parts. Figure 1 shows how Scenarios are derived from a base Scenario.

```mermaid
flowchart LR
    B["Base Scenario"] --> C{"change"}
    C -->|"State Model adaption<br/>(Resources, Processes)"| SM["Static State Model'"]
    C -->|"Agent Model"| AM["Agent Model'"]
    C -->|"simulation parameters"| P["parameters'"]
    SM & AM & P --> N["new Scenario"]
    N --> S["Simulation"] --> E["Scenario Analytics<br/>KPIs, comparison"]
```

<p class="ofact-caption">Figure 1: Deriving Scenarios from a base Scenario.</p>

## What can change

Table 1 lists what can change, with examples from the T-Shirt Factory.

| Part | Changes | Example (T-Shirt Factory) |
|---|---|---|
| **Static State Model** | add a Resource (copied from a template Resource, incl. its storages and Processes), add an alternative Resource for a Process, move or remove a Resource, set or remove a failure model (time to failure, repair time) | the Direct to Garment Printer as alternative for basic printing (`t_shirt_flexibility`) |
| **Agent Model** | Agent Template and Agent Variant per agent, parameters of the Order Pool Agent, Order Agents and Resource Agents; a new Resource is added to its Resource Agent automatically | a different release criterion |
| **Simulation parameters** | start, end (time limit, all Orders finished or whichever first), number of Orders, Availability Plan (working times), resource failures on / off, seed | `*_screen_printer_failures` with failing Screen Printer |

<p class="ofact-caption">Table 1: Parts of a Scenario that can change.</p>

A changed State Model or Agent Model is saved as a new Base Model only when it changed; the Scenario
then references it. So Scenarios that differ only in their parameters share their Base Models.

## How Scenarios are generated

- **Manually in the OFacT UI** — in the Scenario Analytics a Scenario is copied and changed
  (model changes, agents, parameters), simulated and compared side by side with others.
- **With Factotum** — the assistant proposes State Model adaptions (e.g. *add a second DTG
  printer*); the proposal is shown, refined and applied only after confirmation. The UI and
  Factotum use the same proposals.
- **By optimization** — an algorithm generates and evaluates many Scenarios
  (see [Scenario Optimization](scenario_optimization.md)).

## In the code

Table 2 lists the modules.

| Module | Content |
|---|---|
| `ofact/planning_services/scenario_generation/state_model_adaption.py` | the State Model adaptions (add, duplicate, move, remove Resources; alternative Resources; failure models) |
| `ofact/planning_services/scenario_generation/adaption_proposals.py` | the adaptions as proposals (`new_resource`, `alternative_resource`): validate, apply, update the Agent Model |
| `ofact/planning_services/scenario_generation/agents_model_adaption_yaml.py` | the Agent Model update for added or removed Resources |
| `ofact/twin/agent_control_v2/config/scenario_config.py` | the Scenario file (`ScenarioConfig.from_file`) |

<p class="ofact-caption">Table 2: Modules of the scenario generation.</p>
