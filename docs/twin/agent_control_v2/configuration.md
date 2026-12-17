<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Configuration

A run is described by one **scenario file** (YAML). It names the factory, the time frame, how Orders are released, how
the agents behave and how the simulation executes. Loaded with `ScenarioConfig.from_file(...)`
(`ofact/twin/agent_control_v2/config/scenario_config.py`).

Figure 1 shows the sections of a scenario file.

```mermaid
flowchart LR
    Y["scenario.yaml"]
    Y --> SC["scenario<br/><small>factory, start, end, tick</small>"]
    Y --> RL["release<br/><small>Order Pool Agent</small>"]
    Y --> PR["profile<br/><small>preset for all agents</small>"]
    Y --> OA["order_agent<br/><small>overrides</small>"]
    Y --> RA["resource_agent<br/><small>overrides</small>"]
    Y --> EN["engine<br/><small>simulation execution</small>"]
    Y --> AG["agents<br/><small>which agents exist</small>"]
```

<p class="ofact-caption">Figure 1: Sections of a scenario file.</p>

## A complete example

The t_shirt scenario (`projects/t_shirt/models/agents/t_shirt_v2.yaml`), shortened:

```yaml
version: 1

scenario:
  name: t_shirt
  state_model: ../state/t_shirt_factory.xlsx    # relative to this file
  start: 2025-07-04T07:00:00
  end: {all_orders_finished: true}             # or {time_limit: 10h}
  tick: 1s

profile: fast                                  # preset for all agents

release:
  trigger: {mode: event}                       # woken by events, no polling
  criterion: {type: CONWIP, target_con_wip: 4, wip_measure: ACTIVE_ORDER_AGENTS}
  priority: {strategy: urgency, descending: true}
  execution: {max_simultaneously_released: 1}

order_agent:
  retry_budget: 2                              # tries per VAP before it fails
  retry_shift: 1min                            # how much later a retry asks

engine:
  start_mode: pull_forward                     # start as soon as possible
  failure_policy: advance

agents:
  order_pool:
    name: order_pool_agent
  resource_agents:
    - name: dtg_printer_agent
      resources: [dtg_printer_ws]
    - name: main_part_agv0_agent
      resources: [main_part_agv0_nsr]          # one agent per AGV; an agent may
                                               # also hold several resources
```

## The sections

Table 1 explains what each section controls.

| Section | What it controls | Most used keys |
|---|---|---|
| `scenario` | the frame of the run | `state_model`, `start`, `end`, `tick`, `agent_model` |
| `release` | when and how many Orders go into the factory | `trigger.mode`, `criterion.type`, `priority.strategy` |
| `profile` | a preset for all agent settings | `fast` (default) or `market` |
| `order_agent` | overrides for the Order Agents | `parallelism`, `retry_budget`, `request_timing` |
| `resource_agent` | overrides for the Resource Agents | `allocation_mode`, `proposals_per_request` |
| `engine` | how the simulation executes the plan | `start_mode`, `failure_policy`, `max_delay`, `failures`, `route_planning` |
| `agents` | which agents exist and which resources each one holds | `resource_agents[].resources` |

<p class="ofact-caption">Table 1: The sections of a scenario file.</p>

The agent list can also live in a separate file (`scenario.agent_model`), so several scenarios share it.

## Order release

The Order Pool Agent decides in three steps: *when* to look (trigger), *how many* may go in (criterion), *which* first
(priority). Table 2 lists the keys of these steps.

| Key | Values | Meaning |
|---|---|---|
| `trigger.mode` | `event`, `periodic` | look on events (completion, new Order) or every `interval` |
| `criterion.type` | `IMMEDIATE`, `PLANNED_START_DATE`, `CONWIP` | release at once, at the planned start, or while the WIP is below `target_con_wip` |
| `criterion.wip_measure` | `ACTIVE_ORDER_AGENTS`, `RELEASED_ORDERS_IN_PROGRESS`, `OPEN_OPERATIONS` | what counts as WIP |
| `priority.strategy` | e.g. `urgency` | the order in which waiting Orders are released |

<p class="ofact-caption">Table 2: Release keys of the Order Pool Agent.</p>

Example: "at most 4 Orders in the factory, urgent ones first" is the t_shirt release above.

## Agent behaviour: the two profiles

`profile` sets all agent settings at once. Everything you write in `order_agent` or `resource_agent` overrides the
preset. Table 3 compares the two profiles.

| Setting | `fast` (default) | `market` |
|---|---|---|
| Order Agents | one per Order | a pool of competing Order Agents |
| Answer to a request | accept or refuse (`confirmation`) | offer, then award or reject (`proposal`) |
| Commitment | fixed reservation | estimate |
| Offers per request | 1 | 3 |
| Decisions | rules | ML (prepared) |

<p class="ofact-caption">Table 3: The profiles fast and market.</p>

`fast` is what the projects use today.

??? vision "Vision: the market profile"
    `market` is not usable yet: it sets the feasibility check to `ml`, and the Order Agent raises
    `NotImplementedError` for it (read from the code, not run). These settings can be set and are validated, but the
    agent code does not act on them yet (code search 2026-12-17, Table 4):

    | Setting | Values | State |
    |---|---|---|
    | `negotiation.response_mode` | `none`, `confirmation`, `proposal` | not read; agents always accept or refuse |
    | `*_strategy` | `rule`, `preference`, `ml` | only `rule` |
    | `plan_depth` | `processes_only`, `full_network_plan`, `adopt_plan` | only `processes_only` |
    | `kit_policy` | `all_or_nothing`, `partial` | `partial` not read |
    | `shift_window_on_late_supply`, `try_alternative_on_no_supplier`, `recommit_on_deviation` | `true` / `false` | not read |
    | `oa_mode: pool` | competing Order Agents | wired, not run in a project |
    | `commitment: estimate` | estimate instead of fixed | only the availability check reacts |

    <p class="ofact-caption">Table 4: Settings that are validated but not acted on yet.</p>

    Where each one belongs: [Order Agent](agents/order_agent.md), [Resource Agent](agents/resource_agent.md),
    [Order Pool Agent](agents/order_pool_agent.md).

## Settings you will touch most

Table 5 lists the settings you will change most often.

| Key | Default | Effect |
|---|---|---|
| `order_agent.parallelism` | `1` | how many VAPs of one Order may be planned but not started at the same time; 1 keeps the main part at one station |
| `order_agent.retry_budget` | `1` | tries per VAP before it fails |
| `order_agent.retry_shift` | `1min` | how much later a retry asks |
| `order_agent.request_timing.depth_n` | `1` | how many VAPs ahead the Order Agent may ask |
| `order_agent.vap_selection_rule` | `id` | `least_utilized`: ask the least planned resource first |
| `resource_agent.allocation_mode` | standard parts `dispatched`, rest `pre-planned` | who picks the concrete part or resource: the agent when planning, or the execution at start |
| `engine.start_mode` | `pull_forward` | start a ProcessExecution as soon as its predecessors are done, or exactly as planned |
| `engine.max_delay` | — | after how much delay a ProcessExecution fails (`null`: never) |
| `engine.route_planning.enabled` | `false` | AGVs drive on a grid with blocking, see [Route Planning](../route_planning/index.md) |

<p class="ofact-caption">Table 5: Most used settings.</p>

All fields with their types: `config/agent_config.py`, `config/release_config.py`, `config/scenario_config.py`.

## Little or much planning

The same Order needs very different numbers of messages depending on how much the agents plan ahead. The package note
`ofact/twin/agent_control_v2/configurations.md` walks through one Order under three settings (Table 6):

| | Minimal communication | Default | Maximal planning |
|---|---|---|---|
| Answer to a request | none (binding) | accept / refuse | offer → award / reject |
| Request timing | next VAP after completion | one VAP ahead | all VAPs up front |
| Messages for the example | 6 | ≈ 15 | ≈ 60 |
| Where the risk lies | execution (waiting, failures) | balanced | planning effort |

<p class="ofact-caption">Table 6: Messages for the same Order under three settings.</p>

??? vision "Vision"
    Today only the default column runs end to end; minimal communication and maximal planning are design targets.
