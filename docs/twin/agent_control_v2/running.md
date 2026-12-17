<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Running a scenario

There are three ways in. All of them end in the same call: `ScenarioSimulation(config, state_model).run()`. Figure 1 shows the three ways.

```mermaid
flowchart LR
    PY["Python<br/><small>five lines</small>"]
    PS["Project script<br/><small>main_v2.py, variants</small>"]
    UI["UI<br/><small>scenario configurator</small>"]
    RUN["ScenarioSimulation.run()"]
    OUT["KPIs + StateModel with executed ProcessExecutions<br/>→ event log, analytics"]
    PY --> RUN
    PS --> RUN
    UI --> RUN
    RUN --> OUT
```

<p class="ofact-caption">Figure 1: Three ways in, one run.</p>

## From Python

The tutorial in `projects/tutorial/04_simulation/1_t_shirt_factory_simulation.py` is the shortest complete example:

```python
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.persistence import deserialize_state_model

config = ScenarioConfig.from_file("projects/tutorial/models/scenarios/t_shirt_tutorial.yaml")
state_model = deserialize_state_model(
    source_file_path=config.state_model_path(), deserialization_required=True
)
run = ScenarioSimulation(config, state_model).run()
print(run.kpis())
```

What happens inside `run()` (Figure 2):

```mermaid
sequenceDiagram
    participant You
    participant SIM as ScenarioSimulation
    participant AG as Agents
    participant ENG as Simulation execution
    You->>SIM: run()
    SIM->>SIM: build: clock, directory, change handler
    SIM->>AG: create Resource Agents and the Order Pool Agent
    loop every tick until the end condition
        AG->>ENG: planned ProcessExecutions
        ENG-->>AG: started / finished / failed
    end
    SIM-->>You: ScenarioRun (KPIs, warnings, agents)
```

<p class="ofact-caption">Figure 2: What happens inside run().</p>

## Changing the scenario in code

The config objects are frozen dataclasses; change them with `dataclasses.replace`. This is how the project scripts set
the WIP or the run length without editing the YAML:

```python
import dataclasses
from datetime import timedelta

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioEnd

criterion = dataclasses.replace(config.release.criterion, target_con_wip=10)
config = dataclasses.replace(
    config,
    release=dataclasses.replace(config.release, criterion=criterion),
    scenario=dataclasses.replace(
        config.scenario, end=ScenarioEnd(time_limit=timedelta(hours=10))
    ),
)
```

## From a project script

Table 1 lists the project scripts that start a scenario.

| Script | What it does |
|---|---|
| `projects/t_shirt/main_v2.py` | t_shirt factory, WIP and run length as variables, stores the result StateModel |
| `projects/t_shirt/demo_event_log.py` | named demo runs, one event log each |
| `projects/bicycle_world/scenarios/current/main_v2.py` | bicycle factory, optional route planning |
| `projects/bicycle_world/scenarios/current/transport_time_variants.py` | named parameter sets (transport times, routing, WIP), one event log each |

<p class="ofact-caption">Table 1: Project scripts that run a scenario.</p>

Example: all bicycle parameter sets, one event log per set:

```bash
python -m projects.bicycle_world.scenarios.current.transport_time_variants --list
python -m projects.bicycle_world.scenarios.current.transport_time_variants --set baseline routed
```

## From the UI

In the dashboard (`python ofact_ui/app.py`) the **scenario configurator** builds the scenario file from forms, including
the simulation execution settings such as route planning. The run itself is started from the scenario analytics page,
which then shows the results.

## What comes out

Table 2 lists what a run produces and where it is stored.

| Output | Where | Content |
|---|---|---|
| KPIs | `run.kpis()` | `orders_finished`, `orders_deferred`, `mean_lead_time_s`, `max_lead_time_s`, `order_agents`, `main_parts`, `wall_clock_s` |
| Warnings | `run.warnings` | Orders that are still open at the end, with their open step; route planning notes |
| StateModel | the `state_model` you passed in | now holds the executed ProcessExecutions |
| Event log | `write_event_log(state_model, target_dir)` | `executions.xlsx`, `orders.xlsx` (object-centric) |

<p class="ofact-caption">Table 2: Outputs of a run.</p>

The event log writer lives in `ofact/twin/repository_services/serialization/event_log.py`.

??? vision "Vision: a benchmark target"
    v2 is measured against the first agent control, but there is no target value yet for run time or KPIs.

## When a run does not finish all Orders

1. Look at `run.warnings`: each open Order names the step it is waiting for.
2. Check the end condition: with `end: {time_limit: ...}` the run may simply be too short.
3. Check the release: a low `target_con_wip` lets few Orders in at a time.
4. With route planning on, read the route planning notes in the warnings (see
   [Route Planning](../route_planning/configuration.md)).
