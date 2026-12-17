<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Change handler

The change handler is the **one interface between the agents and the execution**, whether that is the simulation
execution or the real world. The agents never talk to the execution directly: they submit their planned
ProcessExecutions to the change handler and get the execution's feedback from it. Figure 1 shows this position between agents, StateModel and execution.

```mermaid
flowchart LR
    RA["Resource Agent"]
    CH["Change handler v2"]
    SM["StateModel"]
    ENV["Simulation execution v2<br/><small>or the real world</small>"]
    RA -- "planned ProcessExecution" --> CH
    CH -- "validate, store" --> SM
    CH -- "admit" --> ENV
    ENV -- "started / finished / failed" --> CH
    CH -- "executed ProcessExecution" --> SM
    CH -- "feedback to the planning agent" --> RA
```

<p class="ofact-caption">Figure 1: The change handler between agents, StateModel and execution.</p>

## What it does

Table 1 lists its tasks and how it does them.

| Task | How |
|---|---|
| Take a plan | `submit(planned_process_execution, receiver)`: the planned ProcessExecution is checked, stored in the StateModel and handed to the execution in the same call |
| Withdraw a plan | `cancel(planned_process_execution)` |
| Write back what happened | the executed ProcessExecution is stored in the StateModel |
| Report to the agents | start, finish, failure, resource failure and repair, and a deadlock report go by direct call to the agent that submitted the plan |
| Tell the time | `get_current_time()` reads the current time; it does not set the time (see below) |

<p class="ofact-caption">Table 1: Tasks of the change handler.</p>

**Example** ([Agent Control v2](agent_control_v2/index.md), Order 747 of the t_shirt scenario). When the screen printer's
Resource Agent has planned *produce black t shirt* of Order 747 for
`[124, 364)`, it submits the planned ProcessExecution. The change handler stores it and admits it to the simulation
execution. At tick 124 the execution starts it and the change handler reports *started* to the screen printer's
Resource Agent; at tick 364 it stores the executed ProcessExecution and reports *finished*.

## One interface, one change handler per execution side

All change handlers share the base class `ChangeHandler` (`ofact/twin/change_handler/change_handler.py`). For each
execution side there is one implementation (Table 2):

| Class | Execution side |
|---|---|
| `ChangeHandlerSimulationV2` (`change_handler_v2.py`) | simulation execution v2, used by Agent Control v2 |
| `ChangeHandlerSimulation` | simulation of the first agent control |
| `ChangeHandlerPhysicalWorld` | the real world |

<p class="ofact-caption">Table 2: Change handler implementations per execution side.</p>

## Time

In the simulation the change handler does not drive the time. The `SimulationClock` is the only time master
(ADR 0019); the change handler reads the current time from it, and the simulation execution registers with the clock
as a source of events.

??? vision "Vision: the real world behind the same interface"
    Agent Control v2 runs only with `ChangeHandlerSimulationV2` today. Behind the same interface the real world
    should report real ProcessExecutions back, so that the same agents plan for the shop floor.

## Tasks of the first change handler

The base class `ChangeHandler` and the change handler of the first agent control (`ChangeHandlerSimulation`) cover
two use cases:

1. Model consistency check (later maybe also the ensurance)
2. Synchronicity ensurance between control and simulation (note: only relevant for the simulation case)
