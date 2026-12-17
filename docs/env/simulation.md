<!-- This file was developed with AI assistance. -->
# Simulation (version 2)

The simulated environment executes the planned Process Executions of the agent control
in simulated time. It answers one question for every planned Process Execution: when can
it start, and when does it end? Figure 1 shows what goes in and what comes out.

```mermaid
flowchart LR
    A["planned Process Executions<br/>(from the Resource Agents)"] --> B["Simulation Execution<br/>start rules per Resource"]
    B --> C["executed Process Executions<br/>(actual times, Event Log)"]
    D["Availability Plans<br/>working times, failures"] --> B
    E["Simulation Clock<br/>(time master)"] --> B
```

<p class="ofact-caption">Figure 1: Planned ProcessExecutions in, executed ProcessExecutions out.</p>

**Time.** A Simulation Clock is the time master of a run. It advances when
every agent waits and jumps to the next event. The run ends at the time limit of the
Scenario, when all released Orders are finished, or — with both set — whichever comes
first.

**Start of a Process Execution.** A planned Process Execution starts when it is next for
all its entities and all its resources are free. Working times of the
resources (their Availability Plans, e.g. from an Availability Plan of the Scenario) are
kept: a Process Execution starts inside the working time; shortly before
its end it starts only if the larger part of its duration still fits (configurable:
`majority`, `fits`, `any`). A started Process Execution may run at most a few minutes
(`max_overtime`, default 5 min) into a blocked time and then pauses until the working
time begins again.

**Resource failures.** With failures switched on, a Resource ages while it executes and
fails now and then (time to failure, repair time); a running Process Execution pauses
for the repair.

**Result.** Every executed Process Execution carries its actual start and end; the run
can be exported as Event Log and compared with other Scenarios in the Scenario
Analytics.
