# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0019. Run v2 simulations in-process with one SimulationClock as the only time master

- Status: accepted
- Date: 2026-10-31
- Affects:
    - `ofact/twin/agent_control_v2/utils/simulation_clock.py` (new, T-0091) —
      `SimulationClock`
    - `ofact/twin/agent_control_v2/utils/time_provider.py` (T-0091) —
      `InProcessTimeProvider`, configurable tick resolution
    - `ofact/twin/agent_control_v2/agents/basic.py` (T-0092) — offline start,
      wake-on-message
    - `ofact/twin/agent_control_v2/utils/contact_provider.py` (T-0092) —
      `InProcessContactProvider`
    - `ofact/twin/agent_control_v2/settings.py` (T-0091/T-0092) — provider kinds
      `in-process`
- Related:
    - v2 arc42 ch. 09 ADR-03 (DF as REST service), ADR-04 (central time service,
      "tick = second"), ADR-05 (blocking wait requests) — ADR-04 is amended here
    - ADR 0012 (v2 SimulationStarter) — the starter selects the runtime
    - ADR 0020 (Simulation Execution v2, planned, E-014) — the engine is an
      external event source of the clock
    - Epic E-013, user decisions 2026-10-31 (single in-process time master,
      exchangeable transport, configurable tick resolution)

## Context

A v2 simulation today has two competing time masters: the v1
`ChangeHandlerSimulation` round barrier (every agent reports `go_on` per round,
response dicts are deep-copied per round) and the v2 `RESTTickProvider`, which
sends one HTTP request per agent and tick to an external tick service. All agent
messages are meant to travel through an XMPP server, and discovery needs the
REST Directory Facilitator (DF). For simulation this costs wall-clock time on
every tick and message, needs three external processes and makes tests slow and
non-deterministic. The tick is hard-wired to one second.

SPADE 4.0.3 already routes a message directly to the recipient's
`Agent.dispatch` when the recipient is registered in the same process
(`spade.container.Container.send`); every agent registers itself in that
container at construction. Only the XMPP connection in `Agent._async_start`
still requires a server.

## Decision

We will run v2 simulations in one process, with a `SimulationClock` as the
only time master, local message delivery through the SPADE container, a local
DF, and a configurable tick resolution. The REST tick service and the REST DF
stay available as alternative providers for distributed runs.

### 1. SimulationClock (single time master)

- Integer ticks. One `SimulationClock` instance per simulation run, owned by
  the starter and injected into every agent's `InProcessTimeProvider`.
- Each agent is one clock client. The existing per-agent aggregation stays:
  `TimeProvider.await_tick` collects one `TickRequest` per behaviour and sends
  one combined request once all behaviours wait. `InProcessTimeProvider`
  implements `wait_for_tick_or_trigger` by a **direct call** to the clock (no
  HTTP).
- The clock advances only when **all** registered clients wait (quiescence):
  1. pending immediate wake-ups exist → resume those clients at the current tick;
  2. otherwise `t_next = min(requested wake ticks, next event tick of every
     external event source)`; the clock lets each external source run up to
     `t_next`, sets `current_tick = t_next` and resumes all clients whose wake
     tick is `t_next` or that were woken by a source;
  3. no requested wake tick and no external event → simulation end; waiting
     clients receive tick `-1` (the existing FINAL convention).
- **External event sources** (the Simulation Execution engine, ADR 0020) plug in
  through a small protocol: `next_event_tick() -> int | None` and
  `run_until(tick) -> None`. Feedback produced while running (e.g. a finished
  process execution) reaches agents by direct call and wakes them through the
  clock.
- Clients are resumed in a deterministic order (sorted by agent name); same
  input → same run.
- Clients register when their time provider is created and deregister on agent
  stop (e.g. a decommissioned OrderAgent), so quiescence never waits for a
  stopped agent.

### 2. Waking

- `TickRequest.wake_targets_immediately` keeps its meaning.
- **Wake on message:** when a message is dispatched to an agent, that agent is
  woken in the current tick. Senders no longer have to name their recipients in
  `wake_targets_immediately` for a message to be processed.
- **Wake now:** a behaviour (or a direct callback such as engine feedback) can
  wake its own agent in the current tick through the time provider, instead of
  setting a context flag and waiting for the next tick.

### 3. Message delivery

- Between agents of one process, messages go through the SPADE container
  (`Container.send` → `Agent.dispatch`); the pydantic message models and the
  behaviour templates stay unchanged. No new transport abstraction is added.
- In in-process mode `DigitalTwinAgent` starts **without an XMPP connection**
  (override of the connection hook); stopping does not disconnect. A message to
  an agent outside the container is an error in this mode (fail fast), not a
  silent XMPP fallback.
- With the XMPP runtime nothing changes: agents connect as today.

### 4. Calls of an agent to itself

An agent never sends a message to itself. Behaviours of one agent cooperate
through methods of the agent context (`NegotiationProgress`, `OrderProgress`,
`LocalSchedule`, `OrderPoolContext`) and wake their agent with "wake now"
(section 2). A one-shot behaviour is spawned only for a genuinely concurrent
protocol run (e.g. one CFP round), not to pass data.

### 5. Directory Facilitator

`InProcessContactProvider` keeps registered capabilities in one in-memory
registry per simulation run (injected like the clock) and supports register,
search and withdraw. The REST DF stays the provider for distributed runs.

### 6. Tick resolution

- The resolution is configured per scenario as `tick_duration: timedelta`
  (e.g. 1 ms, 1 s, 1 min; default 1 s); `simulation_start` is the scenario
  start time. Both live on the clock; the time providers read them from there.
- `datetime = simulation_start + tick * tick_duration`. Converting a duration
  to ticks rounds **up** to whole ticks with a minimum of 1 tick, so no process
  execution gets a zero duration and no deadline moves earlier.
  *Amended by ADR 0020 section 5a (2026-10-31): a duration of
  0 stays 0 ticks (zero-duration processes, e.g. switch decisions); positive
  durations keep the minimum of 1 tick.*
- Code in agents and engine works in ticks; only the boundary to the State
  Model (plan-PE / actual-PE timestamps) converts.

### 7. Selection

`TIME_PROVIDER_KIND` / `CONTACT_PROVIDER_KIND` accept `in-process` in addition
to `rest-tick` / REST; the v2 starter (ADR 0012) selects the in-process runtime
for simulation and creates the clock and the DF registry. Later the scenario
YAML (E-016) carries the choice and the tick resolution.

### Performance rules (binding for E-013 to E-016)

- No polling loops and no fixed `sleep`s or receive timeouts in the simulation
  path; time only advances by the clock.
- No `deepcopy` and no `print` on hot paths; logging stays level-checked.
- Agent-local cooperation is a method call (section 4).

## Consequences

- Positive: one time master, no HTTP per tick, no XMPP or DF process for
  simulation; deterministic, fast tests; the tick resolution matches the
  scenario (e.g. minutes for long horizons, milliseconds for fast processes).
- Positive: no new transport layer — SPADE's own local routing is reused;
  behaviours and message models stay untouched.
- Negative: an in-process run is limited to one Python process; distributed runs
  keep using the REST providers and XMPP, i.e. two runtime paths must be tested.
- Negative: behaviours that rely on SPADE receive timeouts instead of ticks
  would hang in in-process mode — surfaced by the integration test T-0093.
- Negative: wake on message changes when recipients run (same tick instead of
  an explicit wake target); existing explicit wake targets stay valid.
- Follow-up: v2 arc42 ch. 09 — ADR-04 amended (tick resolution configurable,
  in-process clock for simulation); ch. 05/08 updated in T-0113. The v1
  `ChangeHandlerSimulation` round barrier is not used by v2; its replacement is
  `ChangeHandlerSimulationV2` (ADR 0020).

## Alternatives considered

| Option | Rejected because |
|---|---|
| Keep the REST tick service as time master | one HTTP round trip per agent and tick; external process; slower and harder to test |
| Keep the v1 round barrier (`go_on` / `request_go_on`) | O(agents) per round, deep copies per round, hard to understand; competes with the v2 tick model |
| Own `MessageTransport` abstraction (in-process / XMPP) | SPADE 4 already routes locally via its container; an extra layer adds code without benefit |
| XMPP for all messages in simulation | network latency per message; needs a server; non-deterministic ordering |
| Fixed tick = 1 s | too coarse for fast processes, too fine (many ticks) for long horizons |
