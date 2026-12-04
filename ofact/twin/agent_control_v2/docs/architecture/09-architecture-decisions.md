---
status: as-is
verified: 2026-11-02
---

<!-- This file was developed with AI assistance. -->

# 9. Architecture decisions

Short-form ADRs (derived from the thesis). New, component-local decisions may
later be split out into individual ADR files under a local `adr/` folder;
framework-wide decisions go to `docs/architecture/adr/` (see root read-order).

| ID | Decision | Rationale | Consequence |
|----|----------|-----------|-------------|
| ADR-01 | Only two agent roles, no lateral communication | Reduces coordination complexity, prevents deadlocks | All planning runs over Order↔Resource pairs |
| ADR-02 | Recursive Contract Net instead of a central scheduler | Autonomy, scalability | No global optimum, high message volume |
| ADR-03 | DF as a standalone REST service | Decoupling, replaceable backend, horizontal replication | Central component in form, but stateless |
| ADR-04 | Central time service, "tick = second" | One code path for real-time and simulation, no polling | A central tick controller is required. Amended by ADR 0019: in simulation the in-process `SimulationClock` is the time master, tick resolution configurable |
| ADR-05 | Blocking wait-requests instead of polling | Agents sleep fully; resource-friendly | Agents do not actively receive messages while idle |
| ADR-06 | FSM behaviours with callback injection | Separation of control flow / domain logic, testability | More layers, more classes |
| ADR-07 | Two behaviours per role | Concurrent negotiations in different phases | Higher coordination need in the context object |
| ADR-08 | Deadline-based coordination instead of rounds | Fairness without losing autonomy, no starvation | Deadlines must be chosen sensibly |
| ADR-09 | Structured result objects instead of tuples | Semantics explicit, refactoring-safe | More type definitions |
| ADR-10 | Evaluate speculative planning branches in parallel | Fallback planning without tight coupling | Only one branch is accepted → wasted computation |
| ADR-11 | Order Pool Agent restructured to v2: two FSM behaviours + env-interface shim + strategy split by state | Reuses v2 negotiation infra; centralises per-agent state in `OrderPoolContext`; v1 frozen | See framework ADR 0008 (`docs/architecture/adr/0008-order-pool-agent-v2.md`) |
| ADR-12 | In-process simulation runtime: one `SimulationClock`, local delivery via the SPADE container, local DF, configurable tick resolution | One time master, no HTTP/XMPP per tick or message, deterministic tests | See framework ADR 0019 (`docs/architecture/adr/0019-v2-simulation-runtime.md`) |
| ADR-13 | Lean Simulation Execution v2 (ledgers, gates, all-or-nothing claim, event heap, entity sequences, policy per configuration) behind `ChangeHandlerSimulationV2` | Unavailabilities (part, resource, storage) handled where they happen; agents get started / finished / failed feedback | See framework ADR 0020 (`docs/architecture/adr/0020-simulation-execution-v2.md`) |
| ADR-14 | One scenario YAML per simulation (`ScenarioConfig`, sections reuse the existing configs) and a starter without v1 | Reviewable, versionable scenarios; no Excel agent model, no credentials in files | See framework ADR 0021 (`docs/architecture/adr/0021-v2-scenario-yaml.md`) |
| ADR-15 | Main part selection by the OA and carrier binding per order (AGV, box, …; transporter of a passive carrier per allocation mode) | Workpieces taken from stock and travelling on carriers, same workflow for every carrier | See framework ADR 0022 (`docs/architecture/adr/0022-v2-main-part-selection-and-carrier.md`) |
| ADR-16 | Resource pool: one local schedule, capability set and carrier binding per resource; the earliest feasible window wins per request | One agent per pool (e.g. all AGVs), fewer agents and DF entries | See framework ADR 0023 (`docs/architecture/adr/0023-v2-resource-agent-resource-pool.md`) |
| ADR-17 | Tick intervals are half-open `[start, end)` in schedules, bookings and window messages | One convention from the agent schedule to the engine; no `+ 1` at boundaries; 1-tick and zero-duration bookings | See framework ADR 0024 (`docs/architecture/adr/0024-v2-half-open-tick-intervals.md`) |
