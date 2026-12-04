# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0012. v2 SimulationStarter — launches the ReleaseConfig-configured, restructured OPA

- Status: accepted
- Date: 2026-10-01
- Affects:
    - `ofact/twin/agent_control_v2/simulate.py` (new, T-0052) — v2 `SimulationStarter`
      base class
    - `projects/bicycle_world/twin/agent_control_v2/simulate.py` (new, T-0052) —
      `SimulationStarterBicycleWorld` subclass
    - `ofact/twin/agent_control_v2/behaviours/testing/` (new package, T-0052) —
      `__init__.py` + `inject_cfp.py` (`WaitUntilSimStartedThenTriggerSupplyCFP`)
    - `projects/bicycle_world/scenarios/t_shirt/main_v2.py` (rewired, T-0052) —
      launches via the v2 starter instead of v1 `SimulationStarterBicycleWorld`
    - `ofact/twin/agent_control_v2/tests/test_v2_simulation_starter.py` (new, T-0052)
- Related:
    - ADR 0011 (OPA event-driven release FSM + on-demand Order-Agent creation —
      Decision 5 requires that the starter not pre-create Order Agents; this ADR
      records *how* the v2 starter satisfies that constraint)
    - ADR 0010 (OPA release-config system — the `ReleaseConfig` the starter
      populates from a dict/YAML and injects into the OPA)
    - ADR 0008 (order pool agent v2 architecture — superseded in part by ADR 0011;
      its starter coupling that pre-created `OrderAgent`s is dropped here)
    - `ofact/twin/agent_control/simulate.py` (v1 `SimulationStarter` — the lifecycle
      the v2 base mirrors: SPADE version detection, `mapping_class_agents` /
      `environment_class` / `agents_organization` hooks, agent creation, start,
      simulation loop, stop)
    - `ofact/twin/agent_control_v2/utils/order_agent_factory.py`
      (`SpadeOrderAgentFactory`, T-0057 — injected into the OPA by this starter)
    - `ofact/twin/agent_control_v2/agents/resource.py:22` (broken import from the
      non-existent `behaviours/testing/` package — fixed by Decision 3)

## Context

The v2 agent-control tree (`ofact/twin/agent_control_v2/`) had no simulation
launch infrastructure: there was no v2 `SimulationStarter`, no project subclass,
and no scenario entry point wired to v2 agents. The only launch path was v1
(`ofact/twin/agent_control/simulate.py:SimulationStarter` + the per-project
subclasses), which pre-creates all agents — including `OrderAgent`s — from an
agents xlsx via `AgentsObjects(mapping_class=...)` and then starts them. Three
forces reopen the launch design for v2:

1. **The E-008 OPA is now an Order-Agent creator (ADR 0011 Decision 5).** On
   release the restructured `OrderPoolAgent` creates an `OrderAgent` on demand
   via an `OrderAgentFactory` (`SpadeOrderAgentFactory`, T-0057). A starter that
   pre-creates `OrderAgent`s from the mapping fights the OPA and re-introduces the
   hierarchy ADR 0011 reversed. The v2 starter must therefore *not* map order
   types to `OrderAgent`.
2. **The restructured OPA needs construction-time configuration.** The OPA
   `__init__` (T-0056/T-0057) takes a `ReleaseConfig` (ADR 0010) and an
   `OrderAgentFactory`. `AgentsObjects` constructs agents generically from the
   xlsx mapping with no per-agent kwargs, so the OPA cannot receive these through
   the generic mapping path.
3. **`ResourceAgent` is currently un-importable.** `agents/resource.py:22`
   imports `WaitUntilSimStartedThenTriggerSupplyCFP` from a
   `behaviours/testing/` package that does not exist, so importing
   `ResourceAgent` (a non-OPA agent the starter needs) fails. The package must
   exist before the starter can build resource agents.

## Decision

We will add a v2 `SimulationStarter` base class that mirrors the v1 launch
lifecycle (SPADE version detection, logging, the `mapping_class_agents` /
`environment_class` / `agents_organization` hooks, agent creation, start,
simulation loop, stop) but uses v2 agent classes, and constructs the
restructured `OrderPoolAgent` explicitly with a `ReleaseConfig` and a
`SpadeOrderAgentFactory`, leaving order types out of the mapping so no
`OrderAgent` is pre-created.

### Decision 1 — v2 `SimulationStarter` base + project subclass

`ofact/twin/agent_control_v2/simulate.py` defines the v2 `SimulationStarter`
base class. It exposes the same hooks as v1
(`mapping_class_agents`, `environment_class`, `agents_organization`) so a project
specialises by subclassing, exactly as v1 does
(`projects/.../twin/agent_control/simulate.py:SimulationStarterBicycleWorld`).
The v2 bicycle-world subclass lives at
`projects/bicycle_world/twin/agent_control_v2/simulate.py` (a new v2 path,
parallel to the existing v1 `agent_control/` subtree — no file is overwritten).
It mirrors the v1 lifecycle steps — SPADE version detection, logging setup,
state-model build, agent creation, agent start, simulation loop, agent stop —
with v2 agent classes.

### Decision 2 — OPA constructed explicitly; order types omitted from the mapping

The starter builds the non-OPA agents (resources, information desk, ...) through
the v2 `mapping_class_agents` / `AgentsObjects` path, but the mapping **omits
order types**, so no `OrderAgent` is pre-created (R7 constraint from ADR 0011
Decision 5). The starter then constructs the `OrderPoolAgent` **explicitly**: it
builds a `ReleaseConfig` from a dict or YAML (ADR 0010 adapter, T-0049), builds a
`SpadeOrderAgentFactory` (T-0057), constructs the OPA with both, and registers
the OPA into the agents model. This keeps one clean construction path for the OPA
and one generic path for the rest, and enforces R7 by construction rather than
by post-hoc mutation.

### Decision 3 — `behaviours/testing/` package

`ofact/twin/agent_control_v2/behaviours/testing/` is created with `__init__.py`
and `inject_cfp.py`, the latter providing
`WaitUntilSimStartedThenTriggerSupplyCFP` — the test-trigger behaviour
`agents/resource.py:22` imports. This makes `ResourceAgent` importable and
unblocks the starter's non-OPA agent creation. The behaviour is a thin
test/trigger shim, not production negotiation logic.

### Decision 4 — end-to-end demonstration via a fake-platform integration test

Real SPADE agents require a live XMPP server, which is not available in the
development sandbox or CI. AC#6 ("demonstrate the OPA creating Order Agents on
release") is therefore satisfied by a unit/integration test
(`tests/test_v2_simulation_starter.py`) that drives a
`SpadeOrderAgentFactory`-equipped OPA through a release against a fake
SPADE-like platform (the T-0057 `test_order_agent_construction.py` pattern) and
asserts an `OrderAgent` is constructed. `main_v2.py` is wired code-complete to
launch the t_shirt scenario via the v2 starter, but is **not** executed in CI —
a live run needs a provisioned XMPP server. AC#9 ("tests pass") is met by the
fake-platform test without XMPP.

## Consequences

- Positive:
    - The v2 tree gains a launch path that mirrors the v1 lifecycle, so projects
      specialise by subclassing with no new paradigm.
    - R7 (ADR 0011 Decision 5) is enforced by construction: order types are
      absent from the mapping, so the starter cannot pre-create `OrderAgent`s the
      OPA now owns.
    - The OPA receives its `ReleaseConfig` + `SpadeOrderAgentFactory` at
      construction, matching T-0056/T-0057's `__init__` contract.
    - `ResourceAgent` becomes importable; the non-OPA agent-creation path works.
    - The t_shirt scenario is launchable via v2 agents through `main_v2.py`.
- Negative:
    - Two agent-construction paths coexist in the starter (generic mapping for
      non-OPA agents + explicit construction for the OPA). The asymmetry is
      intentional (Decision 2) but is a small cognitive cost over v1's single
      generic path.
    - `main_v2.py` is not CI-executable (needs live XMPP), so wiring regressions
      are caught only by the fake-platform test or a manual live run, not by a
      full end-to-end CI step.
    - `behaviours/testing/` ships a test-trigger behaviour in the package tree;
      it must stay a thin shim and not accumulate production logic.
- Follow-up:
    - The real event source (`ChangeHandlerV2` / Kafka) remains a risk (R8), not
      hard scope; the starter relies on the periodic-tick fallback from ADR 0011.
    - A live-XMPP CI step or a `--dry-run` mode for `main_v2.py` is deferred; both
      are follow-ups, not part of T-0052.
    - ADR 0008's starter coupling that pre-created `OrderAgent`s is dropped for
      v2 (already superseded in part by ADR 0011; this ADR records the v2-side
      mechanism).

## Alternatives considered

| Option | Rejected because |
|---|---|
| Let `AgentsObjects` create the OPA generically and post-process it (set `release_config` + factory on the created OPA before start) | Mutates an already-constructed agent and splits the OPA's configuration across two sites; Decision 2's explicit construction is cleaner and enforces R7 without mutation. |
| Extend `MappingAgents` / `AgentsObjects` to pass per-agent construction kwargs so the OPA gets `release_config` + factory through the generic path | Most invasive — changes the framework agent-importer API for one agent's needs; the asymmetry of Decision 2 is preferable to widening a shared contract. |
| Add a `--dry-run` / test-platform flag to `main_v2.py` so the full launch runs against a fake platform without XMPP | Pushes test scaffolding into the production entry point; the fake-platform test (Decision 4) keeps the wiring code-complete and the test isolated. |
| Require a running XMPP server to actually execute the t_shirt run end-to-end | Blocks the milestone in the sandbox; only viable with a provisioned XMPP server, which is not available here. |
