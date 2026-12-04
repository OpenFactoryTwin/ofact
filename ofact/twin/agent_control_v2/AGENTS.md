# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
# AGENTS.md — ofact/twin/agent_control_v2/

This file supplements the repository-root `AGENTS.md` and `ofact/AGENTS.md`.
Global and `ofact/`-level rules apply unchanged here. Only the rules below are
specific to `agent_control_v2/`.

## What this is

`agent_control_v2/` is a **new** version of agent control, not a rebuild of
`agent_control/` (v1). v1 is frozen; v2 is additive. Do not copy v1 structure
verbatim — design each agent against the v2 layer split and base classes first.

`agent_control_v2/` has an arc42 documentation in docs.

## Docs conventions (`docs/`)

- `docs/concepts/` — **canonical source** for concept-level deep dives (per-agent
  business logic, cross-cutting config systems). Updated in place. Selected docs
  get a *discoverability copy* in the repository-level `docs/concepts/` (only
  `agent_flow.md` today); update the canonical source first, then refresh the
  copy. See `docs/concepts/README.md`.
- `docs/in_revision/` — quarantine for stale/contradictory docs that may retain
  historical value; each carries a supersession banner. Anything **outside**
  `in_revision/` is current. Convention: `docs/in_revision/README.md`.
- `docs/archive/` — historical design records (changelog, resolved decision
  logs, superseded design drafts); not current specs.
- Do not trust quarantined/archived docs as a description of v2; the v2 arc42
  and ADRs (`docs/architecture/adr/`) are the source of truth.

## Layer split

| Layer        | Responsibility                                                  | Base classes / home                        |
|--------------|-----------------------------------------------------------------|--------------------------------------------|
| `agents/`    | One class per agent; holds capabilities + `setup()` that wires behaviours. Subclasses `DigitalTwinAgent`. | `agents/basic.py` |
| `behaviours/`| FSM and cyclic behaviours, one concern per class. Reuse the v2 base classes; subclass, do not edit them. | `behaviours/basic.py`, `behaviours/initiator.py`, `behaviours/participant.py` |
| `states/`    | FSM state classes (entry/exit logic, transitions). Subclass `DigitalTwinFSMState` (`LinearState`/`BranchingState`); add new states in a domain module, not in `basic.py`. | `states/basic.py` |
| `config/`    | OPA release configuration schema — frozen `ReleaseConfig` value object + section dataclasses + adapters (ADR 0010). Consumed, not subclassed. | `config/release_config.py` |
| `agent_context/` | Per-agent context — one module per agent (`resource.py`, `shared.py`, `order.py`): dataclasses + pydantic models holding agent state. One dataclass per agent; do not modify existing ones. | `agent_context/{resource,shared,order}.py` |
| `utils/`     | Stateless helpers (pure functions where possible) + `WipState` dispatch. Holds `release_strategies.py`, `messaging_models.py`, `contact_provider.py`, `time_provider.py`, `order_agent_factory.py`. | `utils/release_strategies.py` |
| `services/`  | Cross-agent infrastructure providers (configuration, messaging, change handling). Consumed, not subclassed by agents. | `services/` |

## Per-agent state vs. stateless helpers

Split logic by state, not by v1 file boundaries:

- **Stateless sequencing / pure derivation** → free functions in a
  `utils/<domain>_strategies.py` module. No class instances, no mutable state.
  Examples: `get_order_pool`, `delivery_date_based_sequence`.
- **Stateful control** (capacity, release, accumulators) → classes with
  instances held in a per-agent dataclass in `agent_context/` (one module
  per agent). Each stateful class exposes `reset()` so a context can be
  reinitialised. Examples: `CapacityControl`, `Release`.
- **Per-agent context** → a dataclass appended to the relevant
  `agent_context/` module (`resource.py` / `shared.py` / `order.py`). One
  dataclass per agent; do not modify existing dataclasses. Instances are
  created once in the agent's `setup()`.

## Behaviour reuse

Subclass the v2 FSM base classes (`InitiatorSendCFPBehaviour`,
`InitiatorEvaluateProposalsBehaviour`, `OneShotDigitalTwinFSMBehaviour`,
`DigitalTwinCyclicBehaviour`). Do not edit the base classes. New states go in a
domain module under `states/`, importing the ABC from `states/basic.py`.

## Testability

- Every new module in `agent_control_v2/` ships with tests under
  `agent_control_v2/tests/`. Tests are mandatory, not optional.
- One behaviour per test. Do not mock v2 domain classes (behaviours, states,
  contexts). Use lightweight stubs for external collaborators (state model,
  agents organization, change handler) where a real instance is too heavy to
  build in isolation.
- Prefer pure-function design so logic can be tested without instantiating
  behaviours or agents.

## Scope discipline

- Change only the files listed in the current task file.
- Do not modify v1 (`ofact/twin/agent_control/`) — it is frozen.
- Do not modify v2 base classes (`behaviours/basic.py`, `behaviours/initiator.py`,
  `behaviours/participant.py`, `states/basic.py`, `agents/basic.py`,
  `agents/order.py`) unless the task explicitly lists them.
- A new layer, abstraction, or public API: propose first, then an ADR in
  `docs/architecture/adr/`, then code.


## Implementation Behaviour
- make small changes and test than
- keep things simple (no overhead)
