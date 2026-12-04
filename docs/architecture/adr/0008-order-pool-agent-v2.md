<!-- This file was developed with AI assistance. -->

# 0008. Order Pool Agent restructure to agent_control_v2

- Status: accepted
- Date: 2026-09-22
- Affects:
    - `ofact/twin/agent_control_v2/agents/order_pool.py` (new)
    - `ofact/twin/agent_control_v2/behaviours/order_pool.py` (new)
    - `ofact/twin/agent_control_v2/behaviours/order_pool_env_interface.py` (new)
    - `ofact/twin/agent_control_v2/utils/release_strategies.py` (new)
    - `ofact/twin/agent_control_v2/utils/agent_context/` (extended)
- Related:
    - ADR 0003 (operator_view plugin interface — unrelated package, same v2-restructure family)
    - `ofact/AGENTS.md` (control logic lives in `agent_control/`, never in the state model)
    - `ofact/twin/agent_control_v2/docs/architecture/05-building-blocks.md`
    - `ofact/twin/agent_control_v2/docs/architecture/06-runtime-view.md`

## Context

The v1 `OrderPoolDigitalTwinAgent` (`ofact/twin/agent_control/order.py`) bundles the entire
order-release pipeline into a single cyclic behaviour (`OrderPool` in
`behaviours/order/release.py`). That behaviour owns, in one class:

- order intake (reading the order pool from the state model each cycle),
- release sequencing (`SequenceCreation` / `DeliveryDateBasedSequenceCreation`),
- capacity control (`CapacityControl` / `ConWIPCapacityControl` / `NoCapacityControl`),
- the release decision itself (`Release` / `UrgencyBasedRelease`),
- the CFP dispatch to `OrderAgent`s, and
- the environment interface (`EnvInterfaceBehaviour` for `ProcessExecution` reporting).

This monolith mixes pure sequencing (stateless) with capacity tracking (stateful) and
negotiation dispatch (FSM). It cannot reuse the v2 negotiation infrastructure
(`InitiatorSendCFPBehaviour` / `InitiatorEvaluateProposalsBehaviour`) and it keeps
per-agent mutable state (`active_oder_agents`, `target_con_wip`, `last_request`) as
loose attributes on the cyclic behaviour instance.

The `agent_control_v2` package already established the target architecture: agents
subclass `DigitalTwinAgent`, behaviours are one-shot or cyclic FSMs that extend shared
abstract behaviours, stateful per-agent data lives in `agent_context/` dataclasses, and
stateless helpers live in `utils/`. The `OrderAgent` (`agents/order.py`,
`behaviours/order.py`) was already migrated to v2 and reuses
`InitiatorSendCFPBehaviour` + `InitiatorEvaluateProposalsBehaviour` for its CFP/Proposal
flow. The `OrderPoolAgent` is the last major agent in the release pipeline without a v2
implementation.

The v1 strategy classes split cleanly along the stateless/stateful boundary:

| v1 class                      | Stateful? | v2 placement                                   |
|-------------------------------|-----------|------------------------------------------------|
| `SequenceCreation`            | no        | pure function in `utils/release_strategies.py` |
| `DeliveryDateBasedSequenceCreation` | no  | pure function in `utils/release_strategies.py` |
| `CapacityControl`             | yes       | class in `utils/release_strategies.py`, instance in `OrderPoolContext` |
| `ConWIPCapacityControl`       | yes       | class in `utils/release_strategies.py`, instance in `OrderPoolContext` |
| `NoCapacityControl`           | yes (base)| class in `utils/release_strategies.py`, instance in `OrderPoolContext` |
| `Release`                     | yes       | class in `utils/release_strategies.py`, instance in `OrderPoolContext` |
| `UrgencyBasedRelease`         | yes       | class in `utils/release_strategies.py`, instance in `OrderPoolContext` |

Order intake in v1 polls the state model each cycle. The intended v2 source is the
Change Handler v2 service (event-driven: the OPA subscribes to new-Order events).
`ChangeHandlerV2` is not yet implemented, so the OPA uses a temporary shim that mirrors
the v1 env-interface pattern (`behaviours/env_release/interface.py`) with a
`# TODO: switch to ChangeHandlerV2` marker. The shim is a thin cyclic behaviour that
reads new Orders from the state model and enqueues them for the release FSM, so the
public interface of the OPA does not change when the real event source lands.

## Decision

1. **New `OrderPoolAgent`** in `agents/order_pool.py`, subclassing
   `DigitalTwinAgent`. `setup()` adds two FSM behaviours (the release CFP dispatch and
   the proposal evaluation) plus the env-interface shim behaviour. It owns an
   `OrderPoolContext` (see point 4) attached to the agent instance, mirroring how
   `OrderAgent` attaches `NegotiationProgress` and `WorkOrder`.

2. **Two FSM behaviours** in `behaviours/order_pool.py`, mirroring the `OrderAgent`
   split:
   - `OrderReleaseSendCFP(InitiatorSendCFPBehaviour)` — one-shot FSM
     (STORE → LOOKUP → SEND → FINAL) that dispatches a CFP for the next Order to
     release. The CFP content and recipient lookup are driven by the release strategy
     and capacity control held in `OrderPoolContext`.
   - `OrderReleaseEvaluateProposals(InitiatorEvaluateProposalsBehaviour)` — cyclic FSM
     (IDLE → LISTEN → COLLECT → EVALUATE → SEND → IDLE) that collects `OrderAgent`
     proposals, rates them, and sends accept responses. Subclass implements
     `evaluate_proposals_fn`.

3. **Env-interface shim** in `behaviours/order_pool_env_interface.py` — a thin
   `DigitalTwinCyclicBehaviour` that reads new Orders from the state model (v1 pattern)
   and enqueues them for the release FSM. Marked `# TODO: switch to ChangeHandlerV2`
   so the swap to the real event source is a one-file change. The shim does not own
   negotiation logic; it only feeds the `OrderPoolContext` order queue.

4. **`OrderPoolContext`** dataclass added to `utils/agent_context/resource.py` alongside
   the existing `ResourceState`, `ResourceStatus`, `JobState`, `EntityType`,
   `TimeWindow`, `ConnectedResource`, and `Job`. It
   holds the stateful release-pipeline data that v1 kept as loose behaviour attributes:
   - `order_queue: list[Order]` — orders awaiting release,
   - `capacity_control: CapacityControl` — active capacity-control strategy instance,
   - `release_strategy: Release` — active release-decision strategy instance,
   - `sequence_creation: SequenceCreation` — active sequencing strategy instance (or
     the equivalent pure-function reference, see point 5),
   - `orders_limit: int | None` and `target_con_wip: int | None` — v1 `OrderPool`
     termination / ConWIP targets.
   The context is the single source of truth for the OPA's mutable state; behaviours
   read and mutate it through the agent, never via globals.

5. **Release strategies** in `utils/release_strategies.py`, split by state:
   - Stateless sequencing (`SequenceCreation`, `DeliveryDateBasedSequenceCreation`)
     becomes pure functions: `get_order_pool(order_pool, current_time)` etc. No class
     instance is needed; `OrderPoolContext` stores the chosen function (or a small
     `SequenceStrategy` protocol if call signatures vary).
   - Stateful capacity control and release (`CapacityControl` and subclasses, `Release`
     and `UrgencyBasedRelease`) stay classes; their instances live in
     `OrderPoolContext`. This preserves the v1 state semantics (`active_oder_agents`
     set, `target_con_wip`, `last_request`) without leaking them onto behaviour
     instances.

6. **v1 untouched.** `ofact/twin/agent_control/` is frozen; the v2 OPA is additive. No
   v1 file is modified or deleted in this epic. Legacy cleanup is a separate post-epic
   step requiring explicit sign-off (same rule as E-002 legacy cleanup).

## Consequences

### Positive
- OPA reuses the v2 negotiation infrastructure (`InitiatorSendCFPBehaviour`,
  `InitiatorEvaluateProposalsBehaviour`) instead of a bespoke cyclic loop, matching
  `OrderAgent` and reducing behavioural divergence between agents.
- Stateful per-agent state is centralised in `OrderPoolContext` and visible on the
  agent, not hidden as cyclic-behaviour attributes — consistent with the v2
  `agent_context/` pattern and the root `AGENTS.md` invariant that control logic
  lives in agents.
- Stateless sequencing helpers are testable in isolation as pure functions, no agent
  or behaviour fixture required.
- The env-interface shim with `# TODO: switch to ChangeHandlerV2` makes the future
  event-source swap a localised, one-file change with no public API impact.
- v1 stays frozen, so the change is rollback-safe at the package level.

### Negative
- Two behaviours plus a shim is more moving parts than the single v1 `OrderPool` class;
  the FSM transition logic is now split across `OrderReleaseSendCFP` and
  `OrderReleaseEvaluateProposals`, requiring care that the `OrderPoolContext` order
  queue is the single handoff point between them.
- The env-interface shim duplicates v1's state-model polling until
  `ChangeHandlerV2` lands; a short-term redundancy, tracked by the TODO marker.
- `OrderPoolContext` adds a new dataclass to `agent_context/resource.py`, which is
  already large; the file is the designated home for per-agent state per the v2
  `AGENTS.md` and arc42 `05-building-blocks.md`, so this is the correct location
  despite its size.

### Follow-up
- Switch the env-interface shim to `ChangeHandlerV2` when that service is implemented
  (tracked by the in-file TODO; not part of E-006).
- After v2 OPA is verified in a running simulation, archive the v1
  `agent_control/order.py` + `behaviours/order/release.py` (separate post-epic step,
  explicit sign-off required — same rule as E-002/E-004 legacy cleanup).
- Consider extracting a shared `ReleaseStrategy` protocol if future release
  strategies diverge in signature; not needed for the two v1 variants.

## Alternatives considered

| Alternative | Description | Rejected because |
|-------------|-------------|------------------|
| Single cyclic behaviour mirroring v1 | Port `OrderPool` as one v2 cyclic FSM that does intake, sequencing, capacity control, CFP dispatch, and proposal eval. | Rejected — loses the v2 separation between one-shot CFP dispatch and cyclic proposal evaluation; does not reuse `InitiatorSendCFPBehaviour`/`InitiatorEvaluateProposalsBehaviour`; keeps state on the behaviour instance instead of `agent_context`. |
| Three-behaviour split (CFP / Evaluate / Intake as separate FSM) | Make the env-interface shim a full FSM rather than a thin cyclic behaviour. | Rejected — the shim is a temporary bridge to `ChangeHandlerV2`; investing FSM structure in it now is wasted effort that must be undone on the swap. A thin cyclic behaviour matches the v1 `EnvInterfaceBehaviour` pattern and is the minimal viable bridge. |
| Strategies all as classes (no pure-function split) | Keep `SequenceCreation`/`DeliveryDateBasedSequenceCreation` as classes with instances in `OrderPoolContext`, mirroring the stateful strategies. | Rejected — sequencing has no mutable state (v1 `SequenceCreation.__init__` is empty / no-op); a class instance adds ceremony without value. Pure functions are easier to test and to swap. |
| Wait for `ChangeHandlerV2` before building the OPA | Defer the entire epic until the event source is ready. | Rejected — blocks the v2 release pipeline indefinitely on an unrelated service; the shim makes the OPA functional now and the swap localised later. |
