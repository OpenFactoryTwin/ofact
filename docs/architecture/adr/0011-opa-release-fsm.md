# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0011. OPA event-driven release FSM + on-demand Order-Agent creation

- Status: accepted
- Date: 2026-09-30
- Supersedes: ADR 0008 (in part — see Decision 3 supersession table)
- Affects:
    - `ofact/twin/agent_control_v2/states/release.py` (new, T-0055)
    - `ofact/twin/agent_control_v2/behaviours/order_pool.py` (extended, T-0056)
    - `ofact/twin/agent_control_v2/behaviours/order_pool_env_interface.py` (removed, T-0056)
    - `ofact/twin/agent_control_v2/agents/order_pool.py` (rewired setup, T-0056)
    - `ofact/twin/agent_control_v2/utils/agent_context/` — `OrderPoolContext` (extended, T-0054)
    - `ofact/twin/agent_control_v2/utils/order_agent_factory.py` (new, T-0057)
- Related:
    - ADR 0008 (order pool agent v2 architecture — superseded in part by this ADR)
    - ADR 0010 (OPA release-config system — the `ReleaseConfig` sections injected at the
      states named in Decision 6; revised in place to rev 2 by this ADR for the
      `SequencingConfig`→`PriorityConfig` rename + new `InitConfig`)
    - ADR 0012 (v2 SimulationStarter, T-0052 — affected by Decision 5: the starter must
      not pre-create Order Agents the OPA now creates on release)
    - `ofact/twin/agent_control_v2/docs/order_pool_release.md` (to-be proposal, section
      "Alternative proposal — event-driven WIP-regulating release (to-be)" — the
      worked-out design source; includes a concrete `states/release.py` sketch)
    - `ofact/twin/agent_control_v2/AGENTS.md` (layer split: `states/` = FSM states,
      `utils/` = stateless helpers + per-agent state; new states go in a domain module
      under `states/`, not in `basic.py`)
    - `ofact/twin/agent_control_v2/behaviours/basic.py:124`
      (`OneShotDigitalTwinFSMBehaviour` forbids cycles — drives Decision 2)
    - `ofact/twin/agent_control_v2/behaviours/initiator.py:126`
      (`InitiatorEvaluateProposalsBehaviour` — the FSM+Idle+TickRequest pattern the
      WAIT state reuses, drives Decision 2)

## Context

ADR 0008 delivered the v2 `OrderPoolAgent` as two negotiation FSM behaviours
(`OrderReleaseSendCFP`, `OrderReleaseEvaluateProposals`) plus a polling env-interface
shim (`behaviours/order_pool_env_interface.py`, a `DigitalTwinCyclicBehaviour` that
reads new Orders from the state model each cycle, marked `# TODO: switch to
ChangeHandlerV2`). Three assumptions baked into that design are now being reopened by
the E-008 re-plan and the T-0040 review:

1. **Order intake via the polling shim.** The shim is a cyclic behaviour that polls the
   state model every cycle. It is not event-ready: replacing it with a real event source
   (`ChangeHandlerV2` / Kafka) means ripping out a cyclic behaviour and re-wiring the
   OPA, not swapping one trigger point.
2. **The implicit release orchestration.** ADR 0008 never makes the release *cycle*
   explicit. The shim feeds `OrderPoolContext.order_queue`; `OrderReleaseSendCFP`
   picks the next order; capacity control and the release decision live as strategy
   instances read inside the CFP behaviour. There is no visible state for "prioritise
   the pool", "gate on WIP", "gate on due date", "drain until the WIP cap is reached",
   "defer and move on". The WIP-regulating ConWIP loop the T-0040 review asks for is
   implicit in shim + SendCFP interplay, not an explicit FSM.
3. **The agent hierarchy: negotiate with pre-existing Order Agents.** ADR 0008 assumes
   `OrderAgent`s already exist (created up front by the simulation starter) and the OPA
   negotiates with them. The E-008 re-plan reverses this: the OPA creates an Order Agent
   on release when none exists for the order. The hierarchy becomes OPA → OrderAgent →
   SubOrderAgent, with Order Agents created on demand at release.

Two v2 base-class facts constrain the shape. `OneShotDigitalTwinFSMBehaviour`
forbids cycles (`behaviours/basic.py:124`), so the repeating release cycle cannot live
in a one-shot behaviour. The polling shim being removed *is* a
`DigitalTwinCyclicBehaviour`. The to-be therefore cannot be "one more cyclic
behaviour" — it must be an FSM with a WAIT state for the trigger, reusing the
established FSM+Idle+TickRequest pattern from `InitiatorEvaluateProposalsBehaviour`
(`behaviours/initiator.py:126`).

`ChangeHandlerV2` / real event sources are **out of scope for E-008** (same boundary as
ADR 0008). The to-be is event-*ready* — the WAIT state is the single swap point — but
ships with a periodic-tick fallback trigger so the OPA is functional now.

## Decision

### 1. Overarching release FSM in `states/release.py`

A new domain module `states/release.py` (subclassing `DigitalTwinFSMState` /
`LinearState` / `BranchingState` per the v2 `AGENTS.md`, not editing
`states/basic.py`) owns the release cycle as **10 states**:

```
WAIT → UPDATE → PRIORITISE → NEXT_CANDIDATE → GATE_WIP → GATE_DUEDATE
     → ENSURE_ORDER_AGENT → DISPATCH → AWAIT_PROPOSAL → RELEASE_OR_DEFER
```

Transition graph:

- `WAIT` — the trigger state. Periodic-tick fallback (Decision 6) fires the cycle when
  no real event source is wired; it is the single swap point for `ChangeHandlerV2`/Kafka.
- `UPDATE` — refresh the pool and WIP accounting from `OrderPoolContext`.
- `PRIORITISE` — (re)build the priority sequence from `PriorityConfig` (ADR 0010 rev 2),
  reset the cursor.
- `NEXT_CANDIDATE` — advance the cursor over the priority sequence **without mutating
  it** (non-destructive iteration). End-of-sequence with WIP-not-full → back to `WAIT`.
- `GATE_WIP` — global WIP cap (the configured `WipMeasure`, ADR 0010 Decision 2b). Cap
  full → end the cycle (back to `WAIT`); not full → `GATE_DUEDATE`.
- `GATE_DUEDATE` — order-specific due-date / advance-horizon gate. Not ok → skip this
  order (→ `NEXT_CANDIDATE`); ok → `ENSURE_ORDER_AGENT`.
- `ENSURE_ORDER_AGENT` — delegate to the `OrderAgentFactory` interface (Decision 5,
  T-0057) to ensure an Order Agent exists for the order.
- `DISPATCH` — launch the one-shot `OrderReleaseSendCFP` (ADR 0008 reuse, Decision 4).
- `AWAIT_PROPOSAL` — read the result the separate cyclic
  `OrderReleaseEvaluateProposals` writes via `OrderPoolContext` (ADR 0008 reuse).
- `RELEASE_OR_DEFER` — release or defer; the **drain loop** continues releasing
  (→ `NEXT_CANDIDATE`) until the WIP cap is reached, then ends the cycle (→ `WAIT`).

Step 5 is **two states** (`GATE_WIP`, `GATE_DUEDATE`) because `BranchingState` is binary
and the two gates are orthogonal: the global WIP cap ends the *cycle*; the
order-specific due date skips *that order*.

### 2. Two behaviours (not a cyclic behaviour)

The FSM is driven by two behaviours on the `OrderPoolAgent`:

- `OrderPoolInitBehaviour` — `OneShotDigitalTwinFSMBehaviour`, runs once in `setup()`,
  implements Step 0 Initialise (acyclic: `INITIALISE → FINAL`) reading `InitConfig`
  (ADR 0010 rev 2). No cycles, per the `OneShotDigitalTwinFSMBehaviour` constraint
  (`behaviours/basic.py:124`).
- `OrderPoolReleaseFSMBehaviour` — `DigitalTwinFSMBehaviour`, drives the 10-state
  release FSM (Decision 1). Its `WAIT` state implements the periodic-tick fallback
  trigger, reusing the FSM+Idle+TickRequest pattern from
  `InitiatorEvaluateProposalsBehaviour` (`behaviours/initiator.py:126`).

This is explicitly **not** a `DigitalTwinCyclicBehaviour`. The polling shim being
removed (Decision 7) *is* the `CyclicBehaviour`; replacing it with another cyclic
behaviour would preserve the polling cost and keep the release cycle implicit. The FSM
with a `WAIT` state makes the cycle explicit and event-ready.

### 3. ADR 0008 supersession — what survives, what is replaced

This ADR supersedes ADR 0008 **in part only**. The supersession is scoped to three axes
(intake mechanism, release orchestration, agent hierarchy); ADR 0008's other decisions
survive.

| ADR 0008 decision | Status under ADR 0011 |
|-------------------|-----------------------|
| **1.** `OrderPoolAgent` in `agents/order_pool.py`, subclasses `DigitalTwinAgent`, owns an `OrderPoolContext`. | **Survives.** `setup()` is rewired (T-0056) to register the two new behaviours; the agent + context ownership pattern is unchanged. |
| **2.** Two negotiation FSM behaviours reusing `InitiatorSendCFPBehaviour` / `InitiatorEvaluateProposalsBehaviour` — `OrderReleaseSendCFP` (one-shot) + `OrderReleaseEvaluateProposals` (cyclic). | **Survives.** `OrderReleaseSendCFP` is launched by the `DISPATCH` state; `OrderReleaseEvaluateProposals` writes the result `AWAIT_PROPOSAL` reads (Decision 4). The negotiation-behaviour investment is reused, not rewritten. |
| **3.** Env-interface shim — a `DigitalTwinCyclicBehaviour` polling the state model, marked `# TODO: switch to ChangeHandlerV2`. | **Replaced.** Removed (T-0056). Its trigger role moves to the `WAIT` state's periodic-tick fallback; real events swap at `WAIT` only. |
| *Implicit:* the shim feeds `OrderPoolContext.order_queue` and `OrderReleaseSendCFP` picks the next order; the WIP-regulating ConWIP loop is implicit in shim + SendCFP interplay. | **Replaced.** The 10-state release FSM (Decision 1) makes intake (`UPDATE`), prioritisation (`PRIORITISE`), candidate selection (`NEXT_CANDIDATE`), gating, dispatch, await, and release/defer explicit. The drain loop is a visible FSM path, not implicit. |
| **4.** `OrderPoolContext` dataclass in `utils/agent_context/`. | **Survives (extended).** Additive fields in T-0054: `wip_state`, `priority_sequence`, `cursor`, `in_negotiation`. Existing ADR 0008 fields preserved. |
| **5.** Release strategies split stateless (pure functions in `utils/release_strategies.py`) vs stateful (classes, instances in `OrderPoolContext`). | **Survives.** `PRIORITISE` delegates to the stateless sequencing functions; the stateful capacity/release classes are read by the gates and `RELEASE_OR_DEFER`. |
| *Agent hierarchy:* the OPA negotiates with pre-existing `OrderAgent`s created up front by the simulation starter. | **Replaced.** The OPA creates an Order Agent on release via `OrderAgentFactory` (Decision 5) when none exists. The starter no longer pre-creates Order Agents (ADR 0012 / T-0052 coupling). |
| **6.** v1 frozen; v2 OPA additive. | **Survives.** No v1 file is modified or deleted. |

### 4. Negotiation stays separate

The release FSM orchestrates *around* the negotiation; it does not fold
`OrderReleaseSendCFP` / `OrderReleaseEvaluateProposals` in. `DISPATCH` launches the
one-shot `OrderReleaseSendCFP` (ADR 0008 Decision 2, reused); `AWAIT_PROPOSAL` reads the
result the separate cyclic `OrderReleaseEvaluateProposals` writes via the shared
`OrderPoolContext`. This honours ADR 0008's rejection of the monolith: the FSM owns the
release *cycle* (prioritise, gate, ensure-agent, dispatch, await, release/defer); the
negotiation behaviours own the CFP/Proposal exchange.

### 5. OPA creates Order Agents on release via `OrderAgentFactory`

When no Order Agent exists for an order being released, the OPA creates one via an
`OrderAgentFactory` (T-0057). The `ENSURE_ORDER_AGENT` state delegates to it. The
hierarchy becomes OPA → OrderAgent → SubOrderAgent; Order Agents are created on demand
at release, not pre-built by the simulation starter. The factory is an **interface**
(`Protocol` / `ABC`) the FSM depends on, so the FSM (T-0055) is testable with a fake
factory; T-0057 is the real SPADE-platform implementation. The factory creates only the
OrderAgent; the OrderAgent's own SubOrderAgent creation (ADR 0008) survives unchanged.
The factory is idempotent (existing handle returned if an Order Agent already exists).

This reverses ADR 0008's "negotiate with existing Order Agents" on the hierarchy axis
only. It also creates a coupling tracked as R7: the simulation starter's
`mapping_class_agents` (ADR 0012 / T-0052) must **not** pre-create Order Agents the OPA
now creates on release — the starter maps order types to the OPA, and the OPA spawns
Order Agents via the factory during the release cycle.

### 6. Config injection points (ADR 0010)

The `ReleaseConfig` sections (ADR 0010, after rev 2) inject at these states:

| `ReleaseConfig` section | FSM injection point |
|-------------------------|----------------------|
| `TriggerConfig` | `WAIT` — trigger interval / periodic-tick fallback cadence |
| `PriorityConfig` (renamed from `SequencingConfig`, ADR 0010 rev 2) | `PRIORITISE` — prioritisation strategy |
| `InitConfig` (new, ADR 0010 rev 2) | Step 0 Initialise — `OrderPoolInitBehaviour` |
| `CriterionConfig` (ADR 0010 Decision 2) | `GATE_WIP` + `GATE_DUEDATE` — the release criteria |
| `ExecutionConfig`, `TerminationConfig` (T-0048) | bound the cycle (max release cycles / `orders_limit` / wall-clock stop), enforced at the FSM/trigger layer |

### 7. Polling shim removed

`behaviours/order_pool_env_interface.py` (the `DigitalTwinCyclicBehaviour` polling shim
with `# TODO: switch to ChangeHandlerV2`) is removed in T-0056. Its order-intake role
moves to the `UPDATE` state; its trigger role moves to the `WAIT` state's
periodic-tick fallback. The file is removed or reduced to an empty deprecation stub;
no `agents/order_pool.py` import of it remains.

### 8. ADR 0010 revised in place (rev 2)

ADR 0010 is revised in place (not superseded) with a second dated `Revisions:` entry:

- `SequencingConfig` → `PriorityConfig` rename (the section that drives `PRIORITISE`).
- New `InitConfig` section (the section that drives Step 0 Initialise).
- The foundation reference in ADR 0010's `Related` block is repointed from ADR 0008 to
  **ADR 0011** as the now-current OPA architecture (ADR 0008 remains the history of the
  negotiation behaviours + context + strategy split that survive).

ADR 0010's status stays `accepted`; this is an in-place revision, matching the rev-1
pattern (T-0045, `Order.urgent`).

## Consequences

### Positive
- The release cycle is an explicit, visible FSM: prioritise, gate, ensure-agent,
  dispatch, await, release/defer. The WIP-regulating ConWIP drain loop is a visible
  path, not implicit in shim + SendCFP interplay (addresses T-0040 review challenges 3
  and 4 directly).
- Event-ready: `WAIT` is the single swap point for `ChangeHandlerV2` / Kafka. There is
  no cyclic-polling behaviour to rip out; the swap is localised to one state.
- On-demand Order-Agent creation matches the re-plan's hierarchy: the OPA creates an
  Order Agent at release when none exists, so Order Agents exist precisely for orders
  in flight, not pre-built in bulk by the starter.
- ADR 0008's investment in the negotiation behaviours (`OrderReleaseSendCFP`,
  `OrderReleaseEvaluateProposals`) and the `OrderPoolContext` / strategy split is
  reused, not rewritten (Decision 3).
- The FSM depends on an `OrderAgentFactory` interface, so T-0055 is testable with a fake
  factory; the real SPADE-platform implementation (T-0057) is decoupled from the FSM
  logic.

### Negative
- 10 states + two behaviours is more structure than ADR 0008's two-behaviours + shim;
  larger surface to implement and test (T-0055, T-0056). This is the cost of making the
  release cycle explicit.
- The periodic-tick fallback is **not** real event-driven release — it preserves the
  polling cost until `ChangeHandlerV2` lands (R8). `WAIT` isolates the future swap to a
  single state, but until then the OPA still polls on a tick.
- Agent-spawning from within an agent (OQ-5) needs SPADE platform access. If the
  platform exposes no direct spawn-from-agent API, `OrderAgentFactory` must use a
  workaround (R7, resolved in T-0057); the chosen approach is recorded here as a
  follow-up note (T-0053 follow-up, see T-0057).
  **Resolution (T-0057):** a running v2 `DigitalTwinAgent` exposes no direct
  spawn-from-agent API (no AMS / starter / registry reachable at run time), so
  the established SPADE workaround is used: the factory instantiates an
  `OrderAgent` and schedules `agent.start()` on the running event loop via
  `asyncio.create_task` (fire-and-forget). SPADE's `async.def start(auto_register=True)`
  connects to XMPP and runs `setup()` asynchronously; the handle is returned
  immediately and the FSM proceeds. Since the F-2 amendment (E-011, 2026-10-25)
  `DISPATCH` addresses the ensured Order Agent's JID directly, so the CFP is no
  longer discovery-based and there is no contact-provider round-trip before it;
  a small start delay is still tolerable because the flow is fire-and-forget
  (this tolerance is superseded by the F-3 amendment below).
  No new platform layer is introduced.
  **Interface coexistence:** the authoritative `OrderAgentFactory` Protocol in
  `utils/order_agent_factory.py` declares `ensure_order_agent(order) -> OrderAgent`
  (returns the handle, per this ADR's AC#1 / AC#3). Originally `states/release.py`
  kept an interim structural Protocol declaring `ensure_order_agent(order) -> None`
  and the FSM discarded the handle (CFP dispatch was discovery-based, not
  handle-based); the two Protocols coexisted with the concrete
  `SpadeOrderAgentFactory` satisfying both.
  **Amendment (F-2, E-011, 2026-10-25 — direct addressing of per-order Order
  Agents):** with per-order Order Agents the discovery-based `release_order` CFP no
  longer reliably reached the freshly created Order Agent. `states/release.py`'s
  Protocol was consolidated to `ensure_order_agent(order) -> Optional[OrderAgent]`
  (the `Optional` covers `pool`-mode factories and test fakes, which return `None`).
  `ENSURE_ORDER_AGENT` stages the returned handle on the FSM blackboard under
  `ensured_order_agent`, and `DISPATCH` passes it to `OrderReleaseSendCFP` as
  `receivers=[str(handle.jid)]`: the behaviour then replaces its discovery-LOOKUP
  pre-state with a `DirectAddressing` state (`states/initiator.py`) that addresses
  the CFP directly, without a contact-provider round-trip. With `receivers=None`
  the behaviour keeps the discovery-based LOOKUP (pool mode, test fakes).

  **Amendment (F-3, E-011, 2026-10-25 — awaited Order-Agent start before DISPATCH):**

  the live demo run (E-011, 2026-10-25) showed that with F-2's direct addressing a

  CFP sent right after `ENSURE_ORDER_AGENT` can be dropped: the Order Agent's

  behaviours were not yet registered when the first CFP arrived, and SPADE drops

  unmatched stanzas (no queue). The T-0057 fire-and-forget resolution above is

  therefore reversed: `ensure_order_agent` is now an `async` method that

  `await`s `agent.start()` before returning the handle, and `ENSURE_ORDER_AGENT`

  awaits the factory call before `DISPATCH` sends the CFP. Readiness gating stays

  behind the factory seam (a platform concern); the FSM states remain

  platform-agnostic. SPADE's `Agent._async_start` resolves only after the XMPP

  connection is established and `setup()` has registered all behaviours, which is

  exactly the readiness point where a CFP is matched instead of dropped. The

  `await` is deliberately unbounded (no `asyncio.wait_for` timeout): on an XMPP

  outage the release FSM may block, which is acceptable because the previous

  fire-and-forget behaviour was equally broken in that scenario.

  **AC#3 nuance:** "returns the existing handle" is expressed as
  *no-duplicate-creation idempotency* — the factory keeps
  a `dict[int, OrderAgent]` keyed by `Order.identification` and returns the same
  handle on a repeat call. Since the F-2 amendment the FSM itself consumes the
  staged handle for direct addressing (see above); the starter (T-0052) may
  additionally use it for bookkeeping. End-to-end SPADE verification (a real XMPP
  round-trip from `ENSURE_ORDER_AGENT` → `DISPATCH` → proposal) is deferred to
  T-0052 (M7, R7).
- R7 coupling: ADR 0012 / T-0052's `mapping_class_agents` must not pre-create Order
  Agents the OPA now creates on release. The starter maps order types to the OPA; the
  OPA spawns Order Agents via the factory during the release cycle.

### Follow-up
- T-0054 — `OrderPoolContext` extensions (`wip_state`, `priority_sequence`, `cursor`,
  `in_negotiation`).
- T-0055 — `states/release.py`, the 10-state FSM (this ADR's core).
- T-0056 — `OrderPoolInitBehaviour` + `OrderPoolReleaseFSMBehaviour`; remove the
  polling shim; rewire `OrderPoolAgent.setup()`.
- T-0057 — `OrderAgentFactory` + the SPADE-platform agent-spawning mechanism (resolves
  OQ-5; the chosen spawn approach — fire-and-forget `asyncio.create_task(agent.start())`
  on the running loop, no direct spawn-from-agent API — is recorded in the
  Negative Consequences above and is superseded by the F-3 amendment above).
- T-0052 (M7) — wires the restructured OPA end-to-end via the v2 `SimulationStarter`;
  ADR 0012 records the starter + the `mapping_class_agents` interaction (R7).
- Swap `WAIT`'s periodic-tick fallback to `ChangeHandlerV2` / Kafka when real event
  sources land (out of scope for E-008; `WAIT` is the swap point).
- After the v2 OPA is verified in a running simulation, archive v1
  `agent_control/order.py` + `behaviours/order/release.py` (unchanged from ADR 0008
  follow-up; separate post-epic step, explicit sign-off).

## Alternatives considered

| Alternative | Description | Rejected because |
|-------------|-------------|------------------|
| Keep ADR 0008 as-is (no FSM restructure) | Leave the polling shim + the implicit shim-feeds-queue / SendCFP-picks-next orchestration; keep the starter pre-creating Order Agents. | Leaves WIP regulation implicit and not event-ready; does not give the OPA the on-demand Order-Agent creation the E-008 re-plan requires; the T-0040 review challenges (explicit ConWIP drain loop, event-readiness) go unmet. |
| Fold negotiation into the release FSM (monolith) | One FSM that does prioritise, gate, CFP send, proposal evaluate, release. | ADR 0008 explicitly rejected the monolith. The two-behaviour negotiation split (`InitiatorSendCFPBehaviour` / `InitiatorEvaluateProposalsBehaviour`) is the right separation; the release FSM orchestrates *around* it via shared context (Decision 4). Folding it in re-creates the v1 problem ADR 0008 fixed. |
| Use a `DigitalTwinCyclicBehaviour` for the release cycle instead of an FSM with `WAIT` | Replace the polling shim with another cyclic behaviour that runs the release cycle each tick. | The polling shim being removed *is* the `DigitalTwinCyclicBehaviour`; replacing it with another cyclic behaviour preserves the polling cost, keeps the release cycle implicit (a loop body, not states), and is not event-ready (no single swap point). The FSM with a `WAIT` state makes the cycle explicit and isolates the future event-source swap. |
| Pre-create Order Agents in the starter (ADR 0008 hierarchy) | Keep the starter building Order Agents up front; the OPA negotiates with the existing ones. | The E-008 re-plan reverses this: Order Agents should be created on demand at release, not in bulk up front. Pre-creating them couples the starter to the order count and re-introduces the hierarchy ADR 0011 replaces. |
| Wait for `ChangeHandlerV2` before the FSM | Defer the restructure until the real event source is ready, so `WAIT` ships event-driven from day one. | Blocks the restructure on an unrelated service not in E-008 scope (same boundary as ADR 0008). The periodic-tick fallback makes the FSM functional now and the swap localised to `WAIT` later — the same rationale as ADR 0008's shim, but now isolated to one state instead of a whole cyclic behaviour. |
