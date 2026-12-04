# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# Order Pool Release — Config System

This document tracks the OPA release-config architecture across E-008
sub-tasks. A common mermaid diagram is enhanced step by step: each development
task (T-0044–T-0052) adds its piece to the diagram below.

## Diagram evolution

| Task  | Adds to diagram                                                          |
|-------|--------------------------------------------------------------------------|
| T-0044 | Initial diagram — config system across v2 layers (utils/ → agents/ → behaviours/ → states): ReleaseConfig + 5 sections + adapter + validation + release pipeline |
| T-0045 | `Order.urgent` → `UrgencyConfig` → `CompositeConfig` path              |
| T-0046 | `get_active_order_agents()` on `OrderPoolContext` (released & not completed) → `ACTIVE_ORDER_AGENTS` `WipMeasure` (T-0050); OPA supplies `order_agents` |
| T-0047 | `ReleaseConfig` container + `validated()` framework: per-section `validate(path)` → warning collection → strict-mode error; rev-2 sections `PriorityConfig` (renamed) + `InitConfig` added; unknown-key error path allocated to `from_dict` (T-0049) |
| T-0048 | `TerminationConfig` bounds + `ExecutionConfig` limit in release flow     |
| T-0049 | `from_dict`/`to_dict`/`from_yaml`/`to_yaml` adapter flow: `dataclasses.fields` introspection, criterion dispatch via `get_criterion_config` registry, unknown top-level key → error, known-but-ignored param → warning (strict → error), dict↔dataclass round-trip |
| T-0050 | `WipMeasure` enum (release_config.py) → `WipState.count(state_model, context)` (release_strategies.py) dispatching on three measures with data sources: `get_orders_in_progress` (default, ConWIP), `get_active_order_agents`, `get_value_added_process_executions` (PLAN) |
| T-0051 | `CriterionConfig` registry (`@register_criterion`), four subclasses, `CombinationMode`, `ReleaseDecision` with `next_review_time` |
| T-0052 | Launch path (ADR 0012): `main_v2.py` builds `ReleaseConfig.from_dict({...})` (ConWIP cap = `work_in_process`, `priority=urgency`, `init` seed+reconstruct, periodic-tick trigger fallback R8) + `SpadeOrderAgentFactory`; `SimulationStarterBicycleWorld` (v2 subclass; `MappingAgents` maps `ResourceAgent` only, omits order types R7) → `build_order_pool_agent(sm, rc, factory)` constructs `OrderPoolAgent` wired with config+factory (Decision 2, not via generic mapping) → `OrderPoolAgent.setup()`. `behaviours/testing/inject_cfp.py` (`WaitUntilSimStartedThenTriggerSupplyCFP`) fixes the `agents/resource.py` import. ADR 0012 records base/subclass + Decision 2 + R7 + lifecycle shell; launch-path subgraph added to the diagram |
| T-0053 | ADR 0011 lands (supersedes ADR 0008 in part — 10-state release FSM + on-demand Order-Agent creation); ADR 0010 rev 2 (`SequencingConfig`→`PriorityConfig`, +`InitConfig`); no diagram redraw — the to-be `states/release.py` sketch already holds the state graph |
| T-0054 | `OrderPoolContext` release-FSM state added (`agent_context/resource.py`): `wip_state` (`WipState`, default `RELEASED_ORDERS_IN_PROGRESS`), `order_agents`, `priority_sequence`, `cursor`, `in_negotiation` (set of `Order.identification`); `next_candidate()` (non-destructive advance, skips `in_negotiation`, `None` at end-of-sequence), `rebuild_priority_sequence(PriorityConfig)` (urgency / due_date None-last / fifo dispatch, resets cursor), `mark_in_negotiation` / `unmark_in_negotiation` (idempotent); `reset()` clears release-FSM state but preserves `wip_state` |
| T-0055 | `states/release.py` — 10 release FSM states (`DigitalTwinFSMState` subclasses) per the ADR 0011 graph: WAIT→UPDATE→PRIORITISE→NEXT_CANDIDATE→GATE_WIP→GATE_DUEDATE→ENSURE_ORDER_AGENT→DISPATCH→AWAIT_PROPOSAL→RELEASE_OR_DEFER; pure gate helpers `wip_cap`/`due_date_ok` (dispatch over the four `CriterionConfig` subclasses + `CombinationMode`); inline `OrderAgentFactory` Protocol; constructor-DI; lazy `OrderReleaseSendCFP` import in DISPATCH. Sketch reconciled: 9→10 states (ENSURE_ORDER_AGENT added), `capacity_control`→`wip_state.count`, base classes aligned to the implementation (WAIT/AWAIT_PROPOSAL `LinearState`; RELEASE_OR_DEFER `BranchingState`; no FINAL state) |
| T-0056 | `behaviours/order_pool.py` + `agents/order_pool.py` — release FSM wired into `OrderPoolAgent`: `OrderPoolInitBehaviour` (Step 0, one-shot INITIALISE→FINAL) + `OrderPoolReleaseFSMBehaviour` (10-state cyclic FSM, WAIT initial, 14 transitions) + reused `OrderReleaseEvaluateProposals`; polling shim `OrderPoolEnvInterfaceBehaviour` removed (file reduced to a deprecation stub); `setup()` wires init + release + evaluator; `_build_cfp`/`_read_proposal` bridge the FSM to the agent's CFP/negotiation state; `_NoOpOrderAgentFactory` default until T-0057 |
| T-0057 | `utils/order_agent_factory.py` — real `OrderAgentFactory` (authoritative Protocol, `ensure_order_agent(order) -> OrderAgent`) + `SpadeOrderAgentFactory` concrete (OQ-5 resolution: no direct spawn-from-agent API on a running `DigitalTwinAgent` → SPADE workaround `asyncio.create_task(OrderAgent(f"order_agent_<id>").start())` fire-and-forget on the running loop; idempotent `dict[int, OrderAgent]` keyed by `Order.identification`; lazy `OrderAgent` import keeps the module light; `agent_class` injectable so tests use a fake platform). `agents/order_pool.py`: `_NoOpOrderAgentFactory` kept as the no-SPADE default/fallback (real factory injected by the v2 SimulationStarter in T-0052, M7); NoOp docstring + warning updated. ADR 0011 Consequences record the chosen SPADE-`.start()` approach + the interface coexistence (real `-> OrderAgent` vs FSM's interim `-> None` Protocol; FSM discards the handle — CFP dispatch is discovery-based). Hierarchy reversal is now wired: OPA → OrderAgent (on demand at release) → SubOrderAgent (ADR 0008 surviving). End-to-end SPADE verification deferred to T-0052 |
| T-0058 | Live-run characterization — no diagram change. `main_v2.py` launched against pyjabber (in-memory, `localhost:5222`): blocked at IMPORT time by pre-existing env gaps (unrelated to E-008) — (A) 16 v2 modules `from ofact.helpers import setup_dual_logger` but it lives in `ofact/twin/utils.py:83`; (B) `ofact.settings` missing ~10 names v2 imports (`XMPP_*`, `CONTACT_PROVIDER_*`, `TIME_PROVIDER_*`). Run never reaches XMPP/R7. Expected-but-unhit downstream: pyjabber `:9090` is an admin webpage, not the Openfire REST `/plugins/restapi/v1/users` that `_register_agents` posts to; R7 — `MappingAgents` maps only `ResourceAgent` (6 v2 agent classes unported). Launch-path subgraph unchanged; characterization recorded in E-008 `progress.md` Log |
| T-0059 | Module-layout refactor (ADR 0013): `release_config.py` moved `utils/` → `config/`; `agent_context/` lifted `utils/agent_context/` → `agent_control_v2/agent_context/` (first-class package); 27 import paths updated; `release_strategies.py` stays in `utils/`; `agent_context/__init__.py` re-exports submodules (submodule-only, preserves test-time `WorkOrder`/`NegotiationProgress` injection); subgraph `UTILS` label corrected to `config/ + utils/ + agent_context/` |
| T-0060 | Docs sync to the T-0059 layout — `order_pool_release.md` T-0054 row + `OrderPoolContext` prose path `utils/agent_context/resource.py` → `agent_context/resource.py` (LAUNCH subgraph + T-0058 note already path-consistent, no change); `system_overview.md` first-diagram `U_CTX` lifted `utils/` → first-class `AGENT_CONTEXT` subgraph + new classDef + `Infrastructure layers` prose rewritten (agent_context/utils/services as three FSM-consumed peers + `config/` noted as the fourth first-class layer, ADR 0010); second-diagram `UTILS_CFG` subgraph relabelled `./utils — release_config.py` → `./config — release_config.py` (ID `UTILS_CFG` → `CFG`, `style` line updated) + `ReleaseConfig` prose `_utils/release_config.py_` → `_config/release_config.py_`; `agent_control_v2/AGENTS.md` "Per-agent state vs. stateless helpers" re-anchored to `agent_context/` (`resource.py`/`shared.py`/`order.py`); `v2-design-overview-diagrams.md` per-agent-state prose `utils/agent_context.py` → `agent_context/`. ~11 other v2 docs with stale `utils/agent_context.py`/`agent_context.py` refs deliberately deferred to T-0061 audit (out of `files:` scope) |

## Architecture diagram

```mermaid
flowchart TB
    subgraph SRC["📁 Configuration Source (external)"]
        direction LR
        YAML["config.yaml<br/>(optional, pyyaml)"]
        JSON["config.json / Python dict"]
    end

    subgraph SM["📁 State Model — sales.py"]
        ORDER["Order.urgent<br/>(urgency source, T-0045)"]
    end

    subgraph UTILS["📁 config/ (release_config) + utils/ (release_strategies) + agent_context/ (OrderPoolContext)"]
        direction TB
        subgraph ADAPT["Dict/JSON Adapter"]
            direction LR
            FROM_DICT["from_dict(data)<br/>dataclasses.fields introspect<br/>→ ReleaseConfig"]
            TO_DICT["to_dict() → dict<br/>(enums → .value)"]
            FROM_YAML["from_yaml(str)<br/>(pyyaml, optional)"]
            TO_YAML["to_yaml() → str<br/>(pyyaml, optional)"]
        end
        subgraph RC["ReleaseConfig (frozen @dataclass)"]
            direction LR
            TRIG["TriggerConfig"]
            CRIT["CriterionConfig<br/>(ABC)"]
            PRIORITY["PriorityConfig<br/>(rev 2)"]
            EXEC["ExecutionConfig<br/>max_simultaneously_released"]
            TERM["TerminationConfig<br/>max_simulation_time · max_released_orders"]
            INIT["InitConfig<br/>(rev 2)"]
        end
        subgraph VAL["Validation"]
            direction LR
            VALIDATE["validated(strict_warnings)<br/>→ ReleaseConfig"]
            ERR["unknown key → error"]
            WARN["ignored param → warning<br/>(strict → error)"]
        end
        DECIDE["ReleaseDecision<br/>quota · is_eligible<br/>next_review_time · reason"]
        subgraph WIP["📁 WIP measure — WipMeasure (release_config) → WipState (release_strategies)"]
            direction TB
            M_REL["RELEASED_ORDERS_IN_PROGRESS (default)<br/>WipMeasure · release_config.py"]
            M_ACTIVE["ACTIVE_ORDER_AGENTS<br/>WipMeasure · release_config.py"]
            M_OPEN["OPEN_OPERATIONS<br/>WipMeasure · release_config.py"]
            WSTATE["WipState.count(state_model, context)<br/>release_strategies.py · dispatches on WipMeasure"]
            Q_REL["StateModel.get_orders_in_progress()<br/>released + not delivered"]
            Q_ACTIVE["OrderPoolContext.get_active_order_agents()<br/>(over order_agents, T-0046/T-0054)"]
            Q_OPEN["Order.get_value_added_process_executions()<br/>where event_type.name == 'PLAN'"]
        end
        subgraph OPC["📁 OrderPoolContext — resource.py (T-0054)"]
            direction TB
            OPC_BOX["OrderPoolContext (T-0054)<br/>state: wip_state (WipState, default RELEASED_ORDERS_IN_PROGRESS)<br/>state: order_agents, priority_sequence, cursor<br/>state: in_negotiation (set of Order.identification)<br/>next_candidate() — skips in_negotiation, None at end<br/>rebuild_priority_sequence(PriorityConfig) — urgency/due_date/fifo<br/>mark/unmark_in_negotiation(order) — idempotent"]
        end
        subgraph CRIT_DETAIL["📁 CriterionConfig — ABC + registry + subclasses (release_config.py, T-0051)"]
            direction TB
            CTYPE["CriterionType (enum)"]
            REG["@register_criterion<br/>→ _CRITERION_REGISTRY"]
            GCI["get_criterion_config(type_str)"]
            IMM["ImmediateConfig<br/>(always eligible)"]
            PSD["PlannedStartDateConfig<br/>(planned start reached)"]
            CONW["ConWipConfig<br/>target_con_wip · wip_measure"]
            COMP["CompositeConfig<br/>mode · criteria · max_overload · urgency"]
            CMB["CombinationMode (enum)<br/>DUE_DATE_ONLY · STOCK_ONLY<br/>AND_STRICT · *_OVERRIDES_*"]
            URG["UrgencyConfig<br/>threshold (reads Order.urgent)"]
        end
    end

    subgraph AGENTS["📁 ./agents — order_pool.py"]
        direction LR
        SETUP["OrderPoolAgent.setup()<br/>consumes validated config"]
    end

    subgraph BEHAV["📁 ./behaviours — order_pool.py"]
        direction LR
        B_SEND["OrderReleaseSendCFP"]
        B_EVAL["OrderReleaseEvaluateProposals"]
    end

    subgraph STATES["📁 ./states — initiator.py"]
        direction LR
        S_SEND["SendCFP"]
        S_EVAL["EvaluateProposals"]
    end

    subgraph LAUNCH["📁 Launch path — main_v2.py → starter → OPA (T-0052, ADR 0012)"]
        direction TB
        MAIN["main_v2.py<br/>config dict → ReleaseConfig.from_dict → validated()"]
        SUB["SimulationStarterBicycleWorld<br/>MappingAgents: ResourceAgent only<br/>(omits order types — R7)"]
        BASE["SimulationStarter<br/>build_order_pool_agent(sm, rc, factory)"]
        FACT["SpadeOrderAgentFactory<br/>(OrderAgentFactory, T-0057)"]
    end

    YAML -->|yaml.safe_load| FROM_YAML
    FROM_YAML -->|from_dict| FROM_DICT
    JSON --> FROM_DICT
    ORDER -->|urgency source| CRIT
    FROM_DICT ==>|constructs| RC
    RC ==>|validates| VALIDATE
    VALIDATE -.->|validate(path) per section| TRIG
    VALIDATE -->|collects warnings| WARN
    WARN -.->|strict_warnings=True| ERR
    FROM_DICT -.->|unknown top-level key| ERR
    VALIDATE ==>|validated config| SETUP
    SETUP ==>|wires| B_SEND
    SETUP ==>|wires| B_EVAL
    SETUP -->|release cycle| DECIDE
    %% T-0054: OrderPoolContext release-FSM state (resource.py)
    SETUP -.->|order_agents| OPC_BOX
    OPC_BOX -.->|order_agents| Q_ACTIVE
    OPC_BOX -.->|wip_state| WSTATE
    M_REL -->|selects| WSTATE
    M_ACTIVE -->|selects| WSTATE
    M_OPEN -->|selects| WSTATE
    WSTATE -->|RELEASED_ORDERS_IN_PROGRESS| Q_REL
    WSTATE -->|ACTIVE_ORDER_AGENTS| Q_ACTIVE
    WSTATE -->|OPEN_OPERATIONS| Q_OPEN
    RC -.->|serialize| TO_DICT
    TO_DICT -->|to_yaml| TO_YAML
    TO_YAML -->|yaml.safe_dump| YAML

    %% T-0049: dict/YAML adapter — dataclasses.fields introspection + registry dispatch
    FROM_DICT -->|criterion.type → registry| GCI
    FROM_DICT -.->|known-but-ignored param| WARN
    TO_DICT -.->|from_dict(to_dict()) == cfg| FROM_DICT

    %% T-0051: CriterionConfig registry + subclasses + CombinationMode
    CRIT -->|subclass| IMM
    CRIT -->|subclass| PSD
    CRIT -->|subclass| CONW
    CRIT -->|subclass| COMP
    CTYPE -->|keys| REG
    REG --> IMM
    REG --> PSD
    REG --> CONW
    REG --> COMP
    GCI -->|lookup| REG
    COMP -->|mode| CMB
    COMP -->|urgency| URG
    ORDER -->|Order.urgent| URG
    CONW -.->|wip_measure| M_REL
    CRIT -.->|evaluated →| DECIDE

    %% T-0048: ExecutionConfig + TerminationConfig bound the release pipeline
    EXEC -.->|max released per cycle| SETUP
    TERM -.->|stop bounds| SETUP

    %% Compose: initiator states are composed into the release FSM behaviours
    S_SEND ==>|Compose| B_SEND
    S_EVAL ==>|Compose| B_EVAL

    %% T-0052: launch path — main_v2.py → starter → OPA (ADR 0012 Decision 2 + R7)
    MAIN -->|ReleaseConfig.from_dict| FROM_DICT
    MAIN -->|constructs| SUB
    MAIN -->|SpadeOrderAgentFactory()| FACT
    SUB -->|subclasses| BASE
    FACT -->|order_agent_factory injected| BASE
    BASE ==>|build_order_pool_agent(rc, factory)| SETUP

    classDef src fill:#fef3c7,stroke:#92400e,color:#78350f
    classDef sm fill:#e2e8f0,stroke:#475569,color:#1e293b
    classDef utils fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    classDef agents fill:#ede9fe,stroke:#6d28d9,color:#4c1d95
    classDef behav fill:#fee2e2,stroke:#991b1b,color:#7f1d1d
    classDef states fill:#dbeafe,stroke:#1e40af,color:#1e3a8a
    classDef launch fill:#dcfce7,stroke:#166534,color:#14532d

    class YAML,JSON src
    class ORDER sm
    class FROM_DICT,TO_DICT,FROM_YAML,TO_YAML,TRIG,CRIT,PRIORITY,EXEC,TERM,INIT,VALIDATE,ERR,WARN,DECIDE,M_REL,M_ACTIVE,M_OPEN,WSTATE,Q_REL,Q_ACTIVE,Q_OPEN,CTYPE,REG,GCI,IMM,PSD,CONW,COMP,CMB,URG,OPC_BOX utils
    class SETUP agents
    class B_SEND,B_EVAL behav
    class S_SEND,S_EVAL states
    class MAIN,SUB,BASE,FACT launch
```

**Layer mapping.** The diagram reflects the v2 layer split (see `system_overview.md`):
`utils/` (teal) holds the frozen `ReleaseConfig`, the dict/JSON adapter, validation,
and the `ReleaseDecision` value object; `agents/` (purple) holds
`OrderPoolAgent.setup()` which consumes the validated config and wires the release
FSM; `behaviours/` (red) holds the `OrderReleaseSendCFP`/`OrderReleaseEvaluateProposals`
FSM behaviours; `states/` (blue) holds the `SendCFP`/`EvaluateProposals` initiator
states composed into those behaviours. The launch path (green, T-0052) is the
`main_v2.py` → `SimulationStarterBicycleWorld` → `SimulationStarter` entry:
`main_v2.py` builds the `ReleaseConfig` via `from_dict`/`validated()` and a
`SpadeOrderAgentFactory`, constructs the v2 starter subclass, and
`build_order_pool_agent(sm, rc, factory)` constructs the `OrderPoolAgent` wired
with config + factory (ADR 0012 Decision 2; the OPA is NOT built via the generic
mapping — R7), flowing into `OrderPoolAgent.setup()`. The configuration source (amber) is external
to the package. The state model (slate) provides `Order.urgent` (T-0045) as the
urgency data source that the T-0051 `UrgencyConfig`/`CompositeConfig` criterion
reads; T-0045 adds the `Order.urgent` → `CriterionConfig` edge. T-0051 fills the
criterion subgraph: the `CriterionType` enum, the `@register_criterion` registry
(keyed by the enum's string value, read by `from_dict` in T-0049), the four
subclasses (`ImmediateConfig`, `PlannedStartDateConfig`, `ConWipConfig`,
`CompositeConfig`), the `CombinationMode` enum, and `UrgencyConfig` (threshold
reading `Order.urgent`, ADR 0010 rev 4). `ConWipConfig` references the `WipMeasure`
enum; `CompositeConfig` composes sub-criteria under a `CombinationMode`. The
`ReleaseDecision` carries `next_review_time` so a criterion defers re-check
(`ConWipConfig` at capacity) without the trigger knowing why (challenge 2);
evaluation happens in T-0055's GATE_WIP state, not in the config. T-0046 adds the
`OrderPoolContext.get_active_order_agents()` query (released & not completed)
feeding the `ACTIVE_ORDER_AGENTS` `WipMeasure` (T-0050); the OPA supplies the
`order_agents` population as the query input. T-0050 adds the `WipMeasure` enum
(in `release_config.py`) and the `WipState.count(state_model, context)` dispatcher
(in `release_strategies.py`) over the three measures — released-in-progress
(default, preserving ConWIP semantics), active order agents, and open operations
(remaining `PLAN` value-added process executions); `WipState` imports `WipMeasure`,
so the dependency is one-way `release_strategies → release_config`. T-0048 fills
the `ExecutionConfig` and `TerminationConfig` stubs: `ExecutionConfig` carries
`max_simultaneously_released` (default 1, preserving as-is one-release-per-cycle;
higher lets one trigger impulse release several orders until the WIP cap),
`TerminationConfig` carries `max_simulation_time` and `max_released_orders`
(`None` = no limit on that axis); both gate the release pipeline via `setup()`.
T-0049 adds the dict/JSON adapter: `ReleaseConfig.from_dict` walks the section
dataclasses via `dataclasses.fields` (so adding a field needs no adapter change),
dispatches the `criterion` section to the registered subclass via
`get_criterion_config` (T-0051 registry, not an if/elif ladder), rejects unknown
top-level keys as typos, and warns on known-but-ignored criterion params (raising
in strict mode); `to_dict` is the inverse (enums serialise to `.value`). Optional
`from_yaml` / `to_yaml` wrap the dict adapter via `pyyaml` only when it is already
importable — never a new dependency (ADR 0010 Decision 4). T-0054 adds the
`OrderPoolContext` release-FSM state (the per-agent context in
`agent_context/resource.py`): a `wip_state` field holding the configured
`WipState` (default `RELEASED_ORDERS_IN_PROGRESS`, preserving ConWIP), the
`order_agents` population the `ACTIVE_ORDER_AGENTS` measure reads, a
`priority_sequence` + `cursor` pair for non-destructive candidate iteration, and
an `in_negotiation` set of `Order.identification` for pessimistic WIP
reservation. `rebuild_priority_sequence(PriorityConfig)` dispatches urgency /
due_date (None-last) / fifo and resets the cursor; `next_candidate()` advances
the cursor, skipping orders in negotiation, returning `None` at end-of-sequence;
`mark_in_negotiation` / `unmark_in_negotiation` are idempotent. `reset()` clears
the release-FSM state but preserves the configured `wip_state` (a pure query
with no accumulated state).

## Release cycle (logical flow)

The architecture diagram above shows the **config system** — how a validated
`ReleaseConfig` reaches `OrderPoolAgent.setup()`. It does not show **what the
OPA does each cycle**. This section describes the logical release cycle and
where the five `ReleaseConfig` sections inject.

> **Not the implemented FSM, and not the superseded 8-state FSM.** The current
> OPA (ADR 0008 / E-006 T-0039) runs as two cyclic behaviours composing the v2
> initiator states `SendCFP` / `EvaluateProposals`. The 8-state FSM
> (`AWAIT_TRIGGER → … → SCHEDULE_NEXT_TRIGGER`) from
> `order_pool_agent_restructuring.md` is **superseded by ADR 0008**. The seven
> steps below are a **logical decomposition** of the release cycle, labelled
> by *concern*, not by implemented state classes. E-008 makes these decision
> points configurable (M3–M5) **and** delivers the 10-state release FSM that
> implements them (M6, T-0054–T-0057, ADR 0011); the to-be sketch further below
> is that FSM.

```mermaid
flowchart TD
    T["1. Trigger — new-Order event; optional initial tick"]
    U["2. Update order pool — env-interface polls SM into order_queue"]
    S["3. Select next order — pop one (no strategy yet)"]
    E["4. Evaluate release criteria — quota · is_eligible into ReleaseDecision"]
    N["5. Negotiate release — SendCFP then EvaluateProposals"]
    R["6. Release / Reject — set Order released or defer"]
    X["7. Schedule next trigger — loop back"]

    T --> U --> S --> E --> N --> R --> X --> T

    TC["TriggerConfig"] -.->|configures| T
    SC["PriorityConfig"] -.->|configures| S
    CC["CriterionConfig"] -.->|drives| E
    EC["ExecutionConfig"] -.->|configures| N
    XC["TerminationConfig"] -.->|configures| X
```

### Steps

1. **Trigger.** A new-Order event from ChangeHandlerV2 starts a release cycle;
   an optional initial bootstrap tick drains the existing queue at startup.
   Status: currently a cyclic polling shim (`OrderPoolEnvInterfaceBehaviour`,
   TODO switch to ChangeHandlerV2); target is event-based.
2. **Update order pool.** New unfinished Orders are intaken into
   `OrderPoolContext.order_queue` — driven by the event (target) or by the
   polling shim (today). No config injection. Status: implemented as polling;
   target is event-based via ChangeHandlerV2.
3. **Select next order.** Currently pops one Order FIFO from the queue, with no
   strategy. Status: thin (pop-one); `PriorityConfig` will make the selection
   configurable (e.g. `delivery_date_based_sequence`).
4. **Evaluate release criteria.** A gate that decides quota / `is_eligible` and
   produces a `ReleaseDecision` (with `reason`). Status: new gate; logic is
   hardcoded in `release_strategies.py` today and becomes configurable via
   `CriterionConfig` in E-008.
5. **Negotiate release.** `OrderReleaseSendCFP` dispatches a CFP to resource
   agents; `OrderReleaseEvaluateProposals` collects and evaluates proposals
   (v2 initiator states composed in). Status: implemented (v2 negotiation).
6. **Release / Reject.** On an accepted proposal the Order is released (status
   set), otherwise deferred or rejected, driven by the `ReleaseDecision` and
   the proposal result. Status: implemented.
7. **Return to wait-for-event.** The cycle returns to wait for the next
   new-Order event (or the next tick under the polling shim).
   `TerminationConfig` configures when the release loop stops. Status:
   implemented (loop); termination becomes configurable via E-008.

### Config injection points (ADR 0010)

- **TriggerConfig** → Step 1 — when/how the cycle fires.
- **PriorityConfig** → Step 3 — which Order is selected next.
- **CriterionConfig** → Step 4 — quota and eligibility into `ReleaseDecision`.
- **ExecutionConfig** → Step 5 — how the negotiation is executed.
- **TerminationConfig** → Step 7 — when the release loop stops.

---

## Alternative proposal — event-driven WIP-regulating release (to-be)

> **Scope note.** This is the to-be release flow, now an **E-008 deliverable**
> (M6, T-0054–T-0057). It restructures the OPA release flow (Step 0 initialise,
> event triggers, non-destructive pool iteration, two scoped gates, drain loop)
> — which ADR 0008 did not cover. **ADR 0011** (accepted, T-0053) records it as
> decision and supersedes ADR 0008 in part; **ADR 0010 rev 2** (T-0053) renamed
> `SequencingConfig` → `PriorityConfig` and added `InitConfig`. The concrete
> 10-state FSM is implemented in `states/release.py` (T-0055) and wired into
> `OrderPoolAgent` via `OrderPoolInitBehaviour` + `OrderPoolReleaseFSMBehaviour`
> (T-0056); the polling shim was removed. The "Release cycle (logical flow)"
> above is the minimal as-is subset the config system makes declarative.

### Goal

A simple, configurable order release agent that implements **WIP-regulating
release** (Lödding Ch. 16) instead of ad-hoc polling. One parameter set
(WIP cap + advance horizon) should reproduce Conwip-like behaviour; all other
variants are config, not code.

### As-is (current solution)

| Aspect         | Implementation today                                                |
|----------------|--------------------------------------------------------------------|
| Trigger        | Was polling via `OrderPoolEnvInterfaceBehaviour`; shim removed in T-0056 — now WAIT-state periodic-tick fallback (ChangeHandlerV2 TODO) |
| Pool handling   | pop one from `OrderPoolContext.order_queue`, FIFO                  |
| Sequence       | none (arrival order)                                               |
| Criteria       | single combined check quota · is_eligible                         |
| Outcome        | Release / Reject                                                   |
| Throughput     | one order per cycle                                                |
| Start-up       | implicit; no defined initial state                                |
| WIP accounting | not modelled explicitly                                            |

### To-be flow

```mermaid
flowchart TD
    I["0. Initialise — load known orders, build queue, reconstruct WIP"]
    T["1. Trigger — 4 release events or periodic tick"]
    U["2. Update pool — intake into order pool"]
    P["3. Prioritise pool — maintain release sequence"]
    C["4. Next candidate — iterate priority list"]
    G["5. Evaluate criteria — due date AND WIP (opt. workload balancing)"]
    N["6. Negotiate availability — CFP; reserve WIP"]
    R["7. Release or defer — book WIP, else keep in pool"]
    L{"8. Loop guard — candidates left? limit reached?"}
    X["Cycle end — WIP cap reached"]

    I --> C
    T --> U --> P --> C --> G
    G -->|pass| N --> R --> L
    G -->|"veto WIP (global)"| X
    G -->|"veto due date / load (order-specific)"| L
    L -->|continue| C
    L -->|done| X --> T

    S[("OrderPoolContext")]
    S -.- I
    S -.- U
    S -.- P
    S -.- G
    S -.- R

    IC["InitConfig"] -.->|configures| I
    TC["TriggerConfig"] -.->|configures| T
    PC["PriorityConfig"] -.->|configures| P
    CC["CriterionConfig"] -.->|drives| G
    EC["ExecutionConfig"] -.->|configures| N
    XC["TerminationConfig"] -.->|configures| L
```
Walk-through of the Flowchart
Nodes
0. Initialise — InitConfig
Runs exactly once at agent start-up, before any event can be processed.

Sub-stepAction0.1Load all known, unreleased orders from the environment into pool0.2Reconstruct wip_actual / wip_per_system from orders already on the shop floor0.3Bulk-build the priority queue over the whole pool (one-off sort)0.4Subscribe to release events (ChangeHandlerV2) before draining, so nothing is lost0.5Enter the loop at Step 4
Enters at Step 4, not Step 1 — no external event has occurred; the initial state itself is the trigger. This replaces the former synthetic "bootstrap tick".

1. Trigger — TriggerConfig
Wakes the agent. Four event-driven sources (Lödding 16.3):

EventMeaningOrder creatednew candidate entered the poolDue date reachednow ≥ planned start − advance horizonWIP drop on completionoutput occurred → capacity for new inputParameter changewip_cap or advance_horizon modified
A periodic tick stays configurable as fallback / reference behaviour. The completion event is the critical one — without it the release is not WIP-regulating.

2. Update pool
Pure intake: new or changed orders are written into OrderPoolState.pool (the planned order pool / Dispositionsbestand). No selection, no removal, no decision here — this separation keeps intake idempotent and replayable.

3. Prioritise pool — PriorityConfig
Maintains the release sequence over the pool. Incremental: newly arrived orders are inserted at their correct position, orders whose urgency changed are re-keyed. No full re-sort per cycle (that was the flaw of a once-sorted list).
Rules: FIFO · planned start date · slack. This is pre-release prioritisation — not a sequencing rule at a work system (Ch. 25).

4. Next candidate
Iterates the priority list and yields the next order for evaluation. Non-destructive — the order stays in the pool. This is what enables skipping a blocked head-of-line order and pulling forward the next feasible one.

5. Evaluate criteria — CriterionConfig
Two mandatory gates, AND-combined, plus an optional third:

GateCheckScopeVeto effectDue datenow ≥ planned start − advance horizonorder-specificskip → next candidateWIP capwip_actual + reserved < wip_capglobalend cycleWorkload balancing (opt.)WIP per work system vs. system limitorder-specificskip → next candidate
Output: ReleaseDecision(verdict, reason, scope). The scope field is what drives the two different outgoing edges — this is exactly the distinction the current quota · is_eligible check collapses.

6. Negotiate availability — ExecutionConfig
Sends a CFP to the resource agents = availability check. WIP is pessimistically reserved (in_negotiation) for the duration of the negotiation, so parallel negotiations cannot jointly overbook the WIP cap. Config: CFP timeout, proposal evaluation, reservation strategy.

7. Release or defer

OutcomeActionAcceptedorder released, WIP booked into wip_actual, reservation cleared, order removed from poolNot accepteddefer — order stays in pool, reservation released, decision recorded in last_decision
No reject: a valid order is never discarded. Discarding only on real cancellation.

8. Loop guard — TerminationConfig
Decides whether the drain continues: candidates left? max_releases_per_cycle reached? WIP cap hit? One trigger impulse may therefore release several orders — necessary because input must follow output.

Cycle end
Terminal state of the drain. The agent returns to the waiting state (→ 1. Trigger) and does nothing until the next event.

Edges worth noting


EdgeWhy it existsI → Cstart-up skips trigger and intake — state is already loadedG → X on WIP vetoglobal limit: no other candidate can pass either → abort immediately, no pointless iterationG → L on due-date/load vetoorder-specific limit: the next candidate may well pass → keep iteratingL → Cthe drain loopX → Tback to idle, wait for the next event
Side elements

OrderPoolState (cylinder, dotted): the single shared state object, touched by steps 0, 2, 3, 5 and 7. Holds pool, priority_queue, in_negotiation, wip_actual, wip_per_system, last_decision.
Config nodes (dotted arrows): the six injection points. Every behavioural variant — Conwip, workload control, immediate release, periodic release — is reachable by configuration alone; the flow itself stays unchanged.
### Key properties

- **Event-driven release** on four events (order creation, due-date reached,
  WIP drop on completion, parameter change); periodic tick remains as a
  configurable fallback.
- **Pool stays intact** — candidates are iterated and skipped, never
  destructively popped.
- **Two orthogonal gates with explicit scope**: due date (order-specific →
  skip) and WIP cap (global → end cycle).
- **Drain loop** — one impulse may release several orders until the WIP cap
  is reached.

### Deltas vs. current solution

| # | Topic       | As-is                     | To-be                                                          | Rationale                                                              |
|---|-------------|---------------------------|----------------------------------------------------------------|------------------------------------------------------------------------|
| 1 | Trigger     | polling / new order only  | + completion (WIP drop), + due date, + parameter change        | without the completion trigger the release is not WIP-regulating (16.3)|
| 2 | Pool access | pop one                   | iterate + skip, pool preserved                                | avoids head-of-line blocking; "pull forward next feasible order" (16.1.3)|
| 3 | Criteria    | quota · is_eligible merged | separate gates: due date / WIP / workload, each with scope     | different semantics: one skips the order, the other ends the cycle     |
| 4 | Outcome     | Release / Reject          | Release / Defer                                                | valid orders are never discarded; reject only on real cancellation     |
| 5 | Throughput  | 1 release per cycle       | release until WIP cap reached                                  | input must follow output (funnel/Wight)                               |
| 6 | Start-up    | implicit bootstrap tick   | explicit Step 0: Initialise (load pool, reconstruct WIP, bulk-build queue, subscribe, then drain) | first cycle otherwise evaluates the WIP cap against zero → over-release |
| 7 | Sequence    | none                      | maintained release sequence (PriorityConfig)                  | FIFO / planned start / slack as config                                 |
| 8 | Concurrency | undefined                 | pessimistic WIP reservation during CFP (`in_negotiation`)     | parallel negotiations must not overbook the WIP cap                   |
| 9 | Naming      | SequencingConfig          | PriorityConfig                                                | avoids collision with sequencing rules at the work system (Ch. 25)     |

### Configuration surface

| Config              | Step | Parameters                                                                  |
|---------------------|------|-----------------------------------------------------------------------------|
| `InitConfig`        | 0    | load_existing_orders, reconstruct_wip, drain_on_start, max_releases_on_start|
| `TriggerConfig`     | 1    | event set, periodic_period                                                  |
| `PriorityConfig`    | 3    | rule: FIFO / planned start / slack                                          |
| `CriterionConfig`   | 5    | wip_cap, advance_horizon, level of detail, gate combination                 |
| `ExecutionConfig`   | 6    | CFP timeout, proposal evaluation, reservation strategy                      |
| `TerminationConfig` | 8    | max_releases_per_cycle, abort conditions                                    |

Baseline config: central WIP regulation, no workload balancing, priority by
planned start date → Conwip + due-date criterion.

### Risks / open points

1. **WIP unit** — hours of work content vs. order count; affects `wip_cap`
   semantics and reconstruction in Step 0.2.
2. **Reservation release** — timeout policy if a CFP never answers (leak of
   `in_negotiation` entries).
3. **Event completeness** — does ChangeHandlerV2 reliably emit order
   completion, or is a derived event needed?
4. **Drain fairness** — should `max_releases_per_cycle` be mandatory to bound a
   single impulse?
5. **Migration** — as-is behaviour is reproducible as a config (periodic
   trigger, FIFO, `max_releases_per_cycle=1`) → allows A/B comparison against
   the new default.

### Relationship to E-008 / ADR 0010 / ADR 0011 / ADR 0008

- **ADR 0011 (OPA event-driven release FSM + on-demand Order-Agent creation,
  accepted, T-0053)** is the ADR that records this to-be proposal as decision
  and supersedes ADR 0008 in part. This section is the worked-out design source
  ADR 0011 cites; the ADR records the decisions, the concrete
  `states/release.py` sketch below is the reference detail, and the FSM
  sub-tasks T-0054–T-0057 implement it.
- **ADR 0008 (OPA v2 architecture, accepted; superseded in part by ADR 0011)**
  chose the two-behaviour split reusing v2 negotiation infra. ADR 0011 keeps
  that on the negotiation axis (`OrderReleaseSendCFP` /
  `OrderReleaseEvaluateProposals` survive, orchestrated around by the new
  release FSM) and replaces the polling shim + the implicit
  shim-feeds-queue / SendCFP-picks-next orchestration + the
  negotiate-with-existing OrderAgents hierarchy.
- **ADR 0010 (OPA config system, accepted; revision 2 via T-0053)** now
  defines six sections: `TriggerConfig`, `CriterionConfig`, `PriorityConfig`
  (renamed from `SequencingConfig`), `ExecutionConfig`, `TerminationConfig`,
  and the new `InitConfig` (Step 0). ADR 0010 rev 2 repoints its foundation
  reference from ADR 0008 to ADR 0011 as the now-current OPA architecture.
- **E-008 scope (re-scoped per the approved re-plan).** E-008 delivers BOTH
  the config system (M3–M5) AND the FSM restructure (M6, T-0054–T-0057). This
  section is the to-be design source for the FSM restructure, not a successor
  epic. The "Release cycle (logical flow)" above is the minimal as-is subset
  the config system makes declarative; the to-be flow below is what the FSM
  sub-tasks implement against that config surface.

### Implementation fit in v2 — states vs utils

> **Not a new layering.** This is the mandated v2 layer split
> (`agent_control_v2/AGENTS.md` "Layer split" table), and the `utils/` side
> already exists. The proposal adds the missing `states/release.py` that
> *delegates* to it.

**What already exists — the elaboration in `utils/`.** `utils/release_strategies.py`
(276 lines) is exactly the decision layer. Its own docstring (lines 1–5) says
it "split the v1 monolithic `release.py` by state, per ADR 0008."

- **Stateless pure functions** (no instances, no mutable state):
  `get_order_pool`, `delivery_date_based_sequence`, `update_order_pool`,
  `_make_release_plan`, `_get_unfinished_orders`.
- **Stateful control classes** (instances held in `OrderPoolContext`, each
  with `reset()`): `CapacityControl`/`ConWIPCapacityControl`/
  `NoCapacityControl` (the WIP gate), `Release`/`UrgencyBasedRelease`
  (the selection).

**What was missing — the overarching release state machine.** `states/`
held only `basic.py`, `common.py`, `initiator.py`, `participant.py`. The current
OPA wired two behaviours that compose the v2 initiator states `SendCFP` /
`EvaluateProposals`; the to-be flow had no state home. T-0055 (ADR 0011) adds it:
`states/release.py` with the 10 release states `WAIT`, `UPDATE`, `PRIORITISE`,
`NEXT_CANDIDATE`, `GATE_WIP`, `GATE_DUEDATE`, `ENSURE_ORDER_AGENT`, `DISPATCH`,
`AWAIT_PROPOSAL`, `RELEASE_OR_DEFER` (subclassing `LinearState` /
`BranchingState` from `states/basic.py`; `FinalState` is not used — termination
is wired at the behaviour level in T-0056).

**Clean contract — different jobs, one elaboration.** A state delegates to
`utils/`; it does not re-implement.

| Layer                         | Job                                          | To-be example                                                                 |
|-------------------------------|----------------------------------------------|-------------------------------------------------------------------------------|
| `states/release.py` (new)     | Control flow + transitions. Thin. No decisions.| `UpdatePool → Prioritise → NextCandidate → …`                                |
| `utils/release_strategies.py` (exists) | Decisions: pure fns + stateful control. | `update_order_pool()`, `delivery_date_based_sequence()`, `CapacityControl.new_release_allowed()` |

Example: the `EvaluateCriteria` state calls
`CapacityControl.new_release_allowed()` (held in `OrderPoolContext`),
branches on the result, and transitions; the WIP accounting stays in `utils/`
where it already is and is already testable.

**Stable core across as-is → to-be.** The `utils/release_strategies.py`
content survives almost unchanged; only the *orchestration* shifts
(behaviours → a release state machine). E-008 configures the `utils/` side:
`PriorityConfig` selects `delivery_date_based_sequence` vs. slack;
`CriterionConfig` feeds `CapacityControl`. So this proposal is mostly a new
`states/release.py` + rewire, not a rewrite of the strategy logic.

**Two-gate nuance (Step 5).** `BranchingState` is binary (primary/secondary),
but Step 5 has two orthogonal gates with different scope → two sequential
branching states, not one:

- **Gate A — global WIP cap:** primary → continue to Gate B; secondary →
  `FinalState` (end cycle).
- **Gate B — order-specific due date / load:** primary → `Negotiate`;
  secondary → `LoopGuard` (skip this candidate).

**The collision is NOT the states/utils split — it's the overarching FSM.**
Splitting states vs utils is the mandated pattern and is fine; introducing an
overarching `release` state machine reopens **ADR 0008** (which chose the
two-behaviour split to avoid exactly that) and needs a superseding ADR. The
layering this section describes is correct; the *existence* of the overarching
FSM is the decision to re-take.

### Concrete state sketch — `states/release.py`

> **Implemented in T-0055** (`states/release.py`, 42 tests in
> `tests/test_release_states.py`). The sketch below is reconciled with the
> implementation: ENSURE_ORDER_AGENT is included, the WIP gate delegates to
> `wip_state.count` (not `capacity_control`), and the base classes match the
> code (WAIT/AWAIT_PROPOSAL are `LinearState`; RELEASE_OR_DEFER is
> `BranchingState`; there is no `FINAL` state — termination is wired at the
> behaviour level in T-0056).

**Two behaviours (driven by the one-shot constraint).**
`OneShotDigitalTwinFSMBehaviour` (`behaviours/basic.py:114`) explicitly forbids
cycles (line 124: "Cycles are not allowed and must be avoided by design"). The
drain loop (Step 8 → 4) is a cycle, so the release flow can't be one-shot. It
splits into:

| Behaviour                       | Base                              | States                 | Why                                                    |
|---------------------------------|-----------------------------------|------------------------|--------------------------------------------------------|
| `OrderPoolInitBehaviour`        | `OneShotDigitalTwinFSMBehaviour`  | `INITIALISE → FINAL`   | Step 0 runs once, acyclic → fits one-shot              |
| `OrderPoolReleaseFSMBehaviour`  | `DigitalTwinFSMBehaviour` (base)  | 10 release states + drain loop | drain loop is a cycle → not one-shot                   |

**Not a `CyclicBehaviour`.** This is the as-is → to-be shift. The v2 behaviour
taxonomy (`behaviours/basic.py`) has two non-interchangeable bases:

- `DigitalTwinCyclicBehaviour` (`CyclicBehaviour`) — re-calls `run()` each
  iteration. **This is the polling mechanism.**
- `DigitalTwinFSMBehaviour` (`FSMBehaviour`) — state machine; transitions via
  `set_next_state` between named states. **Not re-execution, a transition graph.**

The to-be is the latter — an FSM whose `WAIT` state waits for an event (or, in
the periodic fallback, a tick). The polling `OrderPoolEnvInterfaceBehaviour`
(`DigitalTwinCyclicBehaviour`) is **removed**. The v2 already uses FSM+`Idle`
instead of `CyclicBehaviour` for "wait then act": `InitiatorEvaluateProposalsBehaviour`
(`initiator.py:126`) uses an `Idle` state with `TickRequest`, not `CyclicBehaviour`.
The to-be release FSM reuses exactly that established pattern.

**States (release FSM).**

| State              | Base class        | Job (delegates to `utils/`)                       | Config                          | Transitions                              |
|--------------------|-------------------|---------------------------------------------------|---------------------------------|------------------------------------------|
| `WAIT`             | `LinearState`     | await next trigger (periodic tick / event)         | `TriggerConfig`                 | →`UPDATE`                                |
| `UPDATE`           | `LinearState`     | reset per-cycle release counter                    | —                               | →`PRIORITISE`                            |
| `PRIORITISE`       | `LinearState`     | `rebuild_priority_sequence(PriorityConfig)`        | `PriorityConfig`                | →`NEXT_CANDIDATE`                        |
| `NEXT_CANDIDATE`   | `BranchingState`  | `next_candidate()` (non-destructive cursor)        | —                               | primary→`GATE_WIP`, secondary→`WAIT`     |
| `GATE_WIP`         | `BranchingState`  | `wip_state.count(state_model, ctx)` vs `wip_cap`   | `CriterionConfig` (wip_cap)     | primary→`GATE_DUEDATE`, secondary→`WAIT` |
| `GATE_DUEDATE`     | `BranchingState`  | `due_date_ok(criterion, order, current_time)` (pure fn) | `CriterionConfig` (advance) | primary→`ENSURE_ORDER_AGENT`, secondary→`NEXT_CANDIDATE` |
| `ENSURE_ORDER_AGENT` | `LinearState`   | `factory.ensure_order_agent(order)`                | —                               | →`DISPATCH`                              |
| `DISPATCH`         | `LinearState`     | `cfp_builder(order)`; `mark_in_negotiation`; launch `OrderReleaseSendCFP` | `ExecutionConfig` | →`AWAIT_PROPOSAL` |
| `AWAIT_PROPOSAL`   | `LinearState`     | `proposal_reader(order)` → `proposal_accepted`     | `ExecutionConfig` (timeout)     | →`RELEASE_OR_DEFER`                      |
| `RELEASE_OR_DEFER` | `BranchingState`  | `unmark_in_negotiation`; on accept increment `released_this_cycle` | `ExecutionConfig` (max) | primary→`NEXT_CANDIDATE`, secondary→`WAIT` |

**Transition graph.**

```mermaid
flowchart TD
    WAIT["WAIT (LinearState)"] -->|tick / event| UPDATE["UPDATE"]
    UPDATE --> PRIORITISE["PRIORITISE"]
    PRIORITISE --> NEXT_CANDIDATE["NEXT_CANDIDATE"]
    NEXT_CANDIDATE -->|candidate| GATE_WIP["GATE_WIP"]
    NEXT_CANDIDATE -->|exhausted| WAIT
    GATE_WIP -->|count < cap| GATE_DUEDATE["GATE_DUEDATE"]
    GATE_WIP -->|cap reached| WAIT
    GATE_DUEDATE -->|due ok| ENSURE_ORDER_AGENT["ENSURE_ORDER_AGENT"]
    GATE_DUEDATE -->|skip| NEXT_CANDIDATE
    ENSURE_ORDER_AGENT --> DISPATCH["DISPATCH"]
    DISPATCH --> AWAIT_PROPOSAL["AWAIT_PROPOSAL"]
    AWAIT_PROPOSAL -->|proposal read| RELEASE_OR_DEFER["RELEASE_OR_DEFER"]
    RELEASE_OR_DEFER -->|released < max| NEXT_CANDIDATE
    RELEASE_OR_DEFER -->|cap reached| WAIT
```

**Example state — house style.** Matches the initiator pattern exactly:
constructor takes targets, `run()` reads `self.agent.<context>`, delegates to a
`utils/` collaborator, branches.

```python
class GateWipState(BranchingState):
    """Global WIP gate — delegates to ``wip_state``, ends the cycle on cap."""

    def __init__(self, criterion: CriterionConfig):
        super().__init__(primary_state=GATE_DUEDATE, secondary_state=WAIT)
        self._criterion = criterion

    async def run(self) -> None:
        cap = wip_cap(self._criterion)  # None = no WIP gate
        if cap is None:
            self._goto_primary()
            return
        ctx = self.agent.context
        count = ctx.wip_state.count(self.agent.state_model, ctx)
        if count < cap:
            self._goto_primary()  # → GATE_DUEDATE
        else:
            self._goto_secondary()  # → WAIT (cycle ends, wait for WIP drop)
```

`self.agent.context` (`OrderPoolContext`) holds the `wip_state` (`WipState`,
T-0054/T-0050); the pure helper `wip_cap(criterion)` extracts the configured cap
from the `CriterionConfig` (handles `ConWipConfig` and `CompositeConfig`
overload via `CombinationMode`). The state itself stays a thin transition.

**Two honest notes.**

1. **Negotiation stays separate (ADR 0008 honored).** `DISPATCH` launches the
   existing one-shot `OrderReleaseSendCFP`; `AWAIT_PROPOSAL` reads the result
   the separate cyclic `OrderReleaseEvaluateProposals` writes into
   `negotiation_progress`. The release FSM orchestrates around the negotiation
   via shared context — it does **not** fold `SendCFP`/`EvaluateProposals` in.
   That folding is the monolith ADR 0008 rejected.
2. **Step 5 = two states, not one.** `BranchingState` is binary, but the two
   gates have different scope: `GATE_WIP` (global → end cycle) and
   `GATE_DUEDATE` (order-specific → skip). Two sequential branching states, as
   tabled above.


