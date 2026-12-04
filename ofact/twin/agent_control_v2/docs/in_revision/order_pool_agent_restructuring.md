<!-- This file was developed with AI assistance. -->

> **IN REVISION — superseded by ADR 0008.** This draft is quarantined: it
> contradicts the accepted
> [ADR 0008 — Order Pool Agent v2 architecture](../../../../../docs/architecture/adr/0008-order-pool-agent-v2.md)
> (status: accepted) and was not implemented. Historical reference only; do
> not use as a current spec.
>
> Contradictions (per ADR 0008):
> - **Agent hierarchy:** draft has the OPA directly create SubOrderAgents;
>   ADR 0008: the OPA negotiates via CFP/Proposal with existing OrderAgents,
>   which create SubOrderAgents.
> - **Strategy terminology:** draft introduces a new config framework
>   (`CriterionConfig`/`CompositeRelease`/`ReleaseDecision`/`OrderSequencing`/
>   `ReleaseConfig`/registry/YAML); ADR 0008 keeps the v1 class names, split by
>   state into stateless pure functions and stateful classes
>   (`CapacityControl`, `Release`) in `utils/release_strategies.py`.
> - **Behaviour structure:** draft proposes a monolithic
>   `OrderPool(FSMBehaviour)` with 8 states in the v1 package; ADR 0008 chooses
>   two FSM behaviours + an env-interface shim in the v2 package, v1 frozen.
> - **Language:** draft is mostly German; repo standard is English (only
>   arc42/ADR are authoritative).
>
> Relocated from `ofact/twin/agent_control_v2/docs/order_pool_agent_restructuring.md`
> on 2026-10-05 (E-008 follow-up, user-approved; per the package-local
> `in_revision/` quarantine convention — see `in_revision/README.md`). The
> original draft text follows below unchanged for history.

## Unterschiede: Entwurf vs. ADR 0008

| #  | Aspekt                 | Entwurf (dieses Dokument)                                                                                                                                                                                                                                                                                           | ADR 0008 (accepted)                                                                                                                                                                                                                                                                                                      |
|----|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1  | Agentenhierarchie      | OPA → SubOrderAgent direkt; OPA "erzeugt" OrderAgents (`ENSURE_ORDER_AGENT`, `RELEASE_ORDER`, `PUSH_ORDER` states, Zeile 42, 54)                                                                                                                                                                                    | OPA → OrderAgent (CFP/Proposal); OrderAgent erzeugt SubOrderAgent. OPA verhandelt mit bestehenden OrderAgents, erzeugt keine (Zeile 29, 75–84)                                                                                                                                                                           |
| 2  | Verhalten-Struktur     | Ein monolithischer `OrderPool(FSMBehaviour)` mit 8 FSM-Zuständen (`AWAIT_TRIGGER … PUSH_ORDER … SCHEDULE_NEXT_TRIGGER`), Zeile 49–61, 641                                                                                                                                                                           | Zwei FSM-Behaviours + Shim: `OrderReleaseSendCFP` (one-shot) + `OrderReleaseEvaluateProposals` (cyclic) + `OrderPoolEnvInterface`. Single-behaviour-Alternative explizit abgelehnt (Zeile 160)                                                                                                                           |
| 3  | Strategie-Terminologie | Neue Framework-Klassen: `CriterionType`/`CombinationMode`/`TriggerMode` Enums, `CriterionConfig` ABC, `ReleaseDecision`, `ReleaseCriterion`+`CompositeRelease`, `OrderSequencing`+`AttributeBasedSequencing`, `WipMeasure`/`WipState`, `ReleaseConfig`, Registry `register_criterion`, YAML-Adapter (Zeile 159–627) | Keine davon. Übernimmt v1-Klassennamen, geteilt nach Zustand: stateless → Pure Functions (`get_order_pool`, `delivery_date_based_sequence`); stateful → Klassen (`CapacityControl`/`ConWIPCapacityControl`/`NoCapacityControl`, `Release`/`UrgencyBasedRelease`) in `utils/release_strategies.py` (Zeile 47–57, 105–114) |
| 4  | Code-Ort               | `ofact/twin/agent_control/behaviours/planning/release/` (v1-Paket!): `config.py`, `decision.py`, `wip.py`, `strategies.py`, `states.py`, `order_pool.py` (Zeile 751) — ein v1-Refactor                                                                                                                              | `ofact/twin/agent_control_v2/`: `agents/order_pool.py`, `behaviours/order_pool.py`, `behaviours/order_pool_env_interface.py`, `utils/release_strategies.py`, `utils/agent_context/resource.py` (Zeile 8–12). v1 eingefroren                                                                                              |
| 5  | Per-Agent-State        | State im Behaviour-Instanz: `self._config`, `self._criterion`, `self._sequencing`, `self._trigger` (Zeile 643–648). Kein Context-Dataclass                                                                                                                                                                          | `OrderPoolContext`-Dataclass in `utils/agent_context/resource.py` hält `order_queue`, `capacity_control`, `release_strategy`, `sequence_creation`, `orders_limit`, `target_con_wip` (Zeile 92–103). State am Agent, nicht am Behaviour                                                                                            |
| 6  | Trigger / Order-Intake | `TriggerConfig` mit `TriggerMode` (PERIODIC/EVENT_BASED/…), `advance_time_when_idle` treibt `AWAIT_TRIGGER`-State; offene Frage §10.5 "Wer meldet order_completion?" (Zeile 273–297, 766)                                                                                                                           | Temporärer Env-Interface-Shim (dünnes cyclic Behaviour, spiegelt v1 `EnvInterfaceBehaviour`), `# TODO: switch to ChangeHandlerV2`. Echte Event-Quelle = `ChangeHandlerV2`, separates Epic (Zeile 86–90, 148)                                                                                                             |
| 7  | Verhandlungs-Protokoll | Direkter Aufruf: `order.release(...)`, "Push der inform-Nachricht" (Zeile 42). Kein CFP/Proposal                                                                                                                                                                                                                    | CFP/Proposal über v2-Infrastruktur (`InitiatorSendCFPBehaviour`/`InitiatorEvaluateProposalsBehaviour`), OPA bewertet Proposals und sendet accept (Zeile 75–84)                                                                                                                                                           |
| 8  | Sprache                | Überwiegend Deutsch                                                                                                                                                                                                                                                                                                 | Englisch (repo-Standard)                                                                                                                                                                                                                                                                                                 |
| 9  | Status                 | Undated Entwurf, keine Status-Zeile, endet mit offener Frage. Referenziert ADR 0008 nicht                                                                                                                                                                                                                           | `Status: accepted`, `Date: 2026-09-22`. Autoritativ                                                                                                                                                                                                                                                                      |
| 10 | Bug-Fix-Liste          | 13 konkrete v1-Befunde (ConWIP zählt Agentennamen, `target_con_wip: None` TypeError, stummer No-Op-Setter, …) + 6-Phasen-Migrationsplan (Zeile 34, 761)                                                                                                                                                             | Keine Bug-Liste; v1-Cleanup als separater post-epic Schritt mit sign-off (Zeile 150–152)                                                                                                                                                                                                                                 |

## Herausforderungen: konzeptionelle Divergenzen zu ADR 0008 + T-0038

The 10 points below are **conceptual design ideas** in this draft that diverge
from the accepted ADR 0008 and the already-green T-0038 code. They are not bugs
— some could be valuable future enhancements, but adopting them would require
superseding ADR 0008 and reworking T-0038 deliverables (47 passing tests).

### 1. Strategy model: `ReleaseCriterion` ABC vs. state-based split
- **Draft:** Every criterion is a class implementing
  `ReleaseCriterion.evaluate(pool, wip_state, current_time) → ReleaseDecision`.
  Unified interface for all criteria.
- **ADR 0008 + T-0038:** Split by state — stateless pure functions
  (`get_order_pool`, `delivery_date_based_sequence`) + stateful classes
  (`CapacityControl`/`ConWIPCapacityControl`, `Release`/`UrgencyBasedRelease`).
  No unifying ABC.
- **Challenge:** Adopting the ABC would require reworking T-0038's state-based
  split, which is already green.
- **Configurability:** The ABC is a structural prerequisite for config-driven
  strategy selection (a registry maps a config key to a `ReleaseCriterion`
  subclass). Without it, strategy choice is code-level (subclass in
  `setup()`), not data-configurable. However, the existing `CapacityControl`/
  `Release` ABCs in T-0038 already provide per-role pluggability; the unified
  cross-role ABC only adds value once a config system (challenge 4) lands.
- **Classification:** deferred. ADR 0008 Follow-up already lists extracting a
  shared `ReleaseStrategy` protocol "if future release strategies diverge in
  signature"; the two v1 variants don't diverge yet, so a full ABC is premature.
  Revisit when a third release strategy with a different call signature lands.

### 2. Decoupling via `ReleaseDecision` (quota + is_eligible + next_review_time)
- **Draft:** Criterion returns a frozen `ReleaseDecision` dataclass: `quota`,
  `is_eligible` callable, `next_review_time`. The criterion reports *when*
  conditions might change; only the trigger owns the clock. Quote:
  *"next_review_time ist der Kern der Entkopplung"*.
- **ADR 0008 + T-0038:** `CapacityControl` directly decides capacity; `Release`
  directly decides release. No intermediate `ReleaseDecision` object; no
  `next_review_time` mechanism.
- **Challenge:** `next_review_time` is a clean decoupling idea — criterion
  doesn't set the clock, just reports the earliest interesting time. Not present
  in T-0038.
- **Configurability:** `next_review_time` makes the criterion's check frequency
  independently configurable per criterion, decoupled from the poll interval.
  T-0038's hardcoded polling (fixed cyclic interval) is not configurable per
  criterion.
- **Classification:** valid. Decoupling check timing from the criterion is a real
  modularity gain; becomes important once the env-interface shim is replaced by
  ChangeHandlerV2 (event-driven scheduling). Worth a future ADR.
- **Integration path:** Extends ADR 0008 decisions 2 and 3 (the two FSM
  behaviours and the env-interface shim consult `next_review_time` instead of
  polling every cycle). New ADR required before implementation. T-0038/T-0039
  files changed: `utils/release_strategies.py` (criterion return type becomes
  `ReleaseDecision`), `behaviours/order_pool.py`
  (`OrderReleaseEvaluateProposals` consults `next_review_time`),
  `behaviours/order_pool_env_interface.py` (shim schedules next check).
  Blocked by: none — can be pursued independently of the config system.

### 3. `WipState` + `WipMeasure` enum (3 WIP measures)
- **Draft:** `WipState` dataclass (`orders_in_progress`,
  `active_order_agents`, `open_operations`) + `WipMeasure` enum
  (`RELEASED_ORDERS_IN_PROGRESS`, `ACTIVE_ORDER_AGENTS`,
  `OPEN_OPERATIONS`). Read-only snapshot per trigger; no criterion keeps its
  own books.
- **ADR 0008 + T-0038:** `OrderPoolContext` has `order_queue`,
  `dispatched_orders`, `active_order_agents` as plain fields. No `WipState`
  abstraction, no `WipMeasure` enum, no snapshot concept.
- **Challenge:** The `WipState` + `WipMeasure` approach makes WIP measurement
  pluggable. T-0038 hardcodes the ConWIP measure.
- **Configurability:** The `WipMeasure` enum makes the WIP measurement directly
  configurable — a single enum field switches between the three measures.
  T-0038 hardcodes ConWIP (implicit in `ConWIPCapacityControl`); switching the
  measure requires code changes, not a config change.
- **Classification:** valid. Pluggable WIP measurement is a real modularity
  improvement; ConWIP-only scope is sufficient for the current two v1 variants,
  but a second capacity strategy would need it.
- **Integration path:** Supersedes ADR 0008 decisions 4 and 5 (WIP measurement
  moves from plain `OrderPoolContext` fields into a `WipState` snapshot +
  `WipMeasure` enum). New ADR required before implementation. T-0038/T-0039
  files changed: `utils/release_strategies.py` (`CapacityControl` consumes
  `WipState` + `WipMeasure` instead of hardcoded `order_queue` length),
  `utils/agent_context/resource.py` (`OrderPoolContext` exposes `WipState`
  instead of bare fields). Blocked by: open point 3 (`get_active_order_agents()`
  needed for the `ACTIVE_ORDER_AGENTS` measure).

### 4. Config-driven: frozen `ReleaseConfig` + typed sub-configs + YAML adapter + validation
- **Draft:** `ReleaseConfig` (frozen dataclass) with `TriggerConfig`,
  `CriterionConfig`, `SequencingConfig`, `ExecutionConfig`,
  `TerminationConfig`. `validated()` method, unknown keys → error, ignored
  params → warning, `release_config_to_dict()` for experiment
  reproducibility. Composition + registry decorator (4 criteria × 5 modes ≠ 20
  classes).
- **ADR 0008 + T-0038:** Strategy instances created directly in
  `OrderPoolContext`. No config dataclass, no YAML adapter, no validation, no
  registry.
- **Challenge:** The config system is the largest conceptual addition. It
  enables parameter studies and fail-fast validation, but adds significant
  infrastructure not in T-0038.
- **Configurability:** This IS the configurability challenge. The frozen
  dataclass + typed sub-configs + YAML adapter + validation makes release
  behavior data-configurable (parameter studies via `replace()`, YAML for
  experiment files). T-0038 is code-configurable only (strategy instances
  built in `setup()`).
- **Classification:** valid. A config dataclass with validation is a real
  improvement for parameter studies and fail-fast behavior. The current
  T-0038 approach (direct instantiation in `OrderPoolContext`) works for
  the two v1 variants but doesn't scale to configurable experiments.
- **Integration path:** Supersedes ADR 0008 decisions 4 and 5 (strategy
  instances move from direct `OrderPoolContext` construction to a
  `ReleaseConfig`-driven factory). New ADR required before implementation.
  T-0038/T-0039 files changed: new `utils/release_config.py`
  (`ReleaseConfig` + sub-configs + validation + YAML adapter),
  `agents/order_pool.py` (`setup()` builds `OrderPoolContext` from config
  instead of direct args), `utils/agent_context/resource.py`
  (`OrderPoolContext` constructed from `ReleaseConfig`). Blocked by: open
  points 2 and 3 (priority attribute and `get_active_order_agents()` needed
  to validate the config system end-to-end).

### 5. Combination modes (5 modes for composing criteria)
- **Draft:** 5 modes — `DUE_DATE_ONLY`, `STOCK_ONLY`, `AND_STRICT`,
  `PRIORITY_OVERRIDES_STOCK`, `STOCK_OVERRIDES_PRIORITY`. `CompositeConfig`
  composes criteria; `CompositeRelease` delegates to sub-criteria.
- **ADR 0008 + T-0038:** Single strategy per role — `UrgencyBasedRelease` is the
  only release; `ConWIPCapacityControl` / `NoCapacityControl` are the only
  capacity controls. No composition.
- **Challenge:** Supporting multiple criteria with different combination
  semantics is a real capability gap in T-0038.
- **Configurability:** The 5 combination modes (`CombinationMode` enum) make
  criterion composition directly data-configurable — a single enum field
  switches how criteria are combined. However, with only 2 v1 variants
  (`UrgencyBasedRelease` + `ConWIPCapacityControl`) and no second criterion
  type, there is nothing to compose; the modes add infrastructure without a
  consumer.
- **Classification:** deferred. The 5 combination modes depend on the config
  system (challenge 4) and the `ReleaseCriterion` ABC (challenge 1); both
  are prerequisites. With only `UrgencyBasedRelease` +
  `ConWIPCapacityControl` in scope, composition adds infrastructure without
  a consumer. Revisit after the config system lands and a second criterion
  type is needed.

### 6. FSM: single `OrderPool` FSMBehaviour vs. two behaviours reusing v2 negotiation infra
- **Draft:** Single `OrderPool` FSMBehaviour with 8 states (`AWAIT_TRIGGER →
  UPDATE_ORDER_POOL → EVALUATE_RELEASE_CRITERIA → SELECT_NEXT_ORDER →
  ENSURE_ORDER_AGENT → RELEASE_ORDER → PUSH_ORDER → SCHEDULE_NEXT_TRIGGER`).
  Inner loop releases up to `quota`/`max_releases_per_trigger` per trigger.
- **ADR 0008 + T-0039:** Two FSM behaviours — `OrderReleaseSendCFP` (one-shot)
  + `OrderReleaseEvaluateProposals` (cyclic) — subclassing
  `InitiatorSendCFPBehaviour` / `InitiatorEvaluateProposalsBehaviour`. ADR 0008
  explicitly rejected the single-behaviour alternative (see ADR 0008
  Alternatives).
- **Challenge:** The draft's FSM doesn't reuse the v2 negotiation base classes
  at all. This is the most direct conflict with ADR 0008.
- **Configurability:** The single-behaviour FSM doesn't add configurability —
  it hardcodes the negotiation flow in one place. ADR 0008's two-behaviour
  split (`OrderReleaseSendCFP` + `OrderReleaseEvaluateProposals`) is more
  configurable because each phase can be independently subclassed or swapped.
- **Classification:** superseded. ADR 0008 explicitly rejected the
  single-behaviour alternative in its Alternatives table; T-0039 implements
  the two-behaviour split (`OrderReleaseSendCFP` one-shot +
  `OrderReleaseEvaluateProposals` cyclic) reusing the v2 negotiation base
  classes. The draft's FSM doesn't reuse v2 infra at all — fundamental
  conflict, not an enhancement.

### 7. File structure: `release/` subpackage (7 files) vs. `utils/release_strategies.py` + `agent_context/`
- **Draft:** `release/` subpackage: `__init__.py`, `config.py`, `decision.py`,
  `wip.py`, `strategies.py`, `states.py`, `order_pool.py`.
- **ADR 0008 + T-0038:** `utils/release_strategies.py` (276 lines) +
  `OrderPoolContext` in `agent_context/resource.py`.
- **Challenge:** The draft proposes more files (stronger separation of
  concerns) but doesn't follow the v2 `AGENTS.md` layer split (`utils/` for
  strategies + context, `behaviours/` for FSM).
- **Configurability:** File structure doesn't affect runtime configurability.
  The `release/` subpackage mixes config, strategies, states, and FSM in one
  folder, which would actually make configuration harder to find and change.
- **Classification:** superseded. The v2 `AGENTS.md` layer split mandates
  `utils/` for strategies + context and `behaviours/` for FSM. The draft's
  `release/` subpackage (7 files mixing config, strategies, states, and FSM
  in one folder) violates this split. T-0038/T-0039 follows the v2 layer
  convention; reverting would require changing the v2 `AGENTS.md`, not just
  ADR 0008.

### 8. `OrderSequencing` ABC with `refresh()` + `pick()` two-phase interface
- **Draft:** `OrderSequencing` ABC — `refresh(all_orders, current_time)` does
  structural filter + sort; `pick(pool, is_eligible)` selects next eligible
  order. Separates pool maintenance from selection.
- **ADR 0008 + T-0038:** Free functions `get_order_pool`,
  `delivery_date_based_sequence`. No ABC, no refresh/pick split.
- **Challenge:** The two-phase interface (refresh then pick) makes sequencing
  pluggable and testable independently. T-0038's free functions are simpler but
  less structured.
- **Configurability:** The `OrderSequencing` ABC is a structural prerequisite
  for config-driven sequencing strategy selection — analogous to the
  `CapacityControl`/`Release` ABCs already in T-0038. However, with only one
  sequencing variant (`delivery_date_based_sequence`), there is nothing to
  select between; the two-phase `refresh()` + `pick()` split aids testability,
  not configurability.
- **Classification:** deferred. The two-phase `refresh()` + `pick()` split
  is cleaner than free functions, but the free functions
  (`get_order_pool`, `delivery_date_based_sequence`) are simpler, green,
  and sufficient for the single sequencing variant. An ABC is worth
  extracting only when a second sequencing strategy with a different
  pool-maintenance pattern lands.

### 9. Termination + Progress as first-class configurable concerns
- **Draft:** `TerminationConfig` with `orders_limit`; FSM state
  `SCHEDULE_NEXT_TRIGGER` explicitly checks termination. `ExecutionConfig`
  with `max_order_agents`, `max_releases_per_trigger`.
- **ADR 0008 + T-0038:** No explicit termination/execution config. T-0039 will
  handle termination within behaviours.
- **Challenge:** Making termination configurable (e.g. stop after 500 orders)
  is useful for simulations. Not in T-0038/T-0039 scope.
- **Configurability:** `TerminationConfig` (`orders_limit`) and
  `ExecutionConfig` (`max_order_agents`, `max_releases_per_trigger`) are
  directly configurability features — they make simulation stop conditions
  and concurrency limits data-configurable instead of hardcoded in behaviour
  logic. `orders_limit` is partially present as a plain
  `OrderPoolContext.orders_limit` field (code-configurable via the agent
  constructor, not data-configurable via YAML). This is consistent with
  challenges 3 and 4, which are also classified `valid` despite being blocked
  by prerequisites.
- **Classification:** valid. `TerminationConfig` + `ExecutionConfig` are real
  configurability features. Blocked by challenge 4 (the config system) —
  these sub-configs would live alongside `ReleaseConfig` in
  `utils/release_config.py`, and `behaviours/order_pool.py` would read the
  limits from config instead of inline. The current `orders_limit` field on
  `OrderPoolContext` is the partial implementation. Full implementation
  requires the config system from challenge 4 to land first.
- **Integration path:** (depends on challenge 4) Add `TerminationConfig` +
  `ExecutionConfig` frozen dataclasses to `utils/release_config.py`;
  `behaviours/order_pool.py` `OrderReleaseSendCFP` checks
  `termination_config.orders_limit` before dispatching;
  `OrderReleaseEvaluateProposals` respects `execution_config.max_order_agents`;
  `OrderPoolContext` in `utils/agent_context/resource.py` is constructed from
  config sub-objects instead of bare constructor args.

### 10. Open points (6 unresolved design questions)
- **Draft** lists 6 open points:
  1. Separate budgets (`quota` + `urgent_only_quota`) — blocks
     `PRIORITY_OVERRIDES_STOCK`
  2. Does ofact's `Order` have a `priority` attribute? — blocks urgency
     detection
  3. `get_active_order_agents()` needed — blocks `ACTIVE_ORDER_AGENTS` measure
  4. `WORKLOAD_BALANCING` (16.1.4) — data source? — future expansion
  5. Event sources for trigger (`order_completion`) — trigger interface
  6. Who owns the clock: trigger or change_handler? — time control
- **ADR 0008:** *"all design questions resolved during planning"* (progress.md).
  Some of these open points don't apply to ADR 0008's scope; others (e.g.
  priority attribute, clock ownership) may need future ADRs if the draft's
  ideas are adopted.
- **Challenge:** The draft surfaces design questions that ADR 0008 didn't need
  to answer. Points 2 and 3 are marked as "close first" — without them the
  config system can't be validated.
- **Configurability:** Points 2 (`Order.priority` attribute) and 3
  (`get_active_order_agents()`) directly block configurability validation —
  point 2 blocks urgency-based criteria in the config system (challenge 4),
  and point 3 blocks the `ACTIVE_ORDER_AGENTS` WIP measure (challenge 3).
  Without these, two of the three `valid` challenges cannot be exercised.
- **Classification:** deferred. These 6 open points are design questions
  for the draft's architecture, not independent enhancements. Points 2
  (priority attribute) and 3 (`get_active_order_agents()`) are
  prerequisites for validating the config system (challenge 4) and the
  `WipState` abstraction (challenge 3); they should be closed first if
  either is pursued. The other 4 points apply only if the draft's
  trigger/composition ideas are adopted.

---

Order Release – Konzept, Ansätze, Config
Stand: Refactoring-Vorlage für ofact/twin/agent_control/behaviours/planning/release.py (bzw. Aufteilung in ein Package).
Ausgangsbasis: release.py (21.08.2023) — ganz unten steht der Migrationsplan.

Weitere Anmerkungen:
Order Pool Agent
-> sollte sich in Bezug auf den Auftragsagenten so verhalten
wie der Resource Agent mit dem Sub Order Agenten

Order Pool Agent sollte die allgemeinen States des Resource Agents haben
-> Teil ist da? -> Wo bekomme ich es her? usw.

ML Modell sollte als Alternative nutzbar sein

Wie ist die Finite State Machine aufgebaut?
ResourceState/ OrderPoolState

Welche State gibt es hier?

capacity_control_behaviour
-> Triggerung bei Veränderung des OrderPoolState

sequence_creation_behaviour -> brauche ich das?

release_behaviour
-> sofern etwas released werden soll

Zielvision: Auftragsfreigabe als eigenständiger Agent

Ersetzt das request-getriebene release.py. Beschreibt das Zielbild, nicht den Ist-Zustand.


1. Kernidee
Der OrderPool wird vom passiven Antwortgeber zum aktiv entscheidenden Agenten. Nach Lödding (Kap. 16) sind drei Entscheidungen getrennt — plus eine Ausführungsschicht ohne Entscheidungslogik.


#TeilFrageErgebnisInterface1AuslösungWann prüfen?„jetzt"ReleaseTrigger2KriteriumWie viele dürfen hinein?quota + is_eligibleReleaseCriterion3AuswahlWelcher Auftrag?OrderOrderSequencing
Ausführung (keine Entscheidung): OrderAgent finden/erzeugen, order.release(...), inform-Push, Termination, Progress.
Da die Agentenerzeugung nie scheitert, ist Teil 2 die einzige Bestandsbremse.

2. Trennschärfe: drei Arten von „darf nicht"

PrüfungInhaltOrtHäufigkeitStrukturelle Tauglichkeitfeatures_requested, delivery_date_actual is None, nicht freigegebenTeil 3a (Pool-Refresh)1× pro TriggerFreigabefähigkeitPlan-Starttermin, order_date, EilstatusTeil 2: is_eligible(order)pro EntscheidungReihenfolgeSortierpositionTeil 3b, rein sortierendpro Auswahl
Nicht-eligible Aufträge bleiben an ihrer Sortierposition — kein Pop-ohne-Rücklegen, kein Auftragsverlust.

3. Architektur

´´´mermaid
flowchart TB
    subgraph T1["Teil 1 — Auslösung"]
        TRG["ReleaseTrigger<br/>periodisch / ereignisorientiert"]
        NRT["next_review_time<br/>statt set_current_time"]
    end
    subgraph T3A["Teil 3a — Pool-Pflege"]
        REF["OrderSequencing.refresh<br/>Strukturfilter + Sortierung"]
    end
    subgraph WIP["Bestandsmessung"]
        SNAP["WipState.from_state_model<br/>ein Snapshot pro Trigger"]
    end
    subgraph T2["Teil 2 — Kriterium"]
        CRIT["ReleaseCriterion.evaluate"]
        DEC["ReleaseDecision<br/>quota + is_eligible"]
    end
    subgraph T3B["Teil 3b — Auswahl"]
        PICK["OrderSequencing.pick"]
    end
    subgraph EXEC["Ausführung"]
        AG["OrderAgent finden / erzeugen"]
        REL["order.release(...)"]
        MSG["inform-Push"]
        TERM["Termination + Progress"]
    end

    TRG --> REF --> SNAP --> CRIT --> DEC
    DEC -->|"quota > 0"| PICK
    DEC -->|"quota == 0"| NRT
    PICK -->|"Order"| AG --> REL --> MSG
    MSG -->|"quota > 0"| PICK
    MSG --> TERM
    PICK -->|"keiner eligible"| NRT
    NRT --> TRG

    classDef decision fill:#e8f0fe,stroke:#3367d6
    classDef exec fill:#f1f3f4,stroke:#80868b
    class T1,T2,T3A,T3B,WIP decision
    class EXEC exec
´´´

4. Zustandsautomat (FSMBehaviour)
Die Innenschleife gibt pro Trigger bis zu quota bzw. max_releases_per_trigger Aufträge frei.

´´´mermaid
stateDiagram-v2
    direction TB
    [*] --> AWAIT_TRIGGER
    AWAIT_TRIGGER --> UPDATE_ORDER_POOL: Trigger feuert
    UPDATE_ORDER_POOL --> EVALUATE_RELEASE_CRITERIA: Pool refreshed
    EVALUATE_RELEASE_CRITERIA --> SELECT_NEXT_ORDER: quota > 0
    EVALUATE_RELEASE_CRITERIA --> SCHEDULE_NEXT_TRIGGER: quota == 0
    SELECT_NEXT_ORDER --> ENSURE_ORDER_AGENT: Order gefunden
    SELECT_NEXT_ORDER --> SCHEDULE_NEXT_TRIGGER: keiner eligible
    ENSURE_ORDER_AGENT --> RELEASE_ORDER
    RELEASE_ORDER --> PUSH_ORDER
    PUSH_ORDER --> SELECT_NEXT_ORDER: quota noch > 0
    PUSH_ORDER --> SCHEDULE_NEXT_TRIGGER: quota == 0
    SCHEDULE_NEXT_TRIGGER --> AWAIT_TRIGGER: Termination-Check
    SCHEDULE_NEXT_TRIGGER --> [*]: orders_limit erreicht
´´´

5. Klassenmodell

´´´mermaidclassDiagram
    direction LR

    class ReleaseConfig {
        +TriggerConfig trigger
        +CriterionConfig criterion
        +SequencingConfig sequencing
        +ExecutionConfig execution
        +TerminationConfig termination
        +validated(strict_warnings)
    }
    class CriterionConfig {
        <<abstract>>
        +CriterionType type
        +validate(path)
    }
    class ConWipConfig {
        +int target_con_wip
        +WipMeasure wip_measure
    }
    class CompositeConfig {
        +CombinationMode mode
        +int max_overload
        +UrgencyConfig urgency
    }
    CriterionConfig <|-- ImmediateConfig
    CriterionConfig <|-- PlannedStartDateConfig
    CriterionConfig <|-- ConWipConfig
    CriterionConfig <|-- CompositeConfig
    CompositeConfig o-- CriterionConfig : due_date / stock
    ReleaseConfig o-- CriterionConfig

    class ReleaseCriterion {
        <<abstract>>
        +evaluate(pool, wip_state, current_time) ReleaseDecision
    }
    ReleaseCriterion <|-- ImmediateRelease
    ReleaseCriterion <|-- PlannedStartDateRelease
    ReleaseCriterion <|-- ConWipRelease
    ReleaseCriterion <|-- CompositeRelease
    CompositeRelease o-- ReleaseCriterion : due_date + stock

    class ReleaseDecision {
        +int quota
        +is_eligible
        +datetime next_review_time
        +bool release_allowed
    }
    class WipState {
        +int orders_in_progress
        +int active_order_agents
        +int open_operations
        +measure(wip_measure)
    }
    ReleaseCriterion ..> ReleaseDecision : erzeugt
    ReleaseCriterion ..> WipState : liest

    class OrderSequencing {
        <<abstract>>
        +refresh(all_orders, current_time)
        +pick(pool, is_eligible)
    }
    class OrderPool {
        <<FSMBehaviour>>
        +configure(config)
    }
    OrderPool --> ReleaseCriterion
    OrderPool --> OrderSequencing
    OrderPool --> ReleaseConfig
´´´

6. Gemeinsame Bestandsdefinition
Kein Kriterium führt eigene Buchhaltung. Ein Read-only-Snapshot pro Trigger.
pythonclass WipMeasure(str, Enum):
    RELEASED_ORDERS_IN_PROGRESS = "RELEASED_ORDERS_IN_PROGRESS"
    ACTIVE_ORDER_AGENTS = "ACTIVE_ORDER_AGENTS"
    OPEN_OPERATIONS = "OPEN_OPERATIONS"


@dataclass(frozen=True)
class ReleaseDecision:
    """Result of part 2: how many may enter and which ones qualify."""
    quota: int
    is_eligible: Callable[[Order], bool] = lambda order: True
    next_review_time: datetime | None = None   # feeds the trigger, no clock side effect
    reason: str = ""

    @property
    def release_allowed(self) -> bool:
        return self.quota > 0
next_review_time ist der Kern der Entkopplung: Teil 2 meldet den frühesten Änderungszeitpunkt, nur Teil 1 stellt die Uhr.

7. Kombinationsmodi

modeQuotaEligibilityDUE_DATE_ONLYunbegrenztPlan-Starttermin erreichtSTOCK_ONLYBestandslückeimmerAND_STRICTBestandslückePlan-Starttermin erreichtPRIORITY_OVERRIDES_STOCKLücke + max_overloadTermin oder EilauftragSTOCK_OVERRIDES_PRIORITYBestandslückeimmer

8. Konfigurationsprinzipien


PrinzipBegründungTypisierte, frozen Dataclasses als Single Source of TruthAutovervollständigung, replace() für ParameterstudienDict/JSON nur als dünner AdapterYAML optional, keine neue DependencyUnbekannte Keys → FehlerTippfehler bleiben sonst unentdecktIgnorierte Parameter → Warnungmax_overload bei STOCK_ONLY suggeriert WirkungValidierung vor start()Fail fast statt Abbruch nach StundenKomposition + Registry-Decorator4 Kriterien × 5 Modi ≠ 20 Klassen
pythonrush_orders_first = ReleaseConfig(
    trigger=TriggerConfig(period=timedelta(minutes=15)),
    criterion=CompositeConfig(
        mode=CombinationMode.PRIORITY_OVERRIDES_STOCK,
        max_overload=2,
        due_date=PlannedStartDateConfig(),
        stock=ConWipConfig(target_con_wip=12),
        urgency=UrgencyConfig(slack_threshold=timedelta(hours=8)),
    ),
    execution=ExecutionConfig(max_order_agents=30, max_releases_per_trigger=5),
    termination=TerminationConfig(orders_limit=500),
)
release_config_to_dict(config) gehört ins Ergebnis-Log → jedes Experiment reproduzierbar.

9. Dateistruktur
textrelease/
├── __init__.py      # re-exports OrderPool for backwards compatibility
├── config.py        # enums, configs, validation, registry, dict adapter
├── decision.py      # ReleaseDecision
├── wip.py           # WipMeasure, WipState
├── strategies.py    # Trigger / Criterion / Sequencing + impls
├── states.py        # FSM states
└── order_pool.py    # OrderPool (FSMBehaviour)

10. Migration

PhaseInhaltRisiko1config / decision / wipniedrig2Kriterien + Registrymittel3AttributeBasedSequencingmittel—Gate: Sequenz identisch zu legacy_equivalent?—4FSM, run() entfällthoch5Setter → configure()niedrig6Termination + Progressniedrig
Phase 1–3 zunächst in die bestehende run() einhängen; erst nach bestandenem Gate Phase 4 starten.

11. Offene Punkte

#PunktBlockiert1Getrennte Budgets quota + urgent_only_quotaPRIORITY_OVERRIDES_STOCK2Hat ofacts Order ein priority-Attribut?Eilstatus-Erkennung3get_active_order_agents() ergänzenACTIVE_ORDER_AGENTS4WORKLOAD_BALANCING (16.1.4) — Datenquelle?Ausbau später5Ereignisquellen für Teil 1 (order_completion)Trigger-Schnittstelle6Wer stellt die Uhr: Trigger oder change_handler?Zeitsteuerung
Zuerst schließen: (2) und (3) — ohne sie sind die Configs nicht validierbar.