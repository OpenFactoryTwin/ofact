<!-- This file was developed with AI assistance. -->

# Order Agent v2 — Push Concept (3 CNET Levels)

**Status:** concept (not a task, not an epic)
**Scope:** `ofact/twin/agent_control_v2/` — `OrderAgent` + behaviours + states + utils + services
**Supersedes:** `order-agent-v2-concept.md` (pull, single-lifecycle). See the superseded
banner on that file.
**Companion:** `system_architecture.md` (Level 1 — all agents); `resource.md`
(RA side); `planning-modes-v2-concept.md` (L3 evaluation modes); E-006 / ADR 0008 / 0011 (OPA).

## 1. Goal & Scope

Restructure the v1 monolithic `OrderManagementBehaviour`
(`ofact/twin/agent_control/behaviours/order/management.py`) into the v2 layered
architecture. The v2 `OrderAgent` is **persistent**, owns exactly one customer
`Order` for its whole lifetime, and runs **three concurrent, event-driven
Contract-Net (CNET) loops**:

- **L1 — Order Allocation** (OA as *participant* of the OPA's `OrderFulfillment` CFP).
- **L3 — Planning per VAP** (OA as *initiator* of `ProcessExecution` CFPs to RAs).
- **L2 — Supply** (OA as *participant* of a RA's `EntitySupply` CFP, concurrent with L3).

This is the successor to v1 `agent_control`. It is **configurable** (§8). There is no
`SubOrderAgent`; recursion is handled in-memory via `branch_id` + Branch-GC (§7).

This document is a planning concept, not a task file. When the design is accepted it is
converted into an epic (`docs/tasks/...`) with sub-tasks following the E-006 pattern (§10).

### What the Order Agent is (and is not)

- **OrderAgent = one `Order`, persistent.** It bids for the order (L1), then drives its
  value-added processes (VAPs) to completion (L3), while answering supply requests from
  resources (L2). It stays alive across the whole order lifecycle; it does not reset.
- **OPA ≠ OA.** The OPA broadcasts `OrderFulfillment` CFPs and awards; the OA bids and
  executes. L1 is the OA-as-participant side of ADR 0008 — no new ADR.
- **No SubOrderAgent.**

## 2. Relationship to existing concepts & ADRs

| Decision / doc | How this concept relates |
|----------------|---------------------------|
| ADR 0008 / 0011 (OPA) | L1 is the OA *participant* side of the OPA's `OrderFulfillment` CFP. Consistent; no new ADR. |
| ADR-01 (two roles, no lateral comm.) | OA↔RA only; L2 and L3 both run over OA↔RA pairs. |
| ADR-02 (recursive CNET) | L2/L3 recursion via `branch_id` + Branch-GC (§7), not via spawned agents. |
| ADR-08 (deadline-based) | Every CFP carries `reply_deadline`; `reservation_until` is a CFP field owned by the RA. |
| `planning-modes-v2-concept.md` | The 3 modes (Queue/Light, Deep, ML) govern L3 proposal *evaluation* — reused, not redefined (§8). |
| `negotiation-protocol-design.md` (P1–P5) | P1 retry, P2 deadline, P3 recursive termination map to L3 B8/B4/§7. |
| `order-agent-v2-concept.md` | **Superseded** by this doc (pull → push; single lifecycle → persistent 3-loop). |
| `v2-design-overview-diagrams.md` §1/§3/§5/§6 | Proposed `SubOrderAgent`; **superseded** (scoped note added). §2/§4/§8/§9 unchanged. |

## 3. The three loops

```mermaid
flowchart TD
    subgraph L1["L1 - Order Allocation : Participant"]
        A1a["A1a OrderCFP empfangen"]
        A2a["A2a Rough-Cut Arbeitsplan, dry run"]
        A1b["A1b Gebot senden"]
        A1r["A1r Refuse mit Grund"]
        A1c["A1c Award empfangen"]
        A3["A3 Vorzustand aus State Model laden"]
        A2b["A2b Arbeitsplan final, OrderProgress anlegen"]
        A4["A4 Abschluss, OrderOutcome, Slot frei"]
    end

    subgraph L3["L3 - Planung pro VAP : Initiator"]
        B1["B1 Aufgabenauswahl aus ready_vaps"]
        B2["B2 Bedarfsermittlung"]
        B4["B4 Zeitfenster und reply_deadline"]
        B5["B5 PeCFP Verhandlung"]
        B7["B7 Freigabe, accept-proposal"]
        B8["B8 Branch verwerfen"]
        B9["B9 Fortschritt aus actual-PE"]
    end

    subgraph L2["L2 - Supply : Participant, nebenlaeufig"]
        S1["S1 SupplyCFP empfangen"]
        S2["S2 Plan ableiten"]
        S3["S3 propose oder refuse"]
        S4["S4 accept commit, reject discard"]
    end

    subgraph X["Verlagert an Resource Agents"]
        B3["B3 Prozesskettenbildung im Transport-Agent"]
        B6["B6 Plankonsolidierung entfaellt, Branch-Semantik"]
    end

    subgraph C["C - Querschnitt als Service"]
        C1["C1 TimeProvider"]
        C2["C2 Reservation im CFP-Feld"]
        C3["C3 current_location_id"]
        C4["C4 ContactProvider mit Deadline und Backoff"]
    end

    A1a --> A2a
    A2a -->|machbar und Kapazitaet| A1b
    A2a -->|refuse| A1r
    A1r --> A1a
    A1b --> A1c
    A1c -->|reject| A1a
    A1c -->|accept| A3
    A3 --> A2b
    A2b --> B1

    B1 -->|VAP gewaehlt| B2
    B1 -->|kein VAP offen| A4
    A4 --> A1a

    B2 --> B4
    B4 --> B5
    B5 -->|Proposal akzeptabel| B7
    B5 -->|kein Proposal bis Deadline| B8
    B8 -->|Retry mit neuem Fenster| B1
    B8 -->|Dauerfehlschlag| A4
    B7 --> B9
    B9 -->|Schritt fertig, VAP offen| B1
    B9 -->|VAP fertig| B1

    B5 -.->|loest aus| S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 -.->|committeter Branch| B1
    S2 -.->|Teilbedarf| B2

    B5 -.-> B3
    B5 -.-> B6

    C1 -.-> B4
    C1 -.-> B5
    C2 -.-> B4
    C3 -.-> B2
    C4 -.-> B5
    C4 -.-> S2
```

| Loop | Trigger | Runs | Ends with |
|------|---------|------|-----------|
| L1 — Order Allocation (participant) | `OrderFulfillment` CFP from OPA | always, even at full load | bid / refuse; on award → commit + trigger L3; on reject → release slot |
| L3 — Planning per VAP (initiator) | award (L1) or actual-PE (B9) | while `open_vaps` not empty | A4 `OrderOutcome` on `is_complete()` or persistent failure |
| L2 — Supply (participant, concurrent) | `EntitySupply` CFP from a RA | parallel to L3 | branch commit or discard |

> **Deadlock hint:** L2 and L3 run in the same `OrderAgent` and can recurse into each
> other. Termination hangs on `reply_deadline` + Branch-GC — the critical design point (§7).

### 3.1 Domain terminology (German labels → glossary)

The §3 diagrams carry German node labels so a production planner can read the flow
directly. The tables map each term — both the domain-flow term a production planner
uses for the OA's part-processing flow and the German node labels in the diagrams — to
the canonical glossary term (`12-glossary.md`), the concept node where it lives, and a
note where the domain term does not (yet) match a concept node. Use only the glossary
term in code and identifiers (AGENTS.md: no synonyms).

**Domain-flow terms (the OA's part-processing flow)**

| Domain term (DE) | Glossary term | Concept node | Note |
|------------------|---------------|--------------|------|
| *Teil* | `Part` | B2 `DeriveDemand` (per-VAP need) | The OA drives `ValueAddedProcess`es, not parts; parts are derived per VAP. |
| *Zielort* | `Resource Assignment Transition` / `Storage` | PeCFP `destination_id` (`resource.md` §9.3) | Where a `Part` must end up after a VAP; carried on the PeCFP, not a separate step. |
| *Features* | `Order.feature_pool` | L1 input (on the `Order`) | Customer configuration; fixed before the OA bids. The OA receives the `Order` (which already carries the features), not the features as a request. |
| *auf Lager / Lagerprüfung* | `Storage` / `Warehouse` | RA-side: `StockProvider.find_unreserved()` (`resource.md` P4) | **Not an OA step.** Stock knowledge is RA-local (ADR-01). The OA's L1 bid (A2a) does a rough-cut dry run, no stock check; L2 S2 has only loose "buffer knowledge". See §10.6. |
| *WorkOrder* | `WorkOrder` | upstream of the OA (StateModel / sales area) | **The OA does not create the `WorkOrder`.** `WorkOrder.convert_features_to_value_added_processes_requested` runs upstream; the OA receives the `Order` with its `WorkOrder` already mapped. A2b `CommitAward` adopts the `FlatAPC` (priority chart) from the `ConfigurationProvider` and feeds `OrderProgress`. |
| *Arbeitsplan* | (plan-PEs derived from `WorkOrder` + `Priority Chart`) | A2b `CommitAward` | The set of planned `ProcessExecution`s the OA drives; not a separate object. |
| *Los / Batch* | — (no glossary term) | **not modelled** | v1 `supplier.py` lists lot/batch sizes as a requirement note only; v2 processes per-VAP. Needs a glossary term first — see §10.7. |
| *Process the Product* | `ProcessExecution` (planned → executed) | L3 B1→…→B9 | The OA drives `ValueAddedProcess`es to executed PEs via PeCFPs to RAs. Configurable: see §8.1. |
| *Deliver Product* | customer delivery (`Resource Assignment Transition`, sink) | a transport VAP within L3; A4 `OrderOutcome(DONE)` on `is_complete()` | **Not a named step.** Delivery is one VAP among others; the order ends at A4. See §10.8 and §8.1 for configurability. |

**Diagram labels (German nodes in §3)**

| German label | Glossary term / meaning | Concept node |
|--------------|--------------------------|--------------|
| *Vorzustand* | prior state (from `StateModel`) | A3 `BuildOrderRecord` — loaded when the OA commits the award |
| *Aufgabenauswahl* | `ValueAddedProcess` selection | B1 `OrderVAPSelector` — next ready VAP from the frontier |
| *Bedarfsermittlung* | demand derivation (per-VAP `Part` need) | B2 `DeriveDemand` |
| *Gebot* | bid (L1 proposal) | A1b `SendProposal` — OA's L1 offer to the OPA |
| *Freigabe* | accept-proposal | A1c / B7 — OPA accepts OA bid (L1); OA accepts RA PeCFP proposal (L3) |
| *Branch verwerfen* | discard branch | B8 `DiscardBranch` — cascade to descendants (§7) |
| *Dauerfehlschlag* | persistent failure | B8 → A4 `OrderOutcome(FAILED)` — root-branch retry budget exhausted |

## 4. v1 → v2 delta

| Alt (v1 / old concept) | Neu (this concept) | Grund |
|------------------------|--------------------|-------|
| A1 → A2 → A3 (Pull) | A1c →(accept) A3 → A2b → B1 | Wiederaufnahme nur im Award-Pfad |
| A4 → A1 (state reset) | A4 → A1a (slot free, IDLE) | Agent persistent, kein Reset-Zyklus |
| B2 → B3 → B4 | B2 → B4 | B3 (process-chain building) moves to the Transport-Agent |
| B5 → B6 →(ok) B7 | B5 →(Proposal) B7 | B6 (plan consolidation) removed; branch semantics take over |
| B6 →(fail) B8 → B1 | B5 →(Deadline) B8 → B1 | Compensation = DISCARD_BRANCH, no manual PE canceling |
| B8 →(Dauerfehlschlag) C4 → B1 | B8 → A4 with `OrderOutcome(FAILED)` | no "fast-forward time"; pool re-allocates |
| C2 Reservation as step | C2 Reservation as a CFP field | Hoheit beim Resource Agent |
| C4 as a flow node | C4 as a service (dotted) | Availability = lookup + backoff, no state |
| — | L2 loop S1…S4 | new in v2 (was absent in v1) |

Removed nodes: B6, C4-as-step, order polling in A1. New nodes: A1a/A1b/A1r/A1c,
A2a/A2b, S1–S4.

## 5. Layer mapping (Level 2 — building blocks)

The three loops map onto the v2 layer split (`agents/` · `behaviours/` · `states/` ·
`utils/` · `services/`). `OrderAgentContext` (§9) is the glue that the loops share.

```mermaid
flowchart LR
    subgraph AG["agents/order.py — OrderAgent (persistent)"]
        SETUP["setup()<br/>wires behaviours<br/>holds OrderAgentContext"]
    end

    subgraph BH["behaviours/ (subclass v2 base classes)"]
        direction TB
        B_L1["L1 participant<br/>OrderFulfillmentResponder<br/>OrderAwardHandler"]
        B_L3["L3 initiator pair<br/>OrderPeCFPSend<br/>OrderPeCFPEvaluate"]
        B_L3C["L3 control<br/>OrderVAPSelector (cyclic)<br/>OrderResultHandler"]
        B_L2["L2 participant pair<br/>OrderSupplyResponder<br/>OrderSupplyReaction"]
    end

    subgraph ST["states/order.py (new domain module)"]
        direction TB
        ST_L1["BuildOrderRecord · CommitAward"]
        ST_L3["SelectVAPs · DeriveDemand · BuildPeCFP · DiscardBranch"]
        ST_L2["DeriveSupplyPlan"]
    end

    subgraph UT["utils/"]
        direction TB
        OPROG["OrderProgress (reused)"]
        OCTX["OrderAgentContext (new)"]
        STRAT["bidding_strategies (stateless)<br/>vap_selection_strategies (stateless)"]
    end

    subgraph SV["services/ (consumed)"]
        direction TB
        SV1["ConfigurationProvider"]
        SV2["ContactProvider"]
        SV3["TimeProvider"]
    end

    SETUP --> B_L1 & B_L3 & B_L3C & B_L2
    B_L1 --> ST_L1
    B_L3 --> ST_L3
    B_L3C --> ST_L3
    B_L2 --> ST_L2
    B_L1 & B_L3 & B_L3C & B_L2 --> OPROG
    B_L1 & B_L3 & B_L3C & B_L2 --> OCTX
    ST_L3 --> STRAT
    SETUP --> SV1 & SV2 & SV3

    classDef ag fill:#dcfce7,stroke:#166534,color:#14532d
    classDef bh fill:#fee2e2,stroke:#991b1b,color:#7f1d1d
    classDef st fill:#dbeafe,stroke:#1e40af,color:#1e3a8a
    classDef ut fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    classDef sv fill:#fef9c3,stroke:#a16207,color:#713f12
    class SETUP ag
    class B_L1,B_L3,B_L3C,B_L2 bh
    class ST_L1,ST_L3,ST_L2 st
    class OPROG,OCTX,STRAT ut
    class SV1,SV2,SV3 sv
```

### 5.1 Agent — `agents/order.py`

`OrderAgent(DigitalTwinAgent)` is persistent. `setup()` instantiates `OrderProgress` +
`OrderAgentContext`, wires all loop behaviours, registers with the providers. The
existing MVP (62 lines) activates `OrderInitiateCFP` with hardcoded capabilities; this
concept replaces that with the full behaviour set and `ContactProvider`-driven lookups.

> Scope note: `agents/order.py` is a v2 base-class-adjacent file. Per `agent_control_v2/`
> AGENTS.md it is only editable when a task explicitly lists it; the epic must list it.

### 5.2 Behaviours — `behaviours/order.py` (subclass, do not edit base classes)

| Behaviour | v2 base class | Loop | Concern |
|-----------|---------------|------|---------|
| `OrderFulfillmentResponder` | `ParticipantCFPResponseBehaviour` | L1 | A1a/A2a/A1b/A1r — evaluate OrderCFP, bid or refuse |
| `OrderAwardHandler` | `ParticipantProposalResponseBehaviour` | L1 | A1c — on accept: A3+A2b; on reject: release slot |
| `OrderVAPSelector` | `DigitalTwinCyclicBehaviour` | L3 | B1 — `get_possible_vaps`, select per config |
| `OrderPeCFPSend` | `InitiatorSendCFPBehaviour` | L3 | B2/B4/B5 — demand derivation, window, PeCFP dispatch |
| `OrderPeCFPEvaluate` | `InitiatorEvaluateProposalsBehaviour` | L3 | B5/B7/B8 — rate, accept-proposal, or discard branch |
| `OrderResultHandler` | `DigitalTwinCyclicBehaviour` | L3 | B9 — `INFORM_RESULT` → `set_vap_result` → re-trigger B1 |
| `OrderSupplyResponder` | `ParticipantCFPResponseBehaviour` | L2 | S1/S2/S3 — evaluate SupplyCFP, propose/refuse |
| `OrderSupplyReaction` | `ParticipantProposalResponseBehaviour` | L2 | S4 — accept commits branch, reject discards |

### 5.3 States — `states/order.py` (new domain module)

New OA-specific states go in `states/order.py`, **not** in `states/basic.py` (AGENTS.md).
Candidate states: `BuildOrderRecord`, `CommitAward`, `SelectVAPs`, `DeriveDemand`,
`BuildPeCFP`, `DiscardBranch`, `DeriveSupplyPlan`. The reusable states
(`states/initiator.py`, `states/participant.py`, `states/common.py`) are composed, not
extended.

### 5.4 Utils & services — see §9 (key objects) and §8 (configurable strategies).

## 6. Per-behaviour state table (Level 3)

Trigger → State → Message → Context mutation. `OP` = `OrderProgress`; `Ctx` =
`OrderAgentContext`.

### L1 — Order Allocation (participant)

| Node | Trigger | Behaviour / State | Message | Context mutation |
|------|---------|-------------------|---------|------------------|
| A1a | `OrderFulfillment` CFP received | `OrderFulfillmentResponder` / `EvaluateCFP` | CFP in | `Ctx.register_incoming_bid_request(cfp_id)` |
| A2a | A1a | `EvaluateCFP` callback | — | `bidding_strategies.rough_cut(...)` → feasible? capacity? lead time? (stateless) |
| A1b | A2a feasible | `SendProposal` | `OrderBid` proposal (+ slot reservation ref) | `Ctx.reserve_slot(order_id, until)` |
| A1r | A2a not feasible | refuse | refuse | `Ctx.record_refusal(reason)` |
| A1c | accept/reject of own bid | `OrderAwardHandler` | accept-proposal / reject | accept → A3; reject → `Ctx.release_slot(order_id)` |
| A3 | A1c accept | `BuildOrderRecord` | — | load prior state from `StateModel`; `OP.add_record(order_id, flat_apc, tick, deadline)` |
| A2b | A3 | `CommitAward` | — | finalise work plan (plan-PEs); trigger L3 |
| A4 | L3 `is_complete()` or B8 persistent failure | `CommitAward`/terminal | `OrderOutcome`(DONE/FAILED) | `Ctx.release_slot`; `OP.drop_record`; back to IDLE (A1a) |

### L3 — Planning per VAP (initiator)

| Node | Trigger | Behaviour / State | Message | Context mutation |
|------|---------|-------------------|---------|------------------|
| B1 | award (A2b) or actual-PE (B9) | `OrderVAPSelector` / `SelectVAPs` | — | `OP.get_possible_vaps(order_id, limit=N)`; if empty → A4 |
| B2 | B1 | `DeriveDemand` | — | `vap_selection_strategies.derive_demand(vap)` (stateless); `Ctx.update_current_location_id()` |
| B4 | B2 | `BuildPeCFP` | — | `TimeProvider.now()` → `reply_deadline`, `reservation_until` (RA-owned CFP field) |
| B5 | B4 | `OrderPeCFPSend` / `SendCFP` | `ProcessExecutionCFP` (PeCFP) | `OP.mark_vaps_requested(order_id, {inst: cfp_id}, tick)`; `Ctx.open_branch(branch_id, parent)` |
| B5 | proposals arrive | `OrderPeCFPEvaluate` / `EvaluateProposals` | proposals | rate per planning mode (§8 ref); `NegotiationProgress` |
| B7 | feasible proposal | accept-proposal | accept | RA writes plan-PE; `OP.set_vap_executing(order_id, inst, tick)` |
| B8 | no proposal by `reply_deadline` | `DiscardBranch` | reject rest | `Ctx.discard_branch(branch_id)` + descendants; retry → B1; persistent failure → A4 FAILED |
| B9 | `INFORM_RESULT` (actual-PE) | `OrderResultHandler` | INFORM_RESULT | `OP.set_vap_result(order_id, inst, completed, tick)` → cascade; re-trigger B1 |

### L2 — Supply (participant, concurrent)

| Node | Trigger | Behaviour / State | Message | Context mutation |
|------|---------|-------------------|---------|------------------|
| S1 | `EntitySupply` CFP from RA | `OrderSupplyResponder` / `EvaluateCFP` | CFP in | `Ctx.open_branch(branch_id, parent=active_L3_branch)` |
| S2 | S1 | `DeriveSupplyPlan` | — | buffer knowledge, or `Ctx.open_child_L3_branch` (recursive §7) |
| S3 | S2 | `SendProposal` / refuse | `EntitySupplyProposal` or refuse | propose if derivable within window; else refuse |
| S4 | accept/reject of own supply proposal | `OrderSupplyReaction` | accept / reject | accept → `Ctx.commit_branch(branch_id)` (feeds B1); reject → `Ctx.discard_branch(branch_id)` |

> The OA behaviours **never mutate VAP state directly**; they always go through
> `OrderProgress` methods, preserving the invariants (per existing `order-agent-v2-concept.md` §6).

## 7. L2/L3 recursion & deadlock (critical design point)

L2 and L3 run in the same `OrderAgent` and recurse into each other: an L3 PeCFP can make
an RA issue an L2 SupplyCFP back to the same OA, which may open a child L3 branch to
satisfy it. Termination relies on `reply_deadline` + Branch-GC, with a defensive
depth backstop (§7.2).

### 7.1 branch_id inheritance

```mermaid
flowchart TD
    R0["L3 root — branch_id=0<br/>(OA main, order O)"]
    R0 -->|"PeCFP for VAP_v"| RAv["ResourceAgent v"]
    RAv -->|"SupplyCFP: bring entity E to L by T"| L2a["L2 branch_id=1<br/>parent=0"]
    L2a -->|"S2: needs sub-PE"| L3b["L3 branch_id=2<br/>parent=1"]
    L3b -->|"PeCFP"| RA2["ResourceAgent 2"]
    RA2 -.->|"SupplyCFP"| L2c["L2 branch_id=3<br/>parent=2"]

    L2a -.->|"reply_deadline expire"| GC1["Branch-GC<br/>discard 1 + descendants (2,3)"]
    L3b -.->|"Dauerfehlschlag"| A4["A4 OrderOutcome(FAILED)"]

    classDef root fill:#dce9f7,stroke:#2b5d8a
    classDef l3 fill:#dbeafe,stroke:#1e40af
    classDef l2 fill:#fee2e2,stroke:#991b1b
    classDef gc fill:#f4f4f4,stroke:#555,stroke-dasharray: 4 3
    classDef fail fill:#e8f5e9,stroke:#2e7d32,stroke-dasharray: 3 3
    class R0 root
    class L3b,L3 l3
    class L2a,L2c l2
    class GC1 gc
    class A4 fail
```

- **`branch_id`** is a monotonic counter on `OrderAgentContext`; every L2 or L3 branch
  opened gets a new id and a `parent_id`.
- **Inheritance:** a child branch (L3 opened from an L2 S2, or L2 opened from an L3 B5
  feedback) records its parent. The tree is owned by `OrderAgentContext`.
- **`reply_deadline`:** each branch has one (set in B4 / S2). On expiry with no
  acceptable proposal → `DiscardBranch`.
- **Branch-GC:** discarding a branch cascades to **all descendants** (by `parent_id`).
  Discard sends reject for any still-open CFPs of those branches and frees their
  reservations. This replaces v1's manual PE canceling and the removed B6 consolidation.
- **Abort condition (persistent failure):** if B8 exhausts its retry budget
  (§8 config) for the **root** branch, the OA emits A4 with `OrderOutcome(FAILED)` and
  releases the order back to the pool. Persistent failure on a *child* branch only
  discards that subtree; the parent retries (B8 → B1) with a new window.

### 7.2 Termination guarantees

- **Liveness:** every branch has a `reply_deadline`, so no branch waits forever.
- **Safety:** Branch-GC cannot orphan a parent — a parent only progresses once its
  child branch commits (S4 accept) or is discarded (retry).
- **No domain-imposed depth cap** (ADR-02, P3): termination is primarily domain-driven
  via the finite VAP DAG + deadlines — the recursion depth is bounded in practice by the
  product structure (finite VAPs per order).
- **Defensive backstop:** a configurable `max_recursion_depth` (a path-length cap on
  `branch_id`) + a strictly monotonically decreasing `reply_deadline` (a child deadline
  is always earlier than its parent's) guard against model cycles or misconfiguration.
  This is a backstop, not the primary termination argument (see knob 7).

> **Open (§10):** the exact `reply_deadline` / `reservation_until` formulas and the
  retry budget are configurable (§8); locking them is an open question, not a decision
  in this concept.

## 8. Configurability surface

Eight knobs, grouped. Config follows the existing patterns: a frozen dataclass
validated before `setup()` (cf. `release_config.py`, ADR 0010), stateless strategies as
free functions in `utils/<domain>_strategies.py`, stateful strategies as classes with
`reset()` on `OrderAgentContext` (cf. `CapacityControl`, `Release`).

| # | Knob | Group | What it switches | Default |
|---|------|-------|------------------|---------|
| 1 | **L1 bidding policy** | L1 | when to bid vs refuse: capacity threshold, competence dry-run gate, lead-time buffer | bid if `has_capacity` ∧ `dry_run` feasible ∧ `lead_time` ≤ deadline − buffer |
| 2 | **L3 control granularity** | L3 control | `plan-then-push` (derive full work plan once, push, re-plan only on disturbance) vs `stepwise-control` (drive each VAP via B1→…→B9, react to actual-PEs) | `stepwise-control` |
| 3 | **L3 parallelism degree** | L3 control | how many VAPs may be in-flight (REQUESTED PeCFPs) at once: `N=1` (serialised) … `N=k` | `N=1` |
| 4 | **L3 VAP selection** | L3 control | ordering of `ready_vaps` (priority / urgency / due-date) | priority from `FlatAPC` |
| 5 | **L3 window & deadline** | L3 negotiation | `reply_deadline` + `reservation_until` formulas (P2) | `reply_deadline = now + 10 ticks` (P2 safety net) |
| 6 | **L3 branch/retry policy** | L3 negotiation | discard-branch retry budget + persistent-failure threshold → A4 FAILED | retry budget = 2, persistent failure after `budget` root-branch failures |
| 7 | **L2 supply response policy** | L2 | when to propose vs refuse a SupplyCFP; recursion depth cap for nested L3 branches | propose if derivable within window; depth bounded by finite VAP DAG + `max_recursion_depth` backstop (§7.2) |
| 8 | **Planning mode (reference)** | L3 evaluation | reuse the 3 modes (Queue/Light, Deep, ML) from `planning-modes-v2-concept.md` for proposal *evaluation* — not a new knob, just referenced | Mode 1 |
| 9 | **L3 planning trigger point** | L3 control | in `stepwise-control` (knob 2): what event triggers planning the next VAP — after previous VAP **completed** (B9 actual-PE), **started executing** (plan-PE due / R5-due), or **accepted/committed** (B7). Inactive in `plan-then-push` (whole plan derived at A2b). | after previous VAP **completed** (B9) |

**Notes on the added knobs:**
- **Control granularity (knob 2)** turns the runtime-view 06.1 "deliberately one step
  ahead" open marker into a switch. `plan-then-push` changes how `OrderProgress` is
  driven (bulk-plan vs frontier-driven) and may need an `OrderProgress` API extension
  — flagged as an open question (§10), not designed here.
- **Parallelism degree (knob 3)** = how many PeCFPs are *in flight* (REQUESTED) at once.
  `N=1` matches the existing `OrderProgress` (one `executing_instance`). `N>1`
  concurrent **executions** would require extending `OrderProgress.executing_instance`
  from a single field to a set — flagged as an open question (§10).
- **Planning trigger point (knob 9)** = which event re-enters B1 for the next VAP in
  `stepwise-control`. `B9` (completed) is OA-internal via `INFORM_RESULT` and matches
  the current B1 trigger ("award (A2b) or actual-PE (B9)"). `B7` (accepted/committed)
  is also OA-internal (`OP.set_vap_executing`) and gives more look-ahead — plan the
  next VAP once the current is scheduled, not when it finishes. `R5-due` (started
  executing) needs a new "execution started" inform from the RA — flagged as an open
  question (§10), not designed here. Interacts with knob 3: with `N>1`, the trigger
  point determines when a new VAP joins the in-flight set.

### 8.1 Process and deliver product — domain-expert view

A production planner thinks of "process and deliver the product" as one phase. The
concept exposes it as the L3 loop (B1→…→B9) plus the terminal A4. The table maps the
domain questions a planner asks to the knobs that switch them, so the configurability
is legible without reading the full knob table.

| Domain question (DE) | Switched by | Options | Default |
|----------------------|-------------|---------|---------|
| *Concrete plan beforehand (at WorkOrder creation) vs iterative* | Knob 2 (control granularity) | `plan-then-push` (derive full work plan once at A2b `CommitAward`, push, re-plan only on disturbance) vs `stepwise-control` (drive each VAP via B1→…→B9, react to actual-PEs) | `stepwise-control` |
| *Deterministic order (no alternatives) vs consider alternatives on bad time slots* | Knob 8 (planning mode) + Knob 6 (retry) + RA knob 3 (`resource.md`, alternatives per CFP) | Deterministic = Mode 1 (Light, first-fit) + retry budget 0 + RA proposals 1; Alternatives = Mode 2/3 (Deep/ML, best-fit) + retry budget > 0 + RA proposals > 1 → on a bad slot the OA retries (knob 6) or the RA offers alternatives (RA knob 3) | Mode 1 + retry budget 2 + RA proposals 1 (deterministic order, but retry on failure) |
| *When is the next VAP planned/requested?* | Knob 9 (planning trigger point, `stepwise-control` only) | after previous VAP **completed** (B9 actual-PE) / **started executing** (plan-PE due, R5-due) / **accepted** (B7) | after previous VAP **completed** (B9) |

**Notes:**
- **"Plan beforehand vs iterative" (knob 2)** is orthogonal to **"when is the next
  planned" (knob 9)**: knob 9 only applies in `stepwise-control`. In `plan-then-push`
  the whole work plan is derived at A2b, so there is no per-VAP trigger.
- **"Deterministic vs alternatives"** is a cross-cut of three knobs, not one switch.
  The default is "deterministic order, but retry on failure" — the OA follows the
  `FlatAPC` priority order (knob 4) and accepts the first feasible proposal (Mode 1),
  but retries (knob 6) if a proposal is bad. Switching to "consider alternatives"
  means Mode 2/3 + retry budget > 0 + RA proposals > 1, evaluated together.
- **Delivery** is not a separate configurable phase — it is the last transport VAP in
  the L3 sequence (see §3.1, *Deliver Product*). The order ends at A4
  `OrderOutcome(DONE)` on `is_complete()`.

## 9. Key objects

### 9.1 `OrderProgress` (reused, unchanged) — `agent_context/order.py`

Already implemented; reused as the single source of truth for order/VAP state. No
`SubOrderProgress` (the SubOrderAgent layer is dropped).

- **`VAPExecutionState`**: `PENDING → ELIGIBLE → REQUESTED → EXECUTING → COMPLETED`;
  retry path `EXECUTING → ELIGIBLE` on failure (`mark_vap_failed`, `failed_attempts += 1`).
- **`VAPProgress`**: per-instance (`vap_id`, `instance_id`, `unfulfilled_predecessors`,
  `successors`, `state`, `connected_negotiation_id`, `failed_attempts`,
  `postponed_attempts`, `last_state_change_tick`).
- **`OrderRecord`**: `order_id`, `deadline_tick`, `created_tick`,
  `vap_progress: Dict[int, List[VAPProgress]]`, `frontiers: set[int]`,
  `active_candidates`, `executing_instance`.
- **`OrderProgress` API**: `add_record` (from `FlatAPC`), `get_record`, `drop_record`,
  `get_possible_vaps` (frontier), `mark_vaps_requested` (parallel CFPs),
  `set_vap_executing` (one instance → EXECUTING, rest postponed),
  `set_vap_result` (completed → cascade; failed → ELIGIBLE retry).

The OA behaviours always go through these methods; they never mutate VAP state directly.

### 9.2 `OrderAgentContext` (new) — `agent_context/order.py`

A new dataclass appended to `agent_context.py` (one dataclass per agent; existing
dataclasses are not modified — AGENTS.md). It holds the persistent OA's mutable state
that `OrderProgress` does not cover:

```python
@dataclass
class OrderAgentContext:
    """Per-OrderAgent mutable state: bidding, slot reservations, branch tree."""

    owner_agent_id: str
    order_progress: OrderProgress  # reused (9.1)

    # L1 — bidding & slot
    active_bid: Optional[BidRef]  # the current outstanding OrderFulfillment bid
    reserved_slot: Optional[
        SlotRef
    ]  # slot reserved for the bid (released on reject/A4)

    # L2/L3 — branch tree
    branch_counter: int  # monotonic branch_id source
    branches: dict[
        int, Branch
    ]  # branch_id → Branch(parent_id, kind, reply_deadline, state)

    # stateful strategies (each with reset()) — instances, not classes
    bidding: BiddingControl
    retry: RetryControl

    def reset(self) -> None: ...
```

- `Branch` carries `parent_id`, `kind` (`L3`/`L2`), `reply_deadline`, `state`
  (`open`/`committed`/`discarded`), and the linked `negotiation_id`.
- `reserve_slot` / `release_slot`, `open_branch` / `commit_branch` / `discard_branch`
  (with cascade-to-descendants), `open_child_L3_branch` are the mutations; they keep
  the branch-tree invariants from §7.
- Exposes `reset()` so the context can be reinitialised (AGENTS.md: stateful classes
  expose `reset()`).

### 9.3 `Preferences` (planned, not yet implemented)

L3 proposal evaluation in Mode 2/3 (Deep/ML) consumes the `Preference` ABC +
`Combine` + `find_slots` planned in `preferences.md` and
`v2-design-overview-diagrams.md` §8/§9. This module (`ofact/scheduling/`, extracted
from v1 `ProcessExecutionPreference`) does **not yet exist** — it is referenced here
as the target, not as existing code. When it lands, the OA's `OrderPeCFPEvaluate`
callback calls `find_slots` (Mode 2/3) or applies the OA's own `Preference` ranking
(Mode 1). Mode 3 replaces only `Preference.score()` (One-Function-Change).

## 10. Open questions / Out of scope / Sub-task outline

### Open questions

1. **ADR for this concept.** The SubOrderAgent drop and the "control granularity" knob
   take a position against `v2-design-overview-diagrams.md` (never formalised into an
   ADR). Should this concept land as an ADR (`OrderAgent v2 — push / persistent /
   3-loop`) before implementation? Proposed: yes.
2. **`OrderProgress` extensions for `N>1` and `plan-then-push`.** Parallel executions
   (`executing_instance` → set) and bulk-plan driving may need API additions. Decide in
   the epic; do not edit `OrderProgress` semantics without a proposal (AGENTS.md).
3. **`reply_deadline` / `reservation_until` formulas + retry budget.** Defaults in §8
   are placeholders; locking them is part of the epic (cf. negotiation-protocol P2).
4. **L2 supply deferral / recursion depth.** How long may an L2 branch defer (S2)
   before timing out, and what is the `max_recursion_depth` default? The two-layer
   policy (§7.2: finite VAP DAG primary + `max_recursion_depth` & monotonic
   `reply_deadline` backstop) is fixed; only the concrete default values remain open.
5. **Event source for B9 wake-ups.** Until `ChangeHandlerV2` lands, the same shim
   pattern as E-006 applies (out of scope here).
6. **Stock check at the OA (Lagerprüfung).** The domain flow "is the part in stock?"
   is today a RA-side concern (`StockProvider.find_unreserved()`, `resource.md` P4).
   The OA's L1 bid (A2a) does a rough-cut dry run but no stock check; L2 S2 has only
   loose "buffer knowledge". Should the OA gain an explicit stock-awareness step in
   L1 — and if so, where does stock knowledge come from without violating ADR-01
   (RA-local knowledge, no lateral comm.)? Proposed: keep stock at the RA, document
   the mapping in §3.1, do not move it.
7. **Lot / batch processing (Los).** v1 `supplier.py` lists "lot sizes / batch sizes"
   as a requirement; v2 has no glossary term and no concept node — the OA processes
   per-VAP, not per-lot. Adding lot/batch semantics needs (a) a glossary term in
   `12-glossary.md` first, then (b) a decision on whether the OA bundles parts into
   lots and how that interacts with the per-VAP `OrderProgress`. Out of scope until
   the glossary term exists.
8. **Delivery as a named terminal step (Deliver).** "Deliver product" is a
   domain-expert step but in the concept it is one transport VAP among others; the
   order ends at A4 `OrderOutcome(DONE)` on `is_complete()`. Should the concept name
   an explicit "deliver" terminal (e.g. the customer-delivery sink `Resource
   Assignment Transition`) for legibility, or keep it as an ordinary VAP? Proposed:
   keep as VAP; §3.1 makes the mapping explicit.
9. **L3 planning trigger point semantics (knob 9).** The default (B9, completed) is
   OA-internal via `INFORM_RESULT` and matches the current B1 trigger. The `B7`
   (accepted) option is also OA-internal (`OP.set_vap_executing`) and needs no new
   event. The `R5-due` (started executing) option needs a new "execution started"
   inform from the RA — does the RA send one, or is this derived from the plan-PE due
   tick? Interacts with knob 3 (`N>1`): the trigger point determines when a new VAP
   joins the in-flight set. Lock the default and the `R5-due` event source in the epic.

### Out of scope

- Changing v1 (`agent_control/`) — frozen.
- Editing v2 base classes (`behaviours/basic.py`, `initiator.py`, `participant.py`,
  `states/basic.py`, `agents/basic.py`) — subclassed only.
- Changing `OrderProgress` semantics — reused; extensions are a separate proposal.
- The Resource Agent side — `resource.md` owns it.
- Implementing `ofact/scheduling/` — referenced as planned, not built here.

### Sub-task outline (when converted to an epic, E-006 pattern)

1. **ADR** — `OrderAgent v2 — push / persistent / 3-loop` (locks the SubOrderAgent
   drop, control-granularity knob, branch-GC termination).
2. **`OrderAgentContext` + strategies + tests** — bidding control, retry control,
   branch tree (open/commit/discard cascade), stateless `bidding_strategies` /
   `vap_selection_strategies`.
3. **L1 behaviours + tests** — `OrderFulfillmentResponder`, `OrderAwardHandler`,
   `BuildOrderRecord`, `CommitAward`; slot reserve/release.
4. **L3 behaviours + tests** — `OrderVAPSelector`, `OrderPeCFPSend/Evaluate`,
   `OrderResultHandler`, `DiscardBranch`; integrate `OrderProgress`.
5. **L2 behaviours + tests** — `OrderSupplyResponder`, `OrderSupplyReaction`,
   `DeriveSupplyPlan`; recursive branch opening against a stub RA.
6. **Integration** — `OrderAgent.setup()` wiring, provider registration, end-to-end
   L1→L3→L2 flow against stub RAs and the OPA.
