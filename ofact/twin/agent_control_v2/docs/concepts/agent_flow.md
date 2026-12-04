# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# Agent Flow — agent business-logic flow diagram (`agent_control_v2`)

## Goal and scope

This diagram shows the **business logic of all agents** in
`ofact/twin/agent_control_v2/` in domain language (Production Planning and
Control) and marks **where configuration is intended**. It consolidates the
concept docs `agents_overview.md`, `order_agent.md`, `resource_agent.md` and
`cross-cutting/order_pool_release.md` into a flow view; for per-agent details
see the respective per-agent doc.

- **Domain language:** only terms from `docs/architecture/12-glossary.md`; no
  synonyms. Node labels follow `order_agent.md` / `resource_agent.md`; code
  identifiers
  (`PeCFP`, `INFORM_RESULT`, `reply_deadline`, `OrderProgress`, …) stay in
  English, as they are the glossary terms.
- **Push system:** v2 is push-based with **persistent `OrderAgent`s** and three
  concurrent Contract-Net (CNET) loops (L1/L2/L3).
- **Orthogonal configuration:** `ReleaseConfig` (OPA), Dimension A
  (Commitment Mode) × Dimension B (Decision logic), OA/RA configuration
  parameters, `Preferences`.

## Flow diagram

```mermaid
flowchart TD
    %% ============ OPA — L0 Release (Initiator) ============
    subgraph OPA["📁 OrderPoolAgent (OPA) — L0 Release (Initiator)"]
        direction TB
        O_INIT["0. INITIALISE — load pool, reconstruct WIP, build priority sequence"]
        O_WAIT["1. WAIT — trigger (event / periodic tick)"]
        O_UPD["2. UPDATE — intake into order pool"]
        O_PRIO["3. PRIORITISE — maintain release sequence"]
        O_NEXT["4. NEXT_CANDIDATE — iterate, non-destructive cursor"]
        O_GWIP{"5a. GATE_WIP — global WIP cap"}
        O_GDUE{"5b. GATE_DUEDATE — order-specific due date"}
        O_DISP["6. DISPATCH — OrderFulfillment CFP"]
        O_AWAIT["7. AWAIT_PROPOSAL — OA bid / refuse"]
        O_REL["8. RELEASE_OR_DEFER — award or defer"]
        O_LOOP{"Loop guard — candidates left?"}

        O_INIT --> O_NEXT
        O_WAIT --> O_UPD --> O_PRIO --> O_NEXT
        O_NEXT -->|candidate| O_GWIP
        O_NEXT -->|exhausted| O_WAIT
        O_GWIP -->|count < cap| O_GDUE
        O_GWIP -->|cap reached| O_WAIT
        O_GDUE -->|due ok| O_DISP
        O_GDUE -->|skip| O_NEXT
        O_DISP --> O_AWAIT --> O_REL
        O_REL -->|released < max| O_LOOP
        O_REL -->|defer| O_NEXT
        O_LOOP -->|continue| O_NEXT
        O_LOOP -->|done| O_WAIT
    end

    %% ============ OrderAgent — persistent, one Order ============
    subgraph OA["📁 OrderAgent (persistent, one Order) — L1 participant + L3 initiator + L2 participant"]
        direction TB
        subgraph OA_L1["L1 - Order Allocation : Participant"]
            direction TB
            A1a["A1a Receive OrderFulfillment CFP"]
            A2a["A2a Rough-cut work plan (dry run)"]
            A1b["A1b Send bid (OrderBid)"]
            A1r["A1r Refuse with reason"]
            A1c["A1c Receive award (accept / reject)"]
            A3["A3 Load prior state from StateModel"]
            A2b["A2b Finalise work plan, create OrderProgress"]
            A4["A4 Completion — OrderOutcome, slot released"]

            A1a --> A2a
            A2a -->|feasible + capacity| A1b
            A2a -->|not feasible| A1r
            A1b --> A1c
            A1c -->|reject| A1a
            A1c -->|accept| A3
            A3 --> A2b
        end

        subgraph OA_L3["L3 - Planning per VAP : Initiator"]
            direction TB
            B1["B1 Task selection from ready_vaps"]
            B2["B2 Demand derivation (DeriveDemand)"]
            B4["B4 Time window + reply_deadline"]
            B5["B5 PeCFP negotiation (SendCFP / EvaluateProposals)"]
            B7["B7 Award (accept-proposal)"]
            B8["B8 Discard branch (DiscardBranch)"]
            B9["B9 Progress from actual-PE (INFORM_RESULT)"]

            B1 -->|VAP selected| B2
            B1 -->|no VAP open| A4
            B2 --> B4 --> B5
            B5 -->|proposal acceptable| B7
            B5 -->|no proposal by deadline| B8
            B8 -->|retry with new window| B1
            B8 -->|persistent failure| A4
            B7 --> B9
            B9 -->|step done, VAP open| B1
        end

        subgraph OA_L2["L2 - Supply : Participant, concurrent"]
            direction TB
            S1["S1 Receive EntitySupply CFP"]
            S2["S2 Derive plan (recursive L3 branch if needed)"]
            S3["S3 propose or refuse"]
            S4["S4 accept commit / reject discard"]

            S1 --> S2 --> S3 --> S4
        end

        A2b --> B1
        A4 -->|persistent: IDLE, no reset| A1a
        S4 -.->|committed branch| B1
        S2 -.->|partial demand| B2
    end

    %% ============ ResourceAgent — persistent, local Schedule ============
    subgraph RA["📁 ResourceAgent (persistent, local Schedule) — L3 participant + L2 initiator + R execution"]
        direction TB
        subgraph RA_L3["L3 - Process Execution : Participant"]
            direction TB
            P1["P1 CFP screening (Capability / CommitmentPolicy)"]
            P2["P2 Resolve Resource Model (ResourceModelMatcher)"]
            P3["P3 Derive Part Demand (PartDemandDeriver)"]
            P4["P4 Check Local Coverage (StockProvider)"]
            P5["P5 Park Branch (AWAITING_SUPPLY)"]
            P6["P6 Compose Branch (BranchComposer + PrioritizationStrategy)"]
            P7["P7 Send Proposal (stable flag)"]
            P8["P8 Refuse (PeRefuseReason)"]
            P9["P9 Commit — book slot, plan-PE"]
            P10["P10 Discard Branch + descendants"]

            P1 -->|feasible| P2
            P1 -->|not feasible| P8
            P2 --> P3 --> P4
            P4 -->|fully covered| P6
            P4 -->|open demand| P5
            P6 -->|slot free + feasible| P7
            P6 -->|not feasible| P8
            P7 -->|accept| P9
            P7 -->|reject / timeout| P10
        end

        subgraph RA_L2["L2 - Supply : Initiator"]
            direction TB
            RS1["S1 Build EntitySupply CFP"]
            RS2["S2 Find candidates (ContactProvider)"]
            RS3["S3 Collect + evaluate proposals"]
            RS4["S4 accept / reject"]

            RS1 --> RS2 --> RS3 --> RS4
        end

        subgraph RA_R["R - Execution"]
            direction TB
            R5["R5 forward plan-PE to env → INFORM_RESULT (actual-PE)"]
        end

        P5 --> RS1
        RS4 -->|branch resolved| P6
        RS4 -->|no coverage| P8
        P9 --> R5
    end

    %% ============ Inter-agent CNET messages (L0/L1/L2/L3) ============
    O_DISP ==>|"L1 — OrderFulfillment CFP"| A1a
    A1b ==>|"bid (OrderBid)"| O_AWAIT
    O_REL ==>|"award (accept-proposal)"| A1c
    O_REL -->|"reject / defer"| A1c

    B5 ==>|"L3 — ProcessExecution CFP (PeCFP)"| P1
    P7 ==>|"proposal (TimeSlotOffer + stable)"| B5
    B7 ==>|"accept-proposal"| P9
    P10 -.->|"reject rest"| B8
    R5 -.->|"INFORM_RESULT (actual-PE)"| B9

    RS1 ==>|"L2 — EntitySupply CFP"| S1
    S3 ==>|"supply proposal"| RS3
    RS4 ==>|"accept"| S4

    %% Shared infrastructure
    SM[("StateModel")]
    OA -.-> SM
    RA -.-> SM

    %% ============ Configuration (orthogonally injected) ============
    subgraph CFG["⚙️ Configuration — orthogonally injected (dashed)"]
        direction TB
        RC["ReleaseConfig (ADR 0010 rev 2) — OPA<br/>InitConfig · TriggerConfig · PriorityConfig · CriterionConfig · ExecutionConfig · TerminationConfig"]
        DIMA["Dimension A — Commitment Mode (RA: CommitmentPolicy)<br/>DYNAMIC (queue, earliest slot, stable=false) · FIXED (firm slot, stable=true)"]
        DIMB["Dimension B — Decision logic = Planning Modes (RA: PrioritizationStrategy)<br/>RULE (Mode 1) · PREFERENCE (Mode 2) · ML (Mode 3)"]
        OAK["OA configuration parameters (9)<br/>L1 bidding · L3 control/parallelism/VAP-selection/trigger · L3 window/retry · L2 supply"]
        RAK["RA configuration parameters (9)<br/>L3 branching/proposals/transport-chain/resume · R binding-scope · L2 supply · Warehouse replenishment"]
        PREF["Preferences (uniform OA interface)<br/>always TimeSlot + Preferences; for RULE = Preferences.EMPTY"]
    end

    %% ReleaseConfig → OPA states
    RC -.->|"InitConfig"| O_INIT
    RC -.->|"TriggerConfig"| O_WAIT
    RC -.->|"PriorityConfig"| O_PRIO
    RC -.->|"CriterionConfig (WIP)"| O_GWIP
    RC -.->|"CriterionConfig (due)"| O_GDUE
    RC -.->|"ExecutionConfig"| O_DISP
    RC -.->|"ExecutionConfig (max)"| O_REL
    RC -.->|"TerminationConfig"| O_LOOP

    %% Dimension A (Commitment Mode) → RA L3
    DIMA -.->|"free-slot lookup (P1)"| P1
    DIMA -.->|"stable flag (P7)"| P7
    DIMA -.->|"reservation policy (P9)"| P9

    %% Dimension B (PrioritizationStrategy) → RA L3 + L2
    DIMB -.->|"branch ranking (P6)"| P6
    DIMB -.->|"supply rating (S3)"| RS3

    %% OA configuration parameters → OA states
    OAK -.->|"Parameter 1 (L1 bidding)"| A2a
    OAK -.->|"Parameters 2/3/4/9 (L3 control)"| B1
    OAK -.->|"Parameters 5/6 (L3 negotiation)"| B5
    OAK -.->|"Parameter 8 (planning mode, reference)"| B5
    OAK -.->|"Parameter 7 (L2 supply)"| S2

    %% RA configuration parameters → RA states
    RAK -.->|"Parameters 1/3 (branching/proposals)"| P1
    RAK -.->|"Parameter 4 (transport-chain)"| P6
    RAK -.->|"Parameter 5 (resume)"| P5
    RAK -.->|"Parameter 6 (binding scope)"| P9
    RAK -.->|"Parameter 7 (L2 supply)"| RS1
    RAK -.->|"Parameter 9 (prioritization, reference)"| P6

    %% Preferences → OA L3 (PeCFP)
    PREF -.->|"on every PeCFP"| B5

    %% ============ classDef (colour coding) ============
    classDef opa fill:#e6e0f8,stroke:#5b3fa0,color:#3b1e6b
    classDef oa fill:#dce9f7,stroke:#2b5d8a,color:#1e3a5f
    classDef ra fill:#fdf6e6,stroke:#b07d2b,color:#5c3e16
    classDef cfg fill:#fef3c7,stroke:#92400e,color:#78350f
    classDef shared fill:#f4f4f4,stroke:#555,color:#222

    class O_INIT,O_WAIT,O_UPD,O_PRIO,O_NEXT,O_GWIP,O_GDUE,O_DISP,O_AWAIT,O_REL,O_LOOP opa
    class A1a,A2a,A1b,A1r,A1c,A3,A2b,A4,B1,B2,B4,B5,B7,B8,B9,S1,S2,S3,S4 oa
    class P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,RS1,RS2,RS3,RS4,R5 ra
    class RC,DIMA,DIMB,OAK,RAK,PREF cfg
    class SM shared
```

## Legend

| Colour      | Meaning                                                                  |
|-------------|--------------------------------------------------------------------------|
| Purple      | `OrderPoolAgent` (OPA) — L0 Release (Initiator)                          |
| Blue        | `OrderAgent` (OA) — L1 participant, L3 initiator, L2 participant         |
| Amber       | `ResourceAgent` (RA) — L3 participant, L2 initiator, R execution        |
| Yellow      | Configuration — orthogonally injected (dashed arrows)                   |
| Grey        | `StateModel` — shared structure (no control logic)                      |

**Arrows:** `==>` CNET message between agents (L1/L2/L3); `-->` control flow
within an agent; `-.->` configuration injection or loose coupling.

## Per-state walkthrough

A short explanation of every state (bubble) in the diagram — 2–3 sentences
each, grouped by agent and loop. Arrow semantics (`==>` CNET message, `-->`
control flow, `-.->` configuration injection or loose coupling) are called out
where they are load-bearing.

### 🟣 OPA — L0 Release (Initiator)

**`O_INIT` — 0. INITIALISE** (once at start): Loads the existing order pool and
reconstructs the WIP state — i.e. already-released but not-yet-completed
`Order`s — so the OPA continues consistently after a restart. Then the initial
priority sequence is built. Configured via `InitConfig` (`load_existing_orders`,
`reconstruct_wip`, `drain_on_start`).

**`O_WAIT` — 1. WAIT**: The OPA blocks waiting for a release trigger — an event
or, as fallback, a periodic tick. Until the trigger fires the OPA is inactive.
The trigger set and the fallback period come from `TriggerConfig`.

**`O_UPD` — 2. UPDATE**: New, changed or removed `Order`s are taken into the
order pool (intake). The pool contents are made current before prioritisation
runs.

**`O_PRIO` — 3. PRIORITISE**: The release sequence is maintained — the rule
decides whether to sort by FIFO, planned start or slack. The sequence is
non-destructive; the cursor further down does not change it. Configured via
`PriorityConfig`.

**`O_NEXT` — 4. NEXT_CANDIDATE**: A cursor iterates over the prioritised
sequence and hands the next candidate to the gates. When the sequence is
exhausted the OPA returns to `WAIT` — this impulse is finished.

**`O_GWIP` — 5a. GATE_WIP**: Global WIP guard — checks whether the number of
currently released `Order`s is below the WIP cap. When the cap is reached the
candidate is skipped and the OPA returns to `WAIT`. Configured via
`CriterionConfig` (`wip_cap`, `advance_horizon`).

**`O_GDUE` — 5b. GATE_DUEDATE**: Order-specific due-date check — is the
candidate inside the release horizon (early enough to still be worked
meaningfully)? On "skip" the next candidate is taken; on "due ok" the candidate
is dispatched.

**`O_DISP` — 6. DISPATCH**: The OPA sends an `OrderFulfillment` CFP to the
persistent `OrderAgent` of the candidate — L1 negotiation starts (arrow `==>`
to `A1a`). The CFP timeout is set via `ExecutionConfig`.

**`O_AWAIT` — 7. AWAIT_PROPOSAL**: The OPA waits for the `OrderBid` (bid) or a
refuse from the `OrderAgent`. During this phase the OPA side of the L1 CNET
runs.

**`O_REL` — 8. RELEASE_OR_DEFER**: Decision on the candidate — on an acceptable
bid the award is given (`accept-proposal`, the `Order` becomes "released"),
otherwise the candidate is deferred. The number of releases per impulse is
bounded by `max_simultaneously_released` (`ExecutionConfig`).

**`O_LOOP` — Loop guard**: Loop guard — are candidates left and is the release
quota not exhausted (`max_releases_per_cycle`, `TerminationConfig`)? If so,
continue to the next candidate; otherwise return to `WAIT`.

### 🔵 OrderAgent (OA) — persistent, owns exactly one `Order`

#### L1 — Order Allocation (Participant)

**`A1a` — A1a Receive OrderFulfillment CFP**: The persistent `OrderAgent`
receives the `OrderFulfillment` CFP from the OPA — L1 negotiation starts. Since
the OA is persistent and owns exactly one `Order`, the CFP always targets "its"
order.

**`A2a` — A2a Rough-cut work plan (dry run)**: The OA runs a rough-cut estimate
of the work plan (dry run, without booking slots) and checks whether the order
is roughly feasible and whether it has capacity to bid. This decides bid vs.
refuse and is governed by OA parameter 1 (L1 bidding policy).

**`A1b` — A1b Send bid**: The OA sends its `OrderBid` as a proposal to the OPA
(arrow `==>` to `O_AWAIT`). The bid is the binding L1 statement that the order
can be worked.

**`A1r` — A1r Refuse with reason**: On non-feasibility the OA sends a refuse
with reason to the OPA — the order is not released in this impulse (deferred).

**`A1c` — A1c Receive award**: The OA receives the OPA decision — accept
(award) or reject. On reject it returns to `A1a` (slot stays free, the OA stays
IDLE for the next CFP); on accept it proceeds to load the prior state.

**`A3` — A3 Load prior state**: On award the OA loads the prior state from the
`StateModel` — stocks, occupied slots, existing `ProcessExecution`s. This gives
the basis for the final plan.

**`A2b` — A2b Finalise work plan**: The work plan is finalised and the
`OrderProgress` is created — the VAP-DAG as the progress structure that the L3
loop works through step by step. This state is the entry point for L3 (arrow to
`B1`).

**`A4` — A4 Completion**: Completion — `OrderOutcome` is set (SUCCESS / FAILED)
and the slot is released. Because the OA is persistent it then goes IDLE (no
reset) and waits for the next `OrderFulfillment` CFP (arrow back to `A1a`).

#### L3 — Planning per VAP (Initiator)

**`B1` — B1 Task selection**: The OA selects the next VAP from the `ready_vaps`
— prerequisites met, predecessor VAPs completed. The selection order is
governed by OA parameter 4 (VAP selection). When no VAP is open the OA proceeds
to completion `A4`.

**`B2` — B2 Demand derivation**: For the chosen VAP the OA derives the resource
demand (`DeriveDemand` — which `ProcessExecution`, at which `ResourceAgent`s,
with which parts). This is the basis for the PeCFP negotiation.

**`B4` — B4 Time window + reply_deadline**: The OA sets the time window and the
`reply_deadline` for the PeCFP negotiation (OA parameter 5). These determine how
long the OA waits for RA proposals and by when a slot must be reserved.

**`B5` — B5 PeCFP negotiation**: The OA runs the CNET negotiation with the
`ResourceAgent`s — `SendCFP`, waiting for proposals, `EvaluateProposals`. The
evaluation logic references OA parameter 8 (planning mode = `RULE` /
`PREFERENCE` / `ML`); the OA always requests `TimeSlot + Preferences`.

**`B7` — B7 Award**: On an acceptable proposal the OA awards (`accept-proposal`)
to the RA (arrow `==>` to `P9`) — the slot is booked and a `plan-PE` is created.
With several VAPs in flight (OA parameter 3, parallelism degree) several B5
negotiations can run at once.

**`B8` — B8 Discard branch**: When no acceptable proposal arrives by
`reply_deadline` the branch is discarded (`DiscardBranch`). With a retry budget
(OA parameter 6) the OA tries a new time window; on persistent failure it
proceeds to completion `A4` with `OrderOutcome` FAILED.

**`B9` — B9 Progress**: The OA takes the `actual-PE` via `INFORM_RESULT` from
the RA (arrow from `R5`) and records the progress in `OrderProgress`. When the
step is done and another VAP is open it returns to `B1`; when the VAP-DAG is
complete it proceeds to completion `A4`.

#### L2 — Supply (Participant, concurrent with L3)

**`S1` — S1 Receive EntitySupply CFP**: The OA receives an `EntitySupply` CFP
from a `ResourceAgent` (arrow `==>` from `RS1`) — the RA has open part demand
and asks the OA. L2 runs in parallel to L3 inside the same persistent
`OrderAgent`.

**`S2` — S2 Derive plan**: The OA derives a supply plan — for partial demand a
recursive L3 branch is opened (in-memory via `branch_id`, no `SubOrderAgent`).
Whether and how deep to recurse is governed by OA parameter 7
(`max_recursion_depth`).

**`S3` — S3 propose or refuse**: The OA answers with a proposal or a refuse
(arrow `==>` to `RS3`). The decision of when to propose vs. refuse is governed
by OA parameter 7 (L2 supply response policy).

**`S4` — S4 accept commit / reject discard**: The OA receives the RA decision —
commit of the branch (arrow from `RS4`) or discard. A committed branch feeds
back into L3 (dashed arrow to `B1`); a discarded branch is cleaned up via
branch-GC.

### 🟠 ResourceAgent (RA) — persistent, owns a local schedule

#### L3 — Process Execution (Participant)

**`P1` — P1 CFP screening**: The RA screens the PeCFP — capability (can the
resource run the `Process` at all?) and `CommitmentPolicy` (DYNAMIC / FIXED =
Dimension A). Not feasible → refuse (`P8`). RA parameters 1 / 3 (branching,
proposals per CFP) act here.

**`P2` — P2 Resolve Resource Model**: The resource model is resolved
(`ResourceModelMatcher` — which concrete resource, which local schedule). This
tells the RA on which schedule it is planning.

**`P3` — P3 Derive Part Demand**: The RA derives the part demand
(`PartDemandDeriver` — which parts / stations are needed for this
`ProcessExecution`). This is the input to the coverage check.

**`P4` — P4 Check Local Coverage**: The RA checks via the `StockProvider`
whether the demand is locally covered. Fully covered → compose branch; open
demand → park the branch and request supply.

**`P5` — P5 Park Branch**: On open demand the branch is parked
(`AWAITING_SUPPLY`) and the L2 supply loop is started (`EntitySupply` CFP to the
OA, arrow to `RS1`). The resume mechanism (park/resume vs. blocking await) is
governed by RA parameter 5.

**`P6` — P6 Compose Branch**: The RA composes the branch (`BranchComposer` +
`PrioritizationStrategy` = Dimension B) — slot search in the local schedule and
feasibility check. Free slot + feasible → proposal; otherwise refuse. The
branch ranking is determined by `PrioritizationStrategy` (Mode 1 / 2 / 3).

**`P7` — P7 Send Proposal**: The RA sends the proposal to the OA
(`TimeSlotOffer` + `stable` flag, arrow `==>` to `B5`). The `stable` flag follows
the commitment mode: `FIXED` = `stable=true` (firm slot), `DYNAMIC` =
`stable=false` (queue, earliest slot).

**`P8` — P8 Refuse**: The RA sends a refuse with `PeRefuseReason` — capability
missing, no free slot, no coverage. The OA then decides on retry or discard.

**`P9` — P9 Commit**: On `accept-proposal` from the OA (arrow from `B7`) the RA
books the slot in the local schedule and creates a `plan-PE`. The reservation
policy (DYNAMIC vs. FIXED) and the binding scope (RA parameter 6) act here.

**`P10` — P10 Discard Branch**: On reject or timeout the RA discards the branch
and all descendants (branch-GC, cascade-to-descendants). A "reject rest" goes
back to the OA (dashed arrow to `B8`).

#### L2 — Supply (Initiator)

**`RS1` — S1 Build EntitySupply CFP**: The RA builds the `EntitySupply` CFP — it
has open part demand and asks the OA (arrow `==>` to `S1`), never another RA
(ADR-01). The L2 supply response policy is governed by RA parameter 7.

**`RS2` — S2 Find candidates**: The RA finds candidates via the
`ContactProvider` — which `OrderAgent`s or sources could cover the demand.

**`RS3` — S3 Collect + evaluate proposals**: The RA collects the proposals and
evaluates them — the supply rating is governed by `PrioritizationStrategy`
(Dimension B) (arrow from `S3`).

**`RS4` — S4 accept / reject**: The RA decides — accept (branch resolved, arrow
to `P6`) or reject (no coverage, arrow to `P8`). On accept the parked branch is
resumed.

#### R — Execution

**`R5` — R5 forward plan-PE**: The RA forwards the `plan-PE` to the
`Environment` — the actual execution runs there. On completion `INFORM_RESULT`
with the `actual-PE` is sent to the OA (dashed arrow to `B9`). The binding scope
(RA parameter 6) decides how exclusively resources are bound.

### 🟡 Configuration (orthogonally injected, dashed arrows)

**`RC` — ReleaseConfig**: OPA release configuration in 6 sections —
`InitConfig`, `TriggerConfig`, `PriorityConfig`, `CriterionConfig`,
`ExecutionConfig`, `TerminationConfig` (ADR 0010 rev 2). It is injected
orthogonally into the OPA states — e.g. `wip_cap` into `O_GWIP`,
`max_simultaneously_released` into `O_REL`, the trigger set into `O_WAIT`.

**`DIMA` — Dimension A (Commitment Mode)**: RA `CommitmentPolicy` — `DYNAMIC`
(queue, earliest slot, `stable=false`) vs. `FIXED` (firm slot, `stable=true`).
It determines what the OA gets back and how stable the commitment is. It acts
on `P1` (free-slot lookup), `P7` (`stable` flag), `P9` (reservation).

**`DIMB` — Dimension B (Decision logic)**: RA `PrioritizationStrategy` — `RULE`
(Mode 1, FiFo / LiFo / SPT / EDD), `PREFERENCE` (Mode 2), `ML` (Mode 3). It
determines how prioritisation / selection happens. It acts on `P6` (branch
ranking) and `RS3` (supply rating).

**`OAK` — OA configuration parameters (9)**: Nine configurable OA parameters —
L1 bidding policy (when bid vs. refuse), L3 control granularity
(`plan-then-push` vs. `stepwise-control`), parallelism degree, VAP selection,
window / retry, L2 supply response, planning-mode reference, trigger point.
They act on `A2a`, `B1`, `B5`, `S2`.

**`RAK` — RA configuration parameters (9)**: Nine configurable RA parameters —
branching, proposals per CFP, transport-chain granularity, resume mechanism,
binding scope, L2 supply, warehouse replenishment reference, prioritization
reference. They act on `P1`, `P5`, `P6`, `P9`, `RS1`.

**`PREF` — Preferences**: Uniform OA interface — the OA always requests
`TimeSlot + Preferences`; for `RULE` as `Preferences.EMPTY` (null object). It
acts on every PeCFP in `B5`. The `Preference` interface (`find_slots`,
`Combine`) is intended for Mode 2 / 3 but not yet implemented — until then Mode
1 applies.

### ⚪ Shared infrastructure

**`SM` — StateModel**: Shared central structure — OA and RA read and write
state through it (stocks, occupied slots, `ProcessExecution`s, `OrderProgress`).
It holds **no** control logic — control lives in the agents, the `StateModel`
is pure structure (AGENTS invariant).

## The three CNET loops (walkthrough)

| Loop | Trigger | Runs in | Ends with |
|------|---------|---------|-----------|
| **L1 — Order Allocation** (OA participant) | `OrderFulfillment` CFP from OPA | always, even at full load | bid / refuse; on award → commit + trigger L3; on reject → release slot |
| **L3 — Planning per VAP** (OA initiator) | award (L1) or actual-PE (B9) | while `open_vaps` not empty | `A4` completion (`OrderOutcome`) on `is_complete()` or persistent failure |
| **L2 — Supply** (OA participant, concurrent with L3) | `EntitySupply` CFP from RA | parallel to L3 | branch commit or discard |

- **L0 — Release** (OPA): event-driven release with WIP regulation; one impulse
  can release several `Order`s until the WIP limit is reached.
- **L2/L3 recursion:** L2 and L3 run in the same persistent `OrderAgent` and can
  call each other recursively. Termination via `reply_deadline` + branch-GC
  (`branch_id`, cascade-to-descendants); primarily domain-driven by the finite
  VAP-DAG, with `max_recursion_depth` as a backstop.
- **No `SubOrderAgent`:** recursion runs in-memory via `branch_id`; the OA stays
  persistent and owns exactly one Customer-`Order` for its lifetime.
- **No RA↔RA traffic** (ADR-01): an RA with open demand sends an `EntitySupply`
  CFP to the OA, never to another RA.

## Configuration points (overview)

Configuration is **orthogonal** to the business logic and is injected via dashed
arrows. It comprises five groups:

### 1. `ReleaseConfig` (OPA, ADR 0010 rev 2) — 6 sections

| Section            | Injected into OPA state        | Switches                                        |
|--------------------|-------------------------------|-------------------------------------------------|
| `InitConfig`       | 0. INITIALISE                 | `load_existing_orders`, `reconstruct_wip`, `drain_on_start` |
| `TriggerConfig`    | 1. WAIT                       | event set, `periodic_period` (fallback)         |
| `PriorityConfig`   | 3. PRIORITISE                 | rule: FIFO / planned start / slack              |
| `CriterionConfig`  | 5a. GATE_WIP / 5b. GATE_DUEDATE | `wip_cap`, `advance_horizon`, gate combination |
| `ExecutionConfig`  | 6. DISPATCH / 7. AWAIT_PROPOSAL | CFP timeout, `max_simultaneously_released`    |
| `TerminationConfig`| 8. Loop guard                 | `max_releases_per_cycle`, abort conditions      |

### 2. `ResourceDemandSatisfaction` (RA) — Dimension A × Dimension B

| Dimension | Meaning | Variants |
|-----------|---------|----------|
| **A — Commitment Mode** (`CommitmentPolicy`) | What the OA receives back / stability of the commitment | `DYNAMIC` (queue, earliest slot, `stable=false`) · `FIXED` (firm slot, `stable=true`) |
| **B — Decision logic** (`PrioritizationStrategy`) | How prioritisation/selection happens | `RULE` (Mode 1, FiFo/LiFo/SPT/EDD) · `PREFERENCE` (Mode 2) · `ML` (Mode 3) |

Uniform OA interface: the OA always requests `TimeSlot + Preferences`; for `RULE`
as `Preferences.EMPTY` (null object). Six valid combinations (A × B). Injected
into RA P1 (free-slot lookup), P6 (branch ranking), P7 (`stable` flag), RS3
(supply rating).

### 3. OA configuration parameters (9) — `order_agent.md`

| # | Parameter | Group | Switches |
|---|-----------|-------|----------|
| 1 | L1 bidding policy | L1 | when bid vs. refuse |
| 2 | L3 control granularity | L3 control | `plan-then-push` vs. `stepwise-control` |
| 3 | L3 parallelism degree | L3 control | how many VAPs in-flight (`N=1` … `N=k`) |
| 4 | L3 VAP selection | L3 control | order of `ready_vaps` |
| 5 | L3 window & deadline | L3 negotiation | `reply_deadline` / `reservation_until` |
| 6 | L3 branch/retry policy | L3 negotiation | retry budget, persistent failure → A4 FAILED |
| 7 | L2 supply response policy | L2 | when propose vs. refuse; `max_recursion_depth` |
| 8 | Planning mode (reference) | L3 evaluation | Mode 1/2/3 for proposal evaluation |
| 9 | L3 planning trigger point | L3 control | which event triggers the next VAP (`stepwise-control` only) |

### 4. RA configuration parameters (9) — `resource_agent.md`

| # | Parameter | Group | Switches |
|---|-----------|-------|----------|
| 1 | L3 responder branching | L3 | `max_branches_per_cfp` |
| 2 | L3 commitment & reservation policy | L3 | `DYNAMIC` vs. `FIXED` (= Dimension A) |
| 3 | L3 proposals per CFP | L3 | 1 vs. N alternatives |
| 4 | L3 transport-chain granularity | L3 | one proposal per chain vs. n PeCFPs |
| 5 | L3 resume mechanism | L3 | park/resume vs. blocking await |
| 6 | Exclusive binding scope | R | only `PassiveMovingResource`/AGV vs. all |
| 7 | L2 supply response / recursion | L2 | propose vs. refuse; `max_recursion_depth` |
| 8 | Replenishment policy (reference) | Warehouse | own L1-Order via OPA vs. external |
| 9 | L3 prioritization (reference) | L3 | `PrioritizationStrategy` = Mode 1/2/3 (= Dimension B) |

### 5. `Preferences` (planned, `ofact/scheduling/`)

`Preference` ABC + `Combine` + `find_slots` — reference interface for L3
proposal evaluation (Mode 2/3) and RA `BranchComposer` /
`SupplyProposalEvaluator`. Not yet implemented; until then Mode 1 (`RULE`).

## Sources

- `agents_overview.md` — Level-1 agent architecture, 3 CNET loops, FSM layer split.
- `order_agent.md` — Order-Agent business logic (L1/L2/L3), 9 configuration parameters.
- `resource_agent.md` — Resource-Agent business logic (L3/L2/R), 9 configuration parameters.
- `cross-cutting/order_pool_release.md` — OPA release config (`ReleaseConfig` system, 10-state FSM).
- `cross-cutting/configurations.md` — `ResourceDemandSatisfaction` (A × B).
- `cross-cutting/preferences.md` — scheduling/matching logic, strategies.
- `docs/architecture/12-glossary.md` — authoritative domain language.
