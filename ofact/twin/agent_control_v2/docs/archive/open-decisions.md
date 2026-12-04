<!-- This file was developed with AI assistance. -->

# Open decisions before agent_control_v2 implementation

This file consolidates every point the arc42 docs, the source code, and the
`README.md` mark as open (`⚠️ _open_`, `TODO`, or "MVP placeholder") that must
be decided before the v2 implementation can proceed. Each item carries a
short rationale and, where useful, the doc/code location it was derived
from. Decisions taken should be recorded inline (append a "Decision:" line)
or, for architecture-level decisions, as an ADR in
`docs/architecture/adr/` per the root read-order.

Priority markers:
- **[BLOCKER]** — blocks implementation of the first working v2.
- **[HIGH]** — strongly recommended before implementation.
- **[DEFERRABLE]** — can be postponed to a later iteration.

---

## 1. Architecture & Scope

### A1 — SubOrderAgent scope  *[HIGH]*
`SubOrderAgent` appears in the §5.4 building-blocks diagram but has no class,
no task file, and no ADR. Decide:
- in scope for this iteration, or deferred, or removed from the target
  architecture.

Source: `docs/architecture/05-building-blocks.md` (Level 2 diagram).

ToDo: Was bräuchtest du hier für Informationen?

Decision: SubOrderAgent IS in scope for v2. Represents one WorkOrder within an
Order, participates in negotiations.

### A2 — Digital Twin feedback loop (F6)  *[HIGH]*
Marked `⚠️ _open_` in `01`, `03`, `11`. Today the DT sends planned
`ProcessExecution`s but there is no return channel for actual-PE results
(execution outcomes, state transitions). Decide:
- DT pushes actuals back to agents, agents pull them, or out of scope for
  v2's first iteration.

Sources: `01-introduction-goals.md`, `03-context-scope.md`,
`11-risks-technical-debt.md`.

ToDo: DT pushes actuals back to agents - soll weiterhin über den change_handler laufen 
(wie bereits in agent_control - bisherige Version)

Decision: DT pushes actuals back to agents via the change handler, same pattern
as v1 (`ofact/twin/change_handler/`). Agents consume change events; no pull.

### A3 — Pull / upstream planning  *[DEFERRABLE]*
`06-runtime-view.md` states push-planning only; pull/upstream is
`⚠️ _open_`. Decide:
- is upstream planning (resources requesting work) a v2 goal or explicitly
  deferred?

Source: `06-runtime-view.md`, `agent_structure.md:31`.

ToDo: Explain, what you mean

Decision: Deferred — push-only for the first v2 iteration. Pull/upstream
planning (resources requesting work) is a later iteration.

---

## 2. Protocol & Negotiation

### P1 — Timeout / retry on agent non-response (Q7)  *[BLOCKER]*
`10-quality-requirements.md` marks this as undefined behaviour. Decide:
- retry count, backoff strategy, and final fallback (fail the CFP?
  escalate? mark agent unreachable in DF?).

Source: `10-quality-requirements.md` (Q7).

ToDo: Kannst du das nochmal näher erläutern?

Decision: On negotiation failure, the Order Agent first tries selecting a
different/alternative process (VAP) if possible. If no alternative VAP is
available, the Order Agent re-queues the Order for the next tick. This is not
a simple re-queue — alternative VAP selection is attempted first.

### P2 — CFP deadline computation  *[BLOCKER]*
ADR-08 says "deadline-based coordination" but no formula is defined. Decide:
- how deadlines are computed from preferred tick windows, tick duration, and
  number of participants.

Source: `09-architecture-decisions.md` (ADR-08).

ToDo: Kannst du das nochmal näher erläutern?

Decision: Event-driven — all expected RAs responded is the primary trigger
(`expected.issubset(received)` at `states/initiator.py:172`). A generous
global cap (`current_tick + N`, N=10 ticks) acts as a safety net. Non-responders
at the cap are treated as implicit refuse (absent from the proposals dict).

### P3 — Recursive CNET termination  *[BLOCKER]*
ADR-02 allows recursive Contract Net chains. Decide:
- max recursion depth / termination condition (e.g. when an order agent has
  no further dependencies, or a global tick budget).

Source: `09-architecture-decisions.md` (ADR-02).
ToDo: max recurision depth ist inhaltlich bereits gesetzt - keine künstliche einführen

Decision: No artificial max recursion depth. Termination is domain-driven —
an Order Agent that has no further dependencies stops the chain. The existing
domain constraints already bound recursion.

### P4 — Robustness / partial-failure tolerance  *[HIGH]*
`10` marks this aspired-but-open. Decide:
- what happens when one agent in a multi-party negotiation crashes mid-round
  (abort all, continue with remaining, retry the missing one).

Source: `10-quality-requirements.md`.

ToDo: for now - raise a NotImplementedError

Decision: Raise `NotImplementedError` for partial-failure tolerance in the
first v2 iteration. Robustness is deferred.

### P5 — Speculative-proposal evaluation  *[HIGH]*
ADR-10 says "evaluate speculative proposals" but the logic is a stub. Decide:
- evaluation criteria (cost, time, risk) and whether speculative proposals
  can be provisionally accepted then revoked.

Source: `09-architecture-decisions.md` (ADR-10).

ToDo: evaluate speculative proposals - die soll es erstmal nicht geben 

Decision: No speculative proposals in v2. `evaluate speculative proposals`
logic stays a no-op stub.

---

## 3. Agent State & Decision Logic

### D1 — Real evaluation logic (replaces trivial stub)  *[BLOCKER]*
Both `OrderEvaluateProposals` and `ResourceEvaluateProposals` use
`random.choice` with all others rated `-1`. Decide:
- the real ranking function — which inputs (preferred tick, duration, cost,
  resource fitness) and weights.

Sources: `behaviours/order.py:63-79`, `behaviours/resource.py:63-79`.

ToDo: das muss noch bestimmt werden - kannst du das nochmal abfragen? - hier kann ich noch input liefern

Decision: Three configurable planning modes (see `docs/planning-modes-v2-concept.md`):
1. **Queue/Light** — RA returns available intervals only; OA applies own
   per-process preferences. No joint `find_slots`.
2. **Deep** — Full `find_slots` combining OA + RA preferences with weights.
3. **ML** — Same as Mode 2 but `Preference.score()` replaced by an ML model.
The real ranking function is mode-dependent; see concept doc for inputs
(preferred tick, duration, cost, resource fitness) and weights.

### D2 — `eval_cfp_fn` participation decision  *[BLOCKER]*
`OrderCFPResponder` and `ResourceCFPResponder` both return `True`
unconditionally. Decide:
- the real participation gate (capacity check, capability match, conflict
  detection, load threshold).

Sources: `behaviours/order.py:105`, `behaviours/resource.py:107`.

Decision: Participation gate is mode-dependent (see `docs/planning-modes-v2-concept.md`):
- Mode 1: RA checks own availability plan for free intervals; OA checks VAP
  capability match + capacity.
- Mode 2/3: RA checks availability + computes a feasible slot; OA checks VAP
  frontier status + capacity.
The participation gate replaces the unconditional `True` return.

### D3 — `build_proposal_fn` plan derivation  *[BLOCKER]*
Both responders are "MVP placeholder" — proposals return hardcoded
`duration=10` / echo the CFP window. Decide:
- how agents derive a real execution window (query own availability plan?
  compute from process time model?).

Sources: `behaviours/order.py:115-121`, `behaviours/resource.py:119-124`.

Decision: Mode-dependent (see `docs/planning-modes-v2-concept.md`):
- Mode 1: RA queries own availability plan for the next free interval that
  fits the CFP window; duration comes from the process time model.
- Mode 2/3: RA computes a feasible slot via `find_slots` combining OA + RA
  preferences; duration from the process time model; the proposal carries
  the concrete interval (start_tick, end_tick).
OA proposals echo the CFP window + a candidate VAP + preferred tick.

### D4 — `handle_accepted` follow-up logic  *[BLOCKER]*
Both reaction behaviours are no-ops. Decide:
- what "trigger execution plan, reserve slot" concretely means — create a
  planned `ProcessExecution` in the DT? update local schedule? emit a
  confirmation message?

Sources: `behaviours/order.py:138-140`, `behaviours/resource.py:144-146`.

Decision: RA creates a planned `ProcessExecution` in the DT and reserves the
slot in its availability plan. OA updates `OrderProgress` marking the VAP as
scheduled and recording the assigned resource. Both agents persist the
negotiation outcome in their local context (`NegotiationRecord`).

### D5 — `OrderProgress` / `ResourceState` completeness  *[HIGH]*
These classes exist and are substantially implemented (`agent_context.py`,
~1366 lines with VAP frontier tracking, cascade updates, deadlock
detection). `11-risks-technical-debt.md` claims they're "missing" — the doc
is stale. Decide:
- is the current implementation the target, or does v2 require changes
  (e.g. new fields for caching, new state transitions for the
  Quality-of-Communication modes)?

Sources: `utils/agent_context.py`, `11-risks-technical-debt.md`.

Decision: The current implementation in `agent_context.py` (~1366 lines) is the
base. The v2 extensions are added incrementally during implementation, not as
an upfront redesign: (1) negotiation state tracking (`NegotiationRecord`
already exists), (2) resource availability intervals (for planning modes),
(3) SubOrderAgent progress, (4) planning mode state. The stale "missing"
claim in `11-risks-technical-debt.md` is disregarded.

### D6 — Per-agent caching strategy  *[DEFERRABLE]*
Listed as a v2 planned feature (Readme). Decide:
- what is cached (DF search results? capability lookups? proposal
  histories?), invalidation policy, and cache scope (per-agent, shared,
  TTL-based).

Source: `README.md` (planned features).

Decision: Deferred — no caching in the first v2 iteration. DF search results,
capability lookups, and proposal histories are recomputed each cycle.

---

## 4. Settings / Configuration Semantics

### S1 — "Quality of Communication" levels  *[BLOCKER]*
Readme lists 0=Classic, 1=Consent, 2=Proposal, 3=Economy. No doc defines
what each level changes in the message flow. Decide, for each level:
- which messages are sent/suppressed and how negotiation behaviour changes
  (e.g. Economy = agents propose only when marginally better; Consent = all
  proposals require explicit accept).

Source: `README.md` (planned features).

Decision: For v2 first iteration, implement only level 0 (Classic = standard
Contract Net). Levels 1 (Consent), 2 (Proposal), 3 (Economy) are deferred to
later iterations.

### S2 — "Contacts Style" levels  *[BLOCKER]*
Readme lists 0=Organisation, 1=ServiceProvider. Decide:
- what "ServiceProvider" mode changes vs "Organisation" (routing? DF query
  shape? who initiates?).

Source: `README.md` (planned features).

Decision: For v2 first iteration, use level 0 (Organisation) as default —
agents query the DF by capability (already implemented in v2 base classes).
Level 1 (ServiceProvider) semantics are deferred to later iterations.

Organisation = agents are organized in hierarchical/organizational
relationships; CFPs go to RAs based on capability match via the DF.
ServiceProvider = agents act as service providers in a marketplace; the
OA queries the DF for all RAs matching the required capability. The v2 DF
already supports both; only the Organisation routing pattern is used in
the first iteration.

---

## 5. Infrastructure / Deployment

### I1 — Container / deployment / security / network concept  *[DEFERRABLE]*
`07-deployment-view.md` marks this `⚠️ _open_`. Decide:
- Docker/K8s? network isolation between XMPP broker / DF / agents / DT?
  auth between services? XMPP credentials management.

Source: `07-deployment-view.md`.

Decision: Simple deployment — no Docker/K8s. All agents run in one Python
process, communicating via the existing SPADE/XMPP infrastructure. Network
isolation, auth, and credentials management are deferred.

### I2 — DF persistence  *[DEFERRABLE]*
`08` says "in-memory DataFrame storage". Decide:
- is in-memory acceptable for v2, or is persistence (SQLite/Redis/file)
  required? What happens on DF restart — do agents re-register?

Source: `08-crosscutting-concepts.md`.

Decision: In-memory DataFrame storage (as currently implemented in v2).
No persistence. On DF restart, agents re-register automatically via their
`setup()` cycle.

### I3 — Time service persistence/restart  *[HIGH]*
`services/README.md` says Time Management service is not implemented.
Decide:
- is a real time service in scope for v2, or does the tick come from the
  DT/simulation directly?

Source: `services/README.md`.

Decision: Use the existing `TimeProvider` architecture
(`utils/time_provider.py`). `RESTTickProvider` (line 172) coordinates ticks
via a central REST tick coordination service — per-agent `TimeProvider`
instances are NOT fully decentralized. No new TimeService needed. The tick
comes from the simulation/DT via the existing REST tick service.

---

## 6. Services

### SV1 — Change Handler v2  *[HIGH]*
`services/README.md` marks it "not implemented" (TODO). Decide:
- in scope for this iteration? If yes, define the change-event schema,
  subscription model, and which DT mutations trigger changes.

Source: `services/README.md`.

Decision: Reuse v1 Change Handler (`ofact/twin/change_handler/`) for v2.
No new Change Handler v2 implementation in this iteration. Agents consume
change events from the existing v1 change handler. A v2 Change Handler is a
follow-up epic (same pattern as E-006 OPA env-interface shim — the swap is a
one-file change later).

### SV2 — ConfigurationProvider data source  *[HIGH]*
Designed but source undefined. Decide:
- where do `flat_apc` / `sales_order` configs physically live (DT
  serialization? separate config service? files?), and how does the
  provider authenticate.

Source: `services/README.md`.

Decision: ConfigurationProvider reads directly from the Digital Twin (state
model), same as v1. The transfer layer (`Transferschicht`) provides the
data. No separate config service or file-based config. Authentication is
not needed (in-process access to the state model).

---

## 7. Testing

### T1 — End-to-end scenario test  *[HIGH]*
`08` marks this `⚠️ _open_`. Decide:
- which scenario (t_shirt? bicycle_world?), what is verified (full order →
  planning → execution → completion?), and acceptance thresholds.

Source: `08-crosscutting-concepts.md`.

Decision: Start with the t_shirt scenario
(`projects/bicycle_world/scenarios/t_shirt/`) for the first end-to-end test
— it is the smaller scenario. bicycle_world is the larger follow-up. Verify:
full order → planning → execution → completion cycle.

### T2 — Unit test suite  *[DEFERRABLE]*
`11` lists "no automated unit-test suite" as medium debt. Decide:
- is a full suite in scope for v2's first iteration, or only
  characterisation tests for the state classes
  (`OrderProgress`/`ResourceState`) that already exist?

Source: `11-risks-technical-debt.md`.

Decision: Tests where sensible. All new classes must be testable (unit tests).
Focus on testing state classes (`OrderProgress`/`ResourceState`),
strategies, and context dataclasses. Full suite coverage is not required
for the first iteration but classes must be designed for testability.

---

## 8. Data / Scenario

### DA1 — Declarative scenario format  *[DEFERRABLE]*
Readme lists YAML/JSON with schema validation as planned outlook. Decide:
- in scope now? If yes, define the schema (agents, orders, resources,
  capabilities, initial state) and whether it replaces the Excel-based init
  entirely.

Source: `README.md` (planned outlook).

Decision: Deferred. The existing hardcoded scenario init is kept for v2.
YAML/JSON schema-based scenario format is a later iteration.

### DA2 — Hardcoded scenario init replacement  *[DEFERRABLE]*
`11` lists "hardcoded scenario init (Excel)" as medium debt. Decide:
- the replacement source (declarative file? DT serialization? DB?).

Source: `11-risks-technical-debt.md`.

Decision: Use the t_shirt scenario as the v2 init source. Create `main_v2.py`
(alongside the existing `projects/bicycle_world/scenarios/t_shirt/main.py`)
that starts the v2 order agents. This is the first step — launching order
agents via the scenario init.

### DA3 — `WorkOrder` generation  *[HIGH]*
`agent_context.py` has a `WorkOrder` class but no generation logic. Decide:
- who creates WorkOrders (order agent on DT load? a separate orchestrator?
  from sales order config via ConfigurationProvider?).

Source: `utils/agent_context.py`.

Decision: The Order Agent creates WorkOrders. On DT load, the OA generates
WorkOrders from the sales order config via the ConfigurationProvider. 

---

## Summary

23 open decisions across 8 categories. Highest-blockers for implementation
(not just scaffolding): **D1–D4** (decision logic), **S1–S2** (settings
semantics — these change the entire message flow), **P1–P3** (protocol
robustness). The rest can be deferred to later iterations without blocking
the first working v2.
