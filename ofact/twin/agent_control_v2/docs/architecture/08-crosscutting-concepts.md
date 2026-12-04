---
status: as-is
verified: 2026-11-01
---

<!-- This file was developed with AI assistance. -->

# 8. Crosscutting concepts

## 8.1 Domain model (Ofact)

| Concept | Meaning |
|---------|---------|
| **Order** | Production goal: output + process sequence |
| **Entity → Part** | consumable/transformable object |
| **Entity → Resource** | station, transporter, human |
| **Process → Transformation** | join parts into an intermediate product |
| **Process → Transition** | transport between locations |
| **plan-PE** | planned execution incl. reservations, in-/output bindings |
| **actual-PE** | actual result incl. timestamps, deviations, errors |

## 8.2 Communication & messaging

- Typed, structured payloads (JSON schema) instead of opaque body strings and
  metadata flags
- **`TemplateStore`**: central registry for message types, templates and
  routing → no "magic strings"
- Abstracted sender/receiver interfaces with `to_json()` / `from_json()`
- In simulation messages are delivered in-process by the SPADE container
  (no XMPP server); a received message wakes the agent in the same tick
  (ADR 0019)

## 8.3 Discovery concept (DF)

### Capability entry

| Field | Meaning |
|-------|---------|
| `agent_id` | Unique ID of the publishing agent |
| `capability_name` | Process name, e.g. `"painting"` |
| `capability_type` | `PROCESS_EXECUTION` \| `SUPPLY` |
| `capability_details` | Optional key-value metadata (duration, cost, buffer availability) |

### Search query

| Field | Required | Meaning |
|-------|----------|---------|
| `capability_name` | yes | Sought capability |
| `capability_type` | no | Type filter |
| `detail_filter` | no | e.g. `{"duration": {"lt": 500}}` |
| `sort_by_detail` | no | Sort key, e.g. `"duration"` |
| `sort_ascending` | no | Sort direction |
| `limit` | no | Max. number of results |

The DF is deliberately **minimal**: no orchestration, no state transitions, no
decision logic. Currency of entries is the agents' responsibility (FIPA-conformant).

## 8.4 State management

Logic and data are separated: behaviours are stateless, persistent
negotiation/order data lives in semantically named context objects. Several
behaviours may use the same `NegotiationProgress` instance concurrently.

## 8.5 Logging & diagnostics

| Feature | Realisation |
|---------|-------------|
| Dual output | Console (colored) + rotating files |
| Call path | Full module/function path; agent ID and behaviour class dynamically injectable |
| Configuration | Separate log levels for console/file, path in central `settings.py` |
| Singleton | `setup_dual_logger()`, multiple instantiation prevented |

Format:

```
2025-03-10 14:30:00 - INFO - file/agent_id/behaviour_id/state_id/fn_name - msg
```

## 8.6 Code quality & documentation

PEP8 · module/class/method docstrings with parameters, returns, exceptions ·
speaking names · `README.md` per subpackage · `/docs` directories for design
decisions · ADRs · simplified example scripts for isolated testing · Swagger UI
(`/docs`) for all REST services.

## 8.7 Test concept (current state)

| Block | Test type | Result |
|-------|-----------|--------|
| Time Provider / Service | Async script with dummy agents, staged & parallel execution | successful; scripts double as usage docs |
| Contact Provider / DF | Manual via Swagger UI, all endpoints + log check | successful |
| `TemplateStore` et al. | Isolated scripts, console output | successful |
| FSM behaviours | One behaviour per agent, e.g. `IDLE → LISTEN → COLLECT → EVALUATE → SEND → IDLE` | successful |
| End-to-end scenario | — | `⚠️ _open_` not conducted |

## 8.8 Extensibility & customisation

Domain-specific behaviour is injected via **callbacks**, ensuring a strict
separation between control flow (FSM transitions, protocol handling) and
business logic (decision functions). To add custom decision logic, subclass an
existing FSM-based behaviour and override the required decision functions — no
modification of the base architecture is needed.

### Example: Participant agent responding to CFPs

The abstract behaviour `ParticipantCFPResponseBehaviour` defines a full
lifecycle for responding to CFPs:

```text
IDLE → LISTEN → EVALUATE → BUILD → SEND → IDLE
```

To use it, subclass and implement:

- `eval_cfp_fn(cfp)` — decide whether to respond to a CFP
- `build_proposal_fn(cfp)` — generate a proposal if accepted

Each agent using this behaviour automatically:

1. Wakes up via the TimeProvider (IDLE)
2. Listens for new CFP messages (LISTEN)
3. Evaluates each CFP (EVALUATE)
4. Generates proposals if accepted (BUILD)
5. Sends proposals (SEND)

using the injected decision functions that the subclass provides.

## 8.9 Release strategies & capacity control

The `OrderPoolAgent` release pipeline splits its logic by state, not by v1
file boundaries (ADR 0008):

| Category | Stateful? | v2 form | Location |
|----------|-----------|---------|----------|
| Sequencing (`SequenceCreation`, `DeliveryDateBasedSequenceCreation`) | no | pure functions | `utils/release_strategies.py` |
| Capacity control (`CapacityControl`, `ConWIPCapacityControl`, `NoCapacityControl`) | yes | classes with `reset()` | `utils/release_strategies.py` |
| Release decision (`Release`, `UrgencyBasedRelease`) | yes | classes with `reset()` | `utils/release_strategies.py` |

Stateless sequencing helpers are testable in isolation as pure functions —
no agent or behaviour fixture required. Stateful strategy instances live in
`OrderPoolContext` (`utils/agent_context.py`), the single source of truth for
the OPA's mutable state, consistent with the §8.4 state-management concept
and ADR 0006.

## 8.10 Configuration (scenario YAML)

One YAML per scenario (`ScenarioConfig`, ADR 0021): scenario frame, runtime,
profile (`fast` / `market`), release, order agent / resource agent defaults,
engine policy, agents (resources by static model name). Validation runs at
load time (schema) and when the StateModel is loaded (references); the file
holds no credentials.

## 8.11 Main part and carrier

An order without main part gets one from stock (OA Block 3a, StockProvider
reservation). A **carrier** (AGV, box, tray, pallet, workpiece carrier) holds
the main part across processes; it is bound to one order from loading to
unloading, requests carry `carrier_id` / `keep_on_carrier`, station plan-PEs
name the carrier as support resource, and the engine checks the part on the
carrier. A passive carrier's transporter follows the allocation mode
(`dispatched`: assigned by the execution). ADR 0022.

