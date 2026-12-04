---
status: as-is
verified: 2026-11-01
---

<!-- This file was developed with AI assistance. -->

# 12. Glossary

Module-specific terms. The framework glossary at
`docs/architecture/12-glossary.md` is the single source of truth and takes
precedence — do not invent synonyms. The terms below are specific to
`agent_control_v2` and not covered by the framework glossary.

| Term | Meaning |
|------|---------|
| AGV | Autonomous Guided Vehicle; transport unit, capacity 1 part |
| actual-PE | Actual process execution incl. timestamps and deviations |
| BicycleWorld | Reference scenario: 5 assembly stations + supermarket, ~150 parts, ~600 mio. configurations |
| CFP | Call for Proposals; negotiation opener in the Contract Net |
| CNET | Contract Net Protocol (FIPA00029) |
| DF | Directory Facilitator; yellow-pages service (FIPA00023): register, deregister, modify, search |
| DFJSP | Dynamic Flexible Job Shop Problem — here with multi-resource and integrated supply |
| FIPA | Foundation for Intelligent Physical Agents |
| FSM | Finite State Machine |
| MAS | Multi-Agent System |
| MMS | Matrix-structured Manufacturing System |
| Ofact | OpenFactoryTwin — Python platform for production digital twins |
| PE | Process Execution |
| plan-PE | Planned process execution incl. reservations and in-/output bindings |
| SPADE | Smart Python Agent Development Environment |
| Tick | Integer time unit of the agent layer; its resolution is configurable per scenario (e.g. millisecond, second, minute; default second). Mapping tick <-> datetime starts at the scenario start time (ADR 0019, planned) |
| VAP | Value-Added Process; value-adding process step (17–22 per order) |
| XMPP | Extensible Messaging and Presence Protocol |
| OPA | Order Pool Agent; coordinates order release via sequencing, capacity control, and CFP dispatch to `OrderAgent`s |
| ConWIP | Constant Work-In-Process; capacity-control strategy limiting the number of concurrently released orders |
| Capacity Control | Stateful strategy governing how many orders may be released concurrently; instance in `OrderPoolContext` |
| Release Strategy | Stateful strategy deciding whether and which order to release next; instance in `OrderPoolContext` |
| OrderPoolContext | Dataclass in `agent_context/order_pool.py` holding the OPA's mutable state (order queue, strategy instances, ConWIP targets) |
| EntityRequest | Umbrella request for an entity (Part or Resource), always sent to an `OrderAgent`; message class `EntityRequestCFP` |
| PartRequest | EntityRequest for a part (consumed, point in time `time`); sender OPA (release) or RA (supply) |
| ResourceRequest | EntityRequest for a resource (occupied, then freed; `time_window`); RA -> OA -> owning RA |
| ProcessExecutionRequest | Request to execute a process in a `time_window`; OA -> RA; message class `ProcessExecutionCFP` |
| Response mode | Commitment policy of a request: `proposal` (offer -> award/reject), `confirmation` (accept/refuse), `none` (binding, no answer) |
| Commitment | `fix` (reservation) or `estimate` (probabilistic, may be later) |
| Time preference | `asap`, `alap` or `none` within the requested time window |
| Allocation mode | Per entity group: `pre-planned` (RA fixes the concrete instance) or `dispatched` (the simulation execution picks an instance at start) |
| Branch | One planning alternative of a request inside an agent; parked while sub-requests are open, committed or discarded |
| Priority Chart (v2) | `PriorityChart`: serialisable Priority Chart of a product configuration (VAP nodes with predecessors/successors); built by `WorkOrderResolver` |
| ValueAddedProcessNode | Node of a `PriorityChart` referencing one Value Added Process |
| ValueAddedProcessProgress | OA-side progress of one VAP instance (`ValueAddedProcessState`: pending, eligible, requested, executing, completed, failed) |
| WorkOrderResolver | Service for OA Block 2 (Work Order Resolution): derives the `PriorityChart` from the Feature Pool of an Order |
| LocalSchedule | RA-local view of the resource's schedule incl. provisional reservations; holds `ScheduledProcessExecution`s |
| Carrier | Moving resource that holds the main part across several processes and is a support resource of the processes running on it: active (AGV, moves itself) or passive (box, tray, pallet, workpiece carrier; moved by a transporter). Recognised in the StateModel: non-stationary resource in a process's resource group, not its main resource, with a SUPPORT node of its entity type (ADR 0022) |
| Carrier binding | Reservation of one carrier for one order from loading until unloading; the OA keeps the `carrier_id`, the carrier pool's RA books it (ADR 0022) |
| Carrier pool | The carriers one ResourceAgent is responsible for (e.g. the Main Part AGVs, the boxes of a line) |
| Main part selection | OA Block 3a: an order without main part gets a free part of the entry VAPs' main entity type from stock, reserved through the `StockProvider` (ADR 0022) |
| ScheduledProcessExecution | Entry of a `LocalSchedule`: planned/actual ticks of one process execution on the resource (`ScheduledProcessExecutionState`: reserved, pending, executing, done, cancelled) |
