# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# 0022. Select the main part from stock and bind a carrier for the order (v2)

- Status: accepted
- Date: 2026-11-01
- Revisions:
    - 2026-11-01 — framing generalised (user): a carrier is any moving resource
      that holds the main part across processes — an AGV, but also a box, tray,
      pallet or workpiece carrier, which is itself moved by a transporter. The
      t_shirt Main Part AGV stays as the example.
    - 2026-11-01 (E-017 T-0118, user decision) — a ResourceAgent plans with one
      resource only (found: "first resource wins", one local schedule per
      agent). E-017 therefore uses one ResourceAgent per carrier (pool of one);
      the OA's request reaches all carrier agents via the DF and the earliest
      offer selects the carrier. Pools with several carriers per agent follow
      with T-0123.
    - 2026-11-01 (E-017, user decision "box and AGV workflow completely equal;
      what the simulation execution does depends on the configuration") —
      Decision 3 "move" and Decision 5 revised: a passive carrier (box) is the
      main resource of its own steps like an AGV; the transporter of its move
      (AGV) is a further resource whose allocation mode decides: `dispatched`
      → the simulation execution assigns a free one at start; `pre-planned` →
      needs a ResourceRequest (not built; the request is refused with a reason).
      No agent-to-agent delegation for boxes.
    - 2026-12-05 (T-0330, user: "bei Abholung wäre auch eine Anfahrt sinnvoll")
      — Decision 3: a single pick up at a station (process with the carrier as
      destination, e.g. loading at the warehouse) also gets the **access** first
      if the carrier is elsewhere (chain access → pick up). An access is any
      process the carrier performs from its location to the station whose main
      entity is the carrier or that needs no part at all (generated models have
      no part demand). A carrier standing on several stations is at the one a
      drive of it starts from.
- Affects (E-017):
    - `ofact/twin/agent_control_v2/behaviours/order.py`, `agent_context/order.py` —
      main part selection, carrier binding per order
    - `ofact/twin/agent_control_v2/services/stock_provider.py` — part reservation
    - `ofact/twin/agent_control_v2/utils/transport_chain.py`,
      `behaviours/resource.py`, `agents/resource.py` — access step, carrier kept,
      carrier in the plan-PE, passive carriers moved by a transporter
    - `ofact/twin/agent_control_v2/utils/messaging_models.py` — `carrier_id`,
      `keep_on_carrier`
    - `ofact/env/simulation/v2/events.py`, `engine.py` — part on the carrier
- Related:
    - ADR 0020 (Simulation Execution v2) — part gate, exclusive resources
    - ADR 0021 (scenario YAML) — the t_shirt scenario that needs this
    - `docs/concepts/resource_agent.md` — allocation mode (further resources:
      pre-planned, slot booked in every schedule), binding scope
    - Epic E-016 T-0111 (blocked by this), user decisions 2026-11-01 ("new epic:
      carrier"; "more general framing — besides the AGV a box etc. can be the
      carrier")

## Context

The v2 MVP (E-015) assumes that an order knows its main part
(`order.products`) and that a transport delivers the main part into the storage
of the station where the next value added process runs. Many factories work
differently: the workpiece is taken from stock when the order starts, and it
travels on or in a **carrier** through its processes — an AGV that stays under
the workpiece, a box or tray it lies in, a pallet or a workpiece carrier on a
conveyor. The processes then need the carrier as a support resource, and the
station has no storage for the workpiece itself.

Example, found in E-016 T-0111 with the real t_shirt StateModel:

1. **No main part in the order.** `order.products` is empty. The first value
   added process (`produce black t shirt`) has a main entity node of type
   `Black T Shirt` that *exists* (not created): a shirt is taken from the
   warehouse stock (100 per colour).
2. **The Main Part AGV is the carrier.** The shirt is loaded onto a Main Part
   AGV at the warehouse (warehouse → AGV), the AGV moves (station → station),
   the printing runs with the AGV as support resource (resource group
   `[Screen Printer, Main Part AGV]`, SUPPORT node), and at the end `main part
   unloading` (main resource: the AGV; AGV → warehouse) and `customer delivery`
   follow. The printers have no drop-off for the shirt. Empty AGVs move with
   `transport access`.

A box as carrier would look the same, with one difference: the box does not
move itself; a transporter (AGV, conveyor, worker) moves the box with the
workpiece in it.

## Decision

Terms (added to the v2 glossary):

- **carrier** — a moving resource (active: AGV; passive: box, tray, pallet,
  workpiece carrier) that holds the main part across several processes and is
  a support resource of the processes running on it. Recognised from the
  StateModel: a non-stationary resource in a process's resource group, not
  its main resource, with a SUPPORT node of its entity type.
- **carrier binding** — the reservation of one carrier for one order from
  loading until unloading.
- **carrier pool** — the carriers one ResourceAgent is responsible for (e.g.
  the Main Part AGVs, the boxes of a line).

### 1. Main part selection (OA, Block 3a)

If the order has no main part, the OrderAgent selects it before its first
request: the entity type is the main entity type of the entry value added
processes of the Priority Chart; the instance is a free part of that type in
stock, reserved through `StockProvider.reserve_part(entity_type, order_id)`
(in-process ledger, so two OrderAgents never select the same part). The OA
keeps it in its `OrderRecord` (`main_part_id`) and sends it with every request
as today. The StateModel learns the assignment through the actual-PEs; the
`Order` object is not written by the agent.

No free part → the order fails in Block 3a with reason `no_main_part_in_stock`.

### 2. Carrier binding (OA, Block 4, and the ResourceAgent of the carrier pool)

The first supply of an order's main part to a process that needs a carrier is
answered with a concrete carrier: the ResourceAgent of the carrier pool selects
a free carrier, plans the loading (and the moves, Decision 3) and returns the
carrier id in its proposal. The OA stores the binding in its `OrderRecord`
(`carrier_id`) and puts `carrier_id` into every later request of the order that
concerns the main part. The pool's ResourceAgent books the bound carrier for
the order from the start of the loading until the end of the unloading (one
booking "carrier binding" in its local schedule; no other order can get the
carrier meanwhile).

### 3. Moving the main part on its carrier

The chain derived from the transition models (E-015 T-0105) gets these rules:

- **access** (empty move of the carrier, or of the transporter to the carrier)
  first, if it is not at the origin;
- **pick up / loading** only if the part is not on the carrier yet;
- **move**: the carrier is the main resource of its move in both cases. An
  active carrier (AGV) moves itself; for a passive carrier (box) the process
  has the transporter (AGV, conveyor, worker) as a further resource, whose
  allocation mode (`ResourceAgentConfig`) decides: `dispatched` — the
  simulation execution assigns a free transporter at start; `pre-planned` —
  would need a ResourceRequest (not built; refused with a reason). The
  agents' workflow is identical for AGV and box;
- **drop off / unloading** only if the request does not say `keep_on_carrier`
  (the next process needs the carrier as support).

### 4. Process on a carrier (station ResourceAgent)

The availability check of a station ResourceAgent treats the main part as
present when it is on a carrier that is at its resource at the planned start
(promised by the supply answer). The EntityRequest of the station carries
`keep_on_carrier: true` when its process has a SUPPORT node of a carrier's
entity type; the supply answer (OA, Block 4) returns the `carrier_id`. The
station RA puts the carrier into the plan-PE (`resources_used`, resource group
of the process) — the carrier is a further resource, pre-planned.

A process whose main resource is the carrier (t_shirt: `main part unloading`)
is requested from the carrier pool's ResourceAgent with `carrier_id` and runs
on the bound carrier. The finish of the unloading ends the carrier binding.

### 5. Simulation execution

- A plan-PE whose resources contain the carrier of its main part checks the
  part *on the carrier* (part gate origin = carrier), not at the origin.
- The carrier is an exclusive resource of the plan-PE while it runs. Between
  two plan-PEs the engine does not hold it; the carrier binding in the pool's
  schedule keeps other orders away.
- A further resource the plan-PE leaves open (allocation mode `dispatched`,
  e.g. the transporter of a box) is assigned at start: the first free and
  available resource of its type (resource pool gate); the actual-PE names it.
  Relocation of the assigned transporter is not simulated yet.

## Consequences

- Factories with workpiece carriers run on v2 with their model as it is;
  t_shirt stays comparable with v1.
- Requests get two optional fields (`carrier_id`, `keep_on_carrier`);
  proposals of supplies and transports return `carrier_id`. Scenarios without
  carriers behave as before (fields unset).
- The pool's ResourceAgent holds one booking per bound carrier for the
  duration of an order; the number of carriers limits the orders in work (as
  in reality).
- Main part selection is a first OA-level reservation (StockProvider ledger);
  replenishment and several main parts per order stay out of scope.
- E-017 builds and tests the active carrier (AGV, t_shirt) end to end and the
  passive carrier (box moved by an AGV) on the mini factory.

## Alternatives considered

- **ResourceRequests from the station RA to the carrier pool** (planning tree,
  concept): more general, but the MVP decided against ResourceRequests, and the
  carrier must be the *same* one for the whole order, which the OA-level binding
  expresses directly. Kept for later.
- **v2 variant of the t_shirt model without carrier support.** Faster, but no
  longer comparable with v1 and hides a common factory pattern. Rejected by the
  user.
- **Main part chosen by the first station RA.** Later stations and the OA would
  have to learn it from answers; the OA owns the order and is the natural
  place. Rejected.

## Open points

1. Entity type matching with super types (`T Shirt` nodes in later processes
   vs. the selected `Black T Shirt`): use the StateModel's super type check;
   verify in E-017 T-0117.
2. Where free carriers wait between orders (t_shirt: loading stations): stay
   where the unloading ended (default, no extra move), or return with an access
   move — revisit with the KPIs.
3. Nested carriers (part in a box on an AGV for the whole order): not covered;
   the box is the carrier, the AGV only a transporter.
