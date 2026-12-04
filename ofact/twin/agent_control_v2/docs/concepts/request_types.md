<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Request Types

**EntityRequest** is the umbrella term for PartRequest and ResourceRequest
(Entity = Part | Resource). Every EntityRequest goes to an **OrderAgent**:
from the OPA to Order Fulfillment Evaluation, from an RA to Entity Supply
Fulfillment Evaluation. There is no RA↔RA traffic (ADR-01). Both request
types ask for an entity, but with different semantics:

- **PartRequest**: the part is consumed. It is a point-in-time event.
- **ResourceRequest**: the resource is occupied, then freed again. It spans a time window.

## Attributes

| Attribute | Values | Applies to |
|---|---|---|
| **time / time_window** | point in time (`time`) · time window (`time_window`) | `time`: PartRequest · `time_window`: ResourceRequest, ProcessExecutionRequest |
| **time preference** | `asap` (as soon as possible) · `alap` (as late as possible, just-in-time) · `none` (anywhere inside) | all |
| **price** | request: maximum price the requester accepts · offer: quoted price | EntityRequests (PartRequest, ResourceRequest) |
| **commitment** | `fix` (reservation) · `estimate` (probabilistic, may be later) | all |
| **response mode** | `proposal` · `confirmation` · `none` | all |

**Response mode** (the commitment policy of the exchange):

| Mode | Flow | FIPA | Rounds |
|---|---|---|---|
| `proposal` | request → offer → award / reject | Contract Net | 2 |
| `confirmation` | request → accept / refuse | Request (agree / refuse) | 1 |
| `none` | request only, binding without answer; the responder executes and reports the result | Inform | 0 |

`none` is the fastest mode: no negotiation, only results (e.g. actual-PE)
come back. The responder may still refuse if it cannot execute at all.

## Request table

| Request | Content | Time spec | Sender → Receiver | List | Commitment | `proposal` (offer → award/reject) | `confirmation` (accept/refuse only) |
|---|---|---|---|---|---|---|---|
| **PartRequest** | part P (+ feature set), location L, `time`, time preference, price | point in time (latest `time`) | OPA → OA · RA → OA | kit (all-or-nothing · partial) | fix | "P is at L at 10:40, price X" | "Confirmed: P at L by `time`" |
| | | | | | estimate | "P expected at L at 10:40 (90 %), price X" | "Accepted: P expected by `time` (90 %)" |
| **ResourceRequest** | resource type, location L, `time_window`, time preference, price | time window (occupancy) | RA → OA → owning RA | resource group (simultaneous) | fix | "R occupied 10:00–10:30, price X" | "Confirmed: R occupied in `time_window`" |
| | | | | | estimate | "R expected from ~10:00 for 30 min, price X" | "Accepted: R expected in `time_window`" |
| **ProcessExecutionRequest** | process, inputs, destination, `time_window`, time preference | time window (occupancy) | OA → RA | process chain (e.g. transport) | fix | "X runs 10:00–10:20 at S" | "Confirmed: X runs in `time_window`" |
| | | | | | estimate | "X expected done ~10:20 (80 %)" | "Accepted: X expected done in `time_window`" |

With response mode `none` there is no answer column: the request is binding as sent.

## Delivery

Delivery is a property of every request:

- **internal**: a function call within the same agent
- **external**: a message to another agent

## Open points

- **Commitment downgrade:** resolved as counter-offer, the requester decides.
- **Price semantics:** unit, who sets the maximum price, and how price enters offer evaluation (Rule vs. ML).
