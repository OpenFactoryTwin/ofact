<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# OrderPoolAgent (OPA)

> "Which order should I release into factory F at time T?"

The OPA performs **order release** in production planning and control (PPC).
It decides which order enters the shop floor, and when. It holds the **order
pool**, sequences it by a priority rule and releases only while two
conditions hold:

- the **work in process (WIP)** is below its limit,
- the order is inside its **release horizon**.

This is WIP-regulating release ("input follows output", cf. ConWIP, Lödding).
Every completion lowers the WIP and triggers the next release. Formally the
OPA is the resource "factory": its buffer is the order pool, its capacity
limit the WIP cap.

Request types: `request_types.md`. Block template: see `order_agent.md`.

---

## Level 1 — Overview

```mermaid
flowchart LR
    IN1(["Order entry<br/>new / changed orders"])
    IN2(["Tick<br/>periodic (as-built) · due-date horizon (not implemented)"])
    IN3(["Parameter change<br/>(not implemented)"])
    IN4(["from OA<br/>completion report"])
    B0["0 · Pool Initialisation<br/>once at start"]
    B1["1 · Release Trigger"]
    B2["2 · Pool Update and<br/>Prioritisation"]
    B3["3 · Release Gates"]
    B4["4 · Release Negotiation"]
    B5["5 · Completion Handling"]
    OUT1(["to OA<br/>PartRequest list"])

    IN1 --> B1
    IN2 --> B1
    IN3 --> B1
    IN4 --> B5 -->|"WIP drop"| B1
    B0 --> B2
    B1 --> B2 --> B3 -->|"candidate cleared"| B4 --> OUT1

    classDef opa fill:#e6e0f8,stroke:#334155,color:#3b1e6b
    classDef oa fill:#dce9f7,stroke:#334155,color:#1e3a5f
    classDef ext fill:#f4f4f4,stroke:#555,color:#222
    class B0,B1,B2,B3,B4,B5 opa
    class IN4,OUT1 oa
    class IN1,IN2,IN3 ext
```

**Interfaces** (answers are not drawn):

| Block | Receives | Sends |
|---|---|---|
| 4 | accept / refuse / offer (OA) | PartRequest list (OA) · award / reject |
| 5 | completion report with `OrderOutcome` (OA) | — |

---

## Block 0 — Pool Initialisation

| Element | Content |
|---|---|
| **Trigger** | start of the run (once) |
| **Input** | existing orders · released but not yet completed orders |
| **Output** | order pool · WIP state · initial release sequence |
| **Behaviour** | 1. load pool · 2. reconstruct WIP · 3. build initial sequence |
| **State** | reads `StateModel` · writes order pool and WIP state |
| **Config** | `InitConfig`: `seed_orders` · `reconstruct_wip` (as-built, ADR 0010) |
| **Decision** | — |
| **Failure** | released order without a living OA → open point (OA lifecycle) |

## Block 1 — Release Trigger

| Element | Content |
|---|---|
| **Trigger** | as-built: event (`mode = "event"`): WIP drop (Block 5) · order entry (`notify_order_entry`) · proposal rated · next planned start held back by the due-date gate; a cycle capped by `max_simultaneously_released` continues in the same tick · periodic tick (`mode = "periodic"`). Not implemented: parameter change |
| **Input** | event |
| **Output** | release impulse |
| **Behaviour** | stay dormant until an event arrives, then start an impulse |
| **State** | — |
| **Config** | `TriggerConfig`: `mode` (`"event"` · `"periodic"`) · `interval` (ticks, periodic only) |
| **Decision** | — |
| **Failure** | missed event: each wake source wakes the OPA itself (`SimulationClock.wake` is not lost while the agent runs); AWAIT_PROPOSAL is bounded by the `max_await_ticks` deadline |

Order entry only lists a candidate in the pool. Whether it can be released is
decided by the gates (Block 3), not by the trigger.

## Block 2 — Pool Update and Prioritisation

| Element | Content |
|---|---|
| **Trigger** | release impulse |
| **Input** | new, changed or removed orders |
| **Output** | prioritised release sequence |
| **Behaviour** | 1. take orders into the pool · 2. sort by priority rule |
| **State** | writes order pool and sequence |
| **Config** | `PriorityConfig`: `strategy` (`"urgency"` = `Order.urgent` · `"due_date"` = `delivery_date_planned` · `"fifo"`) · `descending` (ignored by `"fifo"`) |
| **Decision** | priority: Rule · ML (learned priority score) |
| **Failure** | — |

## Block 3 — Release Gates

### Level 2 — Steps

```mermaid
flowchart TD
    N["Next candidate<br/>non-destructive cursor"]
    W{"WIP below cap?"}
    D{"Inside release horizon?"}
    R["Release Negotiation<br/>Block 4"]
    Q{"Quota left?"}
    BACK(["back to Release Trigger"])

    N -->|"candidate"| W
    N -->|"sequence exhausted"| BACK
    W -->|"yes"| D
    W -->|"no: cap reached"| BACK
    D -->|"yes"| R
    D -->|"no: skip candidate"| N
    R --> Q
    Q -->|"yes"| N
    Q -->|"no"| BACK
```

| Element | Content |
|---|---|
| **Trigger** | prioritised sequence ready · previous candidate finished |
| **Input** | release sequence · WIP state |
| **Output** | candidate cleared for release |
| **Behaviour** | see steps above: global WIP gate, then order-specific due-date gate |
| **State** | reads WIP state · cursor position |
| **Config** | `CriterionConfig` subclasses per gate (ADR 0010): `ConWipConfig` (`target_con_wip` · `wip_measure`) for the WIP gate · `ImmediateConfig` / `PlannedStartDateConfig` for the due-date gate · `CompositeConfig` (`mode`) to combine · `TerminationConfig`: `max_simulation_time` · `max_released_orders` (consumed in Block 1's WAIT, T-0083) |
| **Decision** | gate logic: Rule (thresholds) · ML (predicted load) |
| **Failure** | cap reached → impulse ends · due-date veto → skip only this candidate |

## Block 4 — Release Negotiation

### Level 2 — Steps

```mermaid
flowchart TD
    S["Send PartRequest list to OA<br/>OA created on first release"]
    M{"Response mode?"}
    E["Evaluate offer"]
    A["Release (award)<br/>WIP + 1"]
    F["Defer candidate<br/>stays in pool"]

    S --> M
    M -->|"confirmation: accepted"| A
    M -->|"confirmation: refused"| F
    M -->|"none"| A
    M -->|"proposal"| E
    E -->|"acceptable"| A
    E -->|"not acceptable / no offer by deadline"| F
```

| Element | Content |
|---|---|
| **Trigger** | candidate cleared (Block 3) |
| **Input** | candidate order |
| **Output** | PartRequest list to the OA (P, L, `time`, feature set, time preference, price + commitment, response mode) · release or defer |
| **Behaviour** | see steps above |
| **State** | writes WIP state · order status (released / deferred) · `release_date_actual` pool-exit anchor on award (T-0081) · `NegotiationProgress` |
| **Config** | `ExecutionConfig`: `max_simultaneously_released` (per-cycle cap, ADR 0010) · `max_await_ticks` (AWAIT_PROPOSAL budget, F-C) |
| **Decision** | offer evaluation (proposal mode): Rule (promised time ≤ due date) · ML |
| **Failure** | refuse or no answer by deadline → defer, order stays in the pool |

## Block 5 — Completion Handling

| Element | Content |
|---|---|
| **Trigger** | completion report from an OA |
| **Input** | `OrderOutcome` (`DONE` / `FAILED`) |
| **Output** | WIP drop → new impulse in Block 1 |
| **Behaviour** | 1. set order status · 2. WIP − 1 · 3. trigger the next impulse |
| **State** | writes WIP state and order status |
| **Config** | `FAILED` handling: decided — handled like `DONE`, no pool re-entry, no release-again (T-0082) · OA decommission policy |
| **Decision** | — |
| **Failure** | — (report channel decided: direct message, OQ-2, 2026-10-20) |

---

## Open points

- **OA lifecycle:** when idle OAs are decommissioned (WIP shrinks for the long term).
- **`FAILED` orders:** decided 2026-10-24 (T-0082) — handled like `DONE`, no pool re-entry, no release-again.
- **Bundling:** does the OPA bundle several parts into one PartRequest list (see "Combine" in `order_agent.md`)?
