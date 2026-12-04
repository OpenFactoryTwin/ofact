# SPDX-License-Identifier: Apache-2.0
<!-- This file was developed with AI assistance. -->

# One order through the t_shirt factory (v2, as run)

Recorded from a real run of `t_shirt_v2.yaml` on 2026-11-02 (20 orders, WIP 3,
1 tick = 1 s, one ResourceAgent per AGV). Shown is the first released order
(`order_agent_747`, white t-shirt): release, negotiation, execution of the first
Process and then, compactly, up to the completion report.

Source: a trace of `Container.send` (every message between agents) and
`ResourceAgent.on_started` / `on_finished` (execution feedback of the Simulation
Execution v2) during `benchmark_v2.py --wip 3`. Execution ticks come from the
engine. Related: [`agent_flow.md`](agent_flow.md) (target flow),
[`order_agent.md`](order_agent.md), [`resource_agent.md`](resource_agent.md),
[`simulation_execution.md`](simulation_execution.md), ADR 0022 (carrier).

## Up to the first completed Process

All negotiation steps happen in tick 1. *Engine* is the Simulation Execution v2
behind `ChangeHandlerSimulationV2`.

```mermaid
sequenceDiagram
    autonumber
    participant OPA as Order Pool Agent
    participant OA as Order Agent 747
    participant DTG as DTG printer RA
    participant AGV as Main Part AGV RAs (0-5)
    participant ENG as Engine (Simulation Execution v2)

    rect rgb(232, 243, 238)
    Note over OPA,OA: t = 1 · release (CONWIP, WIP 3)
    OPA->>OA: cfp release_order
    OA-->>OPA: propose
    OPA->>OA: accept-proposal
    Note over OPA: ledger: order -> OA JID (T-0114)
    end

    rect rgb(240, 240, 248)
    Note over OA,AGV: t = 1 · negotiate VAP 1 produce white t shirt
    OA->>DTG: cfp produce white t shirt
    Note over DTG: Block 2: main part not at the station
    DTG->>OA: cfp supply_White T Shirt (part 136, keep_on_carrier)
    OA->>AGV: cfp main part transport (warehouse -> DTG)
    AGV-->>OA: 6 x propose [1, 4], each with carrier_id
    OA->>AGV: accept AGV 0 (carrier 111), reject AGV 1-5
    AGV->>ENG: plan-PEs: loading + transport
    OA-->>DTG: propose delivery t = 4 on carrier 111
    DTG->>OA: accept-proposal
    DTG-->>OA: propose [4, 303]
    OA->>DTG: accept-proposal
    DTG->>ENG: plan-PE produce white t shirt
    end

    rect rgb(248, 242, 230)
    Note over AGV,ENG: execution (Block 5)
    ENG->>AGV: started white t shirt loading warehouse (t = 1)
    AGV-->>OA: inform STARTED
    ENG->>AGV: finished loading, started main part transport (t = 58)
    ENG->>AGV: finished main part transport (t = 119)
    AGV-->>OA: inform FINISHED
    ENG->>DTG: started produce white t shirt (t = 119)
    DTG-->>OA: inform STARTED
    ENG->>DTG: finished produce white t shirt (t = 419)
    DTG-->>OA: inform FINISHED
    Note over OA: first Process completed
    end
```

## On to the completion report

```mermaid
sequenceDiagram
    participant OPA as Order Pool Agent
    participant OA as Order Agent 747
    participant DTG as DTG printer RA
    participant AGV as Main Part AGV RAs (0-5)
    participant WH as Warehouse RA
    participant ENG as Engine

    Note over OA,DTG: VAP 2 direct to garment printing (detailed)
    OA->>DTG: cfp (carrier_id 111)
    DTG->>OA: cfp supply_White T Shirt
    OA-->>DTG: propose delivery t = 119 (shirt already on carrier 111)
    DTG-->>OA: propose [604, 1023], accepted
    ENG->>DTG: execution t = 719 ... 1139
    DTG-->>OA: inform FINISHED

    Note over OA,AGV: unloading: only the bound carrier may
    OA->>AGV: cfp main part unloading (carrier_id 111)
    AGV-->>OA: AGV 1-5 refuse not_capable · AGV 0 propose [1139, 1142]
    OA->>AGV: accept AGV 0
    ENG->>AGV: transport DTG -> warehouse t = 1139 ... 1200, unloading ... 1202
    Note over AGV: carrier binding ends

    OA->>WH: cfp customer delivery
    WH-->>OA: propose [1142, 1151], accepted
    ENG->>WH: delivery t = 1202 ... 1212
    WH-->>OA: inform FINISHED
    OA->>OPA: CompletionReport DONE
    Note over OPA: ledger entry removed -> WIP drops -> next release cycle
```

## Timeline: offered vs. executed

| Process | Resource | Offered | Executed | Deviation |
|---|---|---|---|---|
| white t shirt loading warehouse + main part transport | Main Part AGV 0 | 1 – 4 | 1 – 119 | +115 ticks |
| **produce white t shirt** (first completed Process) | Direct to Garment Printer | 4 – 303 | 119 – 419 | start +115 |
| direct to garment printing (detailed) | Direct to Garment Printer | 604 – 1023 | 719 – 1139 | start +115 |
| main part transport + main part unloading | Main Part AGV 0 | 1139 – 1142 | 1139 – 1202 | +60 ticks |
| customer delivery | Main Warehouse | 1142 – 1151 | 1202 – 1212 | start +60 |

## Transport durations (fixed by T-0128)

The trace above was taken before T-0128: the AGV agents offered their chain
with 3 ticks while the engine needed 118 and 63, so the stations planned too
early. Cause: Block 1 estimated each step without a distance (one distance
unit), and `Process.get_estimated_process_lead_time` sets the distance to 0 as
soon as origin or destination is a moving resource, which drops the approach of
a loading step. The engine uses `distance / speed` for the plan-PE.

Since T-0128 every chain step is planned with the straight-line distance
between its origin and destination; where the carrier is an endpoint its planned
location is used (approach), and the location is carried along the chain.
Re-traced 2026-11-02 (same order, KPIs unchanged: 20/20, mean lead 1,447.5 s):

| Booking | Offered before | Offered now | Executed |
|---|---|---|---|
| AGV 0: loading + transport | 1 – 4 | [1, 119) | 1 → 119 |
| DTG: produce white t shirt | 4 – 303 | [119, 419) | 119 → 419 |
| DTG: direct to garment printing (detailed) | 604 – 1023 | [719, 1139) | 719 → 1139 |
| AGV 0: transport + unloading | 1139 – 1142 | [1139, 1202) | 1139 → 1202 |
| Warehouse: customer delivery | 1142 – 1151 | [1202, 1212) | 1202 → 1212 |

Since ADR 0024 (T-0129) tick windows are half-open `[start, end)`: the offered
window equals the executed interval, and the OrderAgent uses a window end
directly as delivery tick and as earliest start of the successor. "Offered
before" (and the sequence diagrams above) show the inclusive windows of the
original trace.
