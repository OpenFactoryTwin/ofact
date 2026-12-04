<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Agents Overview — Level 1

All three agents with their blocks and the requests between them. Answers
(accept / refuse / offer, award / reject) travel back on every request and
are not drawn. There is no RA↔RA traffic (ADR-01): every EntityRequest goes
to an OA.

Details: `order_pool_agent.md` · `order_agent.md` · `resource_agent.md` ·
`request_types.md`

```mermaid
flowchart TD
    IN(["Order entry"])

    subgraph OPA["OrderPoolAgent (OPA)"]
        direction LR
        P0["0 · Pool<br/>Initialisation"]
        P5["5 · Completion<br/>Handling"]
        P1["1 · Release<br/>Trigger"]
        P2["2 · Prioritisation"]
        P3["3 · Release<br/>Gates"]
        P4["4 · Release<br/>Negotiation"]
        P5 --> P1 --> P2 --> P3 --> P4
        P0 --> P2
    end

    subgraph OA["OrderAgent (OA)"]
        direction LR
        O1["1 · Order Fulfillment<br/>Evaluation"]
        O4["4 · Entity Supply<br/>Fulfillment Evaluation"]
        O2["2 · Work Order<br/>Resolution"]
        O3["3 · Work Order<br/>Execution"]
        O5["5 · Order<br/>Completion"]
        O1 --> O2 --> O3 --> O5
        O4 --> O2
        O4 --> O3
    end

    subgraph RA["ResourceAgent (RA)"]
        direction LR
        R1["1 · Process<br/>Organisation"]
        R2["2 · Availability<br/>Check"]
        R3["3 · Entity<br/>Request"]
        R4["4 · Offer and<br/>Commitment"]
        R5["5 · Execution"]
        R1 --> R2 --> R4 --> R5
        R2 --> R3 --> R4
    end

    ENV(["Environment"])

    IN --> OPA
    OPA ==>|"PartRequest list"| OA
    OA ==>|"completion report"| OPA
    OA ==>|"ProcessExecutionRequest · ResourceRequest"| RA
    RA ==>|"EntityRequest"| OA
    RA ==>|"actual-PE"| OA
    RA ==>|"plan-PE"| ENV
    ENV ==>|"actual-PE"| RA

    classDef opa fill:#e6e0f8,stroke:#334155,color:#3b1e6b
    classDef oa fill:#dce9f7,stroke:#334155,color:#1e3a5f
    classDef ra fill:#fdf6e6,stroke:#334155,color:#5c3e16
    classDef ext fill:#f4f4f4,stroke:#555,color:#222
    class P0,P1,P2,P3,P4,P5 opa
    class O1,O2,O3,O4,O5 oa
    class R1,R2,R3,R4,R5 ra
    class IN,ENV ext
    style OPA fill:#f6f3fd,stroke:#7c6bb0
    style OA fill:#f1f6fc,stroke:#4a7ab0
    style RA fill:#fefbf3,stroke:#b08a4a
```

## Guiding questions

| Agent | Guiding question |
|---|---|
| OrderPoolAgent | "Which order should I release into factory F at time T?" |
| OrderAgent | "How do I get part P to location L by time T?" |
| ResourceAgent | "Which task should I schedule on resource R at time T?" |

## Requests between agents

| Request | From → To | Sending block | Receiving block |
|---|---|---|---|
| PartRequest list | OPA → OA | OPA 4 · Release Negotiation | OA 1 · Order Fulfillment Evaluation |
| ProcessExecutionRequest | OA → RA | OA 3 · Work Order Execution | RA 1 · Process Organisation |
| EntityRequest (PartRequest list · ResourceRequest) | RA → OA | RA 3 · Entity Request | OA 4 · Entity Supply Fulfillment Evaluation |
| ResourceRequest (forwarded) | OA → owning RA | OA 4 · Entity Supply Fulfillment Evaluation | RA 1 · Process Organisation |
| confirm / cancel (sub-requests) | RA → OA | RA 4 · Offer and Commitment | OA 4 · Entity Supply Fulfillment Evaluation |
| actual-PE | RA → OA | RA 5 · Execution | OA 3 · Work Order Execution |
| completion report | OA → OPA | OA 5 · Order Completion | OPA 5 · Completion Handling |
| plan-PE | RA → Environment | RA 5 · Execution | — |
