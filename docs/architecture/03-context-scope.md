---
status: as-is
verified: 2026-09-03
---

<!-- This file was developed with AI assistance. -->

# 3. Context and scope

This chapter defines the system boundary, the external interfaces, and what is
in and out of scope.

## 3.1 Business context

OFacT sits between the physical production world and the virtual planning /
analytics world. The core closed loop is:

1. Real-world data (sensors, MES, ERP/APS) flows **into** the Environment's
   Data Integration, which builds and keeps the State Model current.
2. Agent Control decides planned **Process Executions** on the State Model.
3. Work Instruction sends those planned Process Executions **back** to the
   physical world (closed loop).
4. Simulation provides a safe virtual environment for scenario evaluation; the
   Interfaces component shares the twin with other virtual systems and
   companies via a data space.

Figure 1 shows the business context.

```mermaid
graph LR
    subgraph "Physical world"
        SEN[Sensors / machines]
        MES[MES]
        WORK[Workers / shop floor]
    end
    subgraph "Planning systems"
        ERP[ERP / APS]
    end
    subgraph "Other virtual systems"
        EXT[External companies / systems]
    end
    subgraph "OFacT"
        ENV[Environment]
        DT[Digital Twin Core]
        PS[Planning Services]
    end
    USER[Planners / operators]

    SEN -->|"sensor / event data"| ENV
    MES -->|"production data"| ENV
    ERP -->|"(planned) Process Executions"| ENV
    ENV -->|"work instructions"| WORK
    ENV <-->|"data space"| EXT
    ENV <--> DT
    DT <--> PS
    USER -->|"design, plan, operate"| PS
    PS -->|"KPIs, scenarios"| USER
    USER -->|"real-time control"| DT
```

<p class="ofact-caption">Figure 1: Business context of OFacT.</p>

## 3.2 Technical context

External interfaces are realized by the Environment components. Each has a
distinct direction and purpose (Table 1):

| Interface | Direction | Channel / protocol | Component | What flows |
|-----------|-----------|--------------------|-----------|------------|
| Sensor / event data | physical → OFacT | to be defined (no concrete adapter pinned in core) | Data Integration | Event Data, Actual Process Execution data, state observations |
| ERP / APS plans | planning systems → OFacT | to be defined | Data Integration | Planned and/or Process Executions, order data |
| MES data | physical → OFacT | to be defined | Data Integration | Planned and/or Process Executions, Production status, machine states |
| Work instructions | OFacT → physical | to be defined | Work Instruction | Planned Process Executions (work plans, schedules) |
| Data space | OFacT ↔ external | Interfaces | Environment | Shared Digital Twin data, bidirectional |
| Agent communication | internal | XMPP (`spade`, `slixmpp`, `pyjabber`, extra `[agents]`) | Agent Control | Agent messages |
| Dashboard | OFacT → users | HTTP / web (`dash`, `plotly`, extra `[frontend]`) | webui | State visualization, control |
| Model learning | OFacT internal | Python ML stack (`torch`, `scikit-learn`, extra `[learning]`) | Model Learning | Trained models from real-system data |

<p class="ofact-caption">Table 1: External interfaces.</p>

> "to be defined" means the concrete adapter / protocol is not pinned in the
> core package; the Environment provides the integration point but the binding
> to a specific source system is project-specific.

## 3.3 External actors and systems

Table 2 lists the external actors and systems.

| Actor / system | Type | Relationship |
|---------------|------|---------------|
| Sensors, machines | Physical | Source of actual Process Execution data and state observations |
| MES | Physical / IT | Source of actual and/or planned Process Executions, production status and machine states |
| ERP / APS | IT system | Source of actual and/or planned Process Executions and order data |
| Workers / shop floor | Physical | Receiver of work instructions (closed loop) |
| External companies / systems | IT | Data space peers; bidirectional twin sharing |
| Planners | Human | Use Planning Services to design, generate and compare scenarios |

<p class="ofact-caption">Table 2: External actors and systems.</p>

## 3.4 Scope

**In scope:**

- **State Model**: virtual representation of orders, entities (resources and
  parts), and processes that define the possibility space.
- **Agent Control**: multi-agent control logic that plans and controls the State Model.
- **Repository Services**: persistence: serialization, deserialization, and DB access for the State Model.
- **Change Handler**: mediates changes between State Model, Environment, and Agent Control; model consistency checks.
- **Model Learning**: retrains process models from real-system data.
- **Path Planning**: AGV trajectory and path planning on the shop floor.
- **Environment**: Data Integration, Work Instruction, Simulation, Auto Model
  Generation, and Interfaces as the bridge to the physical and virtual world.
- **Planning Services**: Scenario Generation, and Scenario
  Analytics to build the State Model and to create, compare, and visualize
  scenarios.

**Out of scope:**

- The physical production system itself (hardware, machines, sensors): OFacT
  interfaces with it but does not control hardware directly.
- External planning systems (ERP, APS, MES): OFacT consumes their data but
  does not implement them.
- Project-specific models and adaptations: these live in `projects/` and are
  built on top of the framework, not part of it.
