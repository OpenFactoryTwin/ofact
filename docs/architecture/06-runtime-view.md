---
status: as-is
verified: 2026-11-05
---

<!-- This file was developed with AI assistance. -->

# 6. Runtime view

This chapter describes the runtime behavior of OFacT through key scenarios. All
facts are verifiable in the source files cited below.

## 6.1 Simulation scenario — the main runtime loop

The central runtime scenario is a simulation run, entered via
`twin/agent_control/simulate.py`. It orchestrates the agent–environment loop
described in chapter 1.1.

The loop is **agent-driven**: each round starts with the ChangeHandler asking
the agents to plan (`request_go_on`), and proceeds only after all agents have
returned their planned Process Executions. Figure 1 shows this loop.

```mermaid
sequenceDiagram
    participant ST as SimulationStarter
    participant CH as ChangeHandlerSimulation
    participant SM as State Model
    participant AC as Agent Control (XMPP)
    participant SIM as EventDiscreteSimulation

    Note over ST,SIM: Setup (simulate.py)
    ST->>SM: load / validate State Model
    ST->>AC: create agents, connect to XMPP server

    Note over ST,SIM: Simulation loop (agent-driven)
    loop each round
        CH->>AC: request_go_on (ask agents to plan)
        AC->>CH: return planned Process Executions
        CH->>SM: add planned Process Executions
        CH->>SIM: enqueue planned PEs / orders
        CH->>SIM: run simulation
        SIM->>SIM: execute (entity queues, resource order)
        SIM->>CH: return actual Process Executions
        CH->>SM: update State Model with actual PEs
        CH->>AC: inform subscribed agents (actual PEs)
    end

    Note over ST,SIM: Shutdown
    ST->>AC: stop agents, disconnect XMPP
```

<p class="ofact-caption">Figure 1: Main runtime loop of a simulation.</p>

Key facts (sources: `env/simulation/README.md`, `env/simulation/event_discrete.py`,
`twin/change_handler/change_handler.py`, `env/planned_event_queue.py`,
`env/simulation/entity_queue.py`, `env/environment.py`):

- The **ChangeHandler** is the interface between the Digital Twin and the
  real world / simulation and the agents (`change_handler.py` docstring). It
  passes planned Process Executions to the simulation and forwards actual
  Process Executions back to the agents (`event_discrete.py` docstring).
- The **EventDiscreteSimulation** is triggered from the Change Handler and
  processes planned Process Executions and orders from the
  **PlannedEventsQueue** (`event_discrete.py`, `planned_event_queue.py`).
- Event ordering: PLAN Process Executions are added at the end of all events
  from a second; ACTUAL at the beginning. This ensures sequential Process
  Executions execute in the right order (`env/simulation/README.md`).
- The simulation ensures availability of required entities (resources and parts)
  via entity queues (`env/simulation/entity_queue.py`).
- Input: planned Process Execution, order event. Output: actual Process
  Execution (`env/simulation/README.md`).

## 6.2 Agent control runtime

Agent Control runs on an XMPP-based multi-agent runtime (SPADE). The agents are
created and connected in `administration.py`; `organization.py` coordinates
rounds. Figure 2 shows the runtime of the agent control.

```mermaid
graph TD
    ADMIN["administration.py<br/>create_agents / stop_agent_control"]
    ORG["organization.py<br/>RoundManagement"]
    OA["OrderDigitalTwinAgent"]
    RA["ResourceDigitalTwinAgent"]
    ISA["InformationServiceAgent"]
    SCA["SchedulingCoordinatorAgent"]
    SUP["SupplierResourceDigitalTwinAgent"]
    XMPP["XMPP server<br/>(PyJabber, port 5222)"]

    ADMIN -->|"creates"| OA
    ADMIN -->|"creates"| RA
    ADMIN -->|"creates"| ISA
    ADMIN -->|"creates"| SCA
    ADMIN -->|"creates"| SUP
    OA <-->|"messages"| XMPP
    RA <-->|"messages"| XMPP
    ISA <-->|"messages"| XMPP
    SCA <-->|"messages"| XMPP
    SUP <-->|"messages"| XMPP
    ORG -->|"coordinates rounds"| OA
    ORG -->|"coordinates rounds"| RA
```

<p class="ofact-caption">Figure 2: Runtime of the agent control.</p>

Key facts (sources: `administration.py`, `organization.py`, `simulate.py`,
`pyproject.toml`):

- Agents are SPADE agents (`spade`, `slixmpp`, `pyjabber`, extra `[agents]`).
- `administration.py` creates agents and connects them to the XMPP server; it
  ensures all agents are stopped at the end of the simulation.
- `organization.py` coordinates agent rounds via `RoundManagement`.
- Agent types: `OrderDigitalTwinAgent`, `ResourceDigitalTwinAgent`,
  `InformationServiceAgent`, `SchedulingCoordinatorAgent` (imported in
  `organization.py`), and `SupplierResourceDigitalTwinAgent` (`supplier.py`).
- Behaviours are split into `negotiation/`, `order/`, `planning/`,
  `scheduling/`, and `env_release/` (`agent_control/behaviours/`).
- The local XMPP server is PyJabber on port 5222 (`README.md` Docker section,
  `pyproject.toml`).

## 6.3 Data integration runtime

The Environment class is the base for both the simulation and the physical
world (data integration). Data Integration builds and updates the State Model
from real-world data. Figure 3 shows its runtime.

```mermaid
graph LR
    SRC["Sources<br/>(sensors, MES, ERP)"]
    PIPE["Data Integration pipeline"]
    PRE["Preprocessing"]
    GEN["Generation & Integration"]
    REF["Refinement & Update"]
    VAL["Validation"]
    SM["State Model"]

    SRC -->|"raw data"| PRE
    PRE --> PIPE
    PIPE --> GEN
    GEN -->|"generate DT objects"| SM
    SM --> REF
    REF -->|"update / refine"| SM
    SM --> VAL
    VAL -->|"validated model"| SM
```

<p class="ofact-caption">Figure 3: Runtime of the data integration.</p>

Key facts (sources: `env/environment.py`, `env/data_integration/` directory
structure, `env/README.md`):

- The `Environment` base class is inherited by the simulation (event discrete)
  and the physical world (data integration / data transformation management)
  (`environment.py` docstring).
- The Environment returns actions to the Change Handler and can receive actions
  from the agents, also through the Change Handler (`environment.py` docstring).
- Data Integration is structured as a pipeline: preprocessing, generation &
  integration, refinement & update, and validation (`data_integration/`
  subdirectories).
- The pipeline is configured via `pipeline_building_blocks.yaml`
  (`data_integration/`).

## 6.4 Persistence runtime

The State Model is persisted and loaded through Repository Services. Figure 4 shows its runtime.

```mermaid
graph LR
    SM["State Model"]
    SER["serialization/<br/>static / dynamic"]
    DES["deserialization/<br/>static / dynamic / agent model"]
    DB["db/mongodb.py"]
    MAP["Excel / JSON mappings"]
    PERS["persistence.py"]

    SM -->|"write"| SER
    SER --> PERS
    PERS --> DB
    DES -->|"read"| SM
    MAP --> DES
```

<p class="ofact-caption">Figure 4: Runtime of the persistence.</p>

Key facts (sources: `twin/repository_services/` directory structure):

- Serialization produces static and dynamic State Model representations
  (`serialization/static_state_model.py`, `serialization/dynamic_state_model.py`).
- Deserialization loads the State Model from files, with agent model YAML
  deserialization and Excel / JSON mappings (`deserialization/`).
- MongoDB is the database backend (`db/mongodb.py`).
- Mapping files configure the Excel ↔ State Model and agent model mapping
  (`agents_model_excel_mapping.json`, `dynamic_model_mapping.json`,
  `static_model_excel_mapping.json`).
- The State Model never writes itself; Repository Services does
  (`ofact/AGENTS.md` invariant).

## 6.5 Frontend twin workflow (ADR 0026)

The user runs data -> agents -> replay -> variant -> simulation inside the
existing pages; the current StateModel registry carries the model between them. Figure 5 shows this workflow.

```mermaid
sequenceDiagram
    actor U as User
    participant P as Page (From Data / Manually)
    participant R as current_state_model
    participant A as Agent Model page
    participant SA as Scenario Analytics
    participant V2 as ScenarioSimulation (v2)

    U->>P: load model / pipeline result
    P->>R: set_current(model, label)
    U->>A: Derive from current model, Save to scenario
    A->>R: get current StateModel
    A-->>U: models/agents/<name>_v2.yaml
    U->>SA: replay (executed ProcessExecutions)
    U->>P: Duplicate resource, Save as variant
    P->>R: set_current(adapted model, unsaved)
    P-->>U: <base>_<variant>.xlsx + _v2.yaml
    U->>SA: run mode simulation (v2), baseline and variant
    SA->>V2: run(StateModel, scenario YAML, Orders)
    V2-->>SA: StateModel with executed ProcessExecutions
    SA-->>U: KPIs (orders finished, delivery reliability)
```

<p class="ofact-caption">Figure 5: Frontend twin workflow (ADR 0026).</p>

Key facts (sources: `ofact_ui/tests/test_twin_workflow_e2e.py`, E-018):

- Saving the Static and / or Dynamic State Model is a user decision; the badge
  shows `saved` / `unsaved`.
- A duplicated station moves with its storages to the nearest free plant area;
  the v2 pool choice prefers the resource holding the main part (ADR 0027).
- The v2 OrderAgent keeps a StateModel WorkOrder per Order (ADR 0030): it
  decides which ValueAddedProcesses are possible (predecessors only,
  alternatives per tuple) and completes each Feature with the actual
  ProcessExecutions reported by the ResourceAgents. On a DONE Order the
  OrderAgent sets the main part as product and `delivery_date_actual` /
  `end_time_actual` (simulation time), so the analytics KPIs count it.
- Orders wait for capacity instead of failing: refusals name a retry tick and
  the OrderAgent sleeps until then (ADR 0029).

