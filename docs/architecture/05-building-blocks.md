---
status: as-is
verified: 2026-11-26
---

<!-- This file was developed with AI assistance. -->

# 5. Building block view

This chapter describes the decomposition of OFacT into building blocks at three
levels. All block names and relationships are verifiable in the package layout.

## Level 1 — Top-level packages

Figure 1 shows the top-level packages.

```mermaid
graph TD
    OFACT["ofact<br/>framework"]
    PROJ["projects<br/>use-case models"]
    WEBUI["webui<br/>operator dashboard (Dash frontend)"]

    PROJ -->|"depends on"| OFACT
    WEBUI -->|"depends on"| OFACT
    OPV -->|"depends on"| OFACT
```

<p class="ofact-caption">Figure 1: Top-level packages.</p>

Table 1 lists the top-level packages.

| Block | Path | Responsibility |
|-------|------|----------------|
| `ofact` | `ofact/` | The framework: Digital Twin, Environment, Planning Services. |
| `projects` | `projects/` | Use-case-specific models and adaptations, built on `ofact`. |
| `webui` | `../../ofact_ui` | Operator dashboard (Dash frontend); parent-repo package extracted from `operator_view` (ADR 0005). |

<p class="ofact-caption">Table 1: Top-level packages.</p>

## Level 2 — Super-components inside `ofact`

Figure 2 shows the super-components inside `ofact`.

```mermaid
graph TD
    TWIN["twin<br/>Digital Twin"]
    ENV["env<br/>Environment"]
    PS["planning_services<br/>Planning Services"]
    CC["cross_cutting<br/>used by all, no domain imports"]

    SM["state_model<br/>static world"]
    AC["agent_control<br/>control logic"]
    RS["repository_services<br/>persistence"]
    CH["change_handler<br/>change mediation"]
    ML["model_learning<br/>retrain process models"]
    PP["path_planning<br/>AGV path planning"]

    DI["data_integration<br/>data in"]
    WI["work_instruction<br/>instructions out"]
    SIM["simulation<br/>virtual world"]
    DSC["interfaces<br/>frontend / data space"]

    MG["model_generation<br/>build State Model"]
    SG["scenario_generation<br/>create scenarios"]
    SA["scenario_analytics<br/>KPIs, comparison"]
    PA["assistant<br/>Factotum tools"]

    LLM["llm<br/>LLM / Assistant core"]

    TWIN --> SM
    TWIN --> AC
    TWIN --> RS
    TWIN --> CH
    TWIN --> ML
    TWIN --> PP
    ENV --> DI
    ENV --> WI
    ENV --> SIM
    ENV --> DSC
    PS --> MG
    PS --> SG
    PS --> SA
    PS --> PA
    CC --> LLM

    DI -->|"builds / updates"| SM
    AC -->|"reads / controls"| SM
    CH -->|"notify / update"| SM
    ML -->|"updates process models"| SM
    PP -->|"reads"| SM
    SIM -->|"uses"| SM
    WI -->|"reads planned PE from"| SM
    RS -->|"persists / loads"| SM
    MG -->|"generates"| SM
    SA -->|"reads"| SM
    PA -->|"registers tools"| LLM
    DI -->|"uses"| LLM
```

<p class="ofact-caption">Figure 2: Super-components inside ofact.</p>

### Digital Twin (`ofact/twin/`)

Table 2 lists the blocks of this part.

| Block | Path | Responsibility |
|-------|------|----------------|
| State Model | `twin/state_model/` | Static world representation: orders, entities, processes, process models. Pure domain, no I/O. |
| Agent Control | `twin/agent_control/` | Multi-agent control logic; reads and controls the State Model. |
| Repository Services | `twin/repository_services/` | Persistence: serialization, deserialization, DB access. |
| Change Handler | `twin/change_handler/` | Mediates changes between State Model, Environment, and Agent Control; model consistency checks. |
| Model Learning | `twin/model_learning/` | Retrain process models from real-system data (extra `[learning]`). |
| Path Planning | `twin/path_planning/` | AGV trajectory and path planning on the shop floor. |

<p class="ofact-caption">Table 2: Blocks of the Digital Twin.</p>

### Environment (`ofact/env/`)

Table 3 lists the blocks of this part.

| Block | Path | Responsibility |
|-------|------|----------------|
| Data Integration | `env/data_integration/` | Build (generation) and update (integration) the State Model from real-world data (sensors, MES, ERP); the former Auto Model Generation is part of it (ADR 0047). |
| Work Instruction | `env/work_instruction/` | Send planned Process Executions back to the physical world. |
| Simulation | `env/simulation/` | Discrete-event simulation; evaluates scenarios without the real system. |
| Interfaces | `env/interfaces/` | Frontend and data space interface points. |

<p class="ofact-caption">Table 3: Blocks of the Environment.</p>

### Planning Services (`ofact/planning_services/`)

Table 4 lists the blocks of this part.

| Block | Path | Responsibility |
|-------|------|----------------|
| Model Generation | `planning_services/model_generation/` | Build the State Model from settings and generators. |
| Scenario Generation | `planning_services/scenario_generation/` | Create scenarios via optimization (genetic optimizer), agent and state model adaptions. |
| Scenario Analytics | `planning_services/scenario_analytics/` | Determine, visualize, and compare KPIs across scenarios. |
| Assistant | `planning_services/assistant/` | Assistant Tools of the Factotum (facts, adaption, recommend, verify), the adaption interpreter and applying confirmed adaption proposals; thin adapters around the planning services (ADR 0044, ADR 0046). |

<p class="ofact-caption">Table 4: Blocks of the Planning Services.</p>

### Cross-cutting (`ofact/cross_cutting/`)

Infrastructure every building block may use; it imports nothing from `twin`, `env`,
`planning_services` or `ofact_ui` (ADR 0046, checked by `cross_cutting/llm/tests/test_import_rule.py`).

Table 5 lists the blocks of this part.

| Block | Path | Responsibility |
|-------|------|----------------|
| LLM | `cross_cutting/llm/` | LLM and Assistant core: client, LLM / tool model, tool registry, Assistant Loop, documentation knowledge (extra `[llm]`). |

<p class="ofact-caption">Table 5: Cross-cutting blocks.</p>

## Level 3 — Key building blocks

### State Model (`twin/state_model/`)

Table 6 lists the blocks of this part.

| Block | File / dir | Responsibility |
|-------|-----------|----------------|
| `StateModel` | `model.py` | Central access to all Digital Twin objects; answers high-level requests. |
| Entities | `entities.py` | `Entity`, `Resource`, `StationaryResource`, `NonStationaryResource`, `Storage`, `WorkStation`, `ConveyorBelt`, `Part`, etc. |
| Processes | `processes.py` | `Process`, `ValueAddedProcess`, `WorkOrder`, priority chart logic. |
| Process Models | `process_models.py`, `dt_models.py` | `DTModel` base, resource / transition / transformation / quality / time models. |
| Resource Models | `resource_models.py` | `ResourceModel`, `ResourceGroup`. |
| Sales | `sales.py` | `Customer`, `Order`, `Feature`, `FeaturePool`, `FeatureCluster`. |
| Sensors | `sensors.py` | `Sensor` model objects. |
| Time | `time.py` | Time representation for the State Model. |
| Validation | `validation.py` | State Model consistency checks. |
| Serialization | `serialization.py`, `seralized_model.py` | `Serializable` mixin, `SerializedStateModel`. |
| Probabilities | `probabilities.py` | Probability helpers for quality / failure models. |
| Helpers | `helpers/` | `duplicate_digital_twin.py` and general helpers. |
| Tests | `test/` | `test_basic_elements.py`, `test_entities.py`, `test_model.py`, `test_processes.py`, `test_time.py`, `test_work_order.py`. |

<p class="ofact-caption">Table 6: Blocks of the State Model.</p>

### Agent Control (`twin/agent_control/`)

Table 7 lists the blocks of this part.

| Block | File / dir | Responsibility |
|-------|-----------|----------------|
| Agents | `order.py`, `resource.py`, `supplier.py`, `information_desk.py`, `scheduling_coordinator.py`, `administration.py`, `organization.py`, `simulate.py` | Order, resource, and supplier agents; scheduling, administration, simulation entry point. |
| Agent Model | `model.py` | Agent model representation. |
| Behaviours | `behaviours/` | `basic.py` plus sub-packages: `env_release/`, `negotiation/`, `order/`, `planning/`, `scheduling/`. |
| Planning Services | `planning_services/` | `process_execution_projection.py`, `routing.py`, `storage_reservation.py`. |
| Helpers | `helpers/` | `communication_objects.py`, `sort_process_executions.py`. |
| Responsibilities | `responsibilities.py` | Agent responsibility definitions. |

<p class="ofact-caption">Table 7: Blocks of the Agent Control.</p>

### Repository Services (`twin/repository_services/`)

Table 8 lists the blocks of this part.

| Block | File / dir | Responsibility |
|-------|-----------|----------------|
| Serialization | `serialization/` | `static_state_model.py`, `dynamic_state_model.py`, `state_model.py`; `event_log.py` — OCEL export (`orders` + `executions` tables, ADR 0042). |
| Deserialization | `deserialization/` | `static_state_model.py`, `dynamic_state_model.py`, `agent_model.py`, `agent_model_yaml_deserialization.py`, `agents_importer.py`, `twin_mapping.py`. |
| DB | `db/` | `mongodb.py` — MongoDB persistence. |
| Persistence | `persistence.py` | Persistence orchestration. |
| Mapping files | `agents_model_excel_mapping.json`, `dynamic_model_mapping.json`, `static_model_excel_mapping.json` | Excel / JSON mapping configuration. |

<p class="ofact-caption">Table 8: Blocks of the Repository Services.</p>

### Change Handler (`twin/change_handler/`)

Table 9 lists the blocks of this part.

| Block | File / dir | Responsibility |
|-------|-----------|----------------|
| Change Handler | `change_handler.py` | Interface between State Model, Environment, and Agent Control; passes Process Executions and actions. |
| Observer | `Observer.py` | Singleton tracking resource utilisation and process executions. |
| Reactions | `reactions.py` | Reaction definitions triggered by change handler events. |
| Consistency Handlers | `state_model_consistency/` | `BatchConsistencyHandler`, `SingleObjectConsistencyHandler` for model consistency. |

<p class="ofact-caption">Table 9: Blocks of the Change Handler.</p>

### Model Learning (`twin/model_learning/`)

Table 10 lists the blocks of this part.

| Block | File / dir | Responsibility |
|-------|-----------|----------------|
| Process Model Updater | `update_process_models.py` | Retrain process models from real-system data. |
| Process Models Advanced | `process_models_advanced.py` | Advanced process model implementations. |
| Data Processing | `data_processing/` | Data exploration, sample extraction, preparation. |
| Learning | `learning/` | ML models: neural network, PCA, random forest. |

<p class="ofact-caption">Table 10: Blocks of the Model Learning.</p>

### Path Planning (`twin/path_planning/`)

Table 11 lists the blocks of this part.

| Block | File / dir | Responsibility |
|-------|-----------|----------------|
| Classes | `classes.py` | Shop floor map, reservations, trajectory points, scenarios. |
| Planner | `planner.py` | Route and leg planning. |
| Scheduler | `scheduler.py` | Order scheduling on the shop floor. |
| Evaluation | `evaluation.py` | AGV metrics and trajectory visualization. |
| RT Interface | `rt_interface.py` | Real-time interface from the Digital Twin. |
| Validation | `validation.py` | Path planning validation. |

<p class="ofact-caption">Table 11: Blocks of the Path Planning.</p>

### Data Integration (`env/data_integration/`)

Table 12 lists the blocks of this part.

| Block | Dir | Responsibility |
|-------|-----|----------------|
| Pipeline | `pipeline/` | Data integration pipeline execution. |
| Preprocessing | `preprocessing/` | Source data preprocessing. |
| Generation & Integration | `generation_and_integration/` | Generate (`generation/`, ADR 0047) and integrate (`integration/`) State Model objects from data. |
| Refinement & Update | `refinement_and_update/` | Refine and continuously update the State Model. |
| Validation | `validation/` | Validate the integrated data / model. |
| Integration Assistant | `integration_assistant/` | Data Integration Assistant: source classification, column mapping, interpreters, proposals; uses `cross_cutting/llm/` (ADR 0046). |
| Tests | `tests/`, `integration_assistant/tests/` | Data integration tests. |

<p class="ofact-caption">Table 12: Blocks of the Data Integration.</p>

### LLM and Assistant core (`cross_cutting/llm/`)

Table 13 lists the blocks of this part.

| Block | File | Responsibility |
|-------|------|----------------|
| LLM client | `client.py` | Process-wide client (`get_llm_client`), model roles from the environment; `None` without `api_key`. |
| LLM / tool model | `model.py` | `Tool`, `ToolCall`, `AssistantReply`, `ScriptedLLM` (test double). |
| Tool registry | `registry.py` | `ToolRegistry`: read-only and proposal-creating Assistant Tools, `Source`. |
| Assistant Loop | `loop.py` | `run_assistant`: bounded sequence of LLM requests and tool calls (`LoopLimits`). |
| Knowledge | `knowledge.py` | `DocsIndex`, `search_docs`: documentation search as Assistant Tool. |

<p class="ofact-caption">Table 13: Blocks of the LLM and Assistant core.</p>

### Simulation (`env/simulation/`)

Table 14 lists the blocks of this part.

| Block | File | Responsibility |
|-------|------|----------------|
| Discrete Event | `event_discrete.py` | Discrete-event simulation engine. |
| Entity Queue | `entity_queue.py` | Queue ensuring availability of required entities. |
| Planned Event Queue | `planned_event_queue.py` (also at `env/`) | Queue for planned Process Executions and order events. |
| Replay | `replay.py` (at `env/`) | Replay of recorded process executions. |
| Resource Execution Order | `resource_execution_order.py` | Resource execution ordering. |
| Queue Logger | `queue_logger.py` | Event queue logging. |

<p class="ofact-caption">Table 14: Blocks of the Simulation.</p>

### Scenario Analytics (`planning_services/scenario_analytics/`)

Table 15 lists the blocks of this part.

| Block | Dir / file | Responsibility |
|-------|-----------|----------------|
| Business Logic | `business_logic/` | KPI calculation (`kpi/`), order trace, schedule, traces. |
| Interface | `interface/` | `controller.py`, `services/`, `settings/` — REST API surface (extra `[frontend-analytics]`). |
| Scenario Handling | `scenario_handling/` | `single.py`, `multi.py`, `state_model_matcher.py`. |
| Repository Services | `repository_services/` | `kpi_data_controller.py`, `raw_data_controller.py` — KPI and raw data access. |
| Data Basis | `data_basis.py` | Data basis for analytics. |

<p class="ofact-caption">Table 15: Blocks of the Scenario Analytics.</p>

The schedule and the project KPI functions need `polars` (extra `[ofact_ui-analytics]`, ADR 0028).

### Scenario Generation (`planning_services/scenario_generation/`)

Table 16 lists the blocks of this part.

| Block | File | Responsibility |
|-------|------|----------------|
| Genetic Optimizer | `genetic_optimizer.py` | Genetic optimization of scenarios. |
| State Model Adaption | `state_model_adaption.py` | Vary State Model parameters across scenarios; `duplicate_resource` copies a resource into selected Processes with own storages and initial stock, moved to the nearest free plant area (ADR 0026, E-018). `add_resource` adds a plain stationary resource without template (ADR 0043). |
| Adaption Proposals | `adaption_proposals.py` | Adaption kinds as typed proposals (`validate`, `apply` via State Model Adaption, `agent_model_update`); kind `new_resource` (with template = duplicate). Used by the "New Resource" card of Scenario Analytics (ADR 0043). |
| Agent Model Adaption | `agent_model_adaption.py`, `agents_model_adaption_yaml.py` | Vary agent model parameters across scenarios. |

<p class="ofact-caption">Table 16: Blocks of the Scenario Generation.</p>

### Frontend twin workflow (`ofact_ui/modules/`, ADR 0026)

The workflow runs inside the existing pages; one current StateModel connects them.

Table 17 lists the blocks of this part.

| Block | File | Responsibility |
|-------|------|----------------|
| Current StateModel registry | `shared/current_state_model.py` | Server-side registry of the current StateModel (`set_current` / `get_current` / `describe` / `mark_saved` / `clear`); reference = file name or `unsaved:<label>:<n>`. |
| Workflow glue | `shared/twin_workflow.py` | Sidebar badge "Current model: <label> · saved/unsaved" and next-step links between the pages. |
| Agent model adaption | `agent_model_adaption/` on the `scenario_configurator/` editor core: the Control tab of Model Generation (`mg-ctl`) and the Scenario Analytics `agent-control` panels (ADR 0039) | Edit the Agent Model adaption: every scenario form section except `scenario` plus the ResourceAgent table; base models stay unmutated (ADR 0035). Stacked mounts show an Agent Template / Agent Variant header and the agent fields in 15 parameter areas with layers and gate conditions (ADR 0048). |
| Resource duplication | `manual_model_generation/resource_duplication.py` | "Duplicate resource" on Manually; "Save as variant" writes `<base>_<variant>.xlsx` and `<base>_<variant>_v2.yaml`. |
| v2 run mode | `analytics/callbacks/simulation.py` (`run_v2_simulation`) | `ScenarioSimulation` on StateModel + `*_v2.yaml` with integrated or generated Orders; runs a copy of the column's edited model or of the current StateModel, applies the column's failures switch, warns when the scenario names another State Model (ADR 0050). |
| Column change list | `scenario_analytics/column_changes.py` | Model changes of a Scenario Analytics column against its base models (duplications, failure models, process-model edits, failures switch, agent panel); shown on run start and in the done status, written as a comment block into a saved scenario YAML (ADR 0050). |

<p class="ofact-caption">Table 17: Modules of the frontend twin workflow.</p>

