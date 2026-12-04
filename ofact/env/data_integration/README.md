# Data Integration & Model Generation

> **Status:** In active development — Apache License 2.0

## Where this fits in the OFacT story

The **Open Factory Twin (OFacT)** separates the *possibility space* of a
production system from its *actual behavior*, and the static **State Model**
from the **Agent Control**. The State Model is built from four basic elements:

| Element                | Role in the state model                                            |
|------------------------|--------------------------------------------------------------------|
| **Orders**             | describe the "customer" demand                                     |
| **Entities**           | physical objects — **resources** (reusable) and **parts** (transformed) |
| **Processes**          | define the *possible* transformations (time, space, quality)       |
| **Process Executions** | the *concrete* transformations — the event log of the twin         |

This module is the bridge between the **real world** (ERP, MES, sensors,
documents) and the digital twin. It learns **two things from event logs**:

1. **The State Model** — orders, entities, processes and process executions,
   plus the derived static models (process graph, times, resources, sales,
   transitions). This is fully implemented today.
2. **The Agent Control logic** — in its early stages: order/resource control
   behavior learned from the same execution traces (see `control_logic/` →
   `ControlLogicLearning`, `ControlDataset`, `ControlSampleExtraction`, and the
   `ControlModelCreation` / `ControlModelUpdate` pipeline steps).

```
Real world data ──►  Data Integration  ──►  State Model      ──►  Simulation
(ERP / MES /          (this module)          + Agent Control        Analytics
 sensors / docs)                              (learned here)
```

Because both the state model and the control logic are *learned from data*
rather than modeled by hand, the resulting digital twin can be simulated,
controlled and analyzed directly — and kept aligned with reality over the whole
life cycle.

## Two pipelines, one lifecycle

The model administration drives **static state model generation** and
**static state model updating**. Both share the same preprocessing and
object-handling code:

| Pipeline             | `PipelineType`     | When in the lifecycle                                                          |
|----------------------|--------------------|--------------------------------------------------------------------------------|
| **Model Generation** | `MODEL_GENERATION` | **Start** of the digital lifecycle — bootstraps a static state model from event logs |
| **Data Integration** | `DATA_INTEGRATION` | **Afterwards** — integrates new event log data into an existing twin and turns a static state model into a **dynamic** one |

Both instantiate new model objects with the same code. Even during data
integration the static state model can still be updated where required.

## How the pipeline learns the model

Everything the pipeline produces maps back to the four state-model elements
above — process executions become the dynamic backbone, from which processes,
resources, sales features and transitions are then *derived* in the refinement
step:

| Pipeline output                | State-model element it fills                          |
|--------------------------------|-------------------------------------------------------|
| Event-log rows → executions    | **Process Executions** (plan / actual)                |
| Resource / part columns        | **Entities** (resources, parts, entity types)         |
| Order / customer / feature cols| **Orders** (+ features, feature clusters via sales model) |
| Derived process graph & times  | **Processes** (predecessors/successors, time, resource, transition models) |

## Configuration

To generate or update the state model, the pipeline is specified in a
**data source mapper** (currently an Excel file) plus a **building blocks
specification** (`.yaml`). The mapper contains three sheets:

1. **general** – general elements, e.g. a reference to the building-blocks spec.
2. **data sources** – one row per source: adapter, building blocks, and a key linking to the columns sheet.
3. **columns** – one row per data point: the state-model mapping, references between objects, and processing operations to standardize the dataset.

The **building blocks specification** stores key–value pairs, where the key is
the building-block name and the value a reference (import path) to the class.

| Sheet / File           | Purpose                                                                      |
|------------------------|------------------------------------------------------------------------------|
| `general` (Excel)      | Reference to the building blocks `.yaml`                                     |
| `data sources` (Excel) | One row per source: adapter type, building blocks, source key                |
| `columns` (Excel)      | One row per data point: external name, state model mapping, processing rules |
| `building_blocks.yaml` | Key → class reference for all pluggable components                           |

## Top level scheme of the pipeline

![Pipeline.png](../data_integration/docs/assets/imgs/Pipeline.png)

1. **Data** — real-world sources (dynamic event logs *and* master data such as process descriptions, routings, BOMs, resource masters, calendars).
2. **Preprocessing** — adapter → raw preprocessing → standardization → preprocessing → aggregation.
3. **Generation and Integration** — object collection → state model creation / update.
4. **Refinement and Update** — data-driven static-model updates + refinement.
5. **Validation** — consistency checks (planned).

## Project Structure

The workflow is controlled by `pipeline.py`.

```
data_integration/
├── pipeline.py                          # Entry point
├── step_executor.py                     # Step-by-step runner (UI-friendly)
├── pipeline_module.py                   # Abstract class for the nodes
├── cache.py                             # Caches objects until instantiation
├── sm_object_handling.py                # Abstract base + naming abbreviations
├── helper.py                            # Helpers
│
├── admin_pipeline/
│   ├── pipeline_building_blocks.yaml    # Key → class registry + DAG layout
│   ├── mapper_initialization.py         # Reads data source mapper → modules
│   └── ...                              # GUI parts
│
├── preprocessing/
│   ├── adapter/table.py                 # XLSX / CSV / MSSQL adapters
│   ├── preprocessing/
│   │   ├── raw_processing.py            # Source-specific raw preprocessing
│   │   └── preprocessing.py             # Clean / filter / merge
│   ├── aggregation/aggregantion.py      # Cross-source join via identifications
│   ├── standardization/
│   │   ├── event_log_standard.py        # OFacT event-log standard (enums)
│   │   └── standardization.py           # Rename to internal schema
│   ├── data_entry_mapping.py            # Single source of truth per column
│   └── main.py
│
├── generation_and_integration/
│   ├── integration/
│   │   ├── sm_object_provision.py       # DI: provide/reuse existing objects
│   │   └── sm_update.py                 # DI: instantiate + store via change handler
│   ├── object_collection.py             # Event log → state-model objects
│   ├── sm_model_creation_and_update.py
│   └── main.py
│
├── refinement_and_update/
│   ├── static_model_update/             # Data-driven model updates (see below)
│   ├── refinement.py
│   └── main.py
│
└── validation/                          # Consistency & verification (planned)
```

## Key Design Decisions

| Decision                                             | Rationale                                                                                                                                                                                                       |
|------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **`DataEntryMapping` is the single source of truth** | All modules (adapter, raw preprocessor, standardization, preprocessing) receive the same mapper list. Column renaming, filtering, merging, static values, and special handling are all configured in one place. |
| **Adapter and RawPreprocessor are decoupled**        | `AdapterToRawPreprocessorMapper` selects the correct preprocessor by adapter type — no branching in `main.py`. Adding a new source only requires registering it in the mapper.                                  |
| **Standardization runs before Preprocessing**        | `EventLogStandardization` renames columns first so that `EventLogPreprocessing` always operates on stable, internal OFacT column names.                                                                         |
| **`ObjectCache` stages objects until instantiation** | During generation/integration, objects are held as dicts and instantiated in dependency order (`_instantiation_sequence`) to satisfy attribute references between entities.                                     |
| **`StepExecutor` enables step-by-step execution**    | Each pipeline node can be triggered independently (e.g. from a UI). Intermediate results are held between steps; `reset(from_step)` invalidates all downstream results.                                         |
| **`MSSQLAdapter.db_connection` is a class variable** | The database connection is established once and shared across all instances, avoiding repeated handshakes per source call.                                                                                      |

## Pipeline Modes

| Mode             | `PipelineType`     | Object Cache                 | State Model Handling         |
|------------------|--------------------|------------------------------|------------------------------|
| Model Generation | `MODEL_GENERATION` | `ObjectCacheAutoModelling`   | `StateModelObjectGeneration` |
| Data Integration | `DATA_INTEGRATION` | `ObjectCacheDataIntegration` | `StateModelObjectProvision`  |

## Supported Data Sources

OFacT models *all kinds of discrete material flow systems* — accordingly the
pipeline ingests both **dynamic** event logs and **master / description** data
(process descriptions, routings, BOMs, resource masters, calendars, order data).

| Type          | Adapter        | Raw Preprocessor                             |
|---------------|----------------|----------------------------------------------|
| Excel `.xlsx` | `XLSXAdapter`  | `SpreadsheetRawDataPreprocessor`             |
| CSV `.csv`    | `CSVAdapter`   | `SpreadsheetRawDataPreprocessor`             |
| MS SQL Server | `MSSQLAdapter` | `DatabaseRawDataPreprocessor` (pass-through) |
| PDF / Word / Markdown | `DocumentAdapter` | unstructured (needs a KnowledgeExtractor) |
| MQTT          | planned        | —                                            |

## Quick Start

```python
from pathlib import Path
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor

project_path = Path("projects/bicycle_world")
mapper_path = project_path / "models/data_source_mapper.xlsx"

executor = create_step_executor(
    data_source_entry_mapper_path=mapper_path,
    project_path=project_path,
    pipeline_type=PipelineType.MODEL_GENERATION,
)

### Adapter → RawPreprocessing → Standardization → Preprocessing →

### Aggregation → ObjectsCollection → StateModelCreation →

### ProcessModelUpdate → StateModelRefinement → Validation

state_model = executor.run_all(store_interim_results=True)
```

The resulting state model can be handed over directly to **Agent Control**,
**Simulation** and **Scenario Analytics** — closing the loop of the OFacT
digital-twin ecosystem.