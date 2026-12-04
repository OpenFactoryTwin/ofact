<!-- This file was developed with AI assistance. -->

# OFacT – Model Generation Pipeline Modelling

![OFacT Logo](assets/ofact%20-%20logo.png)

A **Plotly Dash** web application for creating and editing DSM pipeline
configuration files (`.yml`) without touching YAML by hand.

---

## Requirements

```bash
pip install dash pandas pyyaml plotly
```

## Run

```bash
python -m ofact_ui.modules.data_driven_model_generation.run_standalone   # → http://127.0.0.1:8052
```

## Project Structure

```
ofact_ui/modules/data_driven_model_generation/
├── __init__.py                   # ADR 0003 plugin API: create_layout, register_callbacks, get_stores
├── register.py                   # register_callbacks(): imports callbacks package → registers @app.callback
├── layout.py                     # create_layout(): thin wrapper around ui/layout.py
├── stores.py                     # get_stores(): mg-store-* dcc.Store instances (walks the layout tree)
├── dash_app.py                   # Module-global Dash instance (avoids circular imports)
├── run_standalone.py             # Standalone entry point (Port 8052, no sidebar)
├── control_generation.py         # ControlGeneration – ADR 0006 control variant of the MG pipeline
├── state_generation.py           # StateGeneration – ADR 0006 state variant of the MG pipeline
├── dev_config.example.yaml      # Template for local dev shortcuts (dev_config.yaml is gitignored)
│
├── assets/                       # Only assets folder Dash 4 serves (logo, favicon, CSS)
│
├── utils/
│   ├── pipeline_runner.py       # Thin wrapper around StepExecutor (ofact)
│   ├── dataframe_utils.py       # Pure DataFrame helpers, bool normalisation, tooltip builders
│   ├── column_values.py         # Standardized values of one mapping column (review modals)
│   └── debug_export.py          # Export physical-model data to Excel for standalone testing
│
├── file_io/
│   └── yaml_io.py                # YAML read/write, DataFrame loaders, DEFAULT_COL_ORDER
│
├── ui/
│   ├── components.py             # Atomic UI helpers: ok(), err(), labeled(), dd(), breadcrumb()
│   ├── tables.py                 # DataTable factory functions
│   ├── layout.py                 # create_layout() – root Div assembled from panels
│   ├── review_layout.py          # Shared layout pieces of the review modals (steps, params, tables)
│   └── panels/
│       ├── pipeline_panel.py    # Pipeline Specification view (DAG + inline editors + toolbar)
│       ├── col_mapping_panel.py # Column Mapping view (mounts the extraction modal)
│       ├── extraction_modal.py  # Value extraction review modal (layout)
│       └── decisions_review_modal.py # Automatic decisions review modal: Classification /
│                                     #   Process Models / Resource Models
│                                     #   tabs (ADR 0041 + 0045 + 0046, mg-adr-* shell)
│
├── dag/
│   └── builder.py                # build_dag_figure(), label maps, GEN_NODE_TO_COL, lock logic
│
└── callbacks/                    # bind at import time to dash_app.app via @app.callback
    ├── __init__.py               # Imports all modules → registers every @app.callback
    ├── file_callbacks.py         # Browse project, file select, new config, reload tables
    ├── model_choice_callbacks.py # Manual vs. data-driven creation choice after project selection
    ├── view_callbacks.py         # Tab / sub-tab switching, view visibility, empty-state logic
    ├── source_callbacks.py       # Add / save / update / delete sources; DAG click handler
    ├── column_callbacks.py       # Add / save mappings; notes panel; tooltip decorations
    ├── gen_node_callbacks.py     # Add / save / update general building blocks
    ├── execution_callbacks.py    # Pipeline init, step execution (threaded), DAG status polling
    ├── state_model_bridge_callbacks.py # Sync executor results → Dash stores
    ├── step_result_callbacks.py  # Inspect intermediate DataFrames + step-result section tabs (Results / Layout with the fv embed)
    ├── preview_callbacks.py     # Column Mapping DataFrame preview modal
    ├── extraction_callbacks.py  # Value extraction review modal (open, load values, apply rule)
    └── decisions_review_callbacks.py # Automatic decisions review modal: open (pending-driven
                                       #   tab), per-review approve, blocks Gantt
                                       #   (ADR 0041/0045/0046)
```

Note: the shared style dictionaries live one level up in `ofact_ui/styles.py`
(imported as bare `from styles import ...` — `ofact_ui/` and the repo root are
on `sys.path`, set up in `__init__.py`).

## Configuration Files

| File                                    | Purpose  |
|-----------------------------------------|----------|
| pipeline_building_blocks.yaml           | Adapters, DAG structure, group map, src/general/bool columns|
| <project>/models/generation/<name>.yml | Per-project pipeline config (data sources, columns, general)|

## Per-project config schema
```yaml
general:
  # ${ROOT_DIR} expands to the repo root (ofact.paths.ROOT_DIR); absolute
  # and project-relative paths keep working.
  Pipeline Building Blocks Path: ${ROOT_DIR}/ofact/env/data_integration/pipeline_building_blocks.yaml
  Objects Collection: MyObjectsCollection
  Model Creation: StateModelCreation
  # Availability mode review (ADR 0045):
  #   interactive — the AvailabilityReview step pauses the pipeline on change
  #   auto        — approvals are persisted automatically (reviewed_at set)
  #   null/absent — the step is skipped (default)
  Availability Review: interactive
  # Process time model review (ADR 0048), same mechanics as above:
  #   interactive — the ProcessTimeModelReview step pauses the pipeline when a
  #                 proposed process time model type changed
  #   auto        — approvals are persisted automatically (reviewed_at set)
  #   null/absent — the step is skipped (default)
  Process Time Model Review: interactive
  ### ...

data_sources:

  - source: iot

    Adapter: Excel
    path: data/input/log.xlsx
    skiprows: 1
    # ...

columns:

  - source: iot

    external: "concept:name"
    MG: true
    DI: true
    identification: 1
    class: PROCESS
    attribute: activity
    # ...
```

## Key Features

| Feature              | Description                                                                      | 
|----------------------|----------------------------------------------------------------------------------| 
| DAG Visualization    | Interactive pipeline graph with clickable edit (✏️) and run (▶) zones per node   |
| Inline Editors       | Click any DAG node to edit source or general settings without leaving the view   |
| Step Execution       | Run individual pipeline steps or all steps sequentially via threaded executor    |
| Live Status Colors   | DAG nodes update color in real-time: ⬜ idle / 🟡 running / 🟢 done / 🔴 error   |
| Prerequisite Locking | Nodes requiring earlier steps are shown with 🔒 until prerequisites are met      |
| Step Result Viewer   | Inspect preprocessed event logs and state model summaries as DataFrames in the Results tab; the Layout tab embeds the `factory_visualization` microfrontend |
| Column Mapping       | Full column mapping table with tooltip notes, bool dropdowns, and grouped headers |
| YAML I/O             | All edits persist to .yml; new configs can be created from the UI                |

## Execution Flow

Browse Project Folder
        ↓
Select / Create .yaml config
        ↓
Pipeline initializes (threaded) → msg-pipeline-init
        ↓
Click DAG node ▶  OR  "Run All"
        ↓
_SimpleStepExecutor (threaded)
  run_preprocessing  →  Adapter / RawPreprocessing / Standardization / Preprocessing
  run_generation     →  ObjectsCollection / StateModelCreation / StateModelUpdate
  run_refinement     →  ProcessModelUpdate / StateModelRefinement
  run_control_model  →  ControlModelCreation / ControlModelUpdate
  run_validation     →  ValidationAndVerification
        ↓
Poll every 400 ms → refresh DAG colors + log viewer
        ↓
📋 Step Result  →  inspect DataFrames (Results tab) or the factory layout (Layout tab) in the modal

## Extending the App

| What                             | Where                                                                           | 
|----------------------------------|---------------------------------------------------------------------------------| 
| New style constant               | ofact_ui/styles.py                                                              |
| New reusable component           | ui/components.py                                                                |
| New table variant                | ui/tables.py                                                                    |
| New panel                        | ui/panels/<name>.py → import in ui/layout.py                                    |
| New callback group               | callbacks/<name>_callbacks.py → import in callbacks/__init__.py                 |
| New YAML key                     | pipeline_building_blocks.yaml + ofact/env/data_integration/config.py            |
| New data section in project file | file_io/yaml_io.py (load_full_config, save_full_config, new loader)             |
| New pipeline step                | execution_callbacks.py (_NODE_TO_METHOD, _METHOD_TO_STEPS, _SimpleStepExecutor) | 

## Dependency Flow (no circular imports)
ofact config (ofact/env/data_integration/config.py)
  ↓
utils/dataframe_utils.py
  ↓
file_io/yaml_io.py
  ↓
styles.py (ofact_ui)  ui/components.py  ui/tables.py  dag/builder.py
                        ↓
                ui/panels/*.py
                        ↓
                ui/layout.py
                        ↓
  dash_app.py ←── callbacks/*.py ──→ file_io, utils, dag, ui/components
                        ↓
            run_standalone.py / combined app (ofact_ui/app.py)
