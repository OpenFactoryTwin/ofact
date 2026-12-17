<!-- This file was developed with AI assistance. -->
# Data Integration

The data integration is the bridge from the real world to the digital twin: it turns event data of the production
and/or logistics system (ERP, MES, sensors, tables) into a State Model. It is used twice in the life cycle of a twin
(Table 1):

| Pipeline | When | Result |
|---|---|---|
| **Model Generation** | at the start | a new Static State Model generated from event data |
| **Data Integration** | afterwards, regularly | new events integrated into an existing State Model (Process Executions, Orders) — the static model is updated where needed |

<p class="ofact-caption">Table 1: The two pipelines and when they are used.</p>

Both run the same pipeline with the same building blocks; the OFacT UI runs the model generation
step by step with reviews (see [OFacT UI](../ofact_ui/ofact_ui.md)).

## Overview

Figure 1 shows the data integration at a glance.

```mermaid
flowchart LR
    D["Event data<br/>Orders, executions,<br/>layout, master data"] --> P["Preprocessing"]
    P --> G["Generation and<br/>Integration"]
    G --> R["Refinement and<br/>Update"]
    R --> SM["State Model<br/>Orders, Entities, Processes,<br/>Process Executions"]
    S["Pipeline spec<br/>(YAML)"] -.-> P
    S -.-> G
    U["User reviews"] -.-> G
    U -.-> R
```

<p class="ofact-caption">Figure 1: Data integration at a glance.</p>

The **pipeline spec** describes the data sources, how each column maps to the State Model and which
building blocks run. The pipeline reads the sources, brings them into one event log, creates or updates
the State Model objects from it and finally derives the models of the Processes (times, resources,
transitions) from the integrated Process Executions. At three points the user reviews and corrects the
result before it is stored.

## Preprocessing and generation

Figure 2 shows the steps inside preprocessing and generation.

```mermaid
flowchart TB
    subgraph P["Preprocessing"]
        direction LR
        P1["Adapter<br/>read Excel, CSV, SQL"] --> P2["Standardization<br/>one event log format"] --> P3["Preprocessing<br/>clean, group values"] --> P4["Aggregation"]
    end
    subgraph G["Generation and Integration"]
        direction LR
        G0["Subtype review"] --> G1["Objects collection<br/>Orders, Parts, Resources,<br/>Processes per event"] --> G2["State Model creation / update"]
    end
    subgraph R["Refinement and Update"]
        direction LR
        R1["Process model update<br/>times, resources, transitions"] --> R2["State Model refinement"] --> R3["Availability review<br/>Process time model review<br/>Transition model review<br/>Resource model review"]
    end
    P --> G --> R
```

<p class="ofact-caption">Figure 2: The steps inside preprocessing and generation.</p>

Table 2 describes each stage.

| Stage | What happens |
|---|---|
| **Preprocessing** | An adapter per source reads the data; the standardization maps the columns to the State Model attributes (pipeline spec, `columns`); the preprocessing cleans the event log and groups text values that mean the same (e.g. spelling variants of a resource name). |
| **Generation and Integration** | For every event the objects collection determines the Order, Parts, Resources and the Process; the State Model creation (model generation) or update (data integration) creates the objects and the Process Executions. |
| **Refinement and Update** | From the Process Executions the models of each Process are derived — process time models, resource models (which Resources execute it), transition models (from where to where); the refinement adds what is implicit, e.g. Availability Plans from the observed working times. |

<p class="ofact-caption">Table 2: Stages of preprocessing and generation.</p>

### Reviews

The user confirms what the data cannot decide for sure. A review pauses the pipeline, shows the
proposal and stores the decision next to the pipeline spec, so the next run reuses it. Table 3 lists the reviews and what the user decides in each.

| Review | Decision |
|---|---|
| Value grouping | which text values are the same object |
| Subtype classification | whether a Process is a transport or a value added Process, whether a Resource is stationary or moving (see below) |
| Availability | the working times of the resources |
| Process time model | the distribution of the process times |
| Transition model | from which Resources a Process starts (origins) and at which it ends (destinations) |
| Resource model | which resource types a Process needs (Resource Groups) and which of them is the main resource |

<p class="ofact-caption">Table 3: Reviews of the data integration.</p>

### Transition model review

The process model update derives the possible origins and destinations of each Process from its
Process Executions. With `Transition Model Review: interactive` (or `auto`) in the general part of the
pipeline spec, the derived Resources are stored as proposal in
`transition_model_review/transition_model_overrides.yml` beside the spec. The pipeline pauses when
the proposal differs from the last reviewed one; the user corrects origins and destinations per
Process in the "Process Models" tab of the decisions review. The next run applies the correction
instead of the derived Resources. Without the key nothing changes. Figure 3 shows this review loop.

```mermaid
flowchart LR
    PE["Process Executions"] --> D["Process model update<br/>derive origins / destinations"]
    D --> A[("transition_model_overrides.yml<br/>proposal")]
    A --> C{"changed since<br/>last review?"}
    C -- no --> K["keep reviewed models"]
    C -- "yes, interactive" --> U["Decisions review<br/>user corrects"]
    C -- "yes, auto" --> K
    U --> O[("overrides")]
    O --> D
```

<p class="ofact-caption">Figure 3: Review loop of the transition model.</p>

### Resource model review

The resource model review works the same way with `Resource Model Review: interactive` (or `auto`)
and `resource_model_review/resource_model_overrides.yml`. A Resource Group lists Entity Types, so
the proposal holds per Process its groups as resource types plus main resource types. In the
"Process Models" tab of the decisions review the user corrects a group, adds or removes groups; a
main resource type must belong to its group. A correction replaces all groups of its Process.

### Data that does not fit the pipeline spec

Event data and pipeline spec drift apart, e.g. when a column of the source is renamed. The pipeline
then names the cause instead of failing deep inside the State Model (Figure 4):

```mermaid
flowchart LR
    S["Source data"] --> ST{"Standardization:<br/>mapped columns<br/>in the source?"}
    ST -- "all there" --> OK["continue"]
    ST -- "missing, no static value" --> W["Warning in the step message:<br/>missing and unmapped columns"]
    W --> OC{"Objects collection:<br/>Process found?"}
    OK --> OC
    OC -- yes --> PE["Process Execution"]
    OC -- "no (Model Generation)" --> E["Error: which Process Execution,<br/>which source, what to check<br/>+ the missing columns"]
```

<p class="ofact-caption">Figure 4: Handling of source data that does not fit the specification.</p>

A missing column is only a warning, since a spec may map columns that a data variant does not have.
The pipeline stops where it cannot continue — a Process Execution without its Process — with a
message that names the Process Execution, the source and the columns the spec misses. Each further
case found in practice adds such a check.

## Classification of Processes and Resources

The event data rarely say what kind of Process or Resource a value is. For columns marked with
`CLASSIFY_SUBTYPE` the pipeline derives it from the events, after the aggregation and before the
objects are collected; the user can correct the result in the subtype review. Figure 5 shows where the classification sits in the pipeline.

```mermaid
flowchart LR
    E["Event log<br/>(aggregated)"] --> PC{"Process:<br/>same place?<br/>Parts involved?"}
    E --> RC{"Resource:<br/>moves between<br/>places?"}
    PC -- "different places, no Parts" --> T["Process<br/>(transport)"]
    PC -- "same place" --> V["ValueAddedProcess"]
    RC -- mobile --> M["ActiveMovingResource"]
    RC -- "stationary / not decidable" --> SR["StationaryResource"]
    T & V & M & SR --> REV["Subtype review<br/>user corrects"]
```

<p class="ofact-caption">Figure 5: Classification of Processes and resources from the event log.</p>

Table 4 lists the classifications, their signals and results.

| Classification | Signals | Result |
|---|---|---|
| **Process** | origin equals destination (the Process stays at one place); a Part column is filled (a component is installed) | different places without Parts → transport Process; same place → ValueAddedProcess; different places with Parts → undecided, the mapped class stays |
| **Resource type** | how much the durations of the events a Resource takes part in vary, and how much they vary for its partners in the same events | mobile Resources → ActiveMovingResource; all others, and undecidable cases → StationaryResource |

<p class="ofact-caption">Table 4: Classifications derived from the event log.</p>

A column mapped to the generic `Resource` (it is not known whether its Resources are stations or move)
is always classified. Origin, destination and main resource columns do not take part in the Resource
classification.

## Pipeline spec

The pipeline spec of a project lives in `models/generation/` (example:
`projects/t_shirt/models/generation/pipeline_spec.yaml`) and has three parts (Table 5):

| Part | Content |
|---|---|
| `General` | the building blocks of the pipeline (objects collection, model creation, update, refinement) |
| `data_sources` | one entry per source: adapter, path, standardization, preprocessing |
| `columns` | one entry per column: the State Model class and attribute it maps to, references between objects, processing (e.g. value grouping, subtype classification) |

<p class="ofact-caption">Table 5: Parts of the pipeline spec.</p>

The building blocks are registered in `ofact/env/data_integration/pipeline_building_blocks.yaml`
(name → class), so a project can plug in its own adapter or objects collection. An Excel data source
model with the same three sheets is still read.

## Integration assistant

The integration assistant proposes a pipeline spec for new data: it classifies the sources and
proposes the column mapping. The proposals are artifacts the user confirms — the pipeline itself stays
deterministic (`ofact/env/data_integration/integration_assistant`).
