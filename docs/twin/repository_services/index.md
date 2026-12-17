<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Repository Services

The repository services save and load the models of the digital twin. The State Model holds many
cross-references between its objects; to save it, the objects are serialized into a form without
direct links and connected again when loading. Figure 1 shows the persistence formats.

```mermaid
flowchart LR
    SM["State Model<br/>(Python objects)"] <-->|"serialize / deserialize"| X["Static State Model<br/>.xlsx"]
    SM <-->|"serialize / deserialize"| P["Dynamic State Model<br/>.pkl (also .json, .parquet, MongoDB)"]
    SM -->|"export"| O["Event log (OCEL)<br/>orders.xlsx, executions.xlsx"]
    A["Agent Model<br/>.yaml"] -->|"deserialize"| AG["Agents"]
```

<p class="ofact-caption">Figure 1: Persistence formats of the State Model.</p>

## Formats

Table 1 lists the formats and what they are used for.

| Model | Format | Used for |
|---|---|---|
| **Static State Model** | Excel (`.xlsx`), one sheet per class | modelling and reviewing by hand: Resources, Processes, Parts, Orders — without dynamics |
| **Dynamic State Model** | pickle (`.pkl`); also JSON, Parquet or MongoDB | the State Model with its Process Executions (past and planned), e.g. after a simulation run or a data integration |
| **Agent Model** | YAML (`.yaml`) | the agents of a Scenario; address books and possible Processes are derived when loading |
| **Event log** | OCEL as two Excel files | exchange of the Process Executions with other tools and the data integration |

<p class="ofact-caption">Table 1: Persistence formats.</p>



Table 2 lists the pages of this section.

| Page | Content |
|---|---|
| [Static State Model](static_state_model.md) | the State Model as Excel file, for modelling by hand |
| [Dynamic State Model](dynamic_state_model.md) | the State Model with its ProcessExecutions: pickle, JSON, Parquet, MongoDB |
| [Event log](event_log.md) | export of the ProcessExecutions as object-centric event log (OCEL) |

<p class="ofact-caption">Table 2: Pages of the Repository Services.</p>

## Entry points

Both directions go through two functions in `ofact/twin/repository_services/persistence.py` (Table 3):

| Function | `dynamics=False` | `dynamics=True` |
|---|---|---|
| `deserialize_state_model(source_file_path, ...)` | Excel file → State Model (`deserialization_required=True`), or a pickled State Model as is (`False`) | pickle / JSON / Parquet (`persistence_format`) or MongoDB (`use_db=True`) |
| `serialize_state_model(state_model, target_file_path, ...)` | State Model → Excel file (`serialization_required=True`), or pickle it as is (`False`) | serialized State Model with dynamics, to file or MongoDB |

<p class="ofact-caption">Table 3: Entry points for loading and saving.</p>

## In the code

Table 4 lists the modules.

| Module | Content |
|---|---|
| `ofact/twin/repository_services/persistence.py` | `serialize_state_model`, `deserialize_state_model` — the entry points |
| `serialization/`, `deserialization/` | Static (Excel) and Dynamic State Model, Agent Model (YAML), event log (OCEL) |
| `static_model_excel_mapping.json`, `dynamic_model_mapping.json` | which State Model attribute goes to which sheet and column |
| `db/mongodb.py` | Dynamic State Model in MongoDB |

<p class="ofact-caption">Table 4: Modules of the Repository Services.</p>
