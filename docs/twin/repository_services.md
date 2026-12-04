<!-- This file was developed with AI assistance. -->
# Repository Services

The repository services save and load the models of the digital twin. The State Model holds many
cross-references between its objects; to save it, the objects are serialized into a form without
direct links and connected again when loading.

```mermaid
flowchart LR
    SM["State Model<br/>(Python objects)"] <-->|"serialize / deserialize"| X["Static State Model<br/>.xlsx"]
    SM <-->|"serialize / deserialize"| P["Dynamic State Model<br/>.pkl (also .json, .parquet, MongoDB)"]
    SM -->|"export"| O["Event log (OCEL)<br/>orders.xlsx, executions.xlsx"]
    A["Agent Model<br/>.yaml"] -->|"deserialize"| AG["Agents"]
```

## Formats

| Model | Format | Used for |
|---|---|---|
| **Static State Model** | Excel (`.xlsx`), one sheet per class | modelling and reviewing by hand: Resources, Processes, Parts, Orders — without dynamics |
| **Dynamic State Model** | pickle (`.pkl`); also JSON, Parquet or MongoDB | the State Model with its Process Executions (past and planned), e.g. after a simulation run or a data integration |
| **Agent Model** | YAML (`.yaml`) | the agents of a Scenario; address books and possible Processes are derived when loading |
| **Event log** | OCEL as two Excel files | exchange of the Process Executions with other tools and the data integration |

In the Static State Model, Parts with equal parameters are written as one row with an `amount`;
Parts with the same name but different parameters get the suffixes `_2`, `_3`, … — so the labels
stay the same over repeated saving and loading.

## Usage

```python
from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)

# Static State Model (Excel)
state_model = deserialize_state_model(
    source_file_path="projects/t_shirt/models/state/t_shirt_factory.xlsx",
    deserialization_required=True,
)
serialize_state_model(state_model, target_file_path="my_factory.xlsx")

# Dynamic State Model (pickle)
serialize_state_model(state_model, target_file_path="my_run.pkl", dynamics=True)
state_model = deserialize_state_model(
    source_file_path="my_run.pkl", persistence_format="pkl", dynamics=True
)
```

## In the code

| Module | Content |
|---|---|
| `ofact/twin/repository_services/persistence.py` | `serialize_state_model`, `deserialize_state_model` — the entry points |
| `serialization/`, `deserialization/` | Static (Excel) and Dynamic State Model, Agent Model (YAML), event log (OCEL) |
| `static_model_excel_mapping.json`, `dynamic_model_mapping.json` | which State Model attribute goes to which sheet and column |
| `db/mongodb.py` | Dynamic State Model in MongoDB |
