<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Static State Model

The static State Model is the State Model **without its dynamics**, saved as an Excel file with one sheet per class:
entity types, resources, Processes, process models, Parts, Orders. It is meant for the modelling phase, where people
build and review the model by hand.

```python
from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)

state_model = deserialize_state_model(
    source_file_path="projects/t_shirt/models/state/t_shirt_factory.xlsx",
    deserialization_required=True,
)
serialize_state_model(state_model, target_file_path="my_factory.xlsx")
```

## How objects refer to each other

In the Excel file objects refer to each other by their **label** (static model id), not by Python references. When
loading, the labels are resolved and the objects are linked again; the identification is set anew.

Parts with equal parameters are written as one row with an `amount`; Parts with the same name but different
parameters get the suffixes `_2`, `_3`, … — so the labels stay the same over repeated saving and loading.

## The mapping file

`static_model_excel_mapping.json` decides which attribute of the State Model goes to which sheet and column (Table 1):

| Key | Meaning |
|---|---|
| `sources` | the attributes of the State Model to export, with the allowed classes and attributes to drop |
| `sheets` | one entry per sheet: its name, the classes on it and its columns |
| `columns` | per column: name, description, notation, example, whether it is mandatory, format |

<p class="ofact-caption">Table 1: Keys of the mapping file.</p>

The columns `description`, `notation`, `example` and `mandatory` are written into the Excel file as help for the
modeller.

## In the code

Table 2 lists the modules.

| Module | Content |
|---|---|
| `serialization/static_state_model.py` | State Model → Excel |
| `deserialization/static_state_model.py` | Excel → State Model |
| `static_model_excel_mapping.json` | sheet and column mapping |

<p class="ofact-caption">Table 2: Modules for the static State Model.</p>
