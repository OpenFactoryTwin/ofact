<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Dynamic State Model

The dynamic State Model is the State Model **with its dynamics**: the ProcessExecutions of the past (`executed`) and
of the future (`planned`) and the change history of every object. It grows with every run, so it is saved in formats
that are fast to read and write, not edited by hand.

```python
from ofact.twin.repository_services.persistence import (
    deserialize_state_model,
    serialize_state_model,
)

serialize_state_model(state_model, target_file_path="my_run.pkl", dynamics=True)
state_model = deserialize_state_model(
    source_file_path="my_run.pkl", persistence_format="pkl", dynamics=True
)
```

## Formats

Table 1 lists the formats.

| `persistence_format` | Saved as |
|---|---|
| `pkl` (default) | one pickle file |
| `json` | one JSON file |
| `parquet` | a folder of Parquet files |
| — (`use_db=True`) | MongoDB (`db/mongodb.py`) |

<p class="ofact-caption">Table 1: Formats of the dynamic State Model.</p>

The State Model is first serialized into a form without direct links between objects (`SerializedStateModel`); that
form is saved. Loading builds the objects and links them again.

A State Model can also be pickled **as is**, without this serialization: `serialize_state_model(...,
serialization_required=False)` and `deserialize_state_model(..., deserialization_required=False)`. The projects keep
their prepared models this way, e.g. `projects/t_shirt/models/state/t_shirt_factory.pkl`.

## In the code

Table 2 lists the modules.

| Module | Content |
|---|---|
| `serialization/dynamic_state_model.py` | State Model → serialized form, with `dynamic_model_mapping.json` |
| `deserialization/dynamic_state_model.py` | serialized form → State Model |
| `db/mongodb.py` | MongoDB access |

<p class="ofact-caption">Table 2: Modules for the dynamic State Model.</p>
