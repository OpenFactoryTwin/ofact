<!-- This file was developed with AI assistance. -->
# Pipeline spec of the tutorial

`pipeline_spec.yaml` specifies the data integration pipeline of the tutorial section 02:
it generates a State Model from the event data of a bicycle factory in `data/input/`.

| Part | Content |
|---|---|
| `general` | the building blocks of the pipeline (objects collection, model creation, update, refinement) |
| `data_sources` | one entry per source (`executions`, `orders`): adapter, path, standardization, preprocessing |
| `columns` | one entry per column: the State Model class (`ORDER`, `PROCESS`, `RESOURCE`, `PART`, …) or attribute (`EXECUTION_START_TIME`, `ORIGIN`, …) it maps to and the column it refers to (`reference identification`) |

The folders `subtype_review/`, `availability_review/` and `process_time_model_review/` hold the
decisions of the reviews; they are written by the pipeline next to the spec and reused by the
next run.

Run it with the notebook `02_data_integration/1_data_integration.ipynb` or

```bash
python projects/tutorial/02_data_integration/1_data_integration.py
```

More: [Data Integration](../../../../docs/env/data_integration.md).
