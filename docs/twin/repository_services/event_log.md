<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Event log

The ProcessExecutions of a State Model can be exported as **object-centric event log (OCEL, ADR 0042)**: two Excel
files that other tools and the [data integration](../../env/data_integration.md) can read.

```python
from ofact.twin.repository_services.serialization.event_log import write_event_log

orders_file, executions_file, event_type = write_event_log(state_model, target_dir)
```

`target_dir` must be a new folder; existing files are not overwritten. By default the executed ProcessExecutions are
exported (`event_type`). Table 1 shows the two files.

| File | One row per | Columns |
|---|---|---|
| `orders.xlsx` | Order | Identifier, Product Class, Price, Customer, Order Date, Release Date, Delivery Date Requested / Planned / Actual, Urgent |
| `executions.xlsx` | ProcessExecution | Process Execution ID, Process Name, Start Time, End Time, Order Identifier, Feature, Main Resource, Origin Resource, Destination Resource, Resulting Quality |

<p class="ofact-caption">Table 1: Files of the event log export.</p>

The format is the one the data integration reads (e.g. `projects/t_shirt/data/orders.xlsx`), so an event log of a
simulation run can be used to generate a model again. After a v2 simulation run, see
[Running a scenario](../agent_control_v2/running.md).

Code: `serialization/event_log.py`.
