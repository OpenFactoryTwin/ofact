<!-- This file was developed with AI assistance. -->
# Work Instruction

The work instruction closes the loop back to the physical world: the planned Process Executions of the
agents — or the executed ones of a simulation run — are handed over as plans the shop floor can work
with. Figure 1 shows the way from the State Model to the outputs.

```mermaid
flowchart LR
    SM["State Model<br/>planned / executed<br/>Process Executions"] --> O["OCEL export<br/>orders.xlsx, executions.xlsx"]
    SM --> G["Schedules<br/>per Resource and per Order<br/>(Gantt chart)"]
    O --> W["Physical world /<br/>other systems"]
    G --> W
```

<p class="ofact-caption">Figure 1: From the State Model to the outputs of the work instruction.</p>

Table 1 lists the outputs.

| Output | What it is | Where |
|---|---|---|
| **OCEL export** | the Process Executions of a State Model as Object-Centric Event Log (Orders and executions), readable again by the data integration | Scenario Analytics → *Export OCEL*; `ofact/twin/repository_services/serialization/event_log.py` |
| **Schedules** | the Process Executions per Resource (e.g. worker schedule) and per Order, shown as Gantt chart | Scenario Analytics (schedule chart); `ofact/env/work_instruction/create_schedules.py` |

<p class="ofact-caption">Table 1: Outputs of the work instruction.</p>
