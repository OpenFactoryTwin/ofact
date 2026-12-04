<!-- This file was developed with AI assistance. -->
# Work Instruction

The work instruction closes the loop back to the physical world: the planned Process Executions of the
agents — or the executed ones of a simulation run — are handed over as plans the shop floor can work
with.

```mermaid
flowchart LR
    SM["State Model<br/>planned / executed<br/>Process Executions"] --> O["OCEL export<br/>orders.xlsx, executions.xlsx"]
    SM --> G["Schedules<br/>per Resource and per Order<br/>(Gantt chart)"]
    O --> W["Physical world /<br/>other systems"]
    G --> W
```

| Output | What it is | Where |
|---|---|---|
| **OCEL export** | the Process Executions of a State Model as Object-Centric Event Log (Orders and executions), readable again by the data integration | Scenario Analytics → *Export OCEL*; `ofact/twin/repository_services/serialization/event_log.py` |
| **Schedules** | the Process Executions per Resource (e.g. worker schedule) and per Order, shown as Gantt chart | Scenario Analytics (schedule chart); `ofact/env/work_instruction/create_schedules.py` |
