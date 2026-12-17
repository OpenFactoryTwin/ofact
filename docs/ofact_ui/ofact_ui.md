<!-- This file was developed with AI assistance. -->
# OFacT UI (`ofact_ui`)

The OFacT UI is the web application of OFacT (Dash). It guides through the twin workflow —
"From Event Data to Digital Twin Model. From Digital Twin Model to Decision Support." Figure 1 shows this workflow.

```mermaid
flowchart LR
    D["Event data"] --> MG["Model Generation<br/>manually or data-driven"]
    MG --> SM["State Model"]
    SM --> SA["Scenario Analytics<br/>simulate and compare Scenarios"]
    SA --> DS["Decision"]
    F["Factotum<br/>assistant"] -.-> MG
    F -.-> SA
```

<p class="ofact-caption">Figure 1: Workflow of the OFacT UI from event data to analytics.</p>

Table 1 lists the pages of the UI and their purpose.

| Page | Purpose |
|---|---|
| Home | the active project, the two steps and the number of saved models |
| Model Generation | **manually**: edit a State Model; **data-driven**: the data integration pipeline step by step (Adapter, Preprocessing, State Model) with reviews and step results |
| Scenario Analytics | Scenarios side by side: Base Models, model changes (Resources, failures, Processes), agent settings, simulation, KPIs, OCEL export |
| Factory Visualization | layout of the factory and replay of a run — inside Model Generation and Scenario Analytics |

<p class="ofact-caption">Table 1: Pages of the OFacT UI.</p>

**Factotum**, the assistant (bottom right on every page), explains the current step, acts in the UI
and proposes model changes, which are applied only after confirmation.

## Start

```bash
uv pip install -e ".[agents,ofact_ui,ofact_ui-analytics]"
OFACT_UI_PASSWORD=<password> python ofact_ui/app.py    # → http://localhost:8050
```

Log in with the user `ofact` (or `OFACT_UI_USER`) and the password; with Docker see the
[Quick Start](../index.md#quick-start).

## Example: T-Shirt Factory

The project `t_shirt` ([T-Shirt Factory](../projects/t_shirt_factory.md)) shows the whole workflow:

1. **Select the project** `t_shirt` in the project selection of the sidebar. Home shows its saved
   State Models, Agent Models and Scenarios.
2. **Model Generation → Data-Driven.** The pipeline reads the event data in `projects/t_shirt/data/`
   (Orders, executions, layout). Run it step by step; in the subtype review confirm which Resources move
   (the AGVs become ActiveMovingResources) and which Processes are transports. The step results show
   the generated State Model — Resources, Processes, process model results, Orders.
3. **Scenario Analytics → Add Scenario.** Open `t_shirt_no_flexibility` and, next to it,
   `t_shirt_flexibility`. Each Scenario shows its Base Models and parameters.
4. **Start Simulation** in both Scenarios and **Compare All**: lead times, delivery reliability and the
   utilization of the printers side by side — what does the Direct to Garment Printer as alternative
   bring?
5. **Change the model**, e.g. switch on failures of the Screen Printer, or ask Factotum
   *"Add a second Direct to Garment Printer"*, save the Scenario and simulate again.
6. **Export OCEL** of a run to hand the executions over (see
   [Work Instruction](../env/work_instruction.md)).

The architecture of the package (pages, modules, entry points) is described in `ofact_ui/README.md`.
