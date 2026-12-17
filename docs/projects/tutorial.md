<!-- This file was developed with AI assistance. -->
# Tutorial

`projects/tutorial` introduces OFacT with Jupyter notebooks on a small **board game
factory**. Start with `A Warm Welcome to OFacT!.ipynb`; it leads through four sections (Table 1):

| Section | Folder | Content |
|---|---|---|
| 1 Modelling | `01_modelling/` | build a State Model step by step: sales, entities, parts, entity types, resources and plant, time, processes, their combination, sales generation |
| 2 Data Integration | `02_data_integration/` | generate a State Model of a **bicycle factory** from its event data (pipeline spec in `models/generation/`) |
| 3 Analytics | `03_analytics/` | calculate KPIs of the shop floor from the State Model |
| 4 Simulation | `04_simulation/` | State Model, Agent Model and Scenario; simulate the [T-Shirt Factory](t_shirt_factory.md) with 10 Orders (agent control version 2, no XMPP server) |

<p class="ofact-caption">Table 1: Sections of the tutorial.</p>

Install the notebook dependencies from the repository root and open the notebooks:

```bash
uv pip install -e ".[tutorial]"
jupyter lab "projects/tutorial/A Warm Welcome to OFacT!.ipynb"
```

The board game factory model is `models/state/mini_model.xlsx`; the event data of the
data integration are in `data/input/`.

### Example factories

Each section uses the example that fits its learning goal (Table 2):

| Section | Example | Why |
|---|---|---|
| 1 Modelling | board game factory | small enough to model every object by hand and to understand each modelling element in isolation — the easiest way in |
| 2 Data Integration | bicycle factory (event data) | model generation pays off where hand modelling becomes laborious: many product variants, stations and transports; the pipeline creates the State Model from what the IT systems already record |
| 4 Simulation | T-Shirt Factory | the reference project of the agent control version 2, with ready Base Models and Scenarios, also used in the OFacT UI |

<p class="ofact-caption">Table 2: Example factory of each section.</p>

## Template

`projects/template` is the starting point for an own project: copy it next to the other
projects, set `PROJECT_NAME` in `settings.py` and fill the folders of the
[project structure](../about.md#project-structure). It contains the board game factory
State Model; `python -m projects.template.main` loads it and prints its Resources,
Processes and Orders.
