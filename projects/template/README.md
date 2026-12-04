<!-- This file was developed with AI assistance. -->
# Template

Starting point for an own OFacT project. Copy the folder next to the other projects,
rename it and set `PROJECT_NAME` in `settings.py`.

```
template/
├── data/                   event data (Orders, executions, layout) for the data integration
├── models/
│   ├── generation/         pipeline specification and reviews of the model generation
│   ├── state/              Static State Models (.xlsx), here the board game factory `mini_model.xlsx`
│   ├── agents/             Agent Models (.yaml)
│   ├── scenarios/          Scenarios (.yaml) referencing a State Model and an Agent Model
│   └── scenario_analytics/ Use Case Templates of the scenario analytics
├── results/                results of simulation runs
├── settings.py             project paths
└── main.py                 loads the State Model
```

Run from the repository root:

```bash
python -m projects.template.main
```

A complete project with Agent Models and Scenarios is `projects/t_shirt`; the notebooks
in `projects/tutorial` explain how to model a State Model.
