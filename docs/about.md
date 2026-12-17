<!-- This file was developed with AI assistance. -->
# About OFacT

The *Open Factory Twin* (OFacT) provides a digital twin for production and/or logistics systems. A digital twin
represents the system as a virtual model of all its relevant parts. OFacT supports the design, planning and operation
control of discrete material flow systems over their whole life cycle.

## Motivation

Companies face challenges such as:

- shorter production life cycles,
- frequently changing demands,
- complex supply chains,
- a growing number of product variants,
- regulations, legal requirements and restrictions.

Decisions under these conditions need a dynamic evaluation and comparison of scenarios. Detailed simulation models are
often the only reliable way to evaluate costs and performance, and they must be fed with data of the real world
regularly to stay up to date. In the design (or re-design) phase, the digital twin simulates design alternatives
before the real system exists. In operation, it is used iteratively: planning Orders and resources, and controlling
the plan while dealing with disruptions in real time.

## The State Model

OFacT is based on a general State Model that describes the state of the system and its possible behaviour. It fits
all kinds of discrete material flow systems, e.g. assembly lines, flexible matrix production, job shops, warehouses or
supply networks. Its basic elements are:

- **Orders**, which describe the customer demand;
- **entities**, i.e. **resources** and **parts**: the physical objects; parts are transformed by Processes that
  reusable resources execute;
- **Processes**, which define the possible transformations of parts (and sometimes resources) in time, space, physical
  attributes and quality.

The Processes describe the possibility space of the system. **ProcessExecutions**, planned and actual, describe the
concrete transformations in the past, present and future; together they form an event log of the system's behaviour.
Planned ProcessExecutions come from planning systems such as ERP or APS systems, actual ones from sensor or event data
of the real world. Planned ProcessExecutions are also created by the **multi-agent system** that controls the State
Model.

The control logic lives in the agent behaviours, separate from the State Model. Two separations, possibility space
versus actual behaviour and State Model versus agent-based control, make the digital twin modular: it can be adapted
to the requirements of each system, and its model can be learned from the data of the real system.

## Ecosystem

Figure 1 shows the parts of the OFacT ecosystem.

<div align="center">
  <img src="../assets/imgs/OFacT_Ecosystem.png" width="1000" />
  <p class="ofact-caption">Figure 1: The OFacT ecosystem.</p>
</div>

OFacT consists of three super-components:

- **[Environment](env/environment.md)**: interacts with the real and the virtual world and integrates data.
    - **Data Integration** integrates data into the digital twin, including consistency checks and update mechanisms.
    - **Work Instruction** passes planned ProcessExecutions back to the real world (closed loop).
    - **Simulation** is the virtual environment that mimics the real world, to evaluate scenarios or produce forecasts.
- **[Digital Twin](twin/digital_twin.md)**: the State Model and the control of the system.
    - **State Model** describes the state of the system, its possible behaviour, and past and planned
      transformations.
    - **Agent Control** provides the control logic with Order Pool, Order and Resource Agents.
- **[Planning Services](planning_services/planning_services.md)**: create and evaluate Scenarios.
    - **Scenario Generation** creates Scenarios by manual parameter variation, optimisation or artificial
      intelligence such as reinforcement learning agents or generative models.
    - **Scenario Analytics** calculates KPIs from the State Model, visualises and compares them.

??? vision "Vision: Data Space Connector"
    A Data Space Connector in the Environment will connect the digital twin to a data space and share it with other
    companies. It is not built yet: there is no connector package in `ofact/env/`.

***

## Repository structure

This project uses a [monolithic repository approach](https://en.wikipedia.org/wiki/Monorepo) (Table 1):

| Folder | Content |
|---|---|
| `ofact/` | the framework: environment, digital twin, planning services |
| `ofact_ui/` | the OFacT UI (Dash): model generation, scenario analytics, Factotum |
| `projects/` | use case specific models and adaptions (`t_shirt`, `bicycle_world`), the `tutorial` and a `template` |
| `docs/` | this documentation and the architecture (arc42) |

<p class="ofact-caption">Table 1: Top-level folders of the repository.</p>

### Project structure

Every project in `projects/` keeps its models (the non-code part) in `models/` and its
input data in `data/` — the layout of `projects/t_shirt`:

```
projects/<project>/
├── data/                   event data: Orders, executions, layout, OCEL — input of the data integration
├── models/
│   ├── generation/         pipeline specification and the stored reviews of the model generation
│   ├── state/              Static State Models (.xlsx) and Dynamic State Models (.pkl)
│   ├── agents/             Agent Models (.yaml)
│   ├── scenarios/          Scenarios (.yaml) referencing a State Model and an Agent Model
│   └── scenario_analytics/ Use Case Templates of the scenario analytics
├── results/                results of simulation runs
└── settings.py             project paths
```

Project-specific code mirrors the part of `ofact` it adapts (e.g. `data_integration/`).
