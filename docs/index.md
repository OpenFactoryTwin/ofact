---
template: home.html
title: Open Factory Twin
hide:
  - navigation
  - toc
---
<!-- This file was developed with AI assistance. -->

<div class="grid cards" markdown>

-   ![Factory connected to data sources and a simulation](assets/imgs/home/environment.svg){ .ofact-card-img }

    :material-factory:{ .lg .middle } __Environment__

    ---

    Connect real and simulated factories: data integration, work instructions and
    the event-discrete simulation.

    [:octicons-arrow-right-24: Environment](env/environment.md)

-   ![Factory and its model, linked in both directions](assets/imgs/home/digital_twin.svg){ .ofact-card-img }

    :material-cube-scan:{ .lg .middle } __Digital Twin__

    ---

    The State Model of the factory and the agent control that plans and steers
    Orders and Resources.

    [:octicons-arrow-right-24: Digital Twin](twin/digital_twin.md)

-   ![Scenarios on a schedule, compared by KPIs](assets/imgs/home/planning_services.svg){ .ofact-card-img }

    :material-chart-timeline-variant:{ .lg .middle } __Planning Services__

    ---

    Generate, analyse and optimise Scenarios and compare their KPIs.

    [:octicons-arrow-right-24: Planning Services](planning_services/planning_services.md)

</div>

New to OFacT? Read [what OFacT is and how it is built](about.md), or start right away below.

***

## Getting Started

### System Prerequisites

- Python 3.12
- the package with its dependencies, from the repository root:

```bash
uv pip install -e ".[dev]"            # minimum
uv pip install -e ".[agents,ofact_ui,ofact_ui-analytics]"   # agent control and OFacT UI
```

### Quick Start

Version 0.2 contains the State Model, the agent control (version 2) with its
event-discrete simulation, the data integration and the scenario analytics functions.
The example project `projects/t_shirt` is a small t-shirt factory (screen printing and
direct-to-garment printing, labelling, AGV transport).

Start with the OFacT UI. For a guided introduction with Jupyter notebooks see the
[Tutorial](projects/tutorial.md); to run Scenarios from Python see
[Running a scenario](twin/agent_control_v2/running.md).

**Start the OFacT UI** — locally:

```bash
OFACT_UI_PASSWORD=<password> python ofact_ui/app.py    # → http://localhost:8050
```

or with Docker (OFacT UI and the XMPP server of the agents; `OFACT_UI_PASSWORD` in `.env`):

```bash
docker compose up --build    # → http://localhost:8050
```

The container contains the projects `tutorial`, `t_shirt` and `bicycle_world`; they are mounted
from the host, so models and results written in the container stay on the host.
The user is `ofact` unless `OFACT_UI_USER` is set. See [OFacT UI](ofact_ui/ofact_ui.md).

---

## Release Notes

**0.2** adds the agent control version 2 with its event-discrete simulation (release
rules, resource pools, resource failures, working times), scenarios as YAML files
referencing their base models, the data integration pipeline with model generation and
the scenario analytics functions. The architecture is documented in arc42 with its
decisions — see *Architecture*. All changes: `CHANGELOG.md`.

---

## Publications

An excerpt of the publications of the OFacT working group:

**[Open Factory Twin - A Framework for Data-Driven Model Extraction and Simulation for Digital Twins in Smart Manufacturing](https://ssl.linklings.net/conferences/wsc/wsc2026_program/views/by_date.html#inv222)**  
*Schwede, Freiter, Cirullies, Sliwinski*  
Winter Simulation Conference (WSC), 2026 (accepted)

**[Classification of Resources by Mobility Behavior in the Context of Autogenerating Digital Twins for Production Systems](https://doi.org/10.1016/j.procs.2026.10.673)**  
*Khan, Freiter and Schwede*  
EUROSIM, 2026

**[Enabling Non-Simulation Experts to Adapt Digital Twins during Production System Redesign using Agentic AI](https://doi.org/10.1145/3802463.3802479)**  
*Schwede, Schipper, Cirullies*  
International Conference on Computers in Management and Business (ICCMB), 2026

Full list: [PUBLICATIONS.md](https://github.com/OpenFactoryTwin/ofact/blob/main/PUBLICATIONS.md)

---

## Contributing

Contributions to this project are greatly appreciated! 
For more details, see the `CONTRIBUTING.md` file.

---

## License

This work is licensed under the Apache 2.0 license. 
See `LICENSE` file for more information.

Parts of the project are created within the scope of
the [Center of Excellence Logistics and It](https://ce-logit.com/) and
the [Fraunhofer Cluster of Excellence Cognitive Internet Technologies CCIT](https://www.cit.fraunhofer.de/en.html).

<div align="center" markdown>
![Center of Excellence Logistics and IT](assets/imgs/leistungszentrum-600x200.png){ width="600" }
![Fraunhofer CCIT](assets/imgs/fraunhofer-ccit-logo.png){ width="600" }
</div>

---

If you have any further questions, please do not hesitate to contact us:

- christian.schwede@isst.fraunhofer.de
- adrian.freiter@isst.fraunhofer.de

---

## Notice
The documentation part of this work is 
licensed under the [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode) while the software part is 
licensed under Apache 2.0.