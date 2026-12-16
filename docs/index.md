---
template: home.html
title: Open Factory Twin
hide:
  - navigation
  - toc
---
<!-- This file was developed with AI assistance. -->

<div class="grid cards" markdown>

-   :material-factory:{ .lg .middle } __Environment__

    ---

    Connect real and simulated factories: data integration, work instructions and
    the event-discrete simulation.

    [:octicons-arrow-right-24: Environment](env/environment.md)

-   :material-cube-scan:{ .lg .middle } __Digital Twin__

    ---

    The State Model of the factory and the agent control that plans and steers
    Orders and Resources.

    [:octicons-arrow-right-24: Digital Twin](twin/digital_twin.md)

-   :material-chart-timeline-variant:{ .lg .middle } __Planning Services__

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

There are two ways to start: from Python or with the OFacT UI. For a guided introduction
with Jupyter notebooks see the [Tutorial](projects/tutorial.md).

**1. Run a Scenario from Python** (repository root):

```python
from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.agent_control_v2.simulate import ScenarioSimulation
from ofact.twin.repository_services.persistence import deserialize_state_model

config = ScenarioConfig.from_file(
    "projects/t_shirt/models/scenarios/t_shirt_no_flexibility.yaml"
)
state_model = deserialize_state_model(
    source_file_path=config.state_model_path(), deserialization_required=True
)
run = ScenarioSimulation(config, state_model).run()
print(run.kpis())  # e.g. orders_finished, mean_lead_time_s
```

The Scenario releases up to 100 Orders and runs until all are finished.

**2. Start the OFacT UI** — locally:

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

## Contributing

Contributions to this project are greatly appreciated! 
For more details, see the `CONTRIBUTING.md` file.

---

## License

This work is licensed under the Apache 2.0 license. 
See `LICENSE` file for more information.

In the meantime, the project was created within the scope of
the [Center of Excellence Logistics and It](https://ce-logit.com/).

---

## OFacT Team

<style>
.team-scroll-container {
  overflow: hidden;
  padding: 2rem 0;
  background: var(--md-code-bg-color);
  margin: 2rem -1rem;
  border-radius: 1rem;
  position: relative;
}

.team-scroll-wrapper {
  display: flex;
  animation: scroll-left 20s linear infinite;
  gap: 2rem;
}

.team-scroll-wrapper:hover {
  animation-play-state: paused;
}

@keyframes scroll-left {
  0% {
    transform: translateX(100%);
  }
  100% {
    transform: translateX(-100%);
  }
}

.team-member {
  flex: 0 0 auto;
  background: var(--md-default-bg-color);
  border-radius: 1rem;
  padding: 1.5rem;
  text-align: center;
  box-shadow: 0 4px 16px rgba(0,0,0,0.1);
  border: 1px solid var(--md-default-fg-color--lightest);
  min-width: 280px;
  transition: transform 0.3s ease;
}

.team-member:hover {
  transform: scale(1.05);
}

.team-avatar-small {
  width: 80px;
  height: 80px;
  border-radius: 50%;
  margin: 0 auto 1rem;
  background: var(--md-primary-fg-color);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.8rem;
  color: var(--md-primary-bg-color);
  font-weight: bold;
}

.team-avatar-small img {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  object-fit: cover;
}

.team-name-small {
  font-size: 1.2rem;
  font-weight: 700;
  color: var(--md-primary-fg-color);
  margin-bottom: 0.5rem;
}

.team-role-small {
  font-size: 0.9rem;
  color: var(--md-default-fg-color--light);
  margin-bottom: 1rem;
  font-weight: 500;
}

.team-institutions {
  display: flex;
  gap: 0.5rem;
  justify-content: center;
  flex-wrap: wrap;
}

.institution-badge {
  display: inline-block;
  padding: 0.3rem 0.8rem;
  background: var(--md-primary-fg-color--light);
  color: var(--md-primary-bg-color);
  border-radius: 1rem;
  text-decoration: none;
  font-size: 0.8rem;
  font-weight: 500;
  transition: all 0.3s;
}

.institution-badge:hover {
  background: var(--md-primary-fg-color);
  transform: translateY(-2px);
}

/* Dupliziere den Content für seamless loop */
.team-scroll-wrapper::after {
  content: '';
  flex: 0 0 2rem;
}
</style>

<div class="team-scroll-container">
  <div class="team-scroll-wrapper">
    <!-- Christian Schwede -->
    <div class="team-member">
      <div class="team-avatar-small">
        <img src="assets/imgs/team/christian-schwede.jpg" alt="Christian Schwede">
      </div>
      <div class="team-name-small">Christian Schwede</div>
      <div class="team-role-small">Senior Researcher & Project Lead</div>
      <div class="team-institutions">
        <a href="https://www.hsbi.de/en" class="institution-badge" target="_blank">HSBI</a>
        <a href="https://www.isst.fraunhofer.de/en.html" class="institution-badge" target="_blank">Fraunhofer ISST</a>
      </div>
    </div>
    
    <!-- Jan Cirullies -->
    <div class="team-member">
      <div class="team-avatar-small">
        <img src="assets/imgs/team/jan-cirullies.jpg" alt="Jan Cirullies">
      </div>
      <div class="team-name-small">Jan Cirullies</div>
      <div class="team-role-small">Senior Researcher & Project Lead</div>
      <div class="team-institutions">
        <a href="https://www.fh-dortmund.de/index.php?loc=en" class="institution-badge" target="_blank">FH Dortmund</a>
        <a href="https://www.isst.fraunhofer.de/en.html" class="institution-badge" target="_blank">Fraunhofer ISST</a>
      </div>
    </div>

    <!-- Adrian Freiter -->
    <div class="team-member">
      <div class="team-avatar-small">
        <img src="assets/imgs/team/adrian-freiter.jpg" alt="Adrian Freiter">
      </div>
      <div class="team-name-small">Adrian Freiter</div>
      <div class="team-role-small">Researcher & Software Engineer</div>
      <div class="team-institutions">
        <a href="https://www.isst.fraunhofer.de/en.html" class="institution-badge" target="_blank">Fraunhofer ISST</a>
      </div>
    </div>

  </div>
</div>


Alumni:
- Roman Sliwinski ([HSBI](https://www.hsbi.de/en))
- Jannik Hartog ([Fraunhofer ISST](https://www.isst.fraunhofer.de/en.html))
- Niklas Müller ([Fraunhofer ISST](https://www.isst.fraunhofer.de/en.html))

---

If you have any further questions, please do not hesitate to contact us:

- christian.schwede@isst.fraunhofer.de
- adrian.freiter@isst.fraunhofer.de

---

## Notice
The documentation part of this work is 
licensed under the [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode) while the software part is 
licensed under Apache 2.0.