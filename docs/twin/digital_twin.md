<!-- This file was developed with AI assistance. -->
# Digital Twin

The Digital Twin is the centre of OFacT. It holds the state of the production and/or logistics system and the rules
that control it. Figure 1 shows where it sits in the OFacT ecosystem.

![Digital Twin in the OFacT ecosystem](../assets/imgs/ecosystem_digital_twin.png)

<p class="ofact-caption">Figure 1: The Digital Twin in the OFacT ecosystem.</p>

## Overview

Two components form the core:

- The **State Model** holds the state of the system: its resources, parts, Orders and Processes. Optionally it also
  holds the change history as executed ProcessExecutions.
- The **Agent Control** holds the control rules and policies. Its agents decide what is done, when and by whom.

Supporting services work around the core. The **Change Handler** is the only way in and out of the State Model. The
**Route Planning** plans the routes of moving resources. The **Repository Services** save and load the State Model.
The **Model Learning** learns process models from data.

Each Scenario has its own State Model object. A State Model that reflects the real world and one generated for a
simulation are handled alike: changes from the simulation execution or the real world reach the State Model the same
way, in some cases through the agents first. The Environment and the Planning Services build on the State Model, e.g.
the scenario analytics reads it to calculate KPIs. Figure 2 shows how the components connect.

![Schematic structure of the Digital Twin](../assets/imgs/twin.png)

<p class="ofact-caption">Figure 2: Schematic structure of the Digital Twin.</p>

## Components

Table 1 lists the components, what each one does and where to read more.

| Component | What it does | Page |
|---|---|---|
| State Model | Data model of the production and/or logistics system; one object per Scenario | [State Model](state_model/index.md) |
| Agent Control v2 | Multi-agent system that plans the release, the Orders and the resources | [Agent Control v2](agent_control_v2/index.md) |
| Change Handler | Interface layer of the State Model; every change from the agents or the execution passes it | [Change Handler](change_handler.md) |
| Route Planning | Optional routes of moving resources in space and time, with blocking and station queues | [Route Planning](route_planning/index.md) |
| Repository Services | Save and load the static and the dynamic State Model, export the event log | [Repository Services](repository_services/index.md) |
| Model Learning | Standardised learning of process models: sample generation and data set creation | — |

<p class="ofact-caption">Table 1: Components of the Digital Twin.</p>

## Notice

This work is licensed under the CC-BY-4.0.
