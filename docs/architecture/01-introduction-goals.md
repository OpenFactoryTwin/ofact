---
status: as-is
verified: 2026-09-03
---

<!-- This file was developed with AI assistance. -->

# 1. Introduction and goals

## 1.1 Introduction

The **Open Factory Twin** (OFacT) is a digital twin framework for production and logistics environments. A digital twin
represents the real system as a virtual model of all relevant parts and connects the real system with the virtual model.
The OFacT as digital twin supports the **design, planning and operation control** of discrete material flow systems across their whole life cycle - from early design alternatives (before the
real system exists) through to real-time operation control under disruptions.

OFacT targets discrete material flow systems of many kinds: assembly lines, flexible matrix production, job shops,
warehouses, and even supply networks.

### Motivation

Companies face constantly complex decisions driven by:

- shorter production life cycles,
- frequently changing demands,
- complex supply chains,
- an increasing number of possible product variants,
- regulations, legal requirements and restrictions.

Detailed simulation models are often the only way to get a reliable evaluation of costs and performance. Data of the
real world has to be integrated regularly to keep these models up-to-date.

### Core idea

OFacT is based on a general **State Model** that describes the state of the factory and the possible behaviors. 
In contrast, the **Agent Control** acts within the possibility space of the state model.
The **Digital Twin** has two peer components at the same level:

- **State Model** — the static world representation: orders, entities (resources and parts), and processes that define
  the possibility space of transformations. (see 12-glossary.md)
- **Agent Control** — the actual behaviour: a multi-agent system that plans and controls the State Model.

Two separations follow from this peer design:

**Possibility space vs. actual behavior**: 
The State Model describes what *can* happen; (planned and actual)
**Process Executions** (also part of the state model) describe what *does* happen, in the past or future. 
Process Executions can be created from the real system (planning systems such as ERP/APS, or sensor/event data) or 
from the (multi-)agent control (simulation). The control logic is realized by agent behaviors and kept separate from the
static State Model. This allows complex and flexible control without coupling behaviour into the data model, and it
facilitates learning the model from real-system data.

### Environment - the AI perspective

The **Environment** is what turns State Model + Agent Control into a closed agent–environment loop rather than a static
model. Read through an AI / reinforcement-learning lens, the twin is a standard perceive–decide–act cycle:

- **Data Integration** feeds real-world observations (ERP/APS plans, sensor/event data) into the State Model - the
  "perceive" side, and the basis for learning the model from real-system data.
- **Agent Control** decides planned Process Executions on the State Model - the "decide" side.
- **Work Instruction** sends those planned Process Executions back to the physical world - the "act" side, closing the
  loop.
- **Simulation** is a safe virtual environment that mimics the real world, so scenarios and agents can be evaluated and
  forecasts produced without touching the physical/real system (the agents also act in the simulation); 
  **Scenario Generation** (Planning Services) drives these scenarios with optimization, 
  reinforcement-learning agents or generative models.

In short: the State Model is the virtual state of the world, Agent Control is the policy, and the Environment is the world the "agent"
perceives (data integration), acts on (work instruction), and can safely rehearse in.

### Super-components

Table 1 lists the super-components and their responsibility.

| Super-component    | Components                                                             | Responsibility                                                        |
|--------------------|------------------------------------------------------------------------|-----------------------------------------------------------------------|
| **Environment**    | Data Integration/ Auto Model Generation, Work Instruction, Simulation, Interfaces | Bridge between physical and virtual world; integrate data, emit work instructions, simulate, generate models, share via data space. |
| **Digital Twin**    | State Model, Agent Control, Repository Services, Change Handler, Model Learning, Path Planning | Core: virtual representation of state, the control logic, persistence, change mediation, model retraining, and AGV path planning. |
| **Planning Services** | Model Generation, Scenario Generation, Scenario Analytics             | Build the State Model, create/compare scenarios, determine and visualize KPIs. |

<p class="ofact-caption">Table 1: Super-components of OFacT.</p>

## 1.2 Quality goals

The top quality goals, in priority order (Table 2):

| Priority | Quality goal              | What it means here                                                                                            |
|----------|---------------------------|---------------------------------------------------------------------------------------------------------------|
| 1        | Understandability          | The framework must be easy to comprehend and maintain: clean code (small functions, clear names, no surprising behaviour), a clear State Model / Agent Control separation, documented decisions (ADRs), a glossary of domain terms (`12-glossary.md`), and structured arc42 architecture docs make the system navigable for new contributors and users. |
| 2        | Performance                | The simulation and the agent control must run fast enough to evaluate many scenarios and to control operations in near real time; performance is especially critical for the Simulation component, which may run many evaluations per scenario study. |
| 3        | Dependency discipline      | Keep the dependency footprint small: the core (State Model) installs with no optional dependencies; agents, frontend, learning and tutorial are opt-in extras (`pyproject.toml`). Avoid pulling in heavy libraries unless they are needed for a specific component. All dependencies must be license-compatible with Apache 2.0 (no copyleft / GPL-family risk). |
| 4        | Testability and validation | The system must be testable so behaviour can be validated: `pytest` as the runner, a testing policy that mandates tests for `ofact/twin/` and `ofact/env/`, and characterisation tests for legacy code before any behaviour change. |

<p class="ofact-caption">Table 2: Quality goals in priority order.</p>

## 1.3 Stakeholders

Table 3 lists the stakeholders and what they expect.

| Stakeholder                          | Role                                          | Interest / expectation                                              |
|--------------------------------------|-----------------------------------------------|---------------------------------------------------------------------|
| Production & logistics planners      | Users of design and planning functions        | Evaluate design alternatives and scenarios; reliable cost/performance forecasts. |
| Operations / shop-floor staff        | Users of the operation-control function       | Real-time control decisions under disruptions; closed loop back to the physical world. |
| Researchers (HSBI, Fraunhofer ISST)   | Authors and maintainers                       | A reusable, extensible research framework for production & logistics digital twins. |
| OSS contributors                      | External contributors (Apache 2.0)             | Clear structure, documented decisions (ADRs), reproducible setup.    |

<p class="ofact-caption">Table 3: Stakeholders.</p>

Contact: `repository@openfactorytwin.org` (`ofact/__init__.py`).
