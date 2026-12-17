---
status: as-is
verified: 2026-09-03
---

<!-- This file was developed with AI assistance. -->

# 4. Solution strategy

This chapter describes how the architecture addresses the quality goals from
chapter 1.2.

## 4.1 Top-level structure

OFacT is a monorepo with three top-level packages (`pyproject.toml`):

```
ofact/                  framework
├── twin/               Digital Twin: State Model + Agent Control
│   ├── state_model/        static world representation (orders, entities, processes)
│   ├── agent_control/      multi-agent control logic
│   ├── repository_services/  persistence (serialization, deserialization, DB)
│   ├── change_handler/      mediate changes between State Model and Environment
│   ├── model_learning/      retrain process models from real-system data
│   └── path_planning/       AGV trajectory and path planning on the shop floor
├── env/                Environment: bridge between physical and virtual world
│   ├── data_integration/   build and update the State Model from real-world data
│   ├── work_instruction/   send planned Process Executions back to the physical world
│   ├── simulation/         discrete-event simulation for scenario evaluation
│   └── interfaces/         common interfaces
└── planning_services/  Planning Services
    ├── model_generation/   build the State Model
    ├── scenario_generation/  create scenarios (optimization, RL, generative models)
    └── scenario_analytics/   determine, visualize, and compare KPIs

projects/               use-case-specific models and adaptations
ofact_ui/                  dashboard with model generation and scenario analytics component (Dash frontend, git submodule)
```

The core idea from chapter 1.1 maps directly onto this structure: the
**Digital Twin** is `ofact/twin/` (State Model + Agent Control), the
**Environment** is `ofact/env/`, and **Planning Services** is
`ofact/planning_services/`.

## 4.2 How each quality goal is addressed

Table 1 maps each quality goal to its solution approach.

| Quality goal | Solution approach |
|--------------|-------------------|
| **1. Understandability** | State Model and Agent Control are physically separate packages (`twin/state_model/` vs `twin/agent_control/`), so the separation is visible in the code, not just conceptual. A glossary (`12-glossary.md`) pins every domain term to a code identifier and lists forbidden synonyms, so the vocabulary stays stable. Architecture decisions are recorded as ADRs (`docs/architecture/adr/`), and the arc42 docs provide a navigable structure. |
| **2. Performance** | The discrete-event simulation (`env/simulation/`) processes planned Process Executions via an event queue (`planned_event_queue.py`), so many scenarios can be evaluated without touching the real system. Agent Control uses a lightweight XMPP agent runtime (`spade`, `slixmpp`) for control decisions. The State Model provides central access to all Digital Twin objects, answering high-level requests without scattered lookups. |
| **3. Dependency discipline** | The core (`twin/state_model/`) installs with `uv pip install -e .` and no optional deps. Every heavier component is an opt-in extra: `[agents]` (XMPP stack), `[frontend]` (Dash/Plotly), `[frontend-analytics]` (Flask REST), `[learning]` (torch, scikit-learn), `[tutorial]` (Jupyter widgets). All listed dependencies are permissive licenses (Apache, MIT, BSD); no copyleft/GPL-family dependencies are introduced, keeping Apache 2.0 compatibility. |
| **4. Testability and validation** | `pytest` is the single configured runner (`pyproject.toml` `[dev]` extra). Tests exist across the key modules: `twin/state_model/test/`, `twin/repository_services/serialization/test/`, `env/data_integration/tests/`, `env/data_integration/integration_assistant/tests/`, `cross_cutting/llm/tests/`, `planning_services/assistant/tests/`, and `planning_services/scenario_analytics/`. The testing policy (root `AGENTS.md`) mandates tests for `twin/` and `env/`, and characterisation tests for legacy code before any behaviour change. |

<p class="ofact-caption">Table 1: Solution approach per quality goal.</p>

## 4.3 Key design decisions

The following decisions shape the architecture and are elaborated in chapter 9:

1. **State Model vs. agent control** — control logic lives in agents
   (`twin/agent_control/`), not in the State Model. This allows complex and
   flexible control without coupling behaviour into the data model, and it
   facilitates learning the model from real-system data.
2. **Possibility space vs. actual behavior** — the State Model describes what
   *can* happen; Process Executions describe what *does* happen (past or
   future). This separation (glossary: `ProcessExecution` is `planned` or
   `executed`) keeps the model clean and enables both planning and replay.
3. **Monorepo with optional extras** — one repository, one install command per
   configuration level. Users install only what they need; the framework stays
   coherent without forcing every dependency on every user.
4. **Environment as the closed loop** — the Environment bridges physical and
   virtual world (Data Integration in, Work Instruction out) and provides the
   safe Simulation environment, so the agent–environment loop can run end to
   end within OFacT.
