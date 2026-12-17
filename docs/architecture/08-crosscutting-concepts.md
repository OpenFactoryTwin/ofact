---
status: as-is
verified: 2026-12-15
---

<!-- This file was developed with AI assistance. -->

# 8. Crosscutting concepts

This chapter describes concepts that span multiple building blocks. All facts
are verifiable in the files cited below.

## 8.1 Digital Twin Object hierarchy

All State Model objects inherit from `DigitalTwinObject`
(`twin/state_model/basic_elements.py`). This base class administers object IDs
and provides the foundation for the entire domain model. Figure 1 shows the hierarchy.

```mermaid
graph TD
    DTO["DigitalTwinObject<br/>(basic_elements.py)"]
    DDTO["DynamicDigitalTwinObject<br/>(dynamic attributes over time)"]
    ENT["Entity, Part, Resource, ..."]
    PROC["Process, ProcessExecution, ..."]
    ORD["Order, Customer, ..."]

    DTO --> DDTO
    DDTO --> ENT
    DDTO --> PROC
    DDTO --> ORD
```

<p class="ofact-caption">Figure 1: Digital Twin Object hierarchy.</p>

`DynamicDigitalTwinObject` adds time-tracked attribute changes via
`DynamicAttributes`, `AttributeChangeTracker`,
`SingleObjectAttributeChangeTracker`, and `ListAttributeChangeTracker`. This
allows the State Model to represent both static structure and dynamic state
over time.

Source: `twin/state_model/basic_elements.py` class docstring and definitions.

## 8.2 Serialization

The `Serializable` mixin (`twin/state_model/serialization.py`) is the base class
for serialization across the State Model. It provides JSON-based serialization
of Digital Twin objects. `SerializedStateModel` (`seralized_model.py`) wraps
the serialized representation.

The actual I/O (writing to files or databases) is handled by Repository
Services, not by the State Model itself — the State Model never writes itself.

Source: `twin/state_model/serialization.py`, `ofact/AGENTS.md` invariant.

## 8.3 Change Handler as mediator

The Change Handler (`twin/change_handler/change_handler.py`) sits between the
State Model, the Environment, and Agent Control. It is the single interface for
passing Process Executions and actions between these components. Figure 2 shows the change handler between these components.

```mermaid
graph TD
    SM["State Model"]
    CH["ChangeHandler"]
    ENV["Environment<br/>(Simulation / Data Integration)"]
    AC["Agent Control"]

    ENV -->|"actions"| CH
    AC -->|"actions"| CH
    CH -->|"notify / update"| SM
    CH -->|"trigger / notify"| ENV
    CH -->|"notify"| AC
```

<p class="ofact-caption">Figure 2: Change handler as mediator.</p>

Key facts (`change_handler.py` docstring):

- It ensures the Digital Twin is up to date and filled with high-quality data.
- It checks Digital Twin objects for completeness and validity.
- It updates process models in the State Model.
- It passes Process Executions to the simulation and actual Process Executions
  back to the agents.
- It uses consistency handlers (`BatchConsistencyHandler`,
  `SingleObjectConsistencyHandler`) from `state_model_consistency/`.

## 8.4 Singleton pattern

The `Singleton` metaclass (`ofact/helpers.py`) guarantees at most one instance
per class that inherits from it. Used by `Observer` and other crosscutting
components.

Source: `ofact/helpers.py` class docstring.

## 8.5 Validation

State Model validation uses **pydantic** (`twin/state_model/validation.py`).
The `validate_system` function runs `TypeAdapter(StateModel).validate_python`
on the State Model. Validation is gated by the `VALIDATE` environment variable
(defaults to `false`), so it is opt-in at runtime.

Source: `twin/state_model/validation.py`.

## 8.6 Agent base class and XMPP communication

All agents inherit from `DigitalTwinAgent` (`twin/agent_control/basic.py`), an
abstract base class extending the SPADE `Agent`. It standardizes message
creation, templating, and reception across all agent types. Agent-to-agent
communication runs over XMPP (SPADE / slixmpp), with version-safe metadata
access to handle SPADE 4.0.x vs 4.1.x differences.

Source: `twin/agent_control/basic.py` class docstring and `_compat_get_metadata`.

## 8.7 Time handling with NumPy and Pandas

Timestamps in the simulation and event queues use `np.datetime64` (nanosecond
precision). Conversion to Python `datetime` is handled by
`np_datetime64_to_datetime` (`ofact/env/helper.py`), which uses Pandas for the
conversion and rounds microseconds.

The `PlannedEventsQueue` (`env/planned_event_queue.py`) stores event timestamps
as a NumPy `datetime64[ns]` array for efficient time-ordered insertion and
lookup.

Sources: `ofact/env/helper.py`, `env/planned_event_queue.py`.

## 8.8 Project root resolution

`find_project_root()` (`ofact/settings.py`) walks up from the module location
until it finds the `ofact` directory. This avoids hard-coded paths and works
even if the repository folder is renamed.

Source: `ofact/settings.py`.

## 8.9 Logging

OFacT uses the Python standard `logging` module. The simulation entry point
(`twin/agent_control/simulate.py`) configures root logging with
`logging.basicConfig` (DEBUG level, stdout stream). Individual modules create
named loggers (e.g. `event_discrete_simulation`, `basic-agents`,
`agent_simulation`).

Source: `twin/agent_control/simulate.py`, `env/simulation/event_discrete.py`,
`twin/agent_control/basic.py`.

## 8.10 Event-based waiting in the control

A blocked Process waits for the event that can unblock it: a resource is freed, a
Process finishes, an active moving resource leaves a stationary resource. In the v2
simulation execution a gate names this event as its `watch_key`; the releasing side
wakes the waiting Processes. A time-based retry (`retry_at`) is used only when the
condition changes by the passage of time alone, e.g. the end of a working-time pause
or of a route reservation (ADR 0062). Polling without such a reason only drives the
simulation clock on and hides deadlocks from the deadlock check.

Source: `env/simulation/v2/claim.py`, `env/simulation/v2/engine.py`; decided by the
user 2026-12-15 (E-033).
