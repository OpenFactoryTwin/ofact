<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->
# AGENTS.md — ofact/

This file supplements the repository-root `AGENTS.md`. Global rules (commands,
style, guardrails, DoD, read-order) live there and apply unchanged here.
Only the rules below are specific to the `ofact/` package.

## Scope
`ofact/` is the framework library. It provides the digital twin core and the
services around it. Three subpackages, plus top-level helpers:

| Subpackage          | Responsibility                                                              |
|---------------------|----------------------------------------------------------------------------|
| `twin/`             | Digital twin core: state model, change handler, agent control, persistence.|
| `env/`              | Bridge between physical and virtual world: data integration, work          |
|                     | instructions, simulation, interfaces.                                       |
| `planning_services/`| Model generation, scenario generation, scenario analytics (KPIs).            |
| `helpers.py`, `settings.py` | Cross-cutting utilities and path resolution. Do not put domain logic here. |

## Module invariants
<!-- Hard facts an agent cannot infer from the code alone. -->
- `twin/state_model/` is the pure domain core. It holds the `DigitalTwinObject`s
  and answers high-level requests. No persistence, no (de)serialization I/O, no
  framework imports in the state-model modules.
- Persistence and (de)serialization live in `twin/repository_services/`
  (`serialization/`, `deserialization/`, `db/`, `persistence.py`). The state model
  never writes itself; repository_services does.
- Control logic lives in `twin/agent_control/` (agents, `behaviours/`), never in
  `twin/state_model/`. State model = structure; agent control = behaviour.
- `twin/change_handler/` tracks changes on the state model; it does not decide.
- Vocabulary: use only terms from `docs/architecture/12-glossary.md`. No synonyms.
- Pipeline errors caused by event data or the pipeline spec (ADR 0059): every such bug
  fix adds a check where the error arises that raises
  `env/data_integration/errors.py::PipelineDataError` (what / where / what to do), plus
  a test on that message. Never let such a case end in an error from the domain core.
- Documentation duty (follow-up tasks): every behaviour or structure change in `ofact/`
  updates the matching component doc under `docs/twin|env|planning_services/` — with a
  mermaid diagram of the concept (high level: input → middle → output, plus what happens
  in the middle with a short prose counterpart) and strictly in glossary domain language.
  Example of the expected form (availability derivation, ADR 0045):
  `docs/env/data_integration.md`.
  Feature documentation lives in `docs/` — never in the `AGENTS.md` files; those carry
  this rule, not the content.

## Testing policy
- New and changed code in `twin/` and `env/`: tests are mandatory.
- `twin/state_model/test/` and `env/data_integration/tests/` hold the nearest
  existing fixtures; reuse them instead of inventing ad-hoc data.
- One behaviour per test. Do not mock our own domain code (`StateModel`,
  `Process`, `Entity`, ...).

## What does NOT belong here
- Project-specific models or adaptations go to `projects/`, not `ofact/`.
- Frontend / operator UI goes to `../ofact_ui` (a separate submodule).
- A new subpackage, persistence backend, or public API change: propose first,
  then an ADR in `docs/architecture/adr/`, then code (see root read-order).
