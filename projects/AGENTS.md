<!-- This file was developed with AI assistance. -->

# AGENTS.md — projects/

This file supplements the repository-root `AGENTS.md`. Global rules (commands, style, guardrails, DoD, read-order) live
there and apply unchanged here. Only the rules below are specific to the `projects/` package.

## Scope

`projects/` holds use-case-specific adaptations built on top of `ofact/`. Each project consumes the framework; it does
not redefine it.

| Project                                                                                    | Purpose                                                    |
|--------------------------------------------------------------------------------------------|------------------------------------------------------------|
| `tutorial/`                                                                                | Introductory notebook-based tutorial (board game factory). |
| `template/`                                                                                | Starter layout showing how to use the digital twin.        |
| `bicycle_world/`                                                                           | Industrie 4.0 use case: modular bicycle assembly.          |
| `t_shirt/`                                                                                 | T-shirt production (v2 agent control); project root = scenario folder (no `scenarios/`). |
| `data_detectives/`                                                                         | Tutorial / analytics notebooks.                            |
| `tk_uhde/`                                                                                 | Proxia event-log based state model generation.             |

Unless otherwise specified, feel free to just take a look at the t_shirt/ project. 
Don't look at all projects.

A project folder mirrors the `ofact/` package layout where it needs to adapt framework behaviour: `twin/` (often with
`agent_control/`), `env/`,
`planning_services/`, and a `settings.py`. Non-code models (e.g. Excel files)
live inside the project folder, not under `ofact/`.

## Module invariants

- Projects **depend on `ofact/`**. Import framework code from `ofact`; do not copy or fork it into a project. Project
  code specialises, it does not duplicate.
- Each project may carry its own `requirements.txt` for scenario-specific deps (the core install stays via
  `pyproject.toml` extras at the repo root).
- A project's `settings.py` points at the project root and models; it does not override framework behaviour by
  monkeypatching `ofact`.
- Naming: use only terms from `12-glossary.md` where domain terms appear.

## Testing policy

- Tests are welcome but do not block small focused changes (per root policy).
- Prefer importing and exercising the real `ofact` state model over mocking it.
- One behaviour per test. Do not mock our own domain code.

## What does NOT belong here

- Framework-wide changes: those go to `ofact/`. If a project needs new framework behaviour, propose it at the `ofact/`
  level first (see root read-order).
- New project: add a folder, keep the mirrored layout, and register it here.
