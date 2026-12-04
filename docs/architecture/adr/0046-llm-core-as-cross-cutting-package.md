<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0046. The LLM and assistant core is a cross-cutting package; tools live in an application layer

- Status: accepted
- Date: 2026-11-26
- Amends: ADR 0044 (package locations of the assistant)
- Affects (planned):
    - new `ofact/cross_cutting/llm/` — LLM client, LLM / tool model, tool registry, agent
      loop, documentation knowledge
    - new `ofact/planning_services/assistant/` — Factotum tool adapters (facts, adaption,
      recommend, verify)
    - `ofact/env/data_integration/copilot/` — renamed (data integration assistant), uses
      the new core
    - `ofact_ui/modules/factotum/`, `ofact_ui/modules/analytics/`,
      `ofact_ui/modules/data_driven_model_generation/` — imports
    - `docs/architecture/05-building-blocks.md`, `12-glossary.md`

## Context

`ofact/env/data_integration/copilot/` (≈ 8 600 lines) holds three different things:

1. **A domain-free LLM / assistant core** — `llm_client.py` (completion and tool calls),
   `assistant/llm.py` (LLM, Tool, ToolCall, scripted LLM), `assistant/registry.py`
   (tool registry), `assistant/loop.py` (bounded agent loop), `assistant/knowledge.py`
   (documentation search). It imports nothing from `twin`, `env` or
   `planning_services`.
2. **The Factotum tools** — `assistant/tools/` (facts, adaption, recommend, verify,
   418 lines): thin adapters (tool schema + registration) around domain functions that
   already live in their domain (`planning_services.scenario_analytics.facts`,
   `planning_services.scenario_generation.adaption_proposals`).
3. **The data integration copilot** — `core/`, `capabilities/`, `sources/`, `proposal/`,
   `agent/`: source classification, column mapping, interpreters, proposals for the data
   integration; depends on `env.data_integration.preprocessing`.

The core is used by the Factotum (ADR 0044) and by the data integration, i.e. across
building blocks, but it sits inside one of them (`env/data_integration`). The tools make
`env` import `planning_services` (`assistant/tools/adaption.py`,
`capabilities/adaption_interpreter.py`, `capabilities/apply_targets.py`), against the
direction of the building blocks.

## Decision

1. **Core → `ofact/cross_cutting/llm/`.** The domain-free core moves to a new package
   `ofact/cross_cutting/` with the sub-package `llm/` (named by function), modules
   `client.py` (LLM client, from `llm_client.py`), `model.py` (LLM, Tool, ToolCall, from
   `assistant/llm.py`), `loop.py`, `registry.py`, `knowledge.py`. Rule:
   `cross_cutting` imports nothing from `twin`, `env`, `planning_services` or
   `ofact_ui`; every building block may import it.
2. **Tool adapters → `ofact/planning_services/assistant/`.** The Factotum tools are an
   application layer above `twin` and the other planning services; they register with the
   core's registry. The domain functions they call stay in their domain. The tools are
   not placed near the StateModel: `twin` must not depend on the LLM infrastructure (the
   StateModel stays the domain-pure central source).
3. **Data integration copilot renamed.** It stays in `env/data_integration/` under a name
   that says what it is, `integration_assistant/`, and uses the core from
   `cross_cutting/llm/`. Its imports from `planning_services` are checked: applying
   adaptions to the StateModel goes through the planning services' public functions or
   moves to `planning_services/assistant/`.
4. **Hard switch, test-driven.** Each move changes all imports in one step (no
   re-exports at the old paths); behaviour stays unchanged. A safety net comes first
   (API test of everything used from outside, characterisation tests, coverage baseline);
   each move goes tests first (red at the new path) → code (green). Code that is no longer
   needed or poorly written is removed / improved afterwards in a separate step, each
   deletion agreed with the user.
5. **Terms.** `12-glossary.md` defines *Assistant* (LLM-based helper with tools, ADR 0044),
   *Factotum* (the assistant of the operator UI) and the data integration assistant before
   the packages are named.

## Consequences

- Clear dependency direction: `cross_cutting` ← everyone; `planning_services/assistant`
  → `twin`, `planning_services`, `cross_cutting`; `env` no longer imports
  `planning_services` for the assistant.
- A new top-level package in `ofact` (`cross_cutting`) — a home for further
  cross-cutting infrastructure; it must stay domain-free (checked by an import test).
- About 20 imports in `ofact_ui` and the paths in ADR 0044 change; several hundred lines
  of moves, split into sub-tasks of one concern each.
- `docs/architecture/05-building-blocks.md` gets the new blocks.

## Alternatives considered

- `ofact/llm/` as top-level package — same effect, no umbrella for further cross-cutting
  infrastructure.
- `ofact/assistant/` for core and tools — mixes domain-free core and domain adapters.
- Tools near their domain (`twin/state_model/`, `scenario_generation/`, …) — spreads the
  LLM dependency into the domain packages, `twin` would depend on the LLM core.
- Tools in `ofact_ui/modules/factotum/` — not usable without the UI.
- Re-exports at the old paths for a transition period — softer, but leaves two paths.

## Open questions

Decided with the user on 2026-11-26: tools location, package and module names,
test-driven hard switch.

- Are the read-only StateModel queries of `planning_services.scenario_analytics.facts`
  generic enough to belong to `twin` (StateModel query functions)? Independent of the LLM;
  not part of this decision.
