<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0043. StateModel adaptions are typed proposals — one mechanism for frontend and Factotum

- Status: accepted
- Date: 2026-11-22
- Affects:
    - `ofact/planning_services/scenario_generation/adaption_proposals.py` (new) — adaption
      kinds, registry, propose → refine → confirm → apply
    - `ofact/planning_services/scenario_generation/state_model_adaption.py` — the service
      every kind calls (`StateModelAdaption`)
    - `ofact/twin/agent_control_v2/config/default_scenario.py` — Agent Model follow-up
    - `ofact/env/data_integration/copilot/capabilities/apply_targets.py` —
      `StateModelApplyTarget` applies adaption proposals
    - `ofact_ui/modules/manual_model_generation/` — form of a kind (T-0194)
    - `ofact_ui/modules/factotum/` — request → proposal card → confirm (T-0195)
- Related:
    - ADR 0026 rules 4–6 — duplicate resource, Agent Model follows, variant not overwrite
    - ADR 0035 — thin scenario variants
    - ADR 0023 — ResourceAgent resource pool per Entity Type
    - Copilot concept `ofact/env/data_integration/copilot/README.md` (B. Model-level write)
    - Epic E-023, T-0193 / T-0194 / T-0195

## Context

Step 4 of the t_shirt demo (E-023) adds a new Resource to the current StateModel — from
the frontend tables and from the Factotum chat. Today:

- ADR 0026 allows only *duplicating* an existing resource
  (`StateModelAdaption.duplicate_resource`).
- The copilot has a `StateModelDiffProposal` (elements Orders / Entities / Processes /
  ProcessExecutions with a free payload) and a `StateModelApplyTarget`, which calls
  `change_handler.apply_change(...)` — a method that exists nowhere. Nothing creates such a
  proposal, and a free payload cannot be validated against the domain.

The user wants one general mechanism: a Resource now, a new product and other adaptions
later (2026-11-22).

## Decision

1. **Adaption kind = typed proposal.** Each kind is a dataclass subclass of
   `StateModelAdaptionProposal` with a registry key (`kind`), its parameters as typed fields,
   and three methods:
   - `validate(state_model) -> list[str]` — findings in domain terms (glossary), empty if
     applicable; no side effect;
   - `apply(adaption: StateModelAdaption) -> None` — the only write, through the
     `StateModelAdaption` service;
   - `agent_model_update(config: ScenarioConfig) -> ScenarioConfig` — the Agent Model
     follow-up (identity if the kind does not touch agents).

   A registry maps `kind` → class. Adding a kind means one new class and, if needed, one
   new `StateModelAdaption` method; nothing else changes (open/closed).
2. **One lifecycle for both entry points:** propose → refine → confirm → apply.
   - *propose*: the frontend form fills the parameters directly; the Factotum lets the LLM
     map the user's text to a `kind` and its parameters (LLM fills, never applies);
   - *refine*: the parameters are shown and editable; `validate` runs on every change;
   - *confirm*: an explicit user action; without it nothing changes;
   - *apply*: on the current StateModel (ADR 0026 rule 7); saving happens as a scenario
     variant (ADR 0026 rule 6, ADR 0035), the baseline stays untouched.

   Apply is idempotent: a proposal that is already applied (same kind, same target name,
   same parameters) is a no-op; a name clash with different parameters is a finding.
3. **Copilot path.** `StateModelApplyTarget` (key `state_model`) applies
   `StateModelAdaptionProposal`s via `StateModelAdaption` instead of the missing
   change-handler call. `StateModelDiffProposal` stays unchanged and unsupported for apply
   until a change-handler API for free diffs exists (not part of this decision).
4. **First kind: `new_resource`.** Parameters:
   - `name` (static model name, unique), `entity_type` (an existing Entity Type — the
     Resource Groups list Entity Types, so a new Entity Type would be another kind);
   - optional `template` (existing resource whose attributes are copied; ADR 0026 rule 4
     "duplicate" becomes this kind with a template);
   - attributes of the resource class (e.g. `position`, `length`, `width`, availability
     plan); without template the class defaults apply;
   - `processes` (static names) the resource is bound into. Default: every Process whose
     Resource Groups contain the Entity Type — as main resource **and** as further resource
     (user, 2026-11-22); binding adds the resource to the Transition Models of these
     Processes where its Entity Type is an origin / destination.

   `agent_model_update` adds the resource to the ResourceAgent pool of its Entity Type
   (ADR 0023); if no ResourceAgent holds that Entity Type (e.g. a storage), the Agent Model
   stays unchanged.
5. **Factotum.** The chat gets the current StateModel reference as context. A request
   for an unsupported kind gets an explicit "not supported yet" answer and no proposal.
   The proposal card shows kind, parameters and `validate` findings; confirm is a button.
6. **Next kind (not decided here): `new_product`.** It would add a product class (Entity
   Type), Feature Clusters and Features with selection weights, and the value-added
   Processes with their Resource Models; the Agent Model would stay unchanged (Orders come
   from the order pool). It gets its own ADR amendment when it is built.

## Addendum (2026-12-01, T-0279): kind `alternative_resource`

- Parameters: `process`, `resource` (a main resource of the Process), `alternative`
  (static model names). The user picks resources; the Resource Model binds Entity Types,
  so every resource of the alternative's Entity Type becomes eligible (a warning names
  them).
- `apply` copies the Resource Group whose main resource has the Entity Type of
  `resource`, swaps that Entity Type for the alternative's, labels the group
  `_<group>_<alternative>_rg`, and adds the alternative to the Transition Model wherever
  `resource` is an origin / destination. Process time, transformation and quality stay the
  Process's.
- `validate` refuses: unknown Process or resources, `resource` not a main resource, same
  Entity Type, alternative already a main resource, a transformation or quality model
  that names the replaced Entity Type. `agent_findings(config)` refuses an alternative no
  ResourceAgent holds; `agent_model_update` is the identity.
- The label marks the added group: `alternative_resources` lists it after copies and
  saving, `remove_alternative_resource` takes back only such groups — groups of the base
  model are never removed (moving a Process completely is out of scope).
- Frontend: operation "Add / Remove alternative resource" in the Process Model card of a
  Scenario Analytics column; it edits the column model (ADR 0050), so it is listed with the
  column's changes, travels with a duplicated column and is saved with the variant.

## Consequences

- Frontend tables (T-0194) and Factotum (T-0195) produce the same proposal objects and the
  same result; tests compare both paths.
- The default binding into Processes where the Entity Type is a further resource includes
  transports; the v2 simulation must handle Transition Models with several origins /
  destinations (E-023 F5, T-0201).
- `StateModelDiffProposal` remains in the copilot without an apply path.
- `duplicate_resource` stays as implementation of `new_resource` with a template; ADR 0026
  rule 4 is superseded in its UI meaning, not in its code.

## Alternatives considered

- **Free diffs through the change handler** (`StateModelDiffProposal`): generic, but no
  domain validation, and the change-handler API does not exist. Rejected for now.
- **LLM writes the StateModel Excel**: no validation before import, no confirm step,
  Excel layout coupling. Rejected.
- **One proposal class with a free `kind` string and dict parameters**: fewer classes, but
  no typed parameters and no per-kind validation. Rejected.
