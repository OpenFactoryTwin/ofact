<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# 0044. The Factotum is an assistant that explains, acts and recommends — through tools

- Status: accepted
- Date: 2026-11-23
- Paths changed by ADR 0046 (2026-11-26): `copilot/llm_client.py` → `ofact/cross_cutting/llm/client.py`,
  `copilot/assistant/{llm,loop,registry,knowledge}.py` → `ofact/cross_cutting/llm/{model,loop,registry,knowledge}.py`,
  `copilot/assistant/tools/` → `ofact/planning_services/assistant/`, `copilot/` → `env/data_integration/integration_assistant/`.
- Affects (planned):
    - `ofact/env/data_integration/copilot/llm_client.py` — tool calls (structured
      function calls) next to plain completion
    - `ofact/env/data_integration/copilot/assistant/` (new package) — agent loop, tool
      registry, knowledge source, the three capabilities
    - `ofact/planning_services/scenario_analytics/` — fact tools built on the general
      functions of ADR 0039
    - `ofact/planning_services/scenario_generation/adaption_proposals.py` — self-describing
      adaption kinds (ADR 0043)
    - `ofact_ui/modules/factotum/` — chat with page context, proposal and recommendation
      cards
- Related:
    - ADR 0039 — general Scenario Analytics functions (KPIs, schedule, utilization)
    - ADR 0043 — StateModel adaptions as typed proposals (first kind `new_resource`)
    - Copilot concept `ofact/env/data_integration/copilot/README.md` (propose → refine →
      confirm → apply; deterministic first; read / write isolation)
    - Epic E-023 (T-0195: first Factotum adaption), task T-0211

## Context

The user wants the Factotum to help in three ways (2026-11-23):

1. **Explain** — what the software can do, what a term means, how a page works: an
   alternative to reading the docs.
2. **Act** — change the model on request, e.g. add a Resource (built for one kind in
   E-023 T-0195).
3. **Recommend** — in Scenario Analytics, which measures make sense for a scenario. The
   LLM shall derive them from KPIs, utilization, the schedule (Gantt chart) and what the
   software can change — **no use-case specific rules** such as "add a Resource if the
   delivery reliability is low in project t_shirt".

As-is:

| Part | Today | Gap for the three capabilities |
|------|-------|-------------------------------|
| `CopilotAgent` | deterministic first, LLM fallback, interpreter registry — for data sources (classification, column mapping) | scoped to the pipeline |
| Proposal / ApplyTarget | propose → confirm → apply; since ADR 0043 also StateModel adaptions | fits **Act** |
| LLM client (`FhGenieClient.complete`) | messages in, text out; JSON by prompt | no tool calls, no multi-step loop |
| Factotum chat | keyword replies, source classification bridge, adaption request (T-0195) | knows only the current StateModel; no docs, no scenario results |
| Read-only "explain" | concept for pipeline steps (copilot README C.) | no knowledge source for the software |

## Decision

1. **One assistant, three capabilities, one loop.** The Factotum sends the user's message
   with the **page context** (page, selected project, current StateModel and Agent Model,
   visible scenario columns) to an assistant. A bounded **agent loop** lets the LLM call
   **tools** (structured function calls) until it can answer; limits on steps, tokens and
   time; every tool call and its result are logged for the answer's trace.
2. **Read / write isolation.** Explain and Recommend use **read-only tools** only. Writing
   happens only through **Act**, and only as a **proposal** that the user confirms
   (ADR 0043 lifecycle). A recommendation that names a measure is such a proposal.
3. **Explain — knowledge source with references.** The knowledge base is the repository
   docs: the glossary (`12-glossary.md`, the only vocabulary), the arc42 chapters, ADRs,
   `ofact_ui/README.md` and module READMEs, the demo storyline. They are split into
   sections and indexed (keyword first; embeddings optional later). A tool
   `search_docs(query)` returns sections with their path; answers cite them. No answer
   about the software without a cited source or the hint that none was found.
4. **Act — self-describing adaption kinds.** Each kind of ADR 0043 states its parameters
   and meaning (a schema derived from the dataclass plus a docstring). The tools
   `list_adaption_kinds()` and `propose_adaption(kind, parameters)` let the LLM choose a
   kind and fill it; `validate` runs before the proposal is shown. Deterministic
   interpretation (T-0195) stays the first path.
5. **Recommend — generic fact tools, no rules.** The LLM gets facts, definitions and the
   action space, and reasons on them:
   - **fact tools** (read-only, any project, built on ADR 0039): `kpis(column)` (delivery
     reliability, finished / late Orders, lead times), `utilization(column)` per Resource,
     `waiting_times(column)` before each Resource (bottleneck indicator from the
     schedule), `order_mix(column)` (Features, due dates), `compare(column_a, column_b)`;
   - **definitions** of the KPIs and glossary terms as context, so the numbers are read
     correctly;
   - **action space** = the adaption kinds (point 4) — the LLM only recommends what the
     software can do;
   - optional **verification tool** `simulate_variant(proposal)` — creates a variant and
     runs a v2 Simulation, so a recommendation can be backed by numbers ("second DTG
     printer: delivery reliability 0.80 → 1.00"). It writes only to a scratch variant and
     runs only after the user's go.
6. **Deterministic tests.** The LLM boundary is a protocol; tests use stubs that return
   fixed tool calls. No network in tests. Fact tools are tested like the ADR 0039
   functions.
7. **Configuration and fallback.** Without a configured LLM the Factotum keeps its
   deterministic replies (T-0195) and offers `search_docs` results directly; no capability
   breaks the app.

## Consequences

- New package `copilot/assistant/` and a tool-call capable LLM client; the existing
  `CopilotAgent` (pipeline) stays as it is.
- Scenario Analytics exposes its results per column to the assistant (read-only).
- Every new adaption kind or fact tool extends the assistant without code in the loop
  (registry, open/closed).
- Answers become traceable (cited docs, listed tool calls); recommendations stay
  proposals until confirmed.
- Costs and latency of LLM calls are bounded by the loop limits; long verifications
  (simulation) run in the background with the progress of T-0208.

## Alternatives considered

- **Rule base per use case** (e.g. "low reliability → add Resource"): explicit, but not
  general, grows with every project and contradicts the user's requirement. Rejected.
- **Free-text answers without tools** (whole context in one prompt): simple, but the
  numbers are not grounded, the context gets large and nothing is verifiable. Rejected.
- **Fine-tuning a model on OFacT**: expensive, stale with every change of the code and
  docs. Rejected.
- **Separate assistants per capability**: duplicated context handling and UI. Rejected in
  favour of one loop with capability-specific tools.

## Proposed epic order

1. Tool-call LLM client + bounded agent loop + stubs (no capability yet).
2. **Explain**: docs index, `search_docs`, answers with references, page context.
3. **Recommend (read-only)**: fact tools on ADR 0039, definitions, recommendations as
   proposals.
4. **Act**: self-describing adaption kinds, `list_adaption_kinds` / `propose_adaption`.
5. **Verification**: `simulate_variant` with progress and comparison.
