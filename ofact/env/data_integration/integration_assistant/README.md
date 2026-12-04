<!-- This file was developed with AI assistance. -->

# Data Integration Assistant — Assistance Layer of the Pipeline

The **Data Integration Assistant** (formerly *Pipeline Copilot*, renamed in ADR 0046) is
an assistance layer on top of the deterministic pipeline. Its LLM access comes from
`ofact/cross_cutting/llm/`; the Factotum's StateModel adaptions live in
`ofact/planning_services/assistant/` (ADR 0046).
LLMs are used *only* as a fallback for proposals — pipeline execution
stays **deterministic, reproducible and user-confirmed**.
The Assistant never mutates state directly: it produces confirmable **artifacts**
(mapper sheets, `building_blocks.yaml`, state-model diffs) via an `ApplyTargetRegistry`.

Control pattern for every write feature:

    propose → refine → confirm → apply

## Use cases (categorized)

Features fall into two classes:

- **Write** (produce proposals → confirm → apply)
- and **Read** (explanation only, no side effects).

### A. Config-level write — target: `mapper.xlsx` / `building_blocks.yaml`

| Use case                   | Target artifact                          | Mechanism                          |
|----------------------------|------------------------------------------|------------------------------------|
| **Source Categorization**  | `data sources` sheet                     | `Classifier`                       |
| **Column Mapping**         | `columns` sheet                          | `ColumnMappingProposal`            |
| **Preprocessing Mapping**  | `columns` sheet (processing ops)         | `ColumnMappingProposal` (extended) |
| **Pipeline Specification** | `general` sheet + `building_blocks.yaml` | new `ProposalType` + `ApplyTarget` |

**Architectural impact**

- All Config-level artifacts must be **loss-free readable** by
  `mapper_initialization.py` — schema compatibility is the contract.
- Add a `mapper_yaml` `ApplyTarget` alongside `mapper_xlsx` to unlock
  building-blocks generation.
- Extend `ColumnMappingProposal` with processing/standardization operations —
  no new control path needed.

#### B. Model-level write — target: State Model (via change handler)

| Use case                | Target artifact | Mechanism                                       |
|-------------------------|-----------------|-------------------------------------------------|
| **Model Adaption**      | StateModel diff | new `ProposalType` + `ApplyTarget(state_model)` |
| **Add/remove elements** | StateModel diff | same                                            |

**Architectural impact**

- Routes through `sm_update.py` / the **change handler** — **not** the Excel file.
  Config and Model layers stay strictly separate.
- Diffs must validate against the four state-model elements (Orders / Entities / Processes / Process Executions).
- Most invasive part — build **last**.

### C. Read-only — target: none (no side effects)

| Use case                    | Data source                    | Mechanism                        |
|-----------------------------|--------------------------------|----------------------------------|
| **Processing Explanation**  | pipeline step metadata         | UC `explain` (read-only)         |
| **Step Result Explanation** | `StepExecutor` interim results | UC `explain` + StepExecutor hook |

**Architectural impact**

- Read path is **fully isolated** from the write path — no `Proposal`, no `apply()`.
  Explanation reads `StepExecutor` interim results (`store_interim_results=True`) → context → LLM → text.
- The Assistant **never** triggers `run_all()` with side effects; it only supplies config,
  the user/executor runs the pipeline. This protects reproducibility (anti-corruption layer).

## Data flow

```text
                    ┌─── Write ───┐        ┌─── Read ───┐
IntegrationSession ─────┤ Proposal    │        │ Explainer  │
                    │  ↓ confirm  │        │  ↓         │
                    │ ApplyTarget │        │ StepExecutor (read-only)
                    └──────┬──────┘        └────────────┘
              ┌────────────┼────────────┐
       mapper_xlsx    mapper_yaml   state_model
```

## Requirements catalog

### Functional

| ID  | Requirement                                                                     | 
|-----|---------------------------------------------------------------------------------|
| F-1 | Every write feature is a Proposal subtype with a registered ApplyTarget.        | 
| F-2 | Each proposal carries confidence + origin (deterministic vs. LLM).              | 
| F-3 | Proposals are individually refinable and confirmable before apply.              | 
| F-4 | Config artifacts are loss-free readable by mapper_initialization.py.            | 
| F-5 | Model diffs validate against the four state-model elements before apply.        | 
| F-6 | Read-only use cases produce no side effects and create no proposals.            | 
| F-7 | Explanation reads StepExecutor interim results without re-running the pipeline. | 

### Non-functional

| ID   | Requirement                                                                          |
|------|--------------------------------------------------------------------------------------|
| NF-1 | Deterministic-first: LLM only as fallback; result always user-confirmed.             |
| NF-2 | apply() is idempotent — repeated application yields the same result.                 |
| NF-3 | Auditability: origin of every mapping/diff is traceable.                             |
| NF-4 | Read/Write isolation: explanation cannot trigger side effects.                       |
| NF-5 | Reproducibility: pipeline execution stays deterministic regardless of Assistant use.   |
| NF-6 | Adding a new write feature requires only a new Proposal + ApplyTarget (open/closed). |
