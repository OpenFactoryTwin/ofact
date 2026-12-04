<!-- This file was developed with AI assistance. -->
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## v0.2.0 — 2026-12

Changes since the public state of 2026-03-10. Design decisions are recorded as ADRs in
`docs/architecture/adr/` since 2026-09; earlier changes are summarized here without ADR.

### Added

- **Agent control version 2** (`ofact/twin/agent_control_v2`): restructured Order Pool
  Agent with configurable release (CONWIP, event-driven trigger, ADR 0008/0010/0011/0051),
  Order Agents and Resource Agents with resource pools, main part selection and carrier
  binding (ADR 0022/0023/0027/0034/0037), waiting for capacity (ADR 0029), process
  sequence from the WorkOrder (ADR 0030), origin and destination from the TransitionModel
  (ADR 0032), release estimate of a carrier binding (ADR 0045), half-open tick intervals
  (ADR 0024).
- **Simulation version 2**: in-process run with one Simulation Clock (ADR 0019), lean
  event-discrete execution of planned Process Executions (ADR 0020), resource failures
  that pause running Process Executions (ADR 0036), working times of the resources in
  planning and execution (ADR 0055), scenario end "time limit or all Orders finished,
  whichever first" (ADR 0054).
- **Scenarios** described in one YAML file that references its Base Models (Static State
  Model, Agent Model) and optionally an Availability Plan (ADR 0021/0035/0053).
- **Data integration**: value grouping of text columns, lexical and embedding based
  (ADR 0009/0014/0018), main resource from a mapped column (ADR 0033), process time model
  review, OCEL export of a State Model (ADR 0042).
- **Subtype classification** of Processes and Resources: Processes are classified as
  transport or ValueAddedProcess, Resources as StationaryResource or ActiveMovingResource
  (mobile resources, ADR 0040); the classification can be reviewed — the pipeline pauses,
  the user corrects, the result is persisted (ADR 0041); a column mapped to the generic
  `Resource` is always classified (see Changed).
- **Scenario analytics**: general functions in `ofact`, project specifics as
  configuration (ADR 0039), Use Case Templates (ADR 0038), polars for the analytics
  (ADR 0028).
- **Factotum**, the assistant of the OFacT UI: explains, acts and recommends through
  tools (ADR 0044), on every page; State Model changes are typed adaption proposals that
  the user confirms — one mechanism for the frontend and Factotum (ADR 0043); built on
  the assistant core `ofact/cross_cutting/llm` (ADR 0046).
- **Agent model adaption** in its own module `agent_model_adaption` (ADR 0039); the agent
  panel is structured into parameter areas with an Agent Template and Agent Variants
  (ADR 0048, proposed).
- **Architecture documentation** (arc42) and the ADRs in the documentation site.
- **OFacT UI** (`ofact_ui`, published with this release): Model Generation (data
  integration pipeline with reviews and step results), Scenario Analytics (Scenarios side
  by side, model changes, simulation, KPIs), Factory Visualization, Scenario Configurator
  and Factotum (ADR 0003/0005/0026/0052). A landing page leads to Model Generation
  (manually or data-driven) and Scenario Analytics; the step results show the static
  State Model (overview, resources, processes, process model results, orders, checks).
- **Process time models**: a dominant value (90 % of the times within ±5 % of the median)
  becomes a single value model, the rest counts as outliers (ADR 0057).
- **Scenario Analytics**: a resource added in a column joins the Resource Agent of its
  Entity Type for the run; a main resource without agent is named in a warning.
  The Resource Schedule hover names the Process.
- **T-shirt story** (E-030): demo data sets `initial`, `simple` and `one_month_later`
  (football jersey) with raw-export quirks, and the guideline
  `docs/projects/t_shirt_story.md`.

### Changed

- The automatic model generation is part of the data integration (ADR 0047):
  `ofact/env/auto_model_generation` moved to
  `ofact/env/data_integration/generation_and_integration/generation`.
- A column mapped to the generic `Resource` is always classified into
  StationaryResource / NonStationaryResource (ADR 0040 addendum).
- Default release trigger of the Order Pool Agent: event mode (ADR 0051).
- The Availability Plan of a Scenario is optional in the UI as well (ADR 0053).
- Resource Capacity Utilization and Resource Schedule show one title each; the help
  texts of the Process Models / Resource Models reviews are removed.

### Fixed

- A transformation that creates parts returned each created part twice (e.g. good receipt);
  now every created part is returned once.
- Part labels no longer grow on every save / load of a Static State Model: equal parts are
  written as one row with `amount` again, a label that was individual before stays
  (ADR 0056).
- Copying a Process copied its ResourceModel to `None`; a single value process time
  model ignored `negative_values_allowed`.
- The expected value of a Bernoulli distribution (and its quality model) was `None`.
- `StateModel.get_object_by_id` failed on every loaded State Model.
- Scenario analytics with current pandas: Order times, missing End Times, inventory
  quantities and the names of the variance columns of the lead time KPIs.
- The data integration failed on an Excel data source model (review keys are read
  from YAML specs only).
- Generated Processes no longer list their origins and destinations as resources: a
  transport needs only its carrier, the warehouse / station is origin or destination.
- An unset outlier handling in the pipeline spec no longer switches off the IQR
  default of the process time models.

### Removed

- `ofact/env/auto_model_generation` (see Changed).
- `ofact/twin/state_model/validation.py`: unused, and with `VALIDATE=true` it always failed.

## v0.

### Added

### Changed

### Removed

### Known Knowns

#### Security

#### Upgradeability

#### Data Sovereignty

#### Styleguide
