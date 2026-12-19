---
status: as-is
verified: 2026-12-16
---

<!-- This file was developed with AI assistance. -->

# 9. Architecture decisions

This chapter lists the significant architecture decisions. There are two ADR
collections: a new one at `docs/architecture/adr/` and a legacy one at
`docs/dev/ArchitectureDecisionRecords/`.

## 9.1 ADR process

New decisions go to `docs/architecture/adr/` using the template
`0000-template.md`. The template format is: Context, Decision, Consequences,
Alternatives considered. A new dependency, pattern, module, or changed public
API requires an ADR first (see root `AGENTS.md` read-order).

The legacy collection at `docs/dev/ArchitectureDecisionRecords/` uses the
MADR style and predates the new collection. It is kept for historical context.

## 9.2 New ADR collection

Table 1 lists the ADRs of the new collection.

| ADR | Title | Status | Notes |
|-----|-------|--------|-------|
| 0001 | Record architecture decisions | accepted | File missing (empty file removed); see chapter 11, R-19. |
| 0002 | Enforce module boundaries with import-linter | accepted | File missing (empty file removed); import-linter not yet configured, see chapter 11, R-3 and R-19. |
| [0003](adr/0003-operator-view-plugin-interface.md) | Introduce a plugin interface for operator_view modules | accepted | Epic E-002; gates the operator_view restructure (T-0008–T-0014). |
| [0004](adr/0004-react-3d-animation-architecture.md) | React 3D rendering library and animation architecture for factory_visualization | accepted | Epic E-003; picks react-three-fiber + drei and Dash-driven frames (Option A). |
| [0005](adr/0005-operator-view-extract-webui-package.md) | Extract non-legacy operator_view code into a parent-repo webui/ package | accepted | Moves active combined-app code out of the submodule; keeps legacy packages in `operator_view/`. |
| [0006](adr/0006-shared-control-state-submodule-pattern.md) | Shared control/state submodule pattern | accepted | Per-pipeline control/state with shared base; gates T-0032–T-0034. |
| [0007](adr/0007-scenario-analytics-split-boundary.md) | Scenario analytics split boundary | accepted | Splits `scenario_analytics` → `scenario_management` + `analytics`; `Ctx`/`CallbackFactory`/`helpers` → `modules/shared/`; gates T-0030 + T-0031. |
| [0008](adr/0008-order-pool-agent-v2.md) | Order pool agent v2 architecture | accepted | Restructures OPA from v1 cyclic behaviour to v2 FSM behaviours; strategies split by statelessness; gates T-0038 + T-0039. |
| [0009](adr/0009-value-similarity-grouping.md) | Value similarity grouping for text-heavy event-log columns | accepted | Config-driven value grouping via stdlib `difflib`; opt-in per `DataEntryMapping` column; gates T-0042 + T-0043. Superseded in part by ADR 0014: pipeline wiring happens via the `GROUP_VALUES_EMBEDDING` `special_handling` token, not the `value_grouping` field. |
| [0010](adr/0010-opa-config-system.md) | OPA release-config system | accepted | Epic E-008; frozen `ReleaseConfig` + 6 sections (rev 2 via ADR 0011: `SequencingConfig`→`PriorityConfig`, +`InitConfig`) + `CriterionConfig` registry + optional YAML adapter; gates T-0047 + T-0050 + T-0051 + T-0048 + T-0049 + T-0052. |
| [0011](adr/0011-opa-release-fsm.md) | OPA event-driven release FSM + on-demand Order-Agent creation | accepted | Epic E-008; supersedes ADR 0008 in part; 10-state release FSM in `states/release.py`, two behaviours (`OrderPoolInitBehaviour` + `OrderPoolReleaseFSMBehaviour`), polling shim removed, `OrderAgentFactory` creates Order Agents on release; gates T-0054 + T-0055 + T-0056 + T-0057 + T-0052. |
| [0012](adr/0012-v2-simulation-starter.md) | v2 SimulationStarter — launches the ReleaseConfig-configured, restructured OPA | accepted | Epic E-008; v2 `SimulationStarter` base + project subclass mirroring v1 lifecycle with v2 agent classes; OPA constructed explicitly with `ReleaseConfig` + `SpadeOrderAgentFactory`, order types omitted from `mapping_class_agents` (R7); `behaviours/testing/` package fixes the `ResourceAgent` import; end-to-end demonstrated via a fake-platform integration test; gates T-0052. |
| [0013](adr/0013-v2-module-layout-refactor.md) | v2 module-layout refactor — config/ + agent_context/ promoted to first-class layers | accepted | Epic E-008; pure refactor: `utils/release_config.py` → `config/`, `utils/agent_context/` → `agent_control_v2/agent_context/` (first-class packages); 27 import paths updated; `release_strategies.py` stays in `utils/`; `agent_context/__init__.py` re-exports submodules (submodule-only, preserves test-time `WorkOrder`/`NegotiationProgress` injection); gates T-0059. |
| [0014](adr/0014-embedding-value-grouping.md) | Embedding-based value grouping in EventLogPreprocessing | proposed | Optional `[embeddings]` extra, lazy local sentence-transformers; `GROUP_VALUES_EMBEDDING` token (bare or parameterized) per `DataEntryMapping`; granularity via per-column `similarity_threshold`, `min_share`/`other_label` bucket and `custom_overrides`; `frequency_report()` + `sweep_thresholds()` + `sweep_thresholds_groups()` review artifacts, rendered read-only in the model_generation webui Table View (T-0066); E-007 value-grouping follow-up. D8–D10 (2026-10-13): `linkage` leader default with `single` opt-in; Pre/Core/Post strategy structure with `fold_similarity_threshold` and `embed_normalized`; taxonomy core; LLM core review-path-only, pipeline consumes a frozen mapping artifact. |
| [0015](adr/0015-fv-react-bundle-serving.md) | Serve the fv React bundle from the Dash server (production first) | accepted | Epic E-003; `register_callbacks(app)` registers `/fv/react/` Flask routes over `react/dist` (`send_from_directory`), iframe loads `/fv/react/index.html`, Vite `base: "./"`, dev server opt-in via `FV_REACT_DEV=1`, 404 hint if `dist/` is missing. |
| [0016](adr/0016-remove-operator-view-physical-model-from-webui.md) | Remove operator_view/physical_model references from webui | accepted | Epic E-003 post-epic cleanup; Replay registry → `modules/shared/replay_instance.py`, `extract_resources` → `modules/factory_visualization/bridge.py` (canonical fully-qualified import root — singleton invariant); SA standalone (8051) gets the shared React modal + `register_fv`; dead legacy `physical_model.register` and all `operator_view/` `sys.path` entries removed; freezes `operator_view/physical_model/` as rollback target (deletion is a separate follow-up). |
| [0017](adr/0017-rename-webui-views-to-pages.md) | Rename webui/views/ to webui/pages/ | accepted | Pure rename, zero behaviour change: the composition layer takes the dash-app-structure template's "pages" name; `../../ofact_ui` imports, the FV page test file and the webui docs follow; supersedes only ADR 0005's `views/` layer name — the layering itself stands. |
| [0026](adr/0026-frontend-twin-workflow.md) | Run the twin workflow in the frontend on agent_control_v2 | accepted | Epic E-018; current StateModel shared across the existing pages (`shared-state-model-ref` + server-side registry); saving the Static and/or Dynamic State Model is a user decision; default v2 scenario YAML with one ResourceAgent per Entity Type; UI runs `ScenarioSimulation` (serialised) with integrated or generated Orders; add resource = duplicate an existing resource into selected Processes, saved as variant; no separate workflow page. |
| [0027](adr/0027-v2-pool-choice-main-part-location.md) | v2 pool choice prefers the resource that holds the main part | accepted | Epic E-018 (T-0144); amends ADR 0023 rule 2: main part location first, then earliest window (`alap`: latest), then fewer supply needs and resource order. |
| [0028](adr/0028-polars-for-scenario-analytics.md) | Declare polars as dependency of the scenario analytics | accepted | Epic E-018 (T-0140); `polars==1.44.2` in extra `ofact_ui-analytics`; without it the project KPI functions fail to load and Scenario Analytics shows 0 finished Orders. |
| [0029](adr/0029-v2-wait-for-capacity-instead-of-failing.md) | v2 Orders wait for capacity; refusals say when to retry | accepted | Epic E-018 (T-0148); capacity refusals (no_slot / no_supply / carrier_bound) do not use the retry budget; `Refusal.retry_after_tick`; OrderAgent sleeps until then; optimal binding estimate (longest path of remaining VAPs) sent with the carrier request and updated after each finished process execution. |
| [0030](adr/0030-v2-order-sequence-from-the-work-order.md) | v2 OrderAgent takes the process sequence from the StateModel WorkOrder | accepted | Epic E-018 (T-0149); WorkOrder per customer Order decides the possible VAPs (predecessors only, alternatives per tuple); `complete_value_added_process` with the actual ProcessExecutions; OrderProgress keeps only the execution state. |
| [0032](adr/0032-v2-process-locations-from-the-transition-model.md) | v2 origin and destination of a process follow its TransitionModel and the route | accepted | Epic E-018 (T-0151); ranked candidates per single process (request, executing resource, main entity location / carrier, only possible location); OA sends the known main entity location as origin; Block 1 refuses `no_location`; route follows the actual VAP destination. |
| [0033](adr/0033-pipeline-main-resource-column.md) | The pipeline takes the main resource of an execution from a mapped column | accepted | `EventLogStandardAttributes.MAIN_RESOURCE`; mapped column decides, alphabetical rule as fallback; origin / destination / main resource columns are no participating resources (filter on attribute strings). |
| [0034](adr/0034-v2-carrier-binding-along-the-vap-chain.md) | v2 carrier bound to an Order that needs it throughout its VAP chain | accepted | Amends ADR 0022: OA requests `keep_on_carrier` when a VAP ends on a moving resource and every following VAP needs its Entity Type until the chain leaves it; OA follows the offered `carrier_id`; a single process starting on the bound carrier and ending elsewhere ends the binding. |
| [0035](adr/0035-decouple-agent-model-from-scenario.md) | Decouple the agent model from the scenario and store scenarios in `models/scenarios/` | accepted | Epic E-018 (T-0145); a version-2 scenario references two base models (`state_model` + new `agent_model`, resolved like `state_model`); the agent model lives in `models/agents/<name>_agents_v2.yaml` (`order_pool` + `resource_agents`); inline `agents:` stays valid (version-1 monolith fallback); variants become thin files; gates T-0145–T-0148. Amended 2026-11-19: an `agent_model` reference may also name a version-1 monolith — `read_agent_model` reads its inline `agents:` section. |
| [0036](adr/0036-v2-resource-failures-as-availability.md) | Resource failures pause running ProcessExecutions in the v2 simulation | accepted | Epic E-019 (T-0150); failures only for Resources with a `ResourceFailureController`, MTTF counted in operating time; `ResourceFailureClock` samples per resource in an isolated, seeded random state (common random numbers); a failure pauses the running ProcessExecution on all participating resources, end computed once at the start; `AlwaysAvailable` stays; agents are not informed and observe a `ResourceFailure` entry in the AvailabilityPlan; switch `engine.failures`. |
| [0037](adr/0037-v2-vap-selection-by-planned-utilization.md) | The OrderAgent may request the least utilized possible VAP first (v2) | accepted | Epic E-019 (T-0158), amends ADR 0030; `order_agent.vap_selection_rule` (`id` default / `least_utilized`) and `utilization_horizon` (default 1 h); Planned Utilization = union of not finished plan-PEs (StateModel) and `ResourceFailure` entries in the horizon; VAP value = minimum over capable resources; ties by VAP id; computed once per tick. |
| [0038](adr/0038-scenario-analytics-use-case-templates.md) | Scenario Analytics is built from Use Case Templates | accepted | Epic E-021; building blocks in `dashboard_config.yaml` + `config/catalog.py`, project config v2 (`use_cases`, `scenario_creation` areas) in `config/use_case_config.py`, global templates in `use_case_templates/`; scenario columns are template-placed (`sa-s1` … `sa-s15`). |
| [0039](adr/0039-agent-model-adaption-module.md) | The agent model adaption is an own module embedded in Model Generation and Scenario Analytics | accepted | New ADR 0003 plugin `ofact_ui/modules/agent_model_adaption/` on the `scenario_configurator` editor core; mounts keep their ids (Control tab `mg-ctl-sc-*`, SA `agent-control` panel `<sa-sN>-ctl-sc-*`); base models stay unmutated (Option A, ADR 0035 unchanged); moving default behaviour into the base Agent Model (Option B) is deferred. |
| [0042](adr/0042-ocel-export-of-a-state-model.md) | A StateModel is exported as Object-Centric Event Log (OCEL) from Scenario Analytics | accepted | Epic E-023 (T-0198); `ofact/twin/repository_services/serialization/event_log.py`; button "Export OCEL" below the Process Visualization writes `<project>/data/ocel/<column>_<mode>_<timestamp>/`; ACTUAL, else PLAN (T-0178). |
| [0043](adr/0043-state-model-adaption-proposals.md) | StateModel adaptions are typed proposals — one mechanism for frontend and Factotum | accepted | Epic E-023 (T-0193–T-0195); kinds with `validate` / `apply` via `StateModelAdaption` / `agent_model_update`; propose → refine → confirm → apply; first kind `new_resource` (binding as main and further resource), next `new_product`; `StateModelApplyTarget` applies these instead of the missing `change_handler.apply_change`. |
| [0044](adr/0044-factotum-assistant-explain-act-recommend.md) | The Factotum is an assistant that explains, acts and recommends — through tools | accepted | Task T-0211; one bounded agent loop with tool calls; Explain via docs index with references, Act via self-describing adaption kinds (ADR 0043), Recommend via generic read-only fact tools on ADR 0039 (no use-case rules), optional verification by Simulation; read/write isolation, stubs in tests. |
| [0048](adr/0048-agent-parameter-areas.md) | The agent panel is structured into parameter areas, layers, an Agent Template and Agent Variants | proposed | Task T-0269; 15 areas along the agents' decision sequence, layers procedure / sizing / run limits / fixed (25 / 19 / 4 / 9), five gate conditions, Agent Template = UI name of `profile` (presets derived from `PROFILES`, a switch writes only the 11 differing fields), Agent Variant dropdown with `Default` only. |
| [0050](adr/0050-run-uses-column-model.md) | A Scenario Analytics run simulates the column's edited State Model | proposed | Task T-0270; the column model (duplications, failure models, process-model edits) and the failures switch reach the run without saving; runs simulate a copy, never the registered object; scenario/dropdown mismatch only warns; each column lists its model changes. |
| [0051](adr/0051-event-release-trigger-default.md) | The OPA release trigger defaults to event mode | proposed | Task T-0277; `TriggerConfig.mode` default `"periodic"` → `"event"`; periodic with interval 1 woke the OPA every tick (t_shirt 24 Orders: 14.5 s → 3.2 s). |
| [0052](adr/0052-scenario-slot-header.md) | One header per slot selects, opens, duplicates and deletes scenarios | accepted | Epic E-029; slot bar header with grouped dropdown (open columns, ● unsaved; saved scenarios / models), Duplicate, Delete; replaces the slot cards and the Creation card's Scenario row; unsaved guard on leaving a column. |
| [0056](adr/0056-part-labels-stable-on-export.md) | Give equal parts one label again on the static export | accepted | Task T-0305; only the import suffix ` <identification>` is stripped, equal parts become one row with `amount`, equally named parts with other parameters get `_2`, `_3`; a second export equals the first. |
| [0058](adr/0058-review-of-further-model-kinds.md) | Transition Models, Resource Models and Resource Failure Models enter the automatic decisions review | accepted | Epic E-031; one artifact and opt-in pause point per model kind (ADR 0045 / 0048 mechanics), overrides replace the proposal per `Process` / `Resource`, `Resource Group`s as Entity Type names, failure model review waits for a real derivation, Quality / Transformation Model out of scope. |
| [0059](adr/0059-readable-pipeline-data-errors.md) | Readable pipeline errors for data and spec mismatches | accepted | `PipelineDataError` with what / where / what to do; Standardization reports mapped columns missing in the source (warning); hard check where the pipeline cannot continue (first: Process Execution without Process); every further data / spec bug adds a check plus test. |
| [0060](adr/0060-split-event-log-standard-attributes.md) | Split the event log standard attributes by domain object | accepted | `EventLogStandardAttributes` → `EventLogProcessExecutionAttributes` (incl. times) + `EventLogEntityAttributes` + `EventLogGeneralAttributes` (`INDIVIDUAL_ATTRIBUTE`); names and `.string` values unchanged; one registry `EVENT_LOG_ATTRIBUTE_CLASSES` replaces six hand-written iterations. |
| [0061](adr/0061-rename-execution-class-to-process-execution.md) | Rename the event log class EXECUTION to PROCESS_EXECUTION | accepted | No alias; `.string` `"ProcessExecution'"` unchanged; all stored specs in `projects/` (8 YAML, 2 Excel) migrated; `TimeExpression.EXECUTION` untouched. |
| [0062](adr/0062-route-planning-in-simulation-execution-v2.md) | Plan routes of active moving resources in the v2 simulation execution as an optional gate | accepted | Optional `RouteGate` last in claim order (default off): route searched and reserved at the start, its arrival sets the duration; no route → `ROUTE_BLOCKED`, time-based retry; a transport that cannot have a route at all (no exit / entry, no connection, shortest route longer than the horizon) runs without route and warns; no pause on a route (a failure due on it happens at the arrival, operating time counts); built on the `path_planning` core, not on `Scheduler` / `RoutingService`. |
| [0063](adr/0063-station-queues-in-route-planning.md) | Capacity, waiting areas and holds of stationary resources in route planning | accepted | Only with route planning: `station_capacity` (default 1) counted active moving resources (non-transport Process at the resource) inside a stationary resource; others hold a slot of a waiting area derived from geometry (`queue_depth`, default 2), full → `ROUTE_BLOCKED` at the origin; `EnterGate` reserves the move slot → entry in the claim; bounded evasive moves; the engine decides who enters. |
| [0064](adr/0064-one-fulfilment-path-for-orders-and-part-supply.md) | One fulfilment path for Orders and part supply in the Order Agent | accepted | `EntityRequestCFP` carries items (entity type, amount, optional binding to a part or Order), destination and due tick; release = set of one Order with destination, supply = one request per VAP; one fulfilment path (in stock, produce, bring, resolve, execute, complete) as a service with a strategy per kind; all or nothing; no behaviour change. |

<p class="ofact-caption">Table 1: The new ADR collection.</p>

Sources: `docs/architecture/adr/` directory, `AGENTS.md` Commands section.

## 9.3 Legacy ADR collection

The legacy ADRs are MADR-style, written in German, and date from the MVP era
(2021). They are in `docs/dev/ArchitectureDecisionRecords/ADRs/`. Table 2 lists them.

| ADR | Title | Status | Date | Deciders |
|-----|-------|--------|------|----------|

<p class="ofact-caption">Table 2: Legacy ADRs.</p>

## 9.4 Key decisions evident from the codebase

The following decisions are visible in the code but not yet formally recorded
as ADRs. They are listed here for traceability; each should eventually become a
formal ADR. Table 3 lists them.

| Decision | Evidence | Source |
|----------|----------|--------|
| State Model and Agent Control are peer components | Separate sub-packages, no imports of agent_control in state_model | `twin/state_model/`, `twin/agent_control/` |
| State Model is pure domain — no I/O | No persistence, serialization, or framework imports in state_model modules | `ofact/AGENTS.md` invariant |
| Control logic in agents, not in State Model | Agents read/control State Model via Change Handler | `twin/agent_control/`, `twin/change_handler/` |
| XMPP/SPADE for agent communication | `spade`, `slixmpp`, `pyjabber` deps; `DigitalTwinAgent` base class | `pyproject.toml`, `twin/agent_control/basic.py` |
| Change Handler as mediator between Twin, Environment, Agents | Change Handler passes PEs/actions between all three | `twin/change_handler/change_handler.py` |
| Discrete-event simulation for virtual rehearsal | `EventDiscreteSimulation`, `PlannedEventsQueue` | `env/simulation/` |
| Optional dependencies via extras | `[agents]`, `[frontend]`, `[frontend-analytics]`, `[learning]`, `[tutorial]` | `pyproject.toml` |
| pydantic for validation (opt-in) | `validate_system` gated by `VALIDATE` env var | `twin/state_model/validation.py` |
| Excel / JSON / YAML for model import | Mapping files, deserialization modules | `twin/repository_services/` |

<p class="ofact-caption">Table 3: Implicit decisions not yet recorded as ADRs.</p>
