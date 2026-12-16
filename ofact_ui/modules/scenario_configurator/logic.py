# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the form logic of the scenario configurator (T-0115).

Pure functions between the v2 scenario YAML (ADR 0021) and the form values:
sections are flattened to dotted field paths, field texts are parsed as YAML
scalars, the agents section maps to table rows. Fields with a fixed value
list render as dropdowns (:data:`FIELD_OPTIONS`, values from the domain
enums). Validation and serialisation go through ``ScenarioConfig`` only;
there is no second set of rules here.

Example:
    data = default_scenario()
    fields = section_fields(data, "release")  # [("release.trigger.interval", "1.0"), ...]
    field_options("release.trigger.mode")     # [FieldOption("periodic"), ...]
    errors = validate(data)  # [] when valid
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from ofact.env.simulation.v2.policy import FailurePolicy, StartMode, WorkingTimeStart
from ofact.twin.agent_control_v2.config.agent_config import (
    AllocationMode,
    Anchor,
    Commitment,
    KitPolicy,
    OAMode,
    PlanDepth,
    ResponseMode,
    TimePreference,
    VapSelectionRule,
)
from ofact.twin.agent_control_v2.config.default_scenario import (
    DEFAULT_RELEASE_CRITERION,
    derive_scenario_config,
)
from ofact.twin.agent_control_v2.config.release_config import (
    CombinationMode,
    CriterionType,
    WipMeasure,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    PROFILES,
    ScenarioConfig,
    ScenarioConfigError,
    TimeProviderKind,
    TransportKind,
    write_agent_model,
)

# sections with one form each (ADR 0021 order); "agents" has its own table
FORM_SECTIONS = (
    "scenario",
    "runtime",
    "profile",
    "system",
    "release",
    "order_agent",
    "resource_agent",
    "engine",
)
AGENT_COLUMNS = ("name", "resources", "processes", "config")

# The three agent roles of the agents area as overview cards (user,
# 2026-11-19 — content and illustrations from ``ofact_ui/agents``):
# role, description, goals and their overlay positions on the
# illustration (x/y in 0..1, y counted from the bottom), the role colour
# and the form section whose box carries the card in stacked mode
# (``section``; the tab mode shows all cards on the agents tab).
# ``image`` is the file name of the illustration in ``ofact_ui/assets``
# (the single served assets folder, URL-served as ``/assets/<name>``).
AGENT_OVERVIEW = [
    {
        "name": "Order Pool",
        "section": "release",
        "image": "order_pool.svg",
        "description": (
            "Collects incoming orders and decides when they are released "
            "to the shop floor."
        ),
        "goals": [
            ("Meet due dates", 0.22, 0.88),
            ("Low work in progress", 0.78, 0.88),
            ("Balanced workload", 0.50, 0.12),
        ],
        "color": "#2f5585",
    },
    {
        "name": "Order Agent",
        "section": "order_agent",
        "image": "order_agent.svg",
        "description": (
            "Represents a single order and negotiates its way through "
            "the production system."
        ),
        "goals": [
            ("Produce as fast as possible", 0.50, 0.93),
            ("On-time delivery", 0.75, 0.06),
            ("Low cost", 0.25, 0.06),
        ],
        "color": "#3a7d44",
    },
    {
        "name": "Resource Agent",
        "section": "resource_agent",
        "image": "resource_agent.svg",
        "description": (
            "Represents a machine or worker and decides which order to process next."
        ),
        "goals": [
            ("High utilization", 0.22, 0.93),
            ("Few setups", 0.25, 0.06),
            ("High availability", 0.75, 0.06),
        ],
        "color": "#8a4f14",
    },
]

# User-facing labels of the form sections (dotted YAML key → label): the
# tab label in tab mode, the box title in stacked mode.
SECTION_LABELS = {
    "scenario": "Scenario",
    "runtime": "Runtime",
    "profile": "Profile",
    "system": "System",
    "release": "Release Agent",
    "order_agent": "Order Agent",
    "resource_agent": "Resource Agent",
    "engine": "Simulation Execution",
    "agents": "Agents",
}


@dataclass(frozen=True)
class FieldOption:
    """One selectable value of a form field (a dropdown entry).

    Attributes:
        value: The YAML value of the option (as written into the scenario).
        locked: True for values that exist in the concepts documentation
            only and are not implemented yet — rendered disabled.
    """

    value: str
    locked: bool = False


def _enum_options(enum_cls) -> tuple[FieldOption, ...]:
    """The members of a domain enum as field options."""
    return tuple(FieldOption(member.value) for member in enum_cls)


def _value_options(*values: str) -> tuple[FieldOption, ...]:
    """Free string values (no enum in the domain) as field options."""
    return tuple(FieldOption(value) for value in values)


# Implemented decision-strategy kind — the Strategy enum knows preference
# and ml too, but agent_flow.md §5 keeps both locked ("Preferences",
# planned, ofact/scheduling/) until they are built; the behaviours raise
# NotImplementedError for every kind except rule.
STRATEGY_OPTIONS = (
    FieldOption("rule"),
    FieldOption("preference", locked=True),
    FieldOption("ml", locked=True),
)

# Release triggers (order_pool_agent.md Block 1): periodic and event are
# implemented; "parameter change" is a documented concept without a YAML
# value — shown locked.
TRIGGER_MODE_OPTIONS = (
    FieldOption("periodic"),
    FieldOption("event"),
    FieldOption("parameter_change", locked=True),
)


# Selectable values per dotted field path (dropdowns in the form). The
# values come from the enums and registries of the domain config classes
# (agent_config, release_config, scenario_config, the execution policy) —
# there is no second set of rules here either. Fields without an entry
# stay free-text inputs (numbers, durations, inline YAML). Options with
# ``locked=True`` are documented concepts that are not implemented yet;
# they render disabled and never validate.
FIELD_OPTIONS: dict[str, tuple[FieldOption, ...]] = {
    "runtime.time_provider": _enum_options(TimeProviderKind),
    "runtime.transport": _enum_options(TransportKind),
    "profile": _value_options(*sorted(PROFILES)),
    "system.oa_mode": _enum_options(OAMode),
    "release.trigger.mode": TRIGGER_MODE_OPTIONS,
    "release.criterion.type": _enum_options(CriterionType),
    "release.criterion.mode": _enum_options(CombinationMode),
    "release.criterion.wip_measure": _enum_options(WipMeasure),
    "release.priority.strategy": _value_options("urgency", "due_date", "fifo"),
    "order_agent.negotiation.response_mode": _enum_options(ResponseMode),
    "order_agent.negotiation.commitment": _enum_options(Commitment),
    "order_agent.negotiation.time_preference": _enum_options(TimePreference),
    "order_agent.request_timing.anchor": _enum_options(Anchor),
    "order_agent.plan_depth": _enum_options(PlanDepth),
    "order_agent.kit_policy": _enum_options(KitPolicy),
    "order_agent.vap_selection_rule": _enum_options(VapSelectionRule),
    "order_agent.feasibility_strategy": STRATEGY_OPTIONS,
    "order_agent.offer_evaluation_strategy": STRATEGY_OPTIONS,
    "order_agent.vap_selection_strategy": STRATEGY_OPTIONS,
    "order_agent.source_selection_strategy": STRATEGY_OPTIONS,
    "resource_agent.negotiation.response_mode": _enum_options(ResponseMode),
    "resource_agent.negotiation.commitment": _enum_options(Commitment),
    "resource_agent.negotiation.time_preference": _enum_options(TimePreference),
    # main_resource / main_part stay free text: the domain requires them
    # to be pre-planned always (ResourceAgentConfig.__post_init__)
    "resource_agent.allocation_mode.further_resources": _enum_options(AllocationMode),
    "resource_agent.allocation_mode.order_specific_parts": _enum_options(
        AllocationMode
    ),
    "resource_agent.allocation_mode.standard_parts": _enum_options(AllocationMode),
    "resource_agent.resource_model_strategy": STRATEGY_OPTIONS,
    "resource_agent.branch_ranking_strategy": STRATEGY_OPTIONS,
    "resource_agent.supply_rating_strategy": STRATEGY_OPTIONS,
    "engine.start_mode": _enum_options(StartMode),
    "engine.failure_policy": _enum_options(FailurePolicy),
    "engine.working_time_start": _enum_options(WorkingTimeStart),
    "engine.route_planning.enabled": _value_options("false", "true"),
}


def field_options(path: str, value: Optional[str] = None) -> Optional[list]:
    """The dropdown options of a dotted field path, or ``None`` for free text.

    A current value outside the known options (a YAML the domain does not
    know yet) is kept selectable at the top, so loading never loses data.

    Args:
        path: Dotted field path (e.g. ``"release.trigger.mode"``).
        value: The field's current text, when already known.

    Returns:
        The selectable :class:`FieldOption` entries, or ``None`` when the
        field has no fixed value list (free-text input).
    """
    options = FIELD_OPTIONS.get(path)
    if options is None:
        return None
    if (
        value
        and value not in ("null", "None")
        and all(option.value != value for option in options)
    ):
        return [FieldOption(value), *options]
    return list(options)


def field_info(path: str, options: Optional[list] = None) -> Optional[str]:
    """The rollover text of a field: help text plus the locked-values note.

    Args:
        path: Dotted field path.
        options: The field's options when already computed; ``None``
            derives them (free-text fields have none).

    Returns:
        The info-box text, or ``None`` when the field has neither help
        text nor locked options.
    """
    if options is None:
        options = field_options(path)
    text = field_help(path)
    locked = [option.value for option in (options or []) if option.locked]
    if locked:
        note = (
            f"Locked entries ({', '.join(locked)}) are documented "
            "concepts and not implemented yet."
        )
        text = f"{text} {note}".strip()
    return text


# Plain-language help texts per dotted field path (rollover tooltips in the
# form). Wording follows the docstrings of the config dataclasses in
# ofact/twin/agent_control_v2/config and ofact/env/simulation/v2/policy —
# there is no second set of rules here either.
FIELD_HELP = {
    "scenario.name": "Name of the scenario; saving writes "
    "models/agents/<name>_v2.yaml next to the static model.",
    "scenario.state_model": "Static StateModel file, relative to "
    "this YAML (e.g. ../state/generated_model.xlsx).",
    "scenario.start": "Simulation start, ISO datetime (e.g. 2025-07-04T07:00:00).",
    "scenario.end.time_limit": "Stops the run after this duration "
    "(e.g. 10h). Set exactly one of time_limit / all_orders_finished.",
    "scenario.end.all_orders_finished": "true = run until every order is "
    "finished. Set exactly one of time_limit / all_orders_finished.",
    "scenario.tick": "Simulation clock resolution, e.g. 30s or 1min; must be positive.",
    "runtime.time_provider": "Time master of the run: in_process or rest.",
    "runtime.transport": "Message transport of the run: in_process or xmpp.",
    "profile": "Preset for the agent configs: fast "
    "(firm commitments, rule decisions) or market "
    "(proposals, estimates, ML decisions, competing OAs).",
    "system.oa_mode": "How OrderAgents are created: per_order = one "
    "OrderAgent per order; pool = N agents, each "
    "holding several orders, competing via the DF.",
    "system.oa_pool_size": "Number of OrderAgents in pool mode; "
    "ignored in per_order mode (must be >= 1).",
    "release.trigger.interval": "Polling interval of the periodic release "
    "trigger, in ticks; ignored in 'event' mode.",
    "release.trigger.mode": "Release trigger: periodic = review every "
    "interval; event = wake on completion reports, "
    "new orders and next planned start (no polling).",
    "release.criterion.type": "Release gate: e.g. immediate, "
    "planned_start_date, conwip or composite. "
    "The remaining criterion fields follow this type.",
    "release.criterion.target_con_wip": "ConWIP gate: releases an order "
    "only while the current WIP is below this number.",
    "release.criterion.wip_measure": "How the ConWIP gate counts WIP, "
    "e.g. released orders still in progress.",
    "release.criterion.mode": "How a composite release gate combines "
    "stock and due-date sub-criteria: one side only (DUE_DATE_ONLY / "
    "STOCK_ONLY), both (AND_STRICT) or one side bypassing the other "
    "(ADR 0010 Decision 2a); shown when criterion.type is COMPOSITE.",
    "release.criterion.criteria": "Sub-criteria of the composite gate as "
    "an inline YAML list, e.g. [{type: CONWIP, target_con_wip: 4}, "
    "{type: PLANNED_START_DATE}].",
    "release.criterion.max_overload": "Extra orders the composite gate "
    "may release beyond the stock gate in the priority-override modes.",
    "release.criterion.urgency.threshold": "Urgency cutoff of the "
    "composite gate: an order counts as urgent when Order.urgent is set "
    "and >= this number (default 1).",
    "release.priority.strategy": "Order prioritisation while waiting for "
    "release, e.g. urgency, due_date or fifo.",
    "release.priority.descending": "Sort direction of the priority "
    "strategy; ignored by strategies that do not "
    "sort (fifo).",
    "release.execution.max_simultaneously_released": "Caps how many orders "
    "the order pool agent releases per cycle; 1 = the "
    "classic one-release-per-cycle.",
    "release.execution.max_await_ticks": "Ticks the release FSM waits for "
    "the OrderAgent's answer before deferring the order.",
    "release.termination.max_simulation_time": "Elapsed simulation time "
    "after which the OPA stops releasing orders entirely; "
    "empty = no limit.",
    "release.termination.max_released_orders": "Total count of released "
    "orders after which the OPA stops; empty = no limit.",
    "release.init.seed_orders": "true = seed the order pool with the "
    "currently known orders at start.",
    "release.init.reconstruct_wip": "true = reconstruct the WIP count "
    "from the state model at start.",
    "order_agent.negotiation.response_mode": "Commitment policy of each "
    "request: proposal = offer + award (2 rounds), "
    "confirmation = accept/refuse (1 round), "
    "none = binding without answer.",
    "order_agent.negotiation.commitment": "Strength of the promises: "
    "fix = firm reservation, estimate = probabilistic.",
    "order_agent.negotiation.time_preference": "Preferred position inside "
    "the requested time window: asap, alap or none.",
    "order_agent.negotiation.reply_deadline": "How long the agent waits "
    "for an answer to a request, e.g. 5min.",
    "order_agent.request_timing.depth_n": "How many VAPs are requested "
    "ahead of time; empty = all (full plan).",
    "order_agent.request_timing.anchor": "Trigger event for the next "
    "request: commit, start or end_minus_lead_time.",
    "order_agent.request_timing.lead_time": "Fixed lead time for anchor "
    "end_minus_lead_time; empty = dynamic.",
    "order_agent.parallelism": "Requests the OrderAgent may have in "
    "flight simultaneously (>= 1).",
    "order_agent.retry_budget": "Refused-request retries before the agent "
    "gives up (>= 0).",
    "order_agent.retry_shift": "Waiting time before a refused VAP is "
    "re-requested, e.g. 1min.",
    "order_agent.plan_depth": "How far the Work Order Resolution plans: "
    "processes_only = stepwise control, "
    "adopt_plan or full_network_plan = "
    "plan-then-push.",
    "order_agent.max_recursion_depth": "Recursion limit when walking the "
    "product structure down to the leaves (>= 0).",
    "order_agent.kit_policy": "Handling of a part request list: "
    "all_or_nothing or partial.",
    "order_agent.feasibility_strategy": "Kind of decision strategy at the "
    "feasibility decision point: rule, preference or ml.",
    "order_agent.offer_evaluation_strategy": "Kind of decision strategy at "
    "the offer-evaluation decision point.",
    "order_agent.vap_selection_strategy": "Kind of decision strategy when "
    "selecting a concrete ValueAddingProcess.",
    "order_agent.source_selection_strategy": "Kind of decision strategy "
    "when selecting the source of a part.",
    "resource_agent.negotiation.response_mode": "Commitment policy of each "
    "request: proposal = offer + award (2 rounds), "
    "confirmation = accept/refuse (1 round), "
    "none = binding without answer.",
    "resource_agent.negotiation.commitment": "Strength of the promises: "
    "fix = firm reservation, estimate = probabilistic.",
    "resource_agent.negotiation.time_preference": "Preferred position "
    "inside the requested time window: asap, alap or none.",
    "resource_agent.negotiation.reply_deadline": "How long the agent waits "
    "for an answer to a request, e.g. 5min.",
    "resource_agent.proposals_per_request": "Offers the ResourceAgent "
    "collects per request before ranking (>= 1).",
    "resource_agent.supported_commitments": "Commitment strengths this "
    "agent accepts, e.g. [fix, estimate].",
    "resource_agent.reservation_hold_time": "How long a winning reservation "
    "is held before it may be reassigned, e.g. 5min.",
    "resource_agent.max_branches_per_request": "Alternative allocation "
    "branches the agent explores per request (>= 1).",
    "resource_agent.allocation_mode.main_resource": "Who fixes the "
    "concrete main-resource instance: pre-planned "
    "(agent fixes it) or dispatched (execution at "
    "start). Always pre-planned for the main resource.",
    "resource_agent.allocation_mode.further_resources": "Allocation mode "
    "of the further resources, as inline YAML, e.g. "
    "{further_resources: dispatched}.",
    "resource_agent.allocation_mode.main_part": "Allocation mode of the "
    "main part; always pre-planned.",
    "resource_agent.allocation_mode.order_specific_parts": "Allocation "
    "mode of the order-specific parts, e.g. "
    "pre-planned or dispatched.",
    "resource_agent.allocation_mode.standard_parts": "Allocation mode of "
    "the standard parts, e.g. pre-planned or dispatched.",
    "resource_agent.shift_window_on_late_supply": "true = a late supply "
    "shifts the whole time window instead of failing.",
    "resource_agent.try_alternative_on_no_supplier": "true = try an "
    "alternative branch when no supplier commits.",
    "resource_agent.recommit_on_deviation": "true = re-request a "
    "commitment when the execution deviates from the plan.",
    "resource_agent.resource_model_strategy": "Kind of decision strategy "
    "for the resource model, e.g. rule or ml.",
    "resource_agent.branch_ranking_strategy": "Kind of decision strategy "
    "when ranking alternative allocation branches.",
    "resource_agent.supply_rating_strategy": "Kind of decision strategy "
    "when rating the supply options of a part.",
    "engine.start_mode": "When an execution may start: pull_forward = "
    "after predecessor completion (also earlier than the "
    "planned start); as_planned = never earlier.",
    "engine.max_pull_forward": "Limit for starting earlier than planned, "
    "e.g. 10min; empty = no limit.",
    "engine.max_delay": "Allowed start delay when a plan brings no "
    "tolerance; empty = no limit (the execution "
    "waits for every delay).",
    "engine.failure_policy": "What a failed plan-execution does to the "
    "planned order: advance = successors move up, "
    "hold = position stays until replaced.",
    "engine.failure_policy_overrides": "Failure policy per resource as "
    "inline YAML, e.g. {Drilling Machine: hold}.",
    "engine.working_time_start": "Start shortly before the end of a working "
    "time: majority = start if the larger part lies in the working time, "
    "fits = only if it ends in time, any = always.",
    "engine.max_overtime": "How long a started process may run past the end "
    "of a working time before it pauses until the next one, e.g. 5min; "
    "empty = no limit.",
    "engine.route_retry": "How long a transport waits before it searches a "
    "route again when none is free, e.g. 5s.",
    "engine.route_planning.enabled": "true = active moving resources drive "
    "planned routes and wait for each other; costs runtime.",
    "engine.route_planning.horizon": "Longest route in seconds, waiting included.",
    "engine.route_planning.station_capacity": "How many active moving resources "
    "fit into a station at the same time; the others wait in front of it.",
    "engine.route_planning.queue_depth": "How many rows of waiting places lie "
    "in front of a station entry.",
    "scenario.agent_model": "Reference to the agent model file (ADR 0035), "
    "relative to this YAML exactly like state_model "
    "(e.g. ../agents/<name>_agents_v2.yaml); empty keeps a version-1 "
    "monolith (inline agents section).",
    "order_agent.vap_selection_rule": "Order in which the OrderAgent "
    "requests its possible VAPs (ADR 0037): id = VAP id order (default); "
    "least_utilized = lowest planned utilization first.",
    "order_agent.utilization_horizon": "Look-ahead of the least_utilized "
    "VAP selection (ADR 0037), e.g. 1h; must be positive.",
}

# Help texts of the agents tab (order pool agent + ResourceAgent table).
# Wording follows the spec dataclasses of scenario_config (OrderPoolSpec,
# ResourceAgentSpec) — same rule as FIELD_HELP.
AGENTS_HELP = {
    "order_pool": "The OrderPoolAgent of the scenario — exactly one; it "
    "owns the order release (the release section).",
    "add_agent": "Appends one ResourceAgent row to the table.",
    "columns": "name: agent name · resources: comma-separated static "
    "model names · processes: optional filter of the VAPs the agent "
    "negotiates · config: per-agent overrides as inline YAML, e.g. "
    "{proposals_per_request: 2}.",
}


def field_help(path: str) -> Optional[str]:
    """The rollover help text of a dotted field path, or ``None``."""
    return FIELD_HELP.get(path)


def section_label(section: str) -> str:
    """User-facing tab label of a form section (falls back to the key)."""
    return SECTION_LABELS.get(section, section)


def default_scenario() -> dict:
    """A minimal valid scenario with all defaults filled in."""
    return normalize(
        {
            "version": 1,
            "scenario": {
                "name": "new_scenario",
                "state_model": "state_model.xlsx",
                "start": "2025-07-04T07:00:00",
                "end": {"time_limit": "10h"},
            },
            "release": {"criterion": dict(DEFAULT_RELEASE_CRITERION)},
        }
    )


def normalize(data: dict) -> dict:
    """All defaults filled in (via ``ScenarioConfig``); invalid data is returned unchanged."""
    try:
        return ScenarioConfig.from_dict(data).to_dict()
    except (ScenarioConfigError, ValueError, TypeError):
        return data


def load_yaml(text: str) -> dict:
    """Parse YAML text into scenario data.

    Raises:
        ScenarioConfigError: invalid YAML or not a mapping.
    """
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ScenarioConfigError(f"invalid YAML: {error}") from None
    if not isinstance(data, dict):
        raise ScenarioConfigError("scenario: expected a mapping at the top level")
    return data


def dump_yaml(data: dict) -> str:
    """YAML text of the scenario data (section order kept)."""
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def validate(data: dict) -> list[str]:
    """``ScenarioConfig`` errors of the data, each starting with its YAML path."""
    try:
        ScenarioConfig.from_dict(data)
    except (ScenarioConfigError, ValueError, TypeError) as error:
        return [str(error)]
    return []


def format_value(value: Any) -> str:
    """Text of a field value (strings as they are, everything else as inline YAML)."""
    if isinstance(value, str):
        return value
    text = yaml.safe_dump(value, default_flow_style=True, width=10**6).strip()
    return text.removesuffix("...").strip()


def parse_value(text: Optional[str]) -> Any:
    """Field text back to a value (YAML scalar rules; empty = null)."""
    if text is None or not str(text).strip():
        return None
    try:
        return yaml.safe_load(str(text))
    except yaml.YAMLError:
        return str(text)


def switch_criterion_type(data: dict, new_type: str) -> dict:
    """Copy of scenario data with ``release.criterion.type`` switched.

    The criterion fields follow the type (a type switch in the form
    re-seeds them): IMMEDIATE / PLANNED_START_DATE carry no fields,
    CONWIP keeps (or seeds, like :func:`default_scenario`) the
    ``target_con_wip``, and COMPOSITE keeps the previous criterion as
    its first sub-criterion (composite mode ``AND_STRICT``). The result
    is normalized, so remaining defaults fill in and stale keys drop.

    Args:
        data: Scenario data (loaded or with form fields applied).
        new_type: The selected ``CriterionType`` value.

    Returns:
        The normalized scenario data with the new criterion; *data*
        unchanged when the type is not a known criterion.
    """
    release = dict(data.get("release") or {})
    criterion = dict(release.get("criterion") or {})
    previous = {key: value for key, value in criterion.items() if key != "type"}
    if new_type in ("IMMEDIATE", "PLANNED_START_DATE"):
        new_criterion: dict = {"type": new_type}
    elif new_type == "CONWIP":
        new_criterion = {
            "type": "CONWIP",
            "target_con_wip": previous.get("target_con_wip", 4),
        }
        if "wip_measure" in previous:
            new_criterion["wip_measure"] = previous["wip_measure"]
    elif new_type == "COMPOSITE":
        if "criteria" in previous:
            sub_criteria = previous["criteria"]
        else:
            old_type = criterion.get("type", "CONWIP")
            sub_criteria = [
                {"type": old_type, **previous} if previous else {"type": old_type}
            ]
        new_criterion = {
            "type": "COMPOSITE",
            "mode": "AND_STRICT",
            "criteria": sub_criteria,
        }
    else:
        return data
    release["criterion"] = new_criterion
    result = dict(data)
    result["release"] = release
    return normalize(result)


def section_fields(data: dict, section: str) -> list[tuple[str, str]]:
    """Dotted field paths and texts of one section; non-empty mappings are opened."""
    value = data.get(section)
    if not isinstance(value, dict) or not value:
        return [(section, format_value(value))]
    return list(_flatten(value, section))


def _flatten(value: dict, prefix: str):
    for key, item in value.items():
        path = f"{prefix}.{key}"
        if isinstance(item, dict) and item:
            yield from _flatten(item, path)
        else:
            yield path, format_value(item)


def apply_fields(data: dict, fields: dict[str, Optional[str]]) -> dict:
    """A copy of the data with the form fields (dotted path -> text) written in."""
    result = yaml.safe_load(dump_yaml(data)) or {}
    for path, text in fields.items():
        keys = path.split(".")
        target = result
        for key in keys[:-1]:
            if not isinstance(target.get(key), dict):
                target[key] = {}
            target = target[key]
        target[keys[-1]] = parse_value(text)
    return result


def agent_rows(data: dict) -> list[dict]:
    """Table rows of the ResourceAgents (lists as comma-separated text)."""
    agents = (data.get("agents") or {}).get("resource_agents") or []
    return [
        {
            "name": agent.get("name", ""),
            "resources": ", ".join(agent.get("resources") or []),
            "processes": ", ".join(agent.get("processes") or []),
            "config": format_value(agent["config"]) if agent.get("config") else "",
        }
        for agent in agents
    ]


def apply_agents(data: dict, order_pool_name: Optional[str], rows: list[dict]) -> dict:
    """A copy of the data with the agents section built from the table rows."""
    result = dict(data)
    resource_agents = []
    for row in rows:
        entry = {"name": (row.get("name") or "").strip()}
        entry["resources"] = _split(row.get("resources"))
        if _split(row.get("processes")):
            entry["processes"] = _split(row.get("processes"))
        if (row.get("config") or "").strip():
            entry["config"] = parse_value(row["config"])
        resource_agents.append(entry)
    result["agents"] = {
        "order_pool": {"name": (order_pool_name or "").strip() or "order_pool_agent"},
        "resource_agents": resource_agents,
    }
    return result


def _split(text: Optional[str]) -> list[str]:
    return [part.strip() for part in (text or "").split(",") if part.strip()]


# ── Agent model (base model, ADR 0035) ─────────────────────────────────────────


def write_agent_model_pl(target: Path, agents: dict) -> Path:
    """Write an agents mapping as agent model file (validated).

    Args:
        target: Target YAML file (e.g. ``models/agents/x_agents_v2.yaml``).
        agents: The ``agents`` mapping (``order_pool`` + ``resource_agents``).

    Returns:
        The written path.

    Raises:
        ScenarioConfigError: the mapping is not a valid agent model.
    """
    errors = validate_agent_model(agents)
    if errors:
        raise ScenarioConfigError(errors[0])
    write_agent_model(_agents_of(agents), target)
    return target


def validate_agent_model(agents: Any) -> list[str]:
    """Errors of an agents mapping, each starting with its YAML path."""
    if not isinstance(agents, dict):
        return ["agents: expected a mapping"]
    try:
        _agents_of(agents)
    except (ScenarioConfigError, ValueError, TypeError) as error:
        return [str(error)]
    return []


def _agents_of(agents: dict):
    """Build the agents through the ``ScenarioConfig`` validation.

    The section builders of ``scenario_config`` (names, duplicates,
    per-agent overrides) run inside ``from_dict``; a minimal scenario
    frame carries the mapping through unchanged.
    """
    probe = ScenarioConfig.from_dict(
        {
            "scenario": {
                "name": "probe",
                "state_model": "probe.xlsx",
                "start": "2025-01-01T00:00:00",
            },
            "release": {"criterion": {"type": "IMMEDIATE"}},
            "agents": agents,
        }
    )
    return probe.agents


def default_agent_model_of(state_model: Any) -> dict:
    """The default agent model mapping of a StateModel (ADR 0026 rule 2).

    Args:
        state_model: The current StateModel.

    Returns:
        ``{"order_pool": {...}, "resource_agents": [...]}`` — one
        ResourceAgent per Entity Type pool (ADR 0023).
    """
    from ofact.twin.agent_control_v2.config.default_scenario import (
        resource_agent_pools,
    )

    return {
        "order_pool": {"name": "order_pool_agent"},
        "resource_agents": resource_agent_pools(state_model),
    }


def save_agent_model_of_current(agents: dict) -> Path:
    """Save an agent model next to the current Static State Model.

    Args:
        agents: The agents mapping (``order_pool`` + ``resource_agents``).

    Returns:
        The written ``models/agents/<name>_agents_v2.yaml``.

    Raises:
        ScenarioConfigError: invalid mapping, or no saved Static State Model
            of the current model.
    """
    from ofact_ui.modules.shared import current_state_model

    info = current_state_model.describe(current_state_model.get_current_ref())
    static_file = static_state_model_file(info.source_path if info else None)
    if static_file is None:
        raise ScenarioConfigError(
            "the current StateModel has no saved Static State Model "
            "(models/state/<name>.xlsx); save it first"
        )
    name = static_file.stem
    target = static_file.parent.parent / "agents" / f"{name}_agents_v2.yaml"
    return write_agent_model_pl(target, agents)


def static_state_model_file(source_path: Optional[Path]) -> Optional[Path]:
    """The saved Static State Model the scenario YAML can reference.

    Args:
        source_path: File the current StateModel was loaded from or saved to.

    Returns:
        ``source_path`` if it is a ``models/state/*.xlsx`` file, else ``None``.
    """
    if source_path is None:
        return None
    path = Path(source_path)
    if path.suffix != ".xlsx" or path.parent.name != "state":
        return None
    if path.parent.parent.name != "models":
        return None
    return path


def derive_from_state_model(
    state_model: Any, name: str, source_path: Optional[Path]
) -> tuple[dict, list[str]]:
    """Default scenario data for a StateModel (ADR 0026 rule 2) and its warnings.

    Args:
        state_model: The current StateModel.
        name: Scenario name.
        source_path: File of the current StateModel, if saved.

    Returns:
        ``(data, warnings)``; data references ``../state/<file>`` next to
        ``models/agents``; warnings come from ``ScenarioConfig.resolve`` and name
        a missing Static State Model.
    """
    static_file = static_state_model_file(source_path)
    file_name = static_file.name if static_file else f"{name}.xlsx"
    config = derive_scenario_config(state_model, name, f"../state/{file_name}")
    warnings = list(config.resolve(state_model).warnings)
    if static_file is None:
        warnings.insert(
            0,
            f"Save the Static State Model as {file_name} before saving or "
            "simulating this scenario.",
        )
    return config.to_dict(), warnings


def save_scenario(data: dict, source_path: Optional[Path]) -> Path:
    """Write the scenario YAML to ``models/scenarios/`` (ADR 0035 §1).

    The scenario references the two base models: ``state_model`` (as
    today) and — when the data carries an inline ``agents`` section — an
    agent model file written next to the Static State Model
    (``models/agents/<name>_agents_v2.yaml``) and referenced from the
    scenario.

    Args:
        data: Scenario data (form values).
        source_path: File of the current StateModel.

    Returns:
        The written ``models/scenarios/<name>.yaml``.

    Raises:
        ScenarioConfigError: invalid data, no inline agents to write out,
            or no saved Static State Model.
    """
    errors = validate(data)
    if errors:
        raise ScenarioConfigError(errors[0])
    static_file = static_state_model_file(source_path)
    if static_file is None:
        raise ScenarioConfigError(
            "the current StateModel has no saved Static State Model "
            "(models/state/<name>.xlsx); save it first"
        )
    models_dir = static_file.parent.parent
    name = (data.get("scenario") or {}).get("name") or static_file.stem
    data = dict(data)
    scenario_section = dict(data.get("scenario") or {})
    if "agents" in data:
        # ADR 0035 split form: the agent model becomes its own base model
        # file next to the static model; the scenario only references it.
        agents_target = models_dir / "agents" / f"{name}_agents_v2.yaml"
        write_agent_model_pl(agents_target, data["agents"])
        scenario_section["agent_model"] = f"../agents/{agents_target.name}"
        data.pop("agents")
    if "agents" not in data and "agent_model" not in scenario_section:
        raise ScenarioConfigError(
            "no agent model: load, derive or add ResourceAgents first"
        )
    scenario_section.setdefault("state_model", f"../state/{static_file.name}")
    data["scenario"] = scenario_section
    target = models_dir / "scenarios" / f"{name}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dump_yaml(data), encoding="utf-8")
    return target


# ── Parameter areas of the agent panel (T-0269, ADR 0048) ────────────────────

# Layers of a parameter: what kind of setting it is (procedure chooses the
# mechanism, sizing tunes it, run limits start or stop the release, fixed
# fields have one possible value today)
PARAMETER_LAYERS = (
    ("procedure", "Procedure"),
    ("sizing", "Sizing"),
    ("run_limits", "Run limits"),
    ("fixed", "Fixed"),
)


@dataclass(frozen=True)
class ParameterArea:
    """One area of the agent panel: a step of an agent's decision sequence.

    Attributes:
        number: Position in the schema (1 to 15).
        title: Name of the area.
        agent: Agent column: ``release_agent``, ``order_agent`` or
            ``resource_agent``.
        parameters: ``(dotted field path, layer)`` in display order.
    """

    number: int
    title: str
    agent: str
    parameters: tuple[tuple[str, str], ...]


_P, _S, _R, _F = "procedure", "sizing", "run_limits", "fixed"

PARAMETER_AREAS = (
    ParameterArea(
        1,
        "Trigger",
        "release_agent",
        (
            ("release.trigger.mode", _P),
            ("release.trigger.interval", _S),
        ),
    ),
    ParameterArea(
        2,
        "Release Criterion",
        "release_agent",
        (
            ("release.criterion.type", _P),
            ("release.criterion.wip_measure", _P),
            ("release.criterion.mode", _P),
            ("release.criterion.criteria", _P),
            ("release.criterion.target_con_wip", _S),
            ("release.criterion.max_overload", _S),
            ("release.criterion.urgency", _S),
        ),
    ),
    ParameterArea(
        3,
        "Priority",
        "release_agent",
        (
            ("release.priority.strategy", _P),
            ("release.priority.descending", _P),
        ),
    ),
    ParameterArea(
        4,
        "Release Execution",
        "release_agent",
        (
            ("release.execution.max_simultaneously_released", _S),
            ("release.execution.max_await_ticks", _S),
        ),
    ),
    ParameterArea(
        5,
        "Start & Stop",
        "release_agent",
        (
            ("release.init.seed_orders", _R),
            ("release.init.reconstruct_wip", _R),
            ("release.termination.max_simulation_time", _R),
            ("release.termination.max_released_orders", _R),
        ),
    ),
    ParameterArea(
        6,
        "Order Agent Creation",
        "release_agent",
        (
            ("system.oa_mode", _P),
            ("system.oa_pool_size", _S),
        ),
    ),
    ParameterArea(
        7,
        "Planning Scope",
        "order_agent",
        (
            ("order_agent.plan_depth", _P),
            ("order_agent.kit_policy", _P),
            ("order_agent.max_recursion_depth", _S),
        ),
    ),
    ParameterArea(
        8,
        "VAP Selection",
        "order_agent",
        (
            ("order_agent.vap_selection_rule", _P),
            ("order_agent.utilization_horizon", _S),
            ("order_agent.vap_selection_strategy", _F),
            ("order_agent.feasibility_strategy", _F),
        ),
    ),
    ParameterArea(
        9,
        "Request Timing",
        "order_agent",
        (
            ("order_agent.request_timing.anchor", _P),
            ("order_agent.request_timing.lead_time", _S),
            ("order_agent.request_timing.depth_n", _S),
            ("order_agent.parallelism", _S),
        ),
    ),
    ParameterArea(
        10,
        "Negotiation (Order side)",
        "order_agent",
        (
            ("order_agent.negotiation.response_mode", _P),
            ("order_agent.negotiation.commitment", _P),
            ("order_agent.negotiation.time_preference", _P),
            ("order_agent.negotiation.reply_deadline", _S),
            ("order_agent.offer_evaluation_strategy", _F),
            ("order_agent.source_selection_strategy", _F),
        ),
    ),
    ParameterArea(
        11,
        "Retry",
        "order_agent",
        (
            ("order_agent.retry_budget", _S),
            ("order_agent.retry_shift", _S),
        ),
    ),
    ParameterArea(
        12,
        "Negotiation (Resource side)",
        "resource_agent",
        (
            ("resource_agent.negotiation.response_mode", _P),
            ("resource_agent.negotiation.commitment", _P),
            ("resource_agent.negotiation.time_preference", _P),
            ("resource_agent.supported_commitments", _P),
            ("resource_agent.negotiation.reply_deadline", _S),
            ("resource_agent.reservation_hold_time", _S),
        ),
    ),
    ParameterArea(
        13,
        "Proposal Generation",
        "resource_agent",
        (
            ("resource_agent.proposals_per_request", _S),
            ("resource_agent.max_branches_per_request", _S),
            ("resource_agent.branch_ranking_strategy", _F),
            ("resource_agent.resource_model_strategy", _F),
        ),
    ),
    ParameterArea(
        14,
        "Allocation",
        "resource_agent",
        (
            ("resource_agent.allocation_mode.further_resources", _P),
            ("resource_agent.allocation_mode.order_specific_parts", _P),
            ("resource_agent.allocation_mode.standard_parts", _P),
            ("resource_agent.allocation_mode.main_resource", _F),
            ("resource_agent.allocation_mode.main_part", _F),
            ("resource_agent.supply_rating_strategy", _F),
        ),
    ),
    ParameterArea(
        15,
        "Deviation Handling",
        "resource_agent",
        (
            ("resource_agent.shift_window_on_late_supply", _P),
            ("resource_agent.try_alternative_on_no_supplier", _P),
            ("resource_agent.recommit_on_deviation", _P),
        ),
    ),
)

# Dependent field -> (gate field, gate values, shown when the gate is one of
# them); the criterion fields follow their type through the criterion switch
FIELD_CONDITIONS: dict[str, tuple[str, frozenset, bool]] = {
    "release.trigger.interval": ("release.trigger.mode", frozenset({"periodic"}), True),
    "release.priority.descending": (
        "release.priority.strategy",
        frozenset({"fifo"}),
        False,
    ),
    "system.oa_pool_size": ("system.oa_mode", frozenset({"pool"}), True),
    "order_agent.request_timing.lead_time": (
        "order_agent.request_timing.anchor",
        frozenset({"end_minus_lead_time"}),
        True,
    ),
    "order_agent.utilization_horizon": (
        "order_agent.vap_selection_rule",
        frozenset({"least_utilized"}),
        True,
    ),
}

_AGENT_PANEL_SECTIONS = ("release", "system", "order_agent", "resource_agent")


def area_of(path: str) -> Optional[ParameterArea]:
    """Return the area a dotted field path belongs to, or ``None``.

    Args:
        path: Dotted field path (e.g. ``"order_agent.retry_budget"``).

    Returns:
        The parameter area, or ``None`` for fields outside the agent panel.
    """
    for area in PARAMETER_AREAS:
        if any(path == member for member, _ in area.parameters):
            return area
    return None


def layer_of(path: str) -> Optional[str]:
    """Return the layer key of a dotted field path, or ``None``.

    Args:
        path: Dotted field path.

    Returns:
        ``"procedure"``, ``"sizing"``, ``"run_limits"``, ``"fixed"`` or ``None``.
    """
    area = area_of(path)
    if area is None:
        return None
    return next(layer for member, layer in area.parameters if member == path)


def visible_fields(data: dict) -> set[str]:
    """Return the agent-panel fields whose gate condition holds.

    Args:
        data: Scenario data as the panel shows it.

    Returns:
        Dotted paths of the fields to show; a field without a condition is
        always shown.
    """
    texts = {
        path: text
        for section in _AGENT_PANEL_SECTIONS
        for path, text in section_fields(data, section)
    }
    visible = set()
    for path in texts:
        condition = FIELD_CONDITIONS.get(path)
        if condition is None:
            visible.add(path)
            continue
        gate, values, shown_when_in = condition
        if (texts.get(gate) in values) == shown_when_in:
            visible.add(path)
    return visible


def _template_presets() -> dict[str, dict[str, str]]:
    """Field texts each agent template sets, on the fields where templates differ.

    Derived from ``PROFILES`` of the domain config, never copied: every
    template sets every field on which at least two templates differ, so a
    switch back restores what the other template changed.
    """
    texts = {}
    for name in sorted(PROFILES):
        config = ScenarioConfig.from_dict(
            {
                "version": 1,
                "profile": name,
                "scenario": {
                    "name": "template",
                    "state_model": "state_model.xlsx",
                    "start": "2025-07-04T07:00:00",
                    "end": {"time_limit": "1h"},
                },
                "release": {"criterion": {"type": "IMMEDIATE"}},
            }
        )
        data = config.to_dict()
        texts[name] = {
            path: text
            for section in ("system", "order_agent", "resource_agent")
            for path, text in section_fields(data, section)
        }
    paths = set().union(*(set(values) for values in texts.values()))
    differing = sorted(
        path
        for path in paths
        if len({values.get(path) for values in texts.values()}) > 1
    )
    return {
        name: {path: values[path] for path in differing if path in values}
        for name, values in texts.items()
    }


# Agent template (YAML key ``profile``) -> preset field texts (ADR 0048)
TEMPLATE_PRESETS = _template_presets()


def apply_template(data: dict, name: str) -> dict:
    """Return the data with an agent template applied to its preset fields.

    Args:
        data: Scenario data as the panel shows it.
        name: Agent template (``"fast"`` or ``"market"``).

    Returns:
        A copy with ``profile`` set and the template's preset fields written;
        every other field keeps its value.

    Raises:
        ValueError: the template is unknown.
    """
    if name not in TEMPLATE_PRESETS:
        raise ValueError(f"unknown agent template {name!r}")
    result = apply_fields(data, TEMPLATE_PRESETS[name])
    result["profile"] = name
    return result
