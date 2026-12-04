# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the validation logic of the Scenario Creation screen.

Pure functions that check the four sections (Base Models, Sales Area,
Resource Area, Simulation Configuration) before a simulation can be
submitted, and that build the run parameters from them. No Dash
imports here — the callbacks in ``modules/analytics`` call these
functions, and the tests exercise them directly.

Usage example:
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        validate_scenario_creation,
    )

    errors = validate_scenario_creation(
        factory_file=None, agents_file="t_shirt_v2.yaml", ...
    )  # ["Base Models: State Model is required."]
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# Unit of the time limit → seconds (subset of the YAML duration format,
# ADR 0021 section 4: h, min, s).
_UNIT_TO_SECONDS: dict[str, float] = {"h": 3600.0, "min": 60.0, "s": 1.0}

NEW_SCENARIO_OPTION = "__new__"
"""Picker entry to start a new Scenario (T-0249): the top option of the
Creation card's Scenario picker — a column without a saved starting
point. Picking it resets the column's base models and simulation
parameters to their defaults (the opposite of picking a saved Scenario)."""

# Stopping criteria of the Simulation Configuration (user, 2026-12-01)
STOP_CRITERION_TIME = "time_limit"
STOP_CRITERION_ORDERS = "order_count"
STOP_CRITERION_TIME_OR_ORDERS = "time_limit_or_order_count"
STOP_CRITERIA = (
    STOP_CRITERION_TIME,
    STOP_CRITERION_ORDERS,
    STOP_CRITERION_TIME_OR_ORDERS,
)
STOP_CRITERIA_WITH_TIME = (STOP_CRITERION_TIME, STOP_CRITERION_TIME_OR_ORDERS)
STOP_CRITERIA_WITH_ORDERS = (STOP_CRITERION_ORDERS, STOP_CRITERION_TIME_OR_ORDERS)


@dataclass(frozen=True)
class ScenarioCreationInput:
    """The user input of the Scenario Creation screen.

    Attributes:
        factory_file: Selected State Model (stem in ``models/state``).
        agents_file: Selected Agents Model (``*_v2.yaml`` name or v1 stem).
        order_source: ``"existing"``, ``"generator"`` or ``"state_model"``
            (Sales Area).
        order_notification_file: Order notifications xlsx name
            (required for ``"existing"``).
        availability_plan: Availability plan file name (Resource Area).
        order_count: Number of orders (positive integer).
        start_datetime: Simulation start (ISO datetime string).
        stop_criterion: ``"time_limit"``, ``"order_count"`` or
            ``"time_limit_or_order_count"`` (both apply).
        time_limit: Time limit value (positive number).
        time_limit_unit: ``"h"``, ``"min"`` or ``"s"``.
        reset_orders: Roll the Orders of the State Model back to a fresh
            start before the run (execution attributes and the executed
            ProcessExecutions are removed; simulation with the order
            source ``"existing"`` / ``"state_model"`` only).
        failures_enabled: Failures switch of the column (``None``: not set).
        failures_seed: Seed of the failures (``None``: not set).
    """

    factory_file: Optional[str] = None
    agents_file: Optional[str] = None
    order_source: str = "generator"
    order_notification_file: Optional[str] = None
    availability_plan: Optional[str] = None
    order_count: Optional[int] = None
    start_datetime: Optional[str] = None
    stop_criterion: str = "time_limit"
    time_limit: Optional[float] = None
    time_limit_unit: str = "h"
    reset_orders: bool = False
    failures_enabled: Optional[bool] = None
    failures_seed: Optional[int] = None


def use_case_placed(use_case: Optional[dict]) -> Optional[set]:
    """Element ids the column's Use Case Template places (validation scope).

    A field the template does not place stays in the card hidden
    (:func:`templates.element_visible`) — the user cannot fill it, so it
    must not be required (ADR 0038: the template decides, not the code).

    Args:
        use_case: The column's Use Case Template (a ``model_dump`` of the
            ``UseCaseTemplate`` config, as stored in the Use Case store);
            ``None`` keeps the all-required behaviour for columns without
            a Use Case Template.

    Returns:
        The placed element ids, or ``None`` when *use_case* is ``None``.
    """
    if use_case is None:
        return None
    from ofact_ui.modules.scenario_analytics.utils.templates import (
        placed_elements,
    )

    return placed_elements(use_case.get("scenario_creation") or {})


def validate_scenario_creation(
    inp: ScenarioCreationInput,
    placed: Optional[set] = None,
) -> list[str]:
    """Validate the Scenario Creation screen (all errors, field-named).

    Args:
        inp: The user input of all four sections.
        placed: Element ids the column's Use Case Template places
            (:func:`use_case_placed`). Only placed elements are required
            (ADR 0038): a field the template does not place is hidden and
            cannot be filled. ``None`` requires every field — the
            behaviour for columns without a Use Case Template. The Base
            Models follow the Scenario Type, not the template, and stay
            required either way.

    Returns:
        A list of validation messages, one per violated rule, each
        naming the affected field; empty when the scenario can be
        submitted.
    """

    def required(element: str) -> bool:
        return placed is None or element in placed

    errors: list[str] = []

    # ── Base Models ────────────────────────────────────────────────────────
    if not inp.factory_file:
        errors.append("Base Models: State Model is required.")
    if not inp.agents_file:
        errors.append("Base Models: Agents Model is required.")

    # ── Sales Area ─────────────────────────────────────────────────────────
    if required("order-source") and inp.order_source not in (
        "existing",
        "generator",
        "state_model",
    ):
        errors.append("Sales Area: choose exactly one order source.")
    elif (
        inp.order_source == "existing"
        and required("order-notification-file")
        and not inp.order_notification_file
    ):
        errors.append(
            "Sales Area: select an order notifications file for "
            "'order from existing data'."
        )

    # ── Resource Area ──────────────────────────────────────────────────────
    # the Availability Plan is optional: a run without plan applies no working
    # times (ADR 0053, T-0322)

    # ── Simulation Configuration ──────────────────────────────────────
    # Order Count is the release cap of the criteria with an order count —
    # required there only. Under 'Time Limit' the count stays the
    # (hidden) generator amount; the run takes its last set value.
    if (
        required("order-amount")
        and inp.stop_criterion in STOP_CRITERIA_WITH_ORDERS
        and (inp.order_count is None or int(inp.order_count) <= 0)
    ):
        errors.append(
            "Simulation Configuration: order count must be a positive integer."
        )
    if required("start-datetime") and not inp.start_datetime:
        errors.append("Simulation Configuration: a start timestamp is required.")
    elif inp.start_datetime:
        try:
            datetime.fromisoformat(str(inp.start_datetime))
        except ValueError:
            errors.append(
                "Simulation Configuration: the start timestamp is not a "
                "valid ISO datetime."
            )

    if required("stop-criterion") and inp.stop_criterion not in STOP_CRITERIA:
        errors.append(
            "Simulation Configuration: choose exactly one stopping criterion."
        )
    elif inp.stop_criterion in STOP_CRITERIA_WITH_TIME:
        if required("time-limit") and (
            inp.time_limit is None or float(inp.time_limit) <= 0
        ):
            errors.append(
                "Simulation Configuration: the time limit must be a positive "
                "number (it is the active stopping criterion)."
            )
        if required("time-limit-unit") and inp.time_limit_unit not in _UNIT_TO_SECONDS:
            errors.append(
                "Simulation Configuration: the time limit unit must be h, min or s."
            )

    return errors


_REQUIRED_FIELDS: dict[str, str] = {
    "Base Models: State Model is required.": "State Model (Base Models)",
    "Base Models: Agents Model is required.": "Agents Model (Base Models)",
}
"""Required-field validation errors -> their ``field (area)`` label."""


def compact_creation_errors(errors: list[str]) -> list[str]:
    """Validation errors with the required-field errors as one line.

    The required-field errors name one field each; combined they fit a
    single compact line in the header of the Scenario Creation card
    (under "Save scenario" / "Duplicate", user, 2026-11-30) instead of
    one alert per field that pushes the card apart.

    Args:
        errors: The validation messages
            (:func:`validate_scenario_creation`).

    Returns:
        ``["Required: State Model (Base Models), Agents Model (Base "
        "Models), Availability Plan (Resource Area)", ...others]`` — the
        combined line first, the other messages afterwards in their
        original order; the input list itself when no required-field
        error is present.

    Usage example:
        compact_creation_errors(
            ["Base Models: State Model is required.", "Sales Area: ..."]
        )  # ["Required: State Model (Base Models)", "Sales Area: ..."]
    """
    labels: list[str] = []
    others: list[str] = []
    for error in errors:
        label = _REQUIRED_FIELDS.get(error)
        if label is None:
            others.append(error)
        else:
            labels.append(label)
    if not labels:
        return errors
    return [f"Required: {', '.join(labels)}", *others]


def build_run_params(inp: ScenarioCreationInput) -> dict[str, Any]:
    """Translate the screen input into the ``run_sim`` params dict.

    Args:
        inp: A validated :class:`ScenarioCreationInput`.

    Returns:
        The params dict consumed by ``run_sim`` / ``run_v2_simulation``:
        ``hours`` (the time limit in hours; a fallback value when the
        order count is the active criterion so the v1 path keeps
        working), ``order_amount``, ``start_datetime``, plus the new
        keys ``stop_criterion``, ``time_limit_seconds`` and
        ``order_source``.
    """
    time_limit_seconds = (
        float(inp.time_limit) * _UNIT_TO_SECONDS[inp.time_limit_unit]
        if inp.time_limit is not None
        else None
    )
    hours = time_limit_seconds / 3600.0 if time_limit_seconds else 10.0
    order_amount = int(inp.order_count) if inp.order_count else 0
    if inp.order_source in ("existing", "state_model"):
        # Orders from the notifications file or the Orders integrated in
        # the State Model; the count caps the release
        # (max_released_orders), not generation.
        order_amount = -int(inp.order_count or 0)
    return {
        "factory_file": inp.factory_file,
        "agents_file": inp.agents_file,
        "order_amount": order_amount,
        "start_datetime": inp.start_datetime,
        "hours": hours,
        "stop_criterion": inp.stop_criterion,
        "time_limit_seconds": time_limit_seconds,
        "order_source": inp.order_source,
        "order_notification_file": inp.order_notification_file,
        "availability_plan": inp.availability_plan,
        "reset_orders": bool(inp.reset_orders)
        and inp.order_source in ("existing", "state_model"),
    }


def _limit_from_seconds(seconds: float) -> tuple[float, str]:
    """Split a duration in seconds into a time limit value and its unit.

    The inverse of the ``time_limit * _UNIT_TO_SECONDS[unit]`` product of
    the run params: the largest unit that divides the duration exactly
    wins, so ``3600`` -> ``(1, "h")`` and ``5400`` -> ``(90, "min")``.

    Args:
        seconds: The duration in seconds.

    Returns:
        The ``(time limit, unit)`` pair for :class:`ScenarioCreationInput`.
    """
    for unit, factor in (("h", 3600.0), ("min", 60.0), ("s", 1.0)):
        if seconds % factor == 0:
            return seconds / factor, unit
    return seconds, "s"


def prefill_from_scenario_yaml(
    scenario_yaml: Path,
    models_state_dir: Path,
) -> tuple[ScenarioCreationInput, list[str]]:
    """Pre-fill of a new Scenario Creation column from a saved Scenario.

    The scenario picker of the new-scenario dialog (T-0249) starts a
    simulation column from a saved Scenario: its two base models and its
    simulation parameters become the column's input. The Scenario is read
    through ``ScenarioConfig.from_file`` — no second YAML parser. A
    reference that no longer resolves leaves its field empty and names
    itself in the returned warnings; the rest still applies.

    Args:
        scenario_yaml: The saved Scenario (``models/scenarios/<name>.yaml``).
        models_state_dir: The project's ``models/state`` folder — the files
            the State Model dropdown lists; a referenced State Model whose
            file is missing there, or missing altogether, is not selectable
            and stays empty.

    Returns:
        ``(input, missing)``: the pre-filled :class:`ScenarioCreationInput`
        (the Agents Model is the agent model the Scenario references,
        T-0290) and the warnings of references that did not resolve.

    Usage example:
        prefill, missing = prefill_from_scenario_yaml(
            scenarios_dir / "t_shirt.yaml", scenarios_dir.parent / "state"
        )
    """
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

    missing: list[str] = []
    if not scenario_yaml.is_file():
        return (
            ScenarioCreationInput(agents_file=scenario_yaml.name),
            [f"Scenario file not found: {scenario_yaml.name}"],
        )
    try:
        config = ScenarioConfig.from_file(scenario_yaml)
    except (ValueError, TypeError, OSError) as error:
        # ScenarioConfigError is a ValueError; every load-time defect of the
        # saved Scenario (unknown keys, bad values, a missing agent model
        # reference) degrades to a warning instead of blocking the column
        return (
            ScenarioCreationInput(agents_file=scenario_yaml.name),
            [f"Scenario could not be read ({scenario_yaml.name}): {error}"],
        )

    frame = config.scenario

    factory_file: Optional[str] = None
    state_file = Path(frame.state_model).name
    if (models_state_dir / state_file).is_file():
        factory_file = state_file.removesuffix(".xlsx")
    else:
        missing.append(
            f"State Model not found: scenario.state_model {frame.state_model!r} "
            f"(looked at {models_state_dir / state_file})"
        )

    # the column works on the agent model the scenario references (T-0290)
    agents_file: Optional[str] = None
    if frame.agent_model is None:
        missing.append(
            "The scenario carries its agents inside the file — select an "
            "Agents Model; saving writes the agents as an agent model."
        )
    elif not config.agent_model_path().is_file():
        missing.append(f"Agents Model not found: {frame.agent_model!r}")
    else:
        agents_file = config.agent_model_path().name

    availability_plan: Optional[str] = None
    if frame.availability_plan is not None:
        plan_file = Path(frame.availability_plan).name
        if (models_state_dir / "resource" / plan_file).is_file():
            availability_plan = plan_file
        else:
            missing.append(f"Availability Plan not found: {frame.availability_plan!r}")

    time_limit: Optional[float] = None
    time_limit_unit = "h"
    order_count = config.release.termination.max_released_orders
    if frame.end.all_orders_finished and frame.end.time_limit is not None:
        # whichever comes first (ADR 0054)
        stop_criterion = STOP_CRITERION_TIME_OR_ORDERS
        time_limit, time_limit_unit = _limit_from_seconds(
            frame.end.time_limit.total_seconds()
        )
    elif frame.end.all_orders_finished:
        stop_criterion = STOP_CRITERION_ORDERS
    else:
        # a time limit with a release cap is "Time Limit or Order Count"
        stop_criterion = (
            STOP_CRITERION_TIME_OR_ORDERS if order_count else STOP_CRITERION_TIME
        )
        time_limit, time_limit_unit = _limit_from_seconds(
            frame.end.time_limit.total_seconds()
        )

    inp = ScenarioCreationInput(
        factory_file=factory_file,
        agents_file=agents_file,
        # A release cap (max_released_orders) is saved for the orders of
        # the State Model only (scenario_yaml_from_creation); the column
        # needs that source to keep the cap on its own save
        order_source="state_model" if order_count else "generator",
        start_datetime=frame.start.isoformat(),
        availability_plan=availability_plan,
        stop_criterion=stop_criterion,
        time_limit=time_limit,
        time_limit_unit=time_limit_unit,
        order_count=order_count,
        # the column's failures switch decides the run (T-0290)
        failures_enabled=config.failures.enabled,
        failures_seed=config.failures.seed,
    )
    return inp, missing


_PANEL_SECTIONS = ("runtime", "profile", "system", "order_agent", "resource_agent")
"""Scenario sections the Agents Model Adaption panel owns completely (ADR
0039); the column owns the ``scenario`` frame, ``release.termination`` needs
the guard below, ``agents`` is agent-model content (step 5b), never inline."""


def _normalized_agents(agents: dict) -> dict:
    """The agents mapping as the domain loader normalizes it.

    Invalid mappings pass through unchanged — the variant writer reports
    the error when the difference was already decided.
    """
    from ofact_ui.modules.scenario_configurator import logic as editor_logic

    wrapped = dict(editor_logic.default_scenario())
    wrapped["agents"] = agents
    normalized = editor_logic.normalize(wrapped)
    if normalized == wrapped:
        return agents
    return normalized.get("agents") or {}


def agent_variant_of(panel: dict, base_content: Optional[dict]) -> Optional[dict]:
    """The agent-model variant of the panel's Agents table (None keeps the reference).

    The panel's collected data carries an ``agents`` section from its
    table (order pool name + resource agents). A table nobody touched
    (the empty editor default) never writes a variant — the referenced
    agent model stays authoritative. A configured table is compared with
    the referenced agent model (bare agent model file, or the inline
    ``agents`` section of a version-1 monolith) through the domain
    normalization: equal keeps the reference; a difference returns the
    panel's mapping.

    The caller writes the returned mapping as the thin variant
    ``models/agents/<base>_<scenario>_agents_v2.yaml`` (ADR 0035 §3)
    and points the scenario at it (step 5b).

    Args:
        panel: The collected panel data (Agents table included).
        base_content: The parsed content of the agent model file the
            scenario references; ``None`` treats every configured table
            as a difference.

    Returns:
        The ``agents`` mapping to write as variant, or None when the
        referenced agent model stays.
    """
    from ofact_ui.modules.scenario_configurator import logic as editor_logic

    panel_agents = panel.get("agents") or {}
    untouched = editor_logic.apply_agents({}, None, [])["agents"]
    if panel_agents == untouched:
        return None
    base_agents: dict = {}
    if base_content:
        bare = (
            set(base_content) <= {"order_pool", "resource_agents"}
            and "resource_agents" in base_content
        )
        base_agents = base_content if bare else (base_content.get("agents") or {})
    if not base_agents:
        return panel_agents
    if _normalized_agents(panel_agents) == _normalized_agents(base_agents):
        return None
    return panel_agents


def merge_panel_sections(
    data: dict,
    panel: dict,
    inp: ScenarioCreationInput,
    notes: Optional[list[str]] = None,
) -> None:
    """Merge the collected Agents Model Adaption panel into the column data.

    Merge rules (E-021 step 5a, ADR 0039): the panel wins for the complete
    ``runtime`` / ``profile`` / ``system`` / ``order_agent`` /
    ``resource_agent`` sections and for ``release.criterion`` (an
    untouched panel carries the editor defaults, so nothing changes).
    ``release.termination`` only wins when the panel actually configured
    it — it differs from the untouched editor default — otherwise the
    column keeps its existing-order cap. ``engine`` merges key-wise (the
    column's failure switch and the panel's engine fields are disjoint
    keys). The panel's inline ``agents`` section is skipped: agent model
    content is written as a thin variant (step 5b), never inline.

    Args:
        data: The assembled column scenario data; mutated in place.
        panel: The panel's collected editor data (``view.collect`` of the
            column's ``{prefix}-ctl`` editor).
        inp: The column's input (order source and order count decide the
            termination rule).
        notes: Optional list filled with the applied rules; the save alert
            shows them.
    """
    from ofact_ui.modules.scenario_configurator import logic as editor_logic

    untouched = editor_logic.default_scenario()
    out = notes if notes is not None else []

    # Write every mounted section the panel owns; the note lists only the
    # ones that actually differ from the untouched editor defaults.
    taken = [
        section
        for section in _PANEL_SECTIONS
        if panel.get(section) is not None and panel[section] != untouched[section]
    ]
    for section in _PANEL_SECTIONS:
        if panel.get(section) is not None:
            data[section] = panel[section]

    panel_release = panel.get("release") or {}
    release = data.setdefault("release", {})
    criterion = panel_release.get("criterion")
    if criterion:
        release["criterion"] = criterion
        if criterion != untouched["release"]["criterion"]:
            taken.append("release.criterion")

    termination = panel_release.get("termination")
    if termination is not None and termination != untouched["release"]["termination"]:
        release["termination"] = termination
        taken.append("release.termination")
        out.append(
            "release.termination taken from the panel (overrides the "
            "existing-orders cap)"
        )
    elif inp.order_source in ("existing", "state_model"):
        out.append(
            f"release capped at {int(inp.order_count or 0)} existing orders "
            "(column rule; the panel did not configure a termination)"
        )

    if panel.get("engine") and panel["engine"] != untouched["engine"]:
        engine = data.setdefault("engine", {})
        for key, value in panel["engine"].items():
            engine.setdefault(key, value)
        taken.append("engine")

    if taken:
        out.append(
            "taken over from the Agents Model Adaption panel: " + ", ".join(taken)
        )


def scenario_yaml_from_creation(
    inp: ScenarioCreationInput,
    name: str,
    resolved_agent_model: str,
    base_path: Optional[Path] = None,
    state_model_ref: Optional[str] = None,
    engine: Optional[dict] = None,
    panel: Optional[dict] = None,
    notes: Optional[list[str]] = None,
    placed: Optional[set] = None,
) -> dict:
    """Scenario data (ADR 0035 reference form) from the column's input.

    The "Save scenario" button at the end of the Scenario Creation card
    writes the selected scenario column to ``models/scenarios/<name>.yaml``:
    the scenario references the two selected base models and carries the
    column's simulation parameters (start, stopping criterion); every other
    section keeps the ``ScenarioConfig`` defaults. The collected data of
    the column's Agents Model Adaption panel (ADR 0039) merges on top
    (:func:`merge_panel_sections`).

    Args:
        inp: The validated input of the column's four sections.
        name: Scenario name (the column label).
        resolved_agent_model: Agents Model path relative to
            ``models/scenarios/`` (e.g. ``../agents/t_shirt_agents_v2.yaml``
            or ``../scenarios/t_shirt.yaml``), already resolved by the
            caller (search order ADR 0035 §1).
        base_path: Folder the relative paths resolve against — the
            project's ``models/scenarios`` folder; the caller creates it
            beforehand. ``None`` skips the eager reference validation.
        state_model_ref: Static State Model path relative to
            ``models/scenarios/`` overriding the selected State Model;
            the absorbed persistence of the former "Save as variant"
            buttons (E-021 Step 2) passes the adapted model written as a
            variant.
        engine: Extra ``engine`` section (e.g. the resource failures of
            the failure panel) merged into the scenario data.
        panel: The collected editor data of the column's Agents Model
            Adaption panel (``view.collect`` of the ``{prefix}-ctl``
            editor); ``None`` keeps the pure column form.
        notes: Optional list filled with the applied merge rules
            (:func:`merge_panel_sections`); the save alert shows them.
        placed: Element ids the column's Use Case Template places
            (:func:`use_case_placed`); ``None`` keeps the all-required
            behaviour. Fields the template does not place keep their
            ``ScenarioConfig`` defaults instead of the column's values.

    Returns:
        Scenario data as written by the scenario YAML writer.

    Raises:
        ValueError: invalid input (the caller shows the errors).
    """
    errors = validate_scenario_creation(inp, placed)
    if errors:
        # Saving needs the base models and simulation parameters; the
        # uploads (availability plan / order notifications) are run-time
        # inputs the runner reads from the project, not scenario content.
        blocking = [
            e
            for e in errors
            if not e.startswith(("Resource Area:", "Sales Area: order notifications"))
        ]
        if blocking:
            raise ValueError("\n".join(blocking))

    from ofact.twin.agent_control_v2.config.scenario_config import (
        ScenarioConfig,
        ScenarioConfigError,
    )

    data = {
        "version": 1,
        "scenario": {
            "name": name,
            "state_model": state_model_ref
            or f"../state/{_with_xlsx(inp.factory_file)}",
            "agent_model": resolved_agent_model,
        },
        "release": {"criterion": {"type": "CONWIP", "target_con_wip": 4}},
    }
    if inp.start_datetime:
        # a start the template does not place keeps the ScenarioFrame
        # default (now at parse time)
        data["scenario"]["start"] = inp.start_datetime
    if inp.availability_plan:
        # the plan files of the project live in models/state/resource (ADR 0053)
        data["scenario"]["availability_plan"] = (
            f"../state/resource/{inp.availability_plan}"
        )
    if inp.stop_criterion == STOP_CRITERION_ORDERS:
        data["scenario"]["end"] = {"all_orders_finished": True}
    elif inp.stop_criterion in STOP_CRITERIA_WITH_TIME and inp.time_limit:
        seconds = float(inp.time_limit) * _UNIT_TO_SECONDS[inp.time_limit_unit]
        # YAML duration format: h / min / s (ADR 0021 §4)
        data["scenario"]["end"] = {"time_limit": _as_duration(seconds)}
        if inp.stop_criterion == STOP_CRITERION_TIME_OR_ORDERS:
            # whichever comes first (ADR 0054)
            data["scenario"]["end"]["all_orders_finished"] = True
    # without a placed start or time limit the scenario frame keeps its
    # defaults (start: now at parse time, end: all orders finished)
    if (
        inp.order_source in ("existing", "state_model")
        and inp.stop_criterion in STOP_CRITERIA_WITH_ORDERS
        and inp.order_count
    ):
        # release cap of a criterion with an order count; under 'Time Limit'
        # the hidden order count never caps (user, 2026-12-01)
        data["release"]["termination"] = {
            "max_released_orders": int(inp.order_count or 0)
        }
    if engine:
        data = dict(data, engine=dict(engine))
    if panel is not None:
        merge_panel_sections(data, panel, inp, notes=notes)
    final = Path(base_path) if base_path is not None else None
    try:
        config = ScenarioConfig.from_dict(data, base_path=final)
        return config.to_dict()
    except (ScenarioConfigError, ValueError, TypeError) as error:
        if final is None:
            return data
        raise ValueError(str(error)) from None


def _with_xlsx(factory_file: str) -> str:
    """State Model stem with ``.xlsx`` appended if missing."""
    name = str(factory_file)
    return name if name.endswith(".xlsx") else f"{name}.xlsx"


def _as_duration(seconds: float) -> str:
    """Render seconds as the shortest exact h / min / s duration."""
    if seconds and seconds % 3600 == 0:
        return f"{int(seconds // 3600)}h"
    if seconds and seconds % 60 == 0:
        return f"{int(seconds // 60)}min"
    return f"{int(seconds)}s"
