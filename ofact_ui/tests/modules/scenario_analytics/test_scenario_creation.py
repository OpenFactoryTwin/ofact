# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the Scenario Creation validation logic.

It exercises ``validate_scenario_creation`` and ``build_run_params`` as
pure functions — the four sections (Base Models, Sales Area, Resource
Area, Simulation Configuration) of the Scenario Creation screen and its
acceptance criteria.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_scenario_creation.py
"""

from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
    ScenarioCreationInput,
    build_run_params,
    compact_creation_errors,
    prefill_from_scenario_yaml,
    scenario_yaml_from_creation,
    use_case_placed,
    validate_scenario_creation,
)


def _valid_input(**overrides) -> ScenarioCreationInput:
    base = dict(
        factory_file="t_shirt_factory",
        agents_file="t_shirt_v2.yaml",
        order_source="generator",
        availability_plan="schedule_s1.xlsx",
        order_count=5,
        start_datetime="2025-07-04T07:00",
        stop_criterion="time_limit",
        time_limit=10,
        time_limit_unit="h",
    )
    base.update(overrides)
    return ScenarioCreationInput(**base)


def test_valid_input_has_no_errors():
    assert validate_scenario_creation(_valid_input()) == []


def test_base_models_are_required():
    errors = validate_scenario_creation(
        _valid_input(factory_file=None, agents_file=None)
    )
    assert "Base Models: State Model is required." in errors
    assert "Base Models: Agents Model is required." in errors


def test_existing_orders_need_a_notifications_file():
    errors = validate_scenario_creation(
        _valid_input(order_source="existing", order_notification_file=None)
    )
    assert any("order notifications file" in e for e in errors)


def test_invalid_order_source_is_rejected():
    errors = validate_scenario_creation(_valid_input(order_source="both"))
    assert any("exactly one order source" in e for e in errors)


def test_availability_plan_is_optional():
    errors = validate_scenario_creation(_valid_input(availability_plan=None))
    assert errors == []


def test_the_required_fields_become_one_compact_line():
    errors = compact_creation_errors(
        [
            "Base Models: State Model is required.",
            "Base Models: Agents Model is required.",
        ]
    )
    assert errors == ["Required: State Model (Base Models), Agents Model (Base Models)"]


def test_other_errors_stay_their_own_lines():
    errors = compact_creation_errors(
        [
            "Base Models: Agents Model is required.",
            "Simulation Configuration: a start timestamp is required.",
        ]
    )
    assert errors == [
        "Required: Agents Model (Base Models)",
        "Simulation Configuration: a start timestamp is required.",
    ]


def test_errors_without_required_fields_pass_through():
    errors = ["Simulation Configuration: a start timestamp is required."]
    assert compact_creation_errors(errors) is errors


def test_order_count_criterion_requires_a_positive_integer():
    for value in (None, 0, -3):
        errors = validate_scenario_creation(
            _valid_input(
                order_count=value, stop_criterion="order_count", time_limit=None
            )
        )
        assert any("positive integer" in e for e in errors), value


def test_time_limit_criterion_does_not_require_an_order_count():
    assert (
        validate_scenario_creation(
            _valid_input(order_count=None, stop_criterion="time_limit")
        )
        == []
    )


def test_start_timestamp_must_be_a_valid_iso_datetime():
    """A blank or malformed start timestamp errors; a valid one does not."""
    assert validate_scenario_creation(_valid_input(start_datetime="nonsense"))
    assert validate_scenario_creation(_valid_input(start_datetime=None))
    assert (
        validate_scenario_creation(_valid_input(start_datetime="2025-07-04T07:00"))
        == []
    )


def test_time_limit_active_requires_positive_value_and_known_unit():
    errors = validate_scenario_creation(_valid_input(time_limit=0))
    assert any("positive" in e for e in errors)
    errors = validate_scenario_creation(_valid_input(time_limit=-5))
    assert any("positive" in e for e in errors)
    errors = validate_scenario_creation(_valid_input(time_limit_unit="days"))
    assert any("unit" in e for e in errors)


def test_order_count_criterion_does_not_require_a_time_limit():
    assert (
        validate_scenario_creation(
            _valid_input(stop_criterion="order_count", time_limit=None)
        )
        == []
    )


def test_build_run_params_translates_hours_and_amount():
    params = build_run_params(_valid_input())
    assert params["hours"] == 10.0
    assert params["order_amount"] == 5
    assert params["stop_criterion"] == "time_limit"
    assert params["time_limit_seconds"] == 36000.0


def test_build_run_params_converts_units():
    params = build_run_params(_valid_input(time_limit=30, time_limit_unit="min"))
    assert params["time_limit_seconds"] == 1800.0
    assert params["hours"] == 0.5


def test_build_run_params_existing_orders_negate_the_amount():
    params = build_run_params(
        _valid_input(order_source="existing", order_notification_file="orders.xlsx")
    )
    assert params["order_amount"] == -5
    assert params["order_source"] == "existing"


def test_state_model_orders_need_no_notifications_file():
    assert validate_scenario_creation(_valid_input(order_source="state_model")) == []


def test_build_run_params_state_model_orders_negate_the_amount():
    params = build_run_params(_valid_input(order_source="state_model"))
    assert params["order_amount"] == -5
    assert params["order_source"] == "state_model"


def test_build_run_params_order_count_criterion_gets_fallback_hours():
    params = build_run_params(
        _valid_input(stop_criterion="order_count", time_limit=None)
    )
    assert params["time_limit_seconds"] is None
    assert params["hours"] == 10.0


# ── Use Case Template gating (ADR 0038: the template decides) ─────────────


# placed elements of use_case_templates/flex.yaml (no availability plan)
_FLEX_PLACED = {
    "order-source",
    "order-notification-file",
    "order-amount",
    "resource-failures",
    "process-model",
    "agent-control",
    "time-limit",
    "time-limit-unit",
    "stop-criterion",
    "start-datetime",
}


def test_use_case_placed_maps_the_scenario_creation_areas():
    placed = use_case_placed({"scenario_creation": {"sales": ["order-amount"]}})
    assert placed == {"order-amount"}
    assert use_case_placed(None) is None


def test_not_placed_availability_plan_is_not_required():
    errors = validate_scenario_creation(
        _valid_input(availability_plan=None), _FLEX_PLACED
    )
    assert errors == []


def test_placed_availability_plan_is_optional():
    placed = {*_FLEX_PLACED, "availability-plan"}
    errors = validate_scenario_creation(_valid_input(availability_plan=None), placed)
    assert errors == []


def test_not_placed_simulation_parameters_follow_their_defaults():
    placed = _FLEX_PLACED - {"start-datetime", "order-amount"}
    errors = validate_scenario_creation(
        _valid_input(start_datetime=None, order_count=None), placed
    )
    assert errors == []


def test_base_models_stay_required_in_every_template():
    errors = validate_scenario_creation(
        _valid_input(factory_file=None, agents_file=None), set()
    )
    assert [e for e in errors if e.startswith("Base Models:")] == [
        "Base Models: State Model is required.",
        "Base Models: Agents Model is required.",
    ]


def test_yaml_keeps_the_frame_defaults_for_not_placed_fields(tmp_path):
    (tmp_path / "x_agents_v2.yaml").write_text(
        "order_pool:\n  name: opa\nresource_agents: []\n", encoding="utf-8"
    )
    data = scenario_yaml_from_creation(
        _valid_input(start_datetime=None, time_limit=None),
        "x",
        "x_agents_v2.yaml",
        base_path=tmp_path,
        placed=_FLEX_PLACED - {"start-datetime", "time-limit", "time-limit-unit"},
    )
    # the ScenarioFrame defaults fill in: start (now at parse time) and
    # the all-orders-finished end (time_limit None)
    assert data["scenario"]["start"]
    assert data["scenario"]["end"] == {
        "time_limit": None,
        "all_orders_finished": True,
    }


def test_yaml_caps_the_release_for_state_model_orders(tmp_path):
    (tmp_path / "x_agents_v2.yaml").write_text(
        "order_pool:\n  name: opa\nresource_agents: []\n", encoding="utf-8"
    )
    data = scenario_yaml_from_creation(
        _valid_input(
            order_source="state_model", stop_criterion="time_limit_or_order_count"
        ),
        "x",
        "x_agents_v2.yaml",
        base_path=tmp_path,
    )
    assert data["release"]["termination"]["max_released_orders"] == 5
    assert data["scenario"]["end"]["time_limit"] == "10h"


def test_yaml_time_limit_alone_never_caps_the_release(tmp_path):
    (tmp_path / "x_agents_v2.yaml").write_text(
        "order_pool:\n  name: opa\nresource_agents: []\n", encoding="utf-8"
    )
    data = scenario_yaml_from_creation(
        _valid_input(order_source="state_model", stop_criterion="time_limit"),
        "x",
        "x_agents_v2.yaml",
        base_path=tmp_path,
    )
    assert data["release"]["termination"]["max_released_orders"] is None


def test_time_limit_or_order_count_needs_both_values():
    errors = validate_scenario_creation(
        _valid_input(
            stop_criterion="time_limit_or_order_count", time_limit=None, order_count=0
        )
    )
    assert any("time limit" in e for e in errors)
    assert any("order count" in e for e in errors)


# ── Scenario pre-fill of a new column (T-0249) ──────────────────────────────


_SCENARIO_YAML = """\
version: 1

scenario:
  name: t_shirt
  state_model: ../state/t_shirt_factory.xlsx
  agent_model: ../agents/t_shirt_agents_v2.yaml
  start: 2025-07-04T07:00:00
  end: {time_limit: 10h}

release:
  criterion: {type: CONWIP, target_con_wip: 4}
  termination: {max_released_orders: 5}
"""


def _write_scenario(tmp_path, yaml_text=_SCENARIO_YAML, state_file=True):
    scenarios = tmp_path / "models" / "scenarios"
    state = tmp_path / "models" / "state"
    agents = tmp_path / "models" / "agents"
    for folder in (scenarios, state, agents):
        folder.mkdir(parents=True, exist_ok=True)
    (agents / "t_shirt_agents_v2.yaml").write_text(
        "order_pool: {name: order_pool_agent}\n"
        "resource_agents:\n"
        "  - name: screen_printer_agent\n"
        "    resources: [screen_printer_ws]\n",
        encoding="utf-8",
    )
    (scenarios / "t_shirt.yaml").write_text(yaml_text, encoding="utf-8")
    if state_file:
        (state / "t_shirt_factory.xlsx").touch()
    return scenarios / "t_shirt.yaml", state


def test_prefill_takes_the_base_models_and_parameters(tmp_path):
    yaml_path, state = _write_scenario(tmp_path)
    inp, missing = prefill_from_scenario_yaml(yaml_path, state)
    assert missing == []
    assert inp.factory_file == "t_shirt_factory"
    # the column works on the agent model the scenario references (T-0290)
    assert inp.agents_file == "t_shirt_agents_v2.yaml"
    assert inp.start_datetime == "2025-07-04T07:00:00"
    # a time limit with a release cap opens as "Time Limit or Order Count"
    assert inp.stop_criterion == "time_limit_or_order_count"
    assert (inp.time_limit, inp.time_limit_unit) == (10.0, "h")
    assert inp.order_count == 5
    # the release cap belongs to the orders of the State Model (the only
    # source a save writes the cap for)
    assert inp.order_source == "state_model"


def test_prefill_without_a_release_cap_keeps_the_generator(tmp_path):
    yaml_path, state = _write_scenario(
        tmp_path,
        _SCENARIO_YAML.replace("  termination: {max_released_orders: 5}\n", ""),
    )
    inp, missing = prefill_from_scenario_yaml(yaml_path, state)
    assert missing == []
    assert inp.order_source == "generator"
    assert inp.order_count is None


def test_prefill_missing_state_model_leaves_the_field_empty(tmp_path):
    yaml_path, state = _write_scenario(tmp_path, state_file=False)
    inp, missing = prefill_from_scenario_yaml(yaml_path, state)
    assert inp.factory_file is None
    assert any("State Model not found" in m for m in missing)
    # the rest still applies
    assert inp.agents_file == "t_shirt_agents_v2.yaml"


def test_prefill_all_orders_finished_becomes_the_order_count_criterion(tmp_path):
    yaml_path, state = _write_scenario(
        tmp_path,
        _SCENARIO_YAML.replace(
            "end: {time_limit: 10h}", "end: {all_orders_finished: true}"
        ),
    )
    inp, missing = prefill_from_scenario_yaml(yaml_path, state)
    assert missing == []
    assert inp.stop_criterion == "order_count"
    assert inp.time_limit is None


def test_prefill_splits_a_duration_into_minutes_or_seconds(tmp_path):
    for limit, expected in (("90min", (90, "min")), ("45s", (45, "s"))):
        yaml_path, state = _write_scenario(
            tmp_path,
            _SCENARIO_YAML.replace(
                "end: {time_limit: 10h}", f"end: {{time_limit: {limit}}}"
            ),
        )
        inp, _ = prefill_from_scenario_yaml(yaml_path, state)
        assert (inp.time_limit, inp.time_limit_unit) == expected, limit


def test_prefill_unreadable_scenario_degrades_to_a_warning(tmp_path):
    (tmp_path / "models" / "scenarios").mkdir(parents=True)
    yaml_path = tmp_path / "models" / "scenarios" / "t_shirt.yaml"
    yaml_path.write_text("version: 1\n", encoding="utf-8")
    inp, missing = prefill_from_scenario_yaml(yaml_path, tmp_path / "models" / "state")
    assert inp.agents_file == "t_shirt.yaml"
    assert inp.factory_file is None
    assert any("could not be read" in m for m in missing)


def test_prefill_missing_scenario_file_degrades_to_a_warning(tmp_path):
    inp, missing = prefill_from_scenario_yaml(
        tmp_path / "models" / "scenarios" / "gone.yaml",
        tmp_path / "models" / "state",
    )
    assert inp.agents_file == "gone.yaml"
    assert any("not found" in m for m in missing)


def test_pre_fill_round_trips_through_the_save(tmp_path):
    """Pick → pre-fill → "Save scenario" keeps the Scenario's values."""
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

    yaml_path, state = _write_scenario(tmp_path)
    picked = ScenarioConfig.from_file(yaml_path)
    inp, missing = prefill_from_scenario_yaml(yaml_path, state)
    assert missing == []

    # the save of the pre-filled column references the selected agent model
    data = scenario_yaml_from_creation(
        inp,
        "t_shirt",
        f"../agents/{inp.agents_file}",
        base_path=yaml_path.parent,
    )
    round_tripped = ScenarioConfig.from_dict(data, base_path=yaml_path.parent)

    assert round_tripped.scenario.state_model == picked.scenario.state_model
    assert round_tripped.scenario.start == picked.scenario.start
    # a time limit with a release cap is saved as "whichever first" (ADR 0054)
    assert round_tripped.scenario.end.time_limit == picked.scenario.end.time_limit
    assert round_tripped.scenario.end.all_orders_finished is True
    assert (
        round_tripped.release.termination.max_released_orders
        == picked.release.termination.max_released_orders
    )
    assert (
        round_tripped.agent_model_path().resolve()
        == picked.agent_model_path().resolve()
    )


def test_prefill_of_a_scenario_with_agents_inside_asks_for_an_agent_model(tmp_path):
    yaml_path, state = _write_scenario(
        tmp_path,
        _SCENARIO_YAML.replace("  agent_model: ../agents/t_shirt_agents_v2.yaml\n", "")
        + "\nagents:\n  order_pool: {name: order_pool_agent}\n"
        "  resource_agents:\n    - name: screen_printer_agent\n"
        "      resources: [screen_printer_ws]\n",
    )
    inp, missing = prefill_from_scenario_yaml(yaml_path, state)

    assert inp.agents_file is None
    assert any("select an Agents Model" in m for m in missing)


# ── Resource Area duplication card (moved from the Manually page) ───────────────


def test_duplication_panel_makes_the_column_ids():
    from ofact_ui.modules.scenario_analytics.layouts.resource_duplication import (
        duplication_panel,
    )

    fragment = duplication_panel("sa-s1")
    ids = {
        node.id
        for node in _flatten(fragment)
        if isinstance(getattr(node, "id", None), str)
    }
    assert {
        "sa-s1-dup-source",
        "sa-s1-dup-new-name",
        "sa-s1-dup-processes",
        "sa-s1-dup-apply",
        "sa-s1-dup-msg",
    } <= ids
    # the panel's "Save as variant" button is gone (E-021 Step 2): the
    # "Save scenario" button at the end of the card persists the edits
    assert not ids & {"sa-s1-dup-variant", "sa-s1-dup-save"}


def _flatten(node):
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _flatten(item)
        return
    yield node
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return
    yield from _flatten(children)


def test_prefill_takes_the_availability_plan_of_the_scenario(tmp_path):
    yaml_path, state = _write_scenario(
        tmp_path,
        _SCENARIO_YAML.replace(
            "  start: 2025-07-04T07:00:00\n",
            "  start: 2025-07-04T07:00:00\n"
            "  availability_plan: ../state/resource/plan.xlsx\n",
        ),
    )
    (state / "resource").mkdir()
    (state / "resource" / "plan.xlsx").touch()

    inp, missing = prefill_from_scenario_yaml(yaml_path, state)

    assert missing == []
    assert inp.availability_plan == "plan.xlsx"


def test_prefill_names_a_missing_availability_plan(tmp_path):
    yaml_path, state = _write_scenario(
        tmp_path,
        _SCENARIO_YAML.replace(
            "  start: 2025-07-04T07:00:00\n",
            "  start: 2025-07-04T07:00:00\n"
            "  availability_plan: ../state/resource/gone.xlsx\n",
        ),
    )

    inp, missing = prefill_from_scenario_yaml(yaml_path, state)

    assert inp.availability_plan is None
    assert any("Availability Plan not found" in m for m in missing)


def test_time_limit_or_order_count_ends_whichever_comes_first(tmp_path):
    (tmp_path / "x_agents_v2.yaml").write_text(
        "order_pool:\n  name: opa\nresource_agents: []\n", encoding="utf-8"
    )
    data = scenario_yaml_from_creation(
        _valid_input(
            order_source="state_model", stop_criterion="time_limit_or_order_count"
        ),
        "x",
        "x_agents_v2.yaml",
        base_path=tmp_path,
    )
    assert data["scenario"]["end"] == {
        "time_limit": "10h",
        "all_orders_finished": True,
    }


def test_prefill_reads_both_end_criteria_as_time_limit_or_order_count(tmp_path):
    yaml_path, state = _write_scenario(
        tmp_path,
        _SCENARIO_YAML.replace(
            "end: {time_limit: 10h}",
            "end: {time_limit: 10h, all_orders_finished: true}",
        ),
    )
    inp, _ = prefill_from_scenario_yaml(yaml_path, state)

    assert inp.stop_criterion == "time_limit_or_order_count"
    assert (inp.time_limit, inp.time_limit_unit) == (10.0, "h")
