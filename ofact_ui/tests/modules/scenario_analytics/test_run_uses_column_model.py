# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for runs of a column's edited State Model (T-0270).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_run_uses_column_model.py
"""

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact_ui.modules.analytics.callbacks.simulation import (
    load_v2_state_model,
    run_v2_simulation,
    state_model_mismatch,
    with_panel_fields,
)
from ofact_ui.modules.scenario_analytics.layouts import resource_duplication
from ofact_ui.modules.shared import current_state_model

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"
_COLUMN = "sa-test-t0270"
_MARKER = datetime(2031, 1, 2, 3, 4)


@pytest.fixture(autouse=True)
def _clean_registries():
    current_state_model.clear()
    resource_duplication._COLUMN_MODELS.pop(_COLUMN, None)
    resource_duplication._ADAPTED.discard(_COLUMN)
    yield
    current_state_model.clear()
    resource_duplication._COLUMN_MODELS.pop(_COLUMN, None)
    resource_duplication._ADAPTED.discard(_COLUMN)


@pytest.fixture
def scenario(tmp_path):
    (tmp_path / "models" / "state").mkdir(parents=True)
    (tmp_path / "models" / "agents").mkdir()
    shutil.copy(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        tmp_path / "models" / "state" / "t_shirt_factory.xlsx",
    )
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml",
        tmp_path / "models" / "agents" / "t_shirt_v2.yaml",
    )
    return tmp_path


def _params(**overrides):
    params = {
        "prefix": _COLUMN,
        "agents_file": "t_shirt_v2.yaml",
        "factory_file": "t_shirt_factory",
        "order_amount": 0,
        "start_datetime": "2025-07-04T07:00",
        "hours": 2,
    }
    return params | overrides


def _column_model(scenario):
    static = scenario / "models" / "state" / "t_shirt_factory.xlsx"
    return resource_duplication._load(static, None, _COLUMN)


def _edited():
    # the UI marks every column edit like this (failure, process, duplication)
    resource_duplication.mark_adapted(_COLUMN)


def _finished(state_model) -> int:
    return sum(1 for order in state_model.get_orders() if order.delivery_date_actual)


def test_a_run_uses_the_column_model(scenario):
    column_model = _column_model(scenario)
    next(iter(column_model.get_orders())).delivery_date_planned = _MARKER
    _edited()

    state_model, _ = run_v2_simulation(_params(), scenario)

    planned = {order.delivery_date_planned for order in state_model.get_orders()}
    assert _MARKER in planned


def test_a_run_leaves_the_column_model_untouched(scenario):
    column_model = _column_model(scenario)
    _edited()

    state_model, _ = run_v2_simulation(_params(), scenario)

    assert state_model is not column_model
    assert _finished(state_model) > 0
    assert _finished(column_model) == 0


def test_the_failures_switch_reaches_the_run(scenario):
    column_model = _column_model(scenario)
    StateModelAdaption(column_model).set_failure_model(
        "screen_printer_ws", SingleValueDistribution(60), SingleValueDistribution(3600)
    )
    _edited()

    without, _ = run_v2_simulation(
        _params(failures={"enabled": False, "seed": 0}), scenario
    )
    with_failures, _ = run_v2_simulation(
        _params(failures={"enabled": True, "seed": 0}), scenario
    )

    assert _finished(with_failures) < _finished(without)


def test_a_run_of_the_current_model_leaves_it_untouched(scenario):
    registered = load_v2_state_model(
        scenario / "models" / "state" / "t_shirt_factory.xlsx", 0
    )
    ref = current_state_model.set_current(registered, "t_shirt (current)")
    params = _params(
        prefix=None,
        factory_file=current_state_model.CURRENT_MODEL_OPTION,
        current_ref=ref,
    )

    state_model, _ = run_v2_simulation(params, scenario)

    assert state_model is not registered
    assert _finished(state_model) > 0
    assert _finished(registered) == 0


def _scenario_naming(scenario, state_model: str) -> str:
    (scenario / "models" / "scenarios").mkdir(exist_ok=True)
    (scenario / "models" / "scenarios" / "named.yaml").write_text(
        f"scenario:\n  state_model: ../state/{state_model}.xlsx\n", encoding="utf-8"
    )
    return "named.yaml"


def test_a_scenario_naming_another_state_model_warns(scenario):
    agents_file = _scenario_naming(scenario, "t_shirt_factory_flexibility")

    warning = state_model_mismatch(scenario, agents_file, "t_shirt_factory")

    assert "t_shirt_factory_flexibility" in warning
    assert "'t_shirt_factory'" in warning


def test_a_scenario_naming_the_same_state_model_does_not_warn(scenario):
    agents_file = _scenario_naming(scenario, "t_shirt_factory")

    assert state_model_mismatch(scenario, agents_file, "t_shirt_factory") is None


def test_a_changed_panel_field_reaches_the_run(scenario):
    without, _ = run_v2_simulation(_params(), scenario)
    capped, _ = run_v2_simulation(
        _params(panel_fields={"release.termination.max_released_orders": "2"}),
        scenario,
    )

    assert _finished(without) > 2
    assert _finished(capped) <= 2


def test_no_panel_fields_leave_the_config_unchanged():
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

    config = ScenarioConfig.from_file(
        _T_SHIRT / "models" / "scenarios" / "t_shirt_flexibility.yaml"
    )

    assert with_panel_fields(config, {}) is config


def test_a_criterion_switch_in_the_panel_replaces_the_whole_criterion():
    from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig

    config = ScenarioConfig.from_file(
        _T_SHIRT / "models" / "scenarios" / "t_shirt_flexibility.yaml"
    )

    switched = with_panel_fields(config, {"release.criterion.type": "IMMEDIATE"})

    criterion = switched.to_dict()["release"]["criterion"]
    assert criterion["type"] == "IMMEDIATE"
    assert "target_con_wip" not in criterion


def test_the_run_compares_the_panel_against_its_baseline_store():
    import logging

    import dash

    from ofact_ui.modules.analytics.callbacks import simulation
    from ofact_ui.modules.shared.context import Ctx

    app = dash.Dash("test-run-baseline", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
    )
    simulation._register_run_simulation(ctx, "sa-x")

    [entry] = [
        entry
        for key, entry in app.callback_map.items()
        if "sa-x-simulation-running-store.data" in key
    ]
    state_ids = {item["id"] for item in entry["state"]}
    assert "sa-x-ctl-sc-store-baseline" in state_ids


def test_the_run_shows_validation_errors_in_the_card_header():
    """The run's error list lives under the Scenario picker (user, 2026-11-30).

    The validation errors of a failed start render in the header message
    line — the former list below the fields duplicated them.
    """
    import logging

    import dash

    from ofact_ui.modules.analytics.callbacks import simulation
    from ofact_ui.modules.shared.context import Ctx

    app = dash.Dash("test-run-header-errors", suppress_callback_exceptions=True)
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
    )
    simulation._register_run_simulation(ctx, "sa-x")

    [key] = [
        key for key in app.callback_map if "sa-x-simulation-running-store.data" in key
    ]
    assert "sa-x-sc-messages.children" in key
    assert "sa-x-creation-errors.children" not in key


def test_time_limit_or_order_count_caps_the_release_and_keeps_the_time_limit(
    scenario,
):
    time_only, _ = run_v2_simulation(
        _params(stop_criterion="time_limit", order_amount=-2), scenario
    )
    both, _ = run_v2_simulation(
        _params(stop_criterion="time_limit_or_order_count", order_amount=-2), scenario
    )

    assert _finished(time_only) > 2
    assert _finished(both) <= 2


def _opened(name: str):
    """A column as opening the scenario fills it: fields, panel and failures."""
    from ofact_ui.modules.analytics.callbacks.simulation import column_agent_model
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        prefill_from_scenario_yaml,
    )
    from ofact_ui.modules.scenario_configurator import view as editor_view
    from ofact_ui.modules.scenario_management.callbacks.scenarios import (
        agent_panel_data,
    )

    inp, _ = prefill_from_scenario_yaml(
        _T_SHIRT / "models" / "scenarios" / f"{name}.yaml",
        _T_SHIRT / "models" / "state",
    )
    panel = editor_view.collect(
        "x-ctl", agent_panel_data(_T_SHIRT, inp.agents_file), [], [], None, None
    )
    agent_file, content = column_agent_model(_T_SHIRT, inp.agents_file)
    return inp, panel, agent_file, content


def test_a_scenario_selection_works_on_the_agent_model_it_references():
    _, _, agent_file, content = _opened("t_shirt_flexibility")

    assert agent_file.parent.name == "agents"
    assert "resource_agents" in content


def test_an_unchanged_panel_of_an_opened_scenario_writes_no_agent_model():
    from ofact_ui.modules.analytics.callbacks.simulation import column_scenario_data

    inp, panel, agent_file, content = _opened("t_shirt_flexibility")
    _, changed_agents = column_scenario_data(
        inp, "x", _T_SHIRT, panel, {"enabled": False}, None, agent_file, content
    )

    assert changed_agents is None


def test_the_failures_switch_decides_the_failures_of_the_scenario():
    from ofact_ui.modules.analytics.callbacks.simulation import column_scenario_data

    inp, panel, agent_file, content = _opened(
        "t_shirt_no_flexibility_screen_printer_failures"
    )
    data, _ = column_scenario_data(
        inp, "x", _T_SHIRT, panel, {"enabled": False}, None, agent_file, content
    )

    assert inp.failures_enabled is True
    # a disabled switch is the default and needs no entry
    assert (data["engine"].get("failures") or {}).get("enabled", False) is False


def test_the_run_uses_the_scenario_of_the_column(scenario):
    from ofact_ui.modules.analytics.callbacks.simulation import (
        column_agent_model,
        column_scenario_data,
    )
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        ScenarioCreationInput,
    )

    inp = ScenarioCreationInput(
        factory_file="t_shirt_factory",
        agents_file="t_shirt_v2.yaml",
        order_source="state_model",
        order_count=2,
        start_datetime="2025-07-04T07:00",
        stop_criterion="time_limit_or_order_count",
        time_limit=2,
        time_limit_unit="h",
    )
    agent_file, content = column_agent_model(scenario, inp.agents_file)
    data, _ = column_scenario_data(
        inp, "x", scenario, None, {"enabled": False}, None, agent_file, content
    )
    state_model, _ = run_v2_simulation(
        _params(
            scenario_data=data,
            scenario_base=str(scenario / "models" / "scenarios"),
        ),
        scenario,
    )

    assert data["release"]["termination"]["max_released_orders"] == 2
    assert 0 < _finished(state_model) <= 2


def test_a_model_copy_is_independent_and_knows_its_time_factors(scenario):
    from ofact.twin.state_model.process_models import get_time_factors
    from ofact_ui.modules.analytics.callbacks.simulation import copy_state_model

    original = _column_model(scenario)
    copied = copy_state_model(original)
    resource = copied.get_all_resources()[0]

    assert copied is not original
    assert resource not in original.get_all_resources()
    assert get_time_factors(resource.entity_type) is not None
