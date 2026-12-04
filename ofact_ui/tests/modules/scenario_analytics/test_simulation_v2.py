# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the analytics v2 simulation path (T-0136).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_simulation_v2.py
"""

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.config.scenario_config import (
    ScenarioConfig,
    ScenarioConfigError,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact_ui.modules.analytics.callbacks.simulation import (
    current_agent_scenario_data,
    is_current_agent_model,
    is_v2_agent_model,
    resolve_current_agent_model_save,
    resolve_current_state_model_save,
    resolve_scenario_file,
    run_v2_simulation,
)
from ofact_ui.modules.scenario_analytics.utils.templates import config_fields
from ofact_ui.modules.manual_model_generation.resource_duplication import save_variant
from ofact_ui.modules.scenario_analytics.layouts.process_model import apply_operation
from ofact_ui.modules.scenario_management.callbacks.files import (
    agent_model_options,
    state_model_options_with_current,
)
from ofact_ui.modules.shared import current_agent_model, current_state_model

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"


@pytest.fixture(autouse=True)
def _no_current_agent_model():
    current_agent_model.clear()
    current_state_model.clear()
    yield
    current_agent_model.clear()
    current_state_model.clear()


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


def _params(order_amount, **overrides):
    params = {
        "agents_file": "t_shirt_v2.yaml",
        "factory_file": "t_shirt_factory",
        "order_amount": order_amount,
        "start_datetime": "2025-07-04T07:00",
        "hours": 2,
    }
    return params | overrides


def test_only_a_yaml_agents_file_selects_v2():
    assert is_v2_agent_model("t_shirt_v2.yaml")
    assert not is_v2_agent_model("t_shirt_factory_agents")
    assert not is_v2_agent_model(None)


def test_agents_dropdown_lists_v2_yamls_after_the_excel_files(scenario):
    xlsx = [{"label": "t_shirt_agents", "value": "t_shirt_agents"}]
    options = agent_model_options(scenario / "models" / "agents", xlsx)
    assert options == [
        *xlsx,
        {"label": "t_shirt_v2 (v2)", "value": "t_shirt_v2.yaml"},
    ]


def test_simulation_mode_shows_the_order_amount_field():
    assert "order-amount" in config_fields("simulation")
    assert "order-amount" not in config_fields("replay")


def test_generated_orders_are_simulated(scenario):
    state_model, _ = run_v2_simulation(_params(3), scenario)
    assert len(list(state_model.get_orders())) == 3
    assert state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )


def test_integrated_orders_keep_the_orders_of_the_state_model(scenario):
    static_model = deserialize_state_model(
        source_file_path=scenario / "models" / "state" / "t_shirt_factory.xlsx",
        deserialization_required=True,
    )
    integrated = {
        order.external_identifications.get("static_model", [None])[0]
        for order in static_model.get_orders()
    }
    state_model, _ = run_v2_simulation(_params(0), scenario)
    simulated = {
        order.external_identifications.get("static_model", [None])[0]
        for order in state_model.get_orders()
    }
    assert integrated and simulated == integrated


def test_missing_static_state_model_is_named(scenario):
    with pytest.raises(FileNotFoundError, match="missing.xlsx"):
        run_v2_simulation(_params(0, factory_file="missing"), scenario)


def test_invalid_scenario_yaml_is_reported(scenario):
    (scenario / "models" / "agents" / "broken_v2.yaml").write_text("version: 1\n")
    with pytest.raises(ScenarioConfigError):
        run_v2_simulation(_params(0, agents_file="broken_v2.yaml"), scenario)


def test_bare_agent_model_runs_inline(scenario):
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_agents_v2.yaml",
        scenario / "models" / "agents" / "t_shirt_agents_v2.yaml",
    )
    state_model, _ = run_v2_simulation(
        _params(0, agents_file="t_shirt_agents_v2.yaml"), scenario
    )
    assert list(state_model.get_orders())


# ── Scenario file resolution (ADR 0035, T-0148 part A) ────────────────────────


def test_resolver_prefers_the_scenarios_folder(scenario):
    (scenario / "models" / "scenarios").mkdir()
    (scenario / "models" / "scenarios" / "t_shirt.yaml").write_text("# split")
    found = resolve_scenario_file(scenario, "t_shirt.yaml")
    assert found == scenario / "models" / "scenarios" / "t_shirt.yaml"


def test_resolver_falls_back_to_the_agents_folder(scenario):
    found = resolve_scenario_file(scenario, "t_shirt_v2.yaml")
    assert found == scenario / "models" / "agents" / "t_shirt_v2.yaml"


def test_resolver_appends_the_yaml_suffix_to_a_stem(scenario):
    found = resolve_scenario_file(scenario, "t_shirt_v2")
    assert found == scenario / "models" / "agents" / "t_shirt_v2.yaml"


def test_resolver_names_the_searched_folders(scenario):
    with pytest.raises(FileNotFoundError, match="models/scenarios"):
        resolve_scenario_file(scenario, "missing.yaml")


def test_agents_dropdown_lists_the_agent_models_only(scenario):
    (scenario / "models" / "scenarios").mkdir()
    (scenario / "models" / "scenarios" / "t_shirt.yaml").write_text("# split")
    xlsx = [{"label": "t_shirt_agents", "value": "t_shirt_agents"}]
    options = agent_model_options(scenario / "models" / "agents", xlsx)
    assert options == [
        *xlsx,
        {"label": "t_shirt_v2 (v2)", "value": "t_shirt_v2.yaml"},
    ]


# ── Current Agent Model sentinel (T-0146; no dropdown entry, user 2026-11-28) ─


def test_current_agent_model_option_selects_a_v2_run():
    assert is_current_agent_model(current_agent_model.CURRENT_AGENT_MODEL_OPTION)
    assert not is_current_agent_model("t_shirt_v2.yaml")
    assert not is_current_agent_model(None)


def test_agents_dropdown_lists_the_files_only(scenario):
    """Even a registered current Agent Model is not offered (user, 2026-11-28).

    The Control tab's Agent Model is saved first and picked as a file.
    """
    current_agent_model.set_current({"resource_agents": []}, "t_shirt_factory")
    xlsx = [{"label": "t_shirt_agents", "value": "t_shirt_agents"}]
    options = agent_model_options(scenario / "models" / "agents", xlsx)
    assert options == [
        *xlsx,
        {"label": "t_shirt_v2 (v2)", "value": "t_shirt_v2.yaml"},
    ]


def test_current_agent_model_scenario_data_builds_a_valid_config():
    current = current_agent_model.set_current(
        {
            "order_pool": {"name": "order_pool_agent"},
            "resource_agents": [{"name": "printer_agent", "resources": ["printer"]}],
        },
        "mini",
    )
    config = ScenarioConfig.from_dict(
        current_agent_scenario_data(current, "t_shirt_factory")
    )
    assert config.scenario.state_model == "../state/t_shirt_factory.xlsx"
    assert config.release.criterion.type.value == "CONWIP"
    assert config.release.criterion.target_con_wip == 4
    assert config.agents.order_pool.name == "order_pool_agent"


# ── Current StateModel in the State Model dropdown (user, 2026-11-19) ────────


def _current_option_scenario(tmp_path):
    """A minimal bare agent model for the current-StateModel runs.

    The ``models/state`` folder stays absent — the current-option runs
    read no state file; the bare YAML pairs with any registered model.
    """
    agents = tmp_path / "models" / "agents"
    agents.mkdir(parents=True)
    (agents / "mini_v2.yaml").write_text(
        "order_pool:\n  name: order_pool_agent\nresource_agents: []\n",
        encoding="utf-8",
    )
    return tmp_path


def test_state_model_dropdown_leads_with_the_current_model():
    files = [{"label": "t_shirt_factory", "value": "t_shirt_factory"}]
    options = state_model_options_with_current(files)
    assert options == files  # no current model → just the files

    current_state_model.set_current(object(), "t_shirt pipeline")
    options = state_model_options_with_current(files)
    assert options[0] == {
        "label": "● Current model: t_shirt pipeline (unsaved)",
        "value": current_state_model.CURRENT_MODEL_OPTION,
    }
    assert options[1:] == files


def test_a_stale_current_state_model_is_refused(tmp_path):
    _current_option_scenario(tmp_path)
    with pytest.raises(FileNotFoundError, match="current State Model"):
        run_v2_simulation(
            _params(
                0,
                agents_file="mini_v2.yaml",
                factory_file=current_state_model.CURRENT_MODEL_OPTION,
                current_ref="unsaved:old:1",
            ),
            tmp_path,
        )


def test_a_current_state_model_with_generated_orders_is_refused(tmp_path):
    _current_option_scenario(tmp_path)
    ref = current_state_model.set_current(object(), "t_shirt pipeline")
    with pytest.raises(FileNotFoundError, match="Generated orders"):
        run_v2_simulation(
            _params(
                3,
                agents_file="mini_v2.yaml",
                factory_file=current_state_model.CURRENT_MODEL_OPTION,
                current_ref=ref,
            ),
            tmp_path,
        )


def test_a_current_state_model_runs_without_a_state_file(tmp_path):
    from ofact_ui.modules.analytics.callbacks.simulation import load_v2_state_model

    _current_option_scenario(tmp_path)
    registered = load_v2_state_model(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx", 0
    )
    ref = current_state_model.set_current(registered, "t_shirt (current)")
    state_model, _ = run_v2_simulation(
        _params(
            0,
            agents_file="mini_v2.yaml",
            factory_file=current_state_model.CURRENT_MODEL_OPTION,
            current_ref=ref,
        ),
        tmp_path,
    )
    assert list(state_model.get_orders())


_DELIVERED_AT = datetime(2025, 7, 4, 12, 0)


def _static_id(order):
    return order.external_identifications.get("static_model", [None])[0]


def _delivered_current_model():
    """A current StateModel whose Orders all carry their executed past."""
    from ofact_ui.modules.analytics.callbacks.simulation import load_v2_state_model

    registered = load_v2_state_model(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx", 0
    )
    for order in registered.get_orders():
        order.delivery_date_actual = _DELIVERED_AT
    return registered


def test_delivered_orders_stay_untouched_without_the_reset(scenario):
    registered = _delivered_current_model()
    historical = len(
        registered.get_process_executions_list(event_type=ProcessExecutionTypes.ACTUAL)
    )
    ref = current_state_model.set_current(registered, "t_shirt (delivered)")

    run_v2_simulation(
        _params(
            0,
            factory_file=current_state_model.CURRENT_MODEL_OPTION,
            current_ref=ref,
        ),
        scenario,
    )

    assert all(
        order.delivery_date_actual == _DELIVERED_AT for order in registered.get_orders()
    )
    assert (
        len(
            registered.get_process_executions_list(
                event_type=ProcessExecutionTypes.ACTUAL
            )
        )
        == historical
    )


def test_reset_orders_rolls_delivered_orders_back_into_the_run(scenario):
    registered = _delivered_current_model()
    ref = current_state_model.set_current(registered, "t_shirt (delivered)")

    state_model, _ = run_v2_simulation(
        _params(
            0,
            factory_file=current_state_model.CURRENT_MODEL_OPTION,
            current_ref=ref,
            reset_orders=True,
        ),
        scenario,
    )

    actuals = state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    assert actuals
    # the run simulates a copy (ADR 0050): the Orders match by their static id
    assert {_static_id(pe.order) for pe in actuals if pe.order is not None} <= {
        _static_id(order) for order in registered.get_orders()
    }


def test_running_the_current_agent_model_needs_no_file(scenario):
    agents = ScenarioConfig.from_file(
        scenario / "models" / "agents" / "t_shirt_v2.yaml"
    ).to_dict()["agents"]
    current_agent_model.set_current(agents, "t_shirt_factory")
    state_model, _ = run_v2_simulation(
        _params(0, agents_file=current_agent_model.CURRENT_AGENT_MODEL_OPTION),
        scenario,
    )
    assert state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )


def test_running_without_a_current_agent_model_is_named(scenario):
    with pytest.raises(FileNotFoundError, match="No current Agent Model"):
        run_v2_simulation(
            _params(0, agents_file=current_agent_model.CURRENT_AGENT_MODEL_OPTION),
            scenario,
        )


# ── "Save scenario" button: the column → scenario YAML (ADR 0035 §4) ──────────


def _creation_input(**overrides):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        ScenarioCreationInput,
    )

    inp = ScenarioCreationInput(
        factory_file="t_shirt_factory",
        agents_file="t_shirt_v2.yaml",
        order_source="generator",
        availability_plan="availability.xlsx",
        order_count=5,
        start_datetime="2025-07-04T07:00",
        stop_criterion="time_limit",
        time_limit=2,
        time_limit_unit="h",
    )
    fields = inp.__dict__
    fields.update(overrides)
    return ScenarioCreationInput(**fields)


def test_column_becomes_a_reference_form_scenario(scenario):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        scenario_yaml_from_creation,
    )

    data = scenario_yaml_from_creation(
        _creation_input(), "S1", "../agents/t_shirt_v2.yaml"
    )
    assert data["scenario"]["name"] == "S1"
    assert data["scenario"]["state_model"] == "../state/t_shirt_factory.xlsx"
    assert data["scenario"]["agent_model"] == "../agents/t_shirt_v2.yaml"
    assert data["scenario"]["start"] == "2025-07-04T07:00"
    assert data["scenario"]["end"] == {"time_limit": "2h"}
    # reference form: no inline "agents" section next to the reference
    assert "agents" not in data


def test_column_with_order_count_criterion_sets_all_orders_finished(scenario):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        scenario_yaml_from_creation,
    )

    data = scenario_yaml_from_creation(
        _creation_input(stop_criterion="order_count"),
        "S1",
        "../agents/t_shirt_v2.yaml",
    )
    assert data["scenario"]["end"] == {"all_orders_finished": True}


def test_column_with_existing_orders_sets_the_release_cap(scenario):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        scenario_yaml_from_creation,
    )

    data = scenario_yaml_from_creation(
        _creation_input(
            order_source="existing",
            order_notification_file="orders.xlsx",
            order_count=7,
            stop_criterion="time_limit_or_order_count",
        ),
        "S1",
        "../agents/t_shirt_v2.yaml",
    )
    assert data["release"]["termination"]["max_released_orders"] == 7


def test_column_save_requires_valid_input(scenario):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        scenario_yaml_from_creation,
    )

    with pytest.raises(ValueError, match="State Model is required"):
        scenario_yaml_from_creation(
            _creation_input(factory_file=None), "S1", "../agents/t_shirt_v2.yaml"
        )


def test_saved_scenario_references_the_adapted_model_variant(scenario):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        scenario_yaml_from_creation,
    )

    data = scenario_yaml_from_creation(
        _creation_input(),
        "S1",
        "../agents/t_shirt_v2.yaml",
        state_model_ref="../state/t_shirt_factory_edited.xlsx",
    )

    assert data["scenario"]["state_model"] == "../state/t_shirt_factory_edited.xlsx"


def test_saved_scenario_carries_the_engine_failures_section(scenario):
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        scenario_yaml_from_creation,
    )

    data = scenario_yaml_from_creation(
        _creation_input(),
        "S1",
        "../agents/t_shirt_v2.yaml",
        engine={"failures": {"enabled": True, "seed": 3}},
    )

    assert data["engine"] == {"failures": {"enabled": True, "seed": 3}}


# ── "Save scenario" with the "● current" dropdown entries (T-0146 Part A) ─────


def test_save_resolves_the_current_agent_model_file(scenario):
    target = scenario / "models" / "agents" / "t_shirt_agents_v2.yaml"
    shutil.copy(_T_SHIRT / "models" / "agents" / "t_shirt_agents_v2.yaml", target)
    current_agent_model.set_current({}, "t_shirt_factory", source_path=target)
    found, error = resolve_current_agent_model_save(scenario)
    assert error is None
    assert found == target.resolve()


def test_save_of_a_derived_only_current_agent_model_is_named(scenario):
    current_agent_model.set_current({}, "t_shirt_factory")
    found, error = resolve_current_agent_model_save(scenario)
    assert found is None
    assert "not saved as a file" in error


def test_save_without_a_current_agent_model_is_named(scenario):
    found, error = resolve_current_agent_model_save(scenario)
    assert found is None
    assert "No current Agent Model" in error


def test_save_of_a_current_agent_model_of_another_project_is_named(scenario):
    other = scenario.parent / "other_project"
    (other / "models" / "agents").mkdir(parents=True, exist_ok=True)
    target = other / "models" / "agents" / "mini_agents_v2.yaml"
    target.write_text("order_pool:\n  name: order_pool_agent\n", encoding="utf-8")
    current_agent_model.set_current({}, "mini", source_path=target)
    found, error = resolve_current_agent_model_save(scenario)
    assert found is None
    assert "another project" in error


def test_save_resolves_the_current_state_model_stem(scenario):
    xlsx = scenario / "models" / "state" / "t_shirt_factory.xlsx"
    current_state_model.set_current(object(), "t_shirt factory", source_path=xlsx)
    stem, error = resolve_current_state_model_save(scenario)
    assert error is None
    assert stem == "t_shirt_factory"


def test_save_of_an_unsaved_current_state_model_is_named(scenario):
    current_state_model.set_current(object(), "t_shirt pipeline")
    stem, error = resolve_current_state_model_save(scenario)
    assert stem is None
    assert "no saved Static State Model" in error


def test_save_of_a_current_state_model_of_another_project_is_named(scenario):
    other = scenario.parent / "other_project"
    (other / "models" / "state").mkdir(parents=True, exist_ok=True)
    xlsx = other / "models" / "state" / "t_shirt_factory.xlsx"
    xlsx.touch()
    current_state_model.set_current(object(), "t_shirt factory", source_path=xlsx)
    stem, error = resolve_current_state_model_save(scenario)
    assert stem is None
    assert "another project" in error


# ---------- process model variant (E-019 T-0157) ----------


def _first_start(executions, name):
    return min(pe.executed_start_time for pe in executions if pe.process.name == name)


def test_process_model_variant_runs_and_keeps_the_order_sequence(scenario):
    model = deserialize_state_model(
        source_file_path=scenario / "models" / "state" / "t_shirt_factory.xlsx",
        deserialization_required=True,
    )
    _, changed = apply_operation(
        model,
        "add_predecessor_group",
        "main part unloading",
        ["screen printing (basic)", "direct to garment printing (detailed)"],
        None,
    )
    assert changed
    static_path, yaml_path = save_variant(
        model, scenario, "t_shirt_factory", "edited", [], model_changed=True
    )

    state_model, _ = run_v2_simulation(
        _params(3, agents_file=yaml_path.name, factory_file=static_path.stem),
        scenario,
    )

    actuals = state_model.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    by_order = {}
    for pe in actuals:
        by_order.setdefault(pe.order, []).append(pe)
    printing = {"screen printing (basic)", "direct to garment printing (detailed)"}
    finished = [
        executions
        for executions in by_order.values()
        if any(pe.process.name == "main part unloading" for pe in executions)
    ]
    assert finished
    for executions in finished:
        printed = [pe for pe in executions if pe.process.name in printing]
        assert printed
        assert min(pe.executed_end_time for pe in printed) <= _first_start(
            executions, "main part unloading"
        )
