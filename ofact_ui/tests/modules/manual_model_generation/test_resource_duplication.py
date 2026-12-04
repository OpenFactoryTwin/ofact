# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite for the "duplicate resource" dialog (T-0139).

Usage example:
    pytest -q ofact_ui/tests/modules/manual_model_generation/test_resource_duplication.py
"""

import shutil
from pathlib import Path

import pytest

from ofact.twin.agent_control_v2.config.scenario_config import ScenarioConfig
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.manual_model_generation import resource_duplication as dup
from ofact_ui.modules.manual_model_generation.control_adaption import (
    control_adaption,
)

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "models" / "state").mkdir(parents=True)
    (tmp_path / "models" / "agents").mkdir()
    shutil.copy(
        _T_SHIRT / "models" / "state" / "t_shirt_factory.xlsx",
        tmp_path / "models" / "state" / "t_shirt_factory.xlsx",
    )
    return tmp_path


@pytest.fixture
def loaded(project):
    control_adaption.reset()
    control_adaption.load_state_model(
        str(project / "models" / "state" / "t_shirt_factory.xlsx")
    )
    yield control_adaption.get_state_model()
    control_adaption.reset()


def _static_names(state_model):
    return {
        r.external_identifications["static_model"][0].lstrip("_")
        for r in state_model.get_all_resources()
    }


def test_options_list_resources_and_the_processes_using_one(loaded):
    assert {"label": "screen_printer_ws", "value": "screen_printer_ws"} in (
        dup.resource_options(loaded)
    )
    assert dup.process_options(loaded, "screen_printer_ws")
    assert dup.process_options(loaded, "missing") == []


def test_duplicate_records_the_duplication_and_returns_the_options(loaded):
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    assert dup.duplications_of(loaded) == [("screen_printer_ws", "screen_printer2_ws")]
    assert {"label": "screen_printer2_ws", "value": "screen_printer2_ws"} in (
        dup.resource_options(loaded)
    )


def test_duplicate_of_an_existing_name_is_refused(loaded):
    with pytest.raises(ValueError, match="already in use"):
        dup.duplicate(loaded, "screen_printer_ws", "dtg_printer_ws", None)


def test_variant_without_baseline_yaml_derives_the_agent_model(loaded, project):
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    static_path, yaml_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "two_printers", dup.duplications_of(loaded)
    )
    assert static_path.name == "t_shirt_factory_two_printers.xlsx"
    reloaded = deserialize_state_model(
        source_file_path=static_path, deserialization_required=True
    )
    assert "screen_printer2_ws" in _static_names(reloaded)
    config = ScenarioConfig.from_file(yaml_path)
    assert config.state_model_path().resolve() == static_path.resolve()
    config.resolve(reloaded)


def test_variant_extends_the_baseline_yaml_and_leaves_baseline_files(loaded, project):
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml",
        project / "models" / "agents" / "t_shirt_factory_v2.yaml",
    )
    baseline_files = {
        path: path.read_bytes() for path in project.glob("models/*/*") if path.is_file()
    }
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    _, yaml_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "v", dup.duplications_of(loaded)
    )
    agent = next(
        a
        for a in ScenarioConfig.from_file(yaml_path).agents.resource_agents
        if "screen_printer_ws" in a.resources
    )
    assert "screen_printer2_ws" in agent.resources
    assert all(path.read_bytes() == data for path, data in baseline_files.items())


def test_existing_or_empty_variant_is_refused(loaded, project):
    dup.save_variant(loaded, project, "t_shirt_factory", "v", [])
    with pytest.raises(ValueError, match="already exists"):
        dup.save_variant(loaded, project, "t_shirt_factory", "v", [])
    with pytest.raises(ValueError, match="variant name"):
        dup.save_variant(loaded, project, "t_shirt_factory", " ", [])


def test_overwrite_replaces_an_existing_variant(loaded, project):
    dup.save_variant(loaded, project, "t_shirt_factory", "v", [])
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)

    static_path, yaml_path = dup.save_variant(
        loaded,
        project,
        "t_shirt_factory",
        "v",
        dup.duplications_of(loaded),
        overwrite=True,
    )

    reloaded = deserialize_state_model(
        source_file_path=static_path, deserialization_required=True
    )
    assert "screen_printer2_ws" in _static_names(reloaded)
    assert (
        ScenarioConfig.from_file(yaml_path).state_model_path().resolve()
        == static_path.resolve()
    )


def test_variant_of_a_duplicated_model_writes_the_pair(loaded, project):
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    static_path, yaml_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "two_printers", dup.duplications_of(loaded)
    )
    assert static_path.name == "t_shirt_factory_two_printers.xlsx"
    assert yaml_path.name == "t_shirt_factory_two_printers.yaml"


def test_duplicate_without_process_selection_binds_like_the_source(loaded):
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    assert dup.process_options(loaded, "screen_printer2_ws") == dup.process_options(
        loaded, "screen_printer_ws"
    )


def test_copy_of_a_resource_without_agent_stays_without_agent(loaded, project):
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml",
        project / "models" / "agents" / "t_shirt_factory_v2.yaml",
    )
    baseline = ScenarioConfig.from_file(
        project / "models" / "agents" / "t_shirt_factory_v2.yaml"
    )
    dup.duplicate(loaded, "black_t_shirt_storage_s", "black_t_shirt_storage2_s", None)
    _, yaml_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "v", dup.duplications_of(loaded)
    )
    agents = ScenarioConfig.from_file(yaml_path).agents.resource_agents
    assert [a.resources for a in agents] == [
        a.resources for a in baseline.agents.resource_agents
    ]


# ── Thin variants on a reference-form baseline (ADR 0035 §3, T-0147) ─────────


def _copy_pair(project, name):
    """A reference-form baseline pair (scenario + agent model) for name."""
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_agents_v2.yaml",
        project / "models" / "agents" / f"{name}_agents_v2.yaml",
    )
    scenario = (
        "version: 1\n"
        "scenario:\n"
        "  name: t_shirt\n"
        "  state_model: ../state/t_shirt_factory.xlsx\n"
        f"  agent_model: ../agents/{name}_agents_v2.yaml\n"
        "  start: 2025-07-04T07:00:00\n"
        "  end: {all_orders_finished: true}\n"
        "release:\n"
        "  criterion: {type: IMMEDIATE}\n"
    )
    (project / "models" / "scenarios").mkdir(exist_ok=True)
    (project / "models" / "scenarios" / f"{name}.yaml").write_text(scenario)


def test_thin_variant_of_a_changed_model_writes_only_new_files(loaded, project):
    _copy_pair(project, "t_shirt")
    baseline_files = {
        path: path.read_bytes() for path in project.glob("models/*/*") if path.is_file()
    }
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    static_path, scenario_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "two_printers", dup.duplications_of(loaded)
    )
    assert scenario_path == project / "models" / "scenarios" / (
        "t_shirt_factory_two_printers.yaml"
    )
    # new state file + new agent model file + thin scenario = exactly 3 files
    new_files = {
        path
        for path in project.glob("models/*/*")
        if path.is_file() and path not in baseline_files
    }
    assert new_files == {
        static_path,
        scenario_path,
        project / "models" / "agents" / "t_shirt_factory_two_printers_agents_v2.yaml",
    }
    config = ScenarioConfig.from_file(scenario_path)
    assert not config.agents_inline
    agent = next(
        a for a in config.agents.resource_agents if "screen_printer_ws" in a.resources
    )
    assert "screen_printer2_ws" in agent.resources
    assert config.state_model_path().resolve() == static_path.resolve()
    config.resolve(
        deserialize_state_model(
            source_file_path=static_path, deserialization_required=True
        )
    )
    # baseline untouched
    assert all(path.read_bytes() == data for path, data in baseline_files.items())


def test_thin_variant_of_an_unchanged_model_writes_only_the_scenario(loaded, project):
    _copy_pair(project, "t_shirt")
    static_path, scenario_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "name_only", []
    )
    # only the scenario file is new; the state reference is the baseline's
    assert static_path == (project / "models" / "state" / "t_shirt_factory.xlsx")
    assert scenario_path == project / "models" / "scenarios" / (
        "t_shirt_factory_name_only.yaml"
    )
    assert not (
        project / "models" / "state" / "t_shirt_factory_name_only.xlsx"
    ).exists()
    config = ScenarioConfig.from_file(scenario_path)
    assert config.state_model_path().resolve() == static_path.resolve()
    # the agent model reference is the baseline's, not a new file
    assert config.scenario.agent_model == "../agents/t_shirt_agents_v2.yaml"
    assert not (
        project / "models" / "agents" / "t_shirt_factory_name_only.yaml"
    ).exists()


def test_thin_variant_without_pool_change_reuses_the_agent_model(loaded, project):
    """A copy without ResourceAgent does not duplicate the agent model."""
    _copy_pair(project, "t_shirt")
    dup.duplicate(loaded, "black_t_shirt_storage_s", "black_t_shirt_storage2_s", None)
    static_path, scenario_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "storage", dup.duplications_of(loaded)
    )
    config = ScenarioConfig.from_file(scenario_path)
    assert config.scenario.agent_model == "../agents/t_shirt_agents_v2.yaml"
    assert not (
        project / "models" / "agents" / "t_shirt_factory_storage_agents_v2.yaml"
    ).exists()
    base = ScenarioConfig.from_file(project / "models" / "scenarios" / "t_shirt.yaml")
    assert config.agents == base.agents


def test_variant_of_a_version_1_monolith_keeps_the_monolith_shape(loaded, project):
    """The old monolith fallback: a version-1 baseline produces a version-1 variant."""
    shutil.copy(
        _T_SHIRT / "models" / "agents" / "t_shirt_v2.yaml",
        project / "models" / "agents" / "t_shirt_factory_v2.yaml",
    )
    dup.duplicate(loaded, "screen_printer_ws", "screen_printer2_ws", None)
    static_path, yaml_path = dup.save_variant(
        loaded, project, "t_shirt_factory", "v", dup.duplications_of(loaded)
    )
    assert yaml_path == project / "models" / "agents" / "t_shirt_factory_v_v2.yaml"
    config = ScenarioConfig.from_file(yaml_path)
    assert config.scenario.agent_model is None
    assert config.agents_inline
    assert not (project / "models" / "scenarios").exists() or not list(
        (project / "models" / "scenarios").glob("*.yaml")
    )
