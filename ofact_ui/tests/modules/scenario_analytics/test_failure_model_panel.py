# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the resource failure panel (E-019 T-0155).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_failure_model_panel.py
"""

import pytest

from ofact.planning_services.scenario_generation.state_model_adaption import (
    StateModelAdaption,
)
from ofact.twin.agent_control_v2.config.scenario_config import (
    FailureSettings,
    ScenarioConfig,
)
from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact.twin.state_model.probabilities import (
    NormalDistribution,
    SingleValueDistribution,
)
from ofact_ui.modules.manual_model_generation import resource_duplication as dup
from ofact_ui.modules.scenario_analytics.layouts import failure_model
from ofact_ui.modules.scenario_analytics.layouts import (
    resource_duplication as column_models,
)
from ofact_ui.tests.modules.manual_model_generation import (
    test_resource_duplication as duplication_tests,
)

# fixtures and the baseline helper of the duplication tests (same t_shirt project)
project = duplication_tests.project
loaded = duplication_tests.loaded
_copy_pair = duplication_tests._copy_pair


def _ids(component):
    found = []
    if getattr(component, "id", None):
        found.append(component.id)
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found += _ids(child)
    return found


def test_minutes_without_sigma_give_a_fixed_duration_in_seconds():
    distribution = failure_model.minutes_distribution(60, None)

    assert isinstance(distribution, SingleValueDistribution)
    assert distribution.get_expected_value() == 3600


def test_minutes_with_sigma_give_a_normal_distribution_in_seconds():
    distribution = failure_model.minutes_distribution(5, 1)

    assert isinstance(distribution, NormalDistribution)
    assert (distribution.mue, distribution.sigma) == (300, 60)


def test_minutes_without_mean_are_refused():
    with pytest.raises(ValueError):
        failure_model.minutes_distribution(None, 1)


def test_failure_rows_describe_the_failure_models_in_minutes(loaded):
    StateModelAdaption(loaded).set_failure_model(
        "screen_printer_ws",
        failure_model.minutes_distribution(60, None),
        failure_model.minutes_distribution(5, 1),
    )

    assert failure_model.failure_rows(loaded) == [
        "Screen Printer: MTTF 60 min, MTTR 5 ± 1 min"
    ]


def test_panel_ids_use_the_column_prefix():
    ids = _ids(failure_model.failure_panel("sa-s2"))

    assert ids and all(i.startswith("sa-s2-fail-") for i in ids)


def test_adapted_flag_is_per_column():
    column_models.mark_adapted("sa-s7")

    assert column_models.is_adapted("sa-s7")
    assert not column_models.is_adapted("sa-s8")


def test_variant_with_failure_models_writes_the_model_and_engine_failures(
    loaded, project
):
    _copy_pair(project, "t_shirt")
    StateModelAdaption(loaded).set_failure_model(
        "screen_printer_ws", SingleValueDistribution(3600), SingleValueDistribution(600)
    )

    static_path, scenario_path = dup.save_variant(
        loaded,
        project,
        "t_shirt_factory",
        "failing",
        [],
        model_changed=True,
        failures=FailureSettings(enabled=True, seed=3),
    )

    assert static_path == project / "models" / "state" / "t_shirt_factory_failing.xlsx"
    config = ScenarioConfig.from_file(scenario_path)
    assert config.failures == FailureSettings(enabled=True, seed=3)
    reloaded = deserialize_state_model(
        source_file_path=static_path, deserialization_required=True
    )
    assert [
        r.name for r in reloaded.get_all_resources() if r.resource_failure_controller
    ] == ["Screen Printer"]


def test_variant_of_an_unchanged_model_keeps_the_baseline_state_with_failures(
    loaded, project
):
    _copy_pair(project, "t_shirt")

    static_path, scenario_path = dup.save_variant(
        loaded,
        project,
        "t_shirt_factory",
        "switch_only",
        [],
        failures=FailureSettings(enabled=True, seed=1),
    )

    assert static_path == project / "models" / "state" / "t_shirt_factory.xlsx"
    assert ScenarioConfig.from_file(scenario_path).failures.enabled
