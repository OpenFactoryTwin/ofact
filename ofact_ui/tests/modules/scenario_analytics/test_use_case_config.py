# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for Use Case Templates, their store and config v2.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_use_case_config.py
"""

import pytest
import yaml
from pydantic import ValidationError

from ofact_ui.modules.scenario_analytics.config.use_case_config import (
    ProjectUseCaseConfig,
    UseCaseTemplate,
    add_template,
    create_config,
    delete_template,
    list_templates,
    load_project_config,
    load_template,
    save_project_config,
    save_template,
)


def _template(**changes) -> dict:
    data = {
        "id": "staff_planning",
        "label": "Staff Planning",
        "lifecycle_phases": ["planning"],
        "scenario_types": ["simulation", "replay"],
        "scenario_creation": {
            "sales": ["order-source", "order-amount"],
            "resource": ["availability-plan", "resource-failures"],
        },
        "results": {"kpis": ["delivery_reliability"], "charts": ["schedule-timeline"]},
    }
    return data | changes


def test_valid_template():
    template = UseCaseTemplate.model_validate(_template())
    assert template.scenario_creation["resource"][1] == "resource-failures"
    assert template.results.process_visualization is True


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"lifecycle_phases": []}, "at least 1"),
        ({"scenario_types": []}, "at least 1"),
        ({"lifecycle_phases": ["testing"]}, "unknown Lifecycle Phase"),
        ({"scenario_types": ["forecast"]}, "unknown Scenario Type"),
        ({"scenario_creation": {"logistics": ["order-amount"]}}, "area not assignable"),
        (
            {"scenario_creation": {"base_models": ["order-amount"]}},
            "area not assignable",
        ),
        ({"scenario_creation": {"sales": ["nope"]}}, "unknown element"),
        ({"scenario_creation": {"sales": ["factory-file"]}}, "unknown element"),
        ({"scenario_creation": {"sales": ["delivery_reliability"]}}, "unknown element"),
        (
            {
                "scenario_creation": {
                    "sales": ["order-amount"],
                    "process": ["order-amount"],
                }
            },
            "placed twice",
        ),
        ({"results": {"kpis": ["schedule-timeline"]}}, "unknown KPI"),
        ({"results": {"charts": ["delivery_reliability"]}}, "unknown chart"),
        ({"id": "../evil"}, "pattern"),
    ],
)
def test_invalid_template_is_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        UseCaseTemplate.model_validate(_template(**changes))


def test_duplicate_use_case_ids_are_rejected():
    with pytest.raises(ValidationError, match="id twice"):
        ProjectUseCaseConfig.model_validate({"use_cases": [_template(), _template()]})


@pytest.mark.parametrize("content", [{"version": 1, "inputs": []}, {"inputs": []}])
def test_non_v2_file_is_rejected_by_name(tmp_path, content):
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="old.yaml"):
        load_project_config(path)


def test_global_store_round_trip(tmp_path):
    template = UseCaseTemplate.model_validate(_template())
    save_template(template, store=tmp_path)
    assert list_templates(store=tmp_path) == ["staff_planning"]
    assert load_template("staff_planning", store=tmp_path) == template
    delete_template("staff_planning", store=tmp_path)
    assert list_templates(store=tmp_path) == []


def test_global_template_has_no_based_on(tmp_path):
    template = UseCaseTemplate.model_validate(_template(based_on="other"))
    with pytest.raises(ValueError, match="based_on"):
        save_template(template, store=tmp_path)


def test_store_rejects_an_unsafe_id(tmp_path):
    with pytest.raises(ValueError, match="Invalid"):
        load_template("../evil", store=tmp_path)


def test_create_config_writes_an_empty_v2_file(tmp_path):
    path = create_config(tmp_path, "default")
    assert path == tmp_path / "models" / "scenario_analytics" / "default.yaml"
    assert load_project_config(path) == ProjectUseCaseConfig()


def test_create_config_refuses_an_existing_file(tmp_path):
    create_config(tmp_path, "default")
    with pytest.raises(FileExistsError):
        create_config(tmp_path, "default.yaml")


def test_added_copy_records_its_origin_and_is_independent(tmp_path):
    store = tmp_path / "store"
    save_template(UseCaseTemplate.model_validate(_template()), store=store)
    path = create_config(tmp_path, "default")

    cfg = add_template(
        load_project_config(path), load_template("staff_planning", store)
    )
    cfg.use_cases[0].label = "Staff Planning (adapted)"
    save_project_config(path, cfg)

    reloaded = load_project_config(path)
    assert reloaded.use_cases[0].based_on == "staff_planning"
    assert reloaded.use_cases[0].label == "Staff Planning (adapted)"
    assert load_template("staff_planning", store).label == "Staff Planning"


# ── analytics block (E-022 T-0183) ───────────────────────────────────────────


def test_analytics_block_is_optional():
    assert ProjectUseCaseConfig().analytics.model_dump() == {
        "reference_resource_types": [],
        "shown_resources": [],
        "relevant_processes": [],
    }


def test_unknown_resource_type_is_rejected():
    with pytest.raises(ValidationError, match="unknown resource type"):
        ProjectUseCaseConfig.model_validate(
            {"analytics": {"reference_resource_types": ["Machine"]}}
        )


def test_names_are_stripped_and_unique():
    cfg = ProjectUseCaseConfig.model_validate(
        {"analytics": {"shown_resources": [" Screen Printer", "Screen Printer", ""]}}
    )
    assert cfg.analytics.shown_resources == ["Screen Printer"]


def test_analytics_block_round_trip(tmp_path):
    cfg = ProjectUseCaseConfig.model_validate(
        {"analytics": {"reference_resource_types": ["WorkStation"]}}
    )
    path = tmp_path / "cfg.yaml"
    save_project_config(path, cfg)
    assert load_project_config(path).analytics.reference_resource_types == [
        "WorkStation"
    ]
