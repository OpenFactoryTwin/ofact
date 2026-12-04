# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the transport times the model generation learns (T-0310).

The t_shirt resource layout places the stations at different positions. The
generation takes these positions also into resources an earlier source created,
and learns a free drive per distance unit: the time model of the simulation then
returns the measured time on the measured route. Handling (an AGV is origin or
destination) is learned in seconds.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_transport_times_by_distance.py
"""

import shutil
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from ofact.env.data_integration.pipeline import PipelineType, create_pipeline_run
from ofact.env.data_integration.refinement_and_update.handling_places import (
    handling_at_other_places,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model import (
    _drive_factor,
)
from ofact.twin.state_model.entities import NonStationaryResource

_T_SHIRT = Path(__file__).parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")


@pytest.fixture(scope="module")
def generated_state_model(tmp_path_factory):
    project = tmp_path_factory.mktemp("t_shirt")
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    shutil.copy(
        _T_SHIRT / "models/generation/subtype_review/subtype_overrides.yml",
        generation / "subtype_review" / "subtype_overrides.yml",
    )
    spec = yaml.safe_load(
        (_T_SHIRT / "models/generation/pipeline_spec.yaml").read_text()
    )
    # the interactive reviews would pause the run
    spec["general"].pop("Availability Review", None)
    spec["general"].pop("Process Time Model Review", None)
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_pipeline_run(
            spec_path, project, pipeline_type=PipelineType.MODEL_GENERATION
        ).run_all()


def _executions_by_process(state_model, handling: bool):
    by_process = defaultdict(list)
    for process_execution in state_model.get_process_executions_list():
        origin, destination = process_execution.origin, process_execution.destination
        if origin is None or destination is None or origin is destination:
            continue
        is_handling = isinstance(origin, NonStationaryResource) or isinstance(
            destination, NonStationaryResource
        )
        if is_handling == handling:
            by_process[process_execution.process].append(process_execution)
    return by_process


def test_the_layout_positions_reach_resources_of_an_earlier_source(
    generated_state_model,
):
    positions = {
        resource.name: resource.get_position()
        for resource in generated_state_model.get_all_resources()
    }

    assert positions["label_attacher_ws_sr name"] == (22, 40)
    assert positions["dtg_printer_ws_sr name"] == (30, 55)
    assert positions["main_part_agv0_nsr_amr name"] == (5, 5)


def test_a_drive_takes_the_measured_time_on_the_measured_route(
    generated_state_model,
):
    drives = _executions_by_process(generated_state_model, handling=False)
    drives = {
        process: executions
        for process, executions in drives.items()
        if _drive_factor(executions[0]) != 1.0
    }
    assert len(drives) == 5

    for process, executions in drives.items():
        execution = executions[0]
        simulated = process.lead_time_controller.process_time_model.get_estimated_process_lead_time(
            main_resource=execution.main_resource,
            origin=execution.origin,
            destination=execution.destination,
        )
        measured = np.mean([e.get_process_lead_time() for e in executions])
        assert simulated == pytest.approx(measured, rel=0.01), process.name


def test_handling_is_learned_in_seconds(generated_state_model):
    handlings = _executions_by_process(generated_state_model, handling=True)
    assert handlings

    for process, executions in handlings.items():
        assert all(_drive_factor(execution) == 1.0 for execution in executions)
        learned = process.lead_time_controller.process_time_model.get_expected_value()
        measured = np.mean([e.get_process_lead_time() for e in executions])
        assert learned == pytest.approx(measured, rel=0.05), process.name


def test_handling_has_no_distance_in_the_simulation(generated_state_model):
    handlings = _executions_by_process(generated_state_model, handling=True)

    for process, executions in handlings.items():
        execution = executions[0]
        time_model = process.lead_time_controller.process_time_model
        simulated = time_model.get_estimated_process_lead_time(
            main_resource=execution.main_resource,
            origin=execution.origin,
            destination=execution.destination,
        )
        assert simulated == pytest.approx(time_model.get_expected_value()), process.name


def test_the_warehouse_has_its_layout_position(generated_state_model):
    positions = {
        resource.name: resource.get_position()
        for resource in generated_state_model.get_all_resources()
    }

    assert positions["main_warehouse_w_sr name"] == (25, 25)


def test_handling_at_another_place_is_reported(generated_state_model):
    findings = handling_at_other_places(generated_state_model)

    # each AGV starts at (5, 5); its first loading at the warehouse lacks the approach
    assert len(findings) == 6
    assert len({finding["resource"] for finding in findings}) == 6
    assert {finding["resource_position"] for finding in findings} == {(5, 5)}
    assert {finding["station_position"] for finding in findings} == {(25, 25)}
