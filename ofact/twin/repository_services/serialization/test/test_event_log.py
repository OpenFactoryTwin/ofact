# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the OCEL export of a StateModel (ADR 0042, T-0198).

The fixture is the simulated t_shirt Dynamic State Model
(`projects/t_shirt/results/t_shirt_factory.pkl`); the round trip integrates the export
with the t_shirt `pipeline_spec.yaml`.

Usage example:
    pytest -q ofact/twin/repository_services/serialization/test/test_event_log.py
"""

import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor
from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
)
from ofact.twin.repository_services.serialization.event_log import (
    get_event_log_tables,
    write_event_log,
)
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

_T_SHIRT = Path(__file__).resolve().parents[5] / "projects" / "t_shirt"


@pytest.fixture(scope="module")
def simulated():
    return deserialize_state_model(
        str(_T_SHIRT / "results" / "t_shirt_factory.pkl"), dynamics=True
    )


def test_columns_equal_the_pipeline_input_files(simulated):
    orders, executions = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    for table, name in ((orders, "orders"), (executions, "executions")):
        reference = pd.read_excel(_T_SHIRT / "data" / f"{name}.xlsx")
        assert list(table.columns) == list(reference.columns)


def test_only_actual_process_executions_are_exported(simulated):
    _, executions = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    actual = simulated.get_process_executions_list(
        event_type=ProcessExecutionTypes.ACTUAL
    )
    assert sorted(executions["Process Execution ID"]) == sorted(
        pe.identification for pe in actual
    )


def test_tables_are_identical_for_the_same_state_model(simulated):
    first = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    second = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    assert all(a.equals(b) for a, b in zip(first, second))


def test_resource_0_is_the_main_resource(simulated):
    _, executions = get_event_log_tables(simulated, ProcessExecutionTypes.ACTUAL)
    assert (executions["Resource 0"] == executions["Main Resource"]).all()


def test_write_never_overwrites_existing_files(simulated, tmp_path):
    write_event_log(simulated, tmp_path)
    with pytest.raises(FileExistsError):
        write_event_log(simulated, tmp_path)


def _round_trip(simulated, tmp_path):
    """Write the OCEL and integrate it with the t_shirt pipeline spec."""
    orders_file, executions_file, _ = write_event_log(
        simulated, tmp_path / "data" / "ocel"
    )
    generation = tmp_path / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    shutil.copy(_T_SHIRT / "data" / "resource_layout.xlsx", tmp_path / "data")
    spec = yaml.safe_load(
        (_T_SHIRT / "models/generation/pipeline_spec.yaml").read_text()
    )
    paths = {"orders": orders_file, "executions": executions_file}
    for source in spec["data_sources"]:
        if source["source"] in paths:
            source["path"] = str(paths[source["source"]].relative_to(tmp_path))
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))

    executor = create_step_executor(
        spec_path, tmp_path, pipeline_type=PipelineType.MODEL_GENERATION
    )
    integrated = executor.run_all()
    if integrated is None:
        executor.approve_subtype_review()
        integrated = executor.run_all()
    return integrated, pd.read_excel(executions_file)


def _process_names(names) -> set[str]:
    return {name.replace(" name", "").replace("_vap", "") for name in names}


def test_export_integrates_with_the_pipeline(simulated, tmp_path):
    integrated, executions = _round_trip(simulated, tmp_path)
    assert len(integrated.get_orders()) == len(simulated.get_orders())
    integrated_names = _process_names(
        pe.process.name for pe in integrated.get_process_executions_list()
    )
    assert integrated_names <= _process_names(executions["Process Name"])


def test_every_exported_execution_is_integrated(simulated, tmp_path):
    integrated, executions = _round_trip(simulated, tmp_path)
    identifications = {
        pe.identification for pe in integrated.get_process_executions_list()
    }
    assert len(identifications) == len(executions)
