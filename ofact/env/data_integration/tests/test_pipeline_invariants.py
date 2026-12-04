# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file guards invariants of the model generation pipeline (E-023 F2, F3, F9, F10).

The pipeline runs once on a copy of the t_shirt Event Log (`orders.xlsx`,
`executions.xlsx`, `resource_layout.xlsx`) with its `pipeline_spec.yaml`.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_pipeline_invariants.py
"""

import re
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")

# the committed t_shirt spec opts into the availability review; this test is
# about the generation invariants, not about the review pause point, so the
# interactive key is stripped from the copied spec
_AVAILABILITY_KEY_LINE = re.compile(r"^  Availability Review:.*\n", re.MULTILINE)


def _strip_availability_review_key(spec_path: Path) -> None:
    spec_path.write_text(_AVAILABILITY_KEY_LINE.sub("", spec_path.read_text()))


@pytest.fixture(scope="module")
def integrated(tmp_path_factory):
    project = tmp_path_factory.mktemp("t_shirt")
    generation = project / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (project / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, project / "data" / name)
    for name in ("pipeline_spec.yaml", "subtype_review/subtype_overrides.yml"):
        shutil.copy(_T_SHIRT / "models" / "generation" / name, generation / name)
    _strip_availability_review_key(generation / "pipeline_spec.yaml")
    executor = create_step_executor(
        generation / "pipeline_spec.yaml",
        project,
        pipeline_type=PipelineType.MODEL_GENERATION,
    )
    state_model = executor.run_all()
    assert state_model is not None, "subtype review pending"
    return state_model


def _sheet(name: str) -> pd.DataFrame:
    return pd.read_excel(_T_SHIRT / "data" / f"{name}.xlsx")


def test_each_process_execution_is_listed_once(integrated):
    counts = Counter(
        process_execution.identification
        for process_execution in integrated.get_process_executions_list()
    )
    assert set(counts.values()) == {1}


def test_every_execution_row_becomes_a_process_execution(integrated):
    identifications = {
        pe.identification for pe in integrated.get_process_executions_list()
    }
    assert len(identifications) == len(_sheet("executions"))


def test_every_order_carries_the_dates_of_the_event_log(integrated):
    orders = _sheet("orders").set_index("Identifier")
    assert {
        int(order.identifier): (
            pd.Timestamp(order.delivery_date_planned),
            pd.Timestamp(order.delivery_date_actual),
        )
        for order in integrated.get_orders()
    } == {
        int(identifier): (row["Delivery Date Planned"], row["Delivery Date Actual"])
        for identifier, row in orders.iterrows()
    }


def test_enrichment_sources_create_no_process(integrated):
    names = {process.name for process in integrated.get_all_processes()}
    assert not {name for name in names if name.startswith("Standard")}
