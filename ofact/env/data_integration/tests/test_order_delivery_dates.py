# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the Order delivery dates of the model generation pipeline (T-0199).

The pipeline runs on a copy of the t_shirt Event Log (`orders.xlsx`, `executions.xlsx`,
`resource_layout.xlsx`) with its `pipeline_spec.yaml`; single column mappings are
removed per test to reach the event-time fallbacks.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_order_delivery_dates.py
"""

import shutil
from pathlib import Path

import pandas as pd
import yaml

from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.pipeline import create_step_executor

_T_SHIRT = Path(__file__).resolve().parents[4] / "projects" / "t_shirt"
_DATA_FILES = ("executions.xlsx", "orders.xlsx", "resource_layout.xlsx")


def _integrate(tmp_path: Path, unmapped: tuple[str, ...] = ()) -> dict:
    """Run the pipeline on a t_shirt copy and return {order identifier: Order}.

    Args:
        tmp_path: Project folder of the copy.
        unmapped: External column names of `orders.xlsx` whose mapping is removed.
    """
    generation = tmp_path / "models" / "generation"
    (generation / "subtype_review").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    for name in _DATA_FILES:
        shutil.copy(_T_SHIRT / "data" / name, tmp_path / "data" / name)
    shutil.copy(
        _T_SHIRT / "models/generation/subtype_review/subtype_overrides.yml",
        generation / "subtype_review" / "subtype_overrides.yml",
    )
    spec = yaml.safe_load(
        (_T_SHIRT / "models/generation/pipeline_spec.yaml").read_text()
    )
    spec["columns"] = [
        column
        for column in spec["columns"]
        if not (column["source"] == "orders" and column["external"] in unmapped)
    ]
    # this test is about delivery dates, not about the review pause points:
    # strip the interactive review keys the t_shirt spec opts into
    spec.get("general", {}).pop("Availability Review", None)
    spec_path = generation / "pipeline_spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))

    executor = create_step_executor(
        spec_path, tmp_path, pipeline_type=PipelineType.MODEL_GENERATION
    )
    state_model = executor.run_all()
    assert state_model is not None, "subtype review pending"
    return {int(order.identifier): order for order in state_model.get_orders()}


def _orders_sheet() -> pd.DataFrame:
    return pd.read_excel(_T_SHIRT / "data" / "orders.xlsx").set_index("Identifier")


def _executions_sheet() -> pd.DataFrame:
    return pd.read_excel(_T_SHIRT / "data" / "executions.xlsx")


def test_planned_delivery_date_comes_from_the_mapped_column(tmp_path):
    orders = _integrate(tmp_path)
    planned = _orders_sheet()["Delivery Date Planned"]
    assert {
        identifier: pd.Timestamp(order.delivery_date_planned)
        for identifier, order in orders.items()
    } == {int(identifier): date for identifier, date in planned.items()}


def test_actual_delivery_date_comes_from_the_mapped_column(tmp_path):
    orders = _integrate(tmp_path)
    actual = _orders_sheet()["Delivery Date Actual"]
    assert {
        identifier: pd.Timestamp(order.delivery_date_actual)
        for identifier, order in orders.items()
    } == {int(identifier): date for identifier, date in actual.items()}


def test_actual_delivery_date_fallback_is_the_end_of_the_last_execution(tmp_path):
    orders = _integrate(tmp_path, unmapped=("Delivery Date Actual",))
    last_end = _executions_sheet().groupby("Order Identifier")["End Time"].max()
    assert {
        identifier: pd.Timestamp(order.delivery_date_actual)
        for identifier, order in orders.items()
    } == {int(identifier): end for identifier, end in last_end.items()}
