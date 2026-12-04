# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is a test module for the data-source name space default.

Data sources may omit or leave empty the ``name space`` field; the source
settings then fall back to ``static_model``. An explicitly set name space is
kept unchanged.

Usage: pytest ofact/env/data_integration/tests/test_name_space_default.py
"""

import pandas as pd

from ofact.env.data_integration.config import DEFAULT_NAME_SPACE, PipelineType
from ofact.env.data_integration.helper import new_data_source_entry
from ofact.env.data_integration.mapper_initialization import (
    _get_source_settings,
    _resolve_pipeline_building_blocks_path,
)


def _blocks_path() -> str:
    """Resolve the packaged pipeline building blocks file."""
    general_df = pd.DataFrame([{"Pipeline Building Blocks Path": None}])
    return str(
        _resolve_pipeline_building_blocks_path(general_df, project_path="/nonexistent")
    )


def _source_settings(name_space_value):
    """Build the source settings for one row with the given name space value."""
    row = pd.Series(
        {
            "source": "orders",
            "Adapter": "Excel",
            "path": "data/orders.xlsx",
            "sequence": 1,
            "name space": name_space_value,
        }
    )
    return _get_source_settings(
        data_source_entry=row,
        project_path="/nonexistent",
        column_mappings_df=pd.DataFrame(),
        pipeline_type=PipelineType.MODEL_GENERATION,
        pipeline_building_blocks_path=_blocks_path(),
    )


def test_unset_name_space_falls_back_to_the_default() -> None:
    for value in (None, float("nan"), ""):
        source_settings = _source_settings(value)

        assert source_settings["name_space"] == DEFAULT_NAME_SPACE


def test_missing_name_space_falls_back_to_the_default() -> None:
    row = pd.Series(
        {
            "source": "orders",
            "Adapter": "Excel",
            "path": "data/orders.xlsx",
            "sequence": 1,
        }
    )
    source_settings = _get_source_settings(
        data_source_entry=row,
        project_path="/nonexistent",
        column_mappings_df=pd.DataFrame(),
        pipeline_type=PipelineType.MODEL_GENERATION,
        pipeline_building_blocks_path=_blocks_path(),
    )

    assert source_settings["name_space"] == DEFAULT_NAME_SPACE


def test_explicit_name_space_is_kept() -> None:
    source_settings = _source_settings("erp")

    assert source_settings["name_space"] == "erp"


def test_new_data_source_entry_prefills_the_default_name_space() -> None:
    entry = new_data_source_entry("orders", adapter="Excel")

    assert entry["name space"] == DEFAULT_NAME_SPACE
