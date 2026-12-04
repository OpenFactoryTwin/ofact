# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the fallback Process "Standard<source>" of the model generation (T-0200).

A source with neither a process column nor ProcessExecutions only enriches objects of
other sources and creates no Process; a source with ProcessExecutions but without a
process column keeps the fallback Process.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_standard_process_fallback.py
"""

import pandas as pd

from ofact.env.data_integration.generation_and_integration.generation.sm_object_generation import (
    StateModelObjectGeneration,
)
from ofact.env.data_integration.cache import ObjectCacheAutoModelling
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.generation_and_integration.collection_context import (
    CollectionContext,
)
from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectLevelPhase,
)


def _built_process_names(df: pd.DataFrame, execution_id_column=None) -> list[str]:
    ctx = CollectionContext(source_name="enrichment")
    ctx.df = df
    ctx._col_execution_id = execution_id_column
    cache = ObjectCacheAutoModelling()
    ObjectLevelPhase(
        ctx, cache, StateModelObjectGeneration(), PipelineType.MODEL_GENERATION, ""
    )._build_processes()
    return [process.name for process in cache.get_objects_by_class("Process")]


def test_source_without_process_column_and_executions_creates_no_process():
    df = pd.DataFrame({"Identifier": [1, 2], "Delivery Date Planned": [None, None]})
    assert _built_process_names(df) == []


def test_source_with_executions_but_without_process_column_keeps_the_fallback():
    df = pd.DataFrame({"Execution ID": [1, 2], "Start Time": [None, None]})
    names = _built_process_names(df, execution_id_column="Execution ID")
    assert len(names) == 1 and names[0].startswith("Standardenrichment")
