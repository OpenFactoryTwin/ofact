# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Hermetic tests for the shared column value loader of the review modals."""

import sys
import types

import numpy as np
import pandas as pd
import pytest

from ofact_ui.modules.data_driven_model_generation.utils.column_values import (
    ColumnValuesError,
    ValuesCache,
    ident_key,
    load_column_values,
    run_cache_key,
)


class _Mapping:
    def __init__(self, identification, column):
        self.identification = identification
        self._column = column

    def get_new_column_name(self):
        return self._column


class _Adapter:
    def get_data(self, start, end):
        return pd.DataFrame({"Kurztext": ["Gewinde M176x4", np.nan, "ø190"]})


class _Preprocessor:
    def preprocess(self, raw_df, start_datetime, end_datetime):
        return raw_df


class _Standardization:
    def __init__(self, mappings):
        self.mappings = mappings

    def standardize(self, event_log_df, store):
        renamed = event_log_df.rename(columns={"Kurztext": "PartType_feature_7"})
        return renamed, None


def _install_pipeline_stubs(sources):
    init = types.ModuleType("ofact.env.data_integration.mapper_initialization")
    init.get_data_transformation_model = lambda path, project, mode: (
        sources,
        None,
        None,
        None,
    )
    raw = types.ModuleType(
        "ofact.env.data_integration.preprocessing.preprocessing.raw_preprocessing"
    )
    raw.AdapterToRawPreprocessorMapper = types.SimpleNamespace(
        get_preprocessor=lambda adapter: _Preprocessor()
    )
    sys.modules[init.__name__] = init
    sys.modules[raw.__name__] = raw


def _sources():
    return [
        {
            "name": "orders",
            "adapter": _Adapter(),
            "standardization_class": _Standardization,
            "data_entry_mappings": [_Mapping(7.0, "PartType_feature_7")],
        }
    ]


CONTEXT = {"identification": "7", "external": "Kurztext", "filepath": "cfg.yml"}


def test_ident_key_and_run_key():
    assert ident_key("7.0") == 7
    assert ident_key(float("nan")) is None
    assert run_cache_key(CONTEXT) == (7, "Kurztext", "cfg.yml", "")
    assert run_cache_key({}) is None


def test_values_cache_is_bounded_lru():
    cache = ValuesCache(maxsize=2)
    cache.put(("a",), ["1"])
    cache.put(("b",), ["2"])
    assert cache.get(("a",)) == ["1"]  # refreshes "a"
    cache.put(("c",), ["3"])  # evicts "b"
    assert cache.get(("b",)) is None
    assert cache.get(("a",)) == ["1"]
    cache.put(None, ["x"])
    assert cache.get(None) is None


def test_load_column_values():
    _install_pipeline_stubs(_sources())
    loaded = load_column_values(CONTEXT)
    assert loaded.source_name == "orders"
    assert loaded.column == "PartType_feature_7"
    assert loaded.values == ["Gewinde M176x4", "ø190"]


def test_load_column_values_errors():
    _install_pipeline_stubs(_sources())
    with pytest.raises(ColumnValuesError, match="not found"):
        load_column_values({**CONTEXT, "identification": 8})
    other = _sources()
    other[0]["data_entry_mappings"] = [_Mapping(7, "missing_column")]
    _install_pipeline_stubs(other)
    with pytest.raises(ColumnValuesError, match="not present"):
        load_column_values(CONTEXT)
