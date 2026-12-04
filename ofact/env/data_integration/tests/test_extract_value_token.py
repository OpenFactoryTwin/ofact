# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Pipeline wiring of the EXTRACT_VALUE token (token, mapping, preprocessing)."""

import numpy as np
import pandas as pd
import pytest

from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    DataEntryMapping,
)
from ofact.env.data_integration.preprocessing.preprocessing.preprocessing import (
    EventLogPreprocessing,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
    get_special_handling_options,
)

MACHINE = "Gewinde M176x4 mit Dichtung\n20°\nRohmaß ø190\n[WKZ]"
PROVIDE = "Bereitstellen\naller Lager- und Bestellteile"


def _mapping(identification, special_handling):
    return DataEntryMapping(
        external_name="Kurztext",
        identification=identification,
        state_model_class="PartType",
        state_model_attribute="feature",
        special_handling=special_handling,
    )


def test_token_is_offered():
    assert EventLogSpecialHandling.EXTRACT_VALUE.string == "EXTRACT_VALUE"
    assert "EXTRACT_VALUE" in get_special_handling_options()


def test_mapping_detects_token_and_parameters():
    parameters = {"pattern": r"ø(\d+)", "type": "int"}
    mapping = _mapping(1, ["ffill", {"EXTRACT_VALUE": parameters}])
    assert mapping.is_value_extraction()
    assert mapping.get_value_extraction_parameters() == parameters
    assert not mapping.is_value_grouping()
    bare = _mapping(2, ["EXTRACT_VALUE"])
    assert bare.is_value_extraction()
    assert bare.get_value_extraction_parameters() == {}
    assert not _mapping(3, None).is_value_extraction()


def test_preprocessing_extracts_per_mapping_column():
    diameter = _mapping(
        1, [{"EXTRACT_VALUE": {"pattern": r"ø\s*(\d+)", "type": "float"}}]
    )
    tool = _mapping(2, [{"EXTRACT_VALUE": {"pattern": r"\[WKZ\]", "type": "bool"}}])
    plain = _mapping(3, None)
    columns = [m.get_new_column_name() for m in (diameter, tool, plain)]
    texts = [MACHINE, PROVIDE, np.nan]
    event_log = pd.DataFrame({column: texts for column in columns})

    result = EventLogPreprocessing([diameter, tool, plain])._apply_value_extraction(
        event_log
    )

    assert result[columns[0]].iloc[0] == 190.0
    assert pd.isna(result[columns[0]].iloc[1])  # no match -> missing
    assert pd.isna(result[columns[0]].iloc[2])  # NaN stays NaN
    assert result[columns[1]].tolist()[:2] == [True, False]
    assert result[columns[2]].tolist()[:2] == [MACHINE, PROVIDE]


def test_preprocessing_rejects_missing_pattern():
    mapping = _mapping(1, ["EXTRACT_VALUE"])
    event_log = pd.DataFrame({mapping.get_new_column_name(): [MACHINE]})
    with pytest.raises(ValueError, match="EXTRACT_VALUE"):
        EventLogPreprocessing([mapping])._apply_value_extraction(event_log)


def test_preprocessing_rejects_invalid_pattern():
    mapping = _mapping(1, [{"EXTRACT_VALUE": {"pattern": "("}}])
    event_log = pd.DataFrame({mapping.get_new_column_name(): [MACHINE]})
    with pytest.raises(ValueError, match="compile"):
        EventLogPreprocessing([mapping])._apply_value_extraction(event_log)


# ── Mapper initialization parses the parameterized token (ADR 0014) ──────────


def _special_handling_column(raw) -> pd.Series:
    """Build a one-cell `special_handling` column like the mapping sheet."""
    return pd.Series({"special_handling": raw})


def test_parse_accepts_parameterized_extract_value():
    """The EXTRACT_VALUE dict form passes with its rule parameters intact."""
    from ofact.env.data_integration.mapper_initialization import _parse_special_handling

    raw = '[{"EXTRACT_VALUE": {"pattern": "\u00f8(\\\\d+)", "type": "float"}}]'
    parsed = _parse_special_handling(_special_handling_column(raw))
    assert parsed == [{"EXTRACT_VALUE": {"pattern": "\u00f8(\\d+)", "type": "float"}}]


def test_parse_rejects_empty_extract_value_parameters():
    """EXTRACT_VALUE is parameterized-only: an empty body fails loudly."""
    from ofact.env.data_integration.mapper_initialization import _parse_special_handling

    raw = '[{"EXTRACT_VALUE": {}}]'
    with pytest.raises(ValueError, match="parameterized-only"):
        _parse_special_handling(_special_handling_column(raw))


def test_parse_rejects_unknown_extract_value_parameter_keys():
    """A key outside ValueExtractionConfig fails loudly."""
    from ofact.env.data_integration.mapper_initialization import _parse_special_handling

    raw = '[{"EXTRACT_VALUE": {"pattern": "x", "nonsense_key": 1}}]'
    with pytest.raises(ValueError, match="Unknown EXTRACT_VALUE parameters"):
        _parse_special_handling(_special_handling_column(raw))
