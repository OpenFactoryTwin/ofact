# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Tests for the ColumnMappingProposal special_handling validation.

This file is a unit test module for the copilot proposal filter: every
bare EventLogSpecialHandling token except the parameterized-only
EXTRACT_VALUE must survive validate(), while unknown entries are dropped
with a 0.10 confidence penalty each; the signed pd.Timedelta expression
form and the parameterized dict forms (GROUP_VALUES_EMBEDDING,
EXTRACT_VALUE) must be kept, and the handling field keeps using the
separate EventLogStandardHandling vocabulary.
Usage: pytest ofact/env/data_integration/tests/test_column_mapping_proposal.py
"""

import pytest

from ofact.env.data_integration.integration_assistant.proposal.proposal import (
    ColumnMappingProposal,
)
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogSpecialHandling,
)


def _proposal(special_handling: list) -> ColumnMappingProposal:
    return ColumnMappingProposal(
        external_column="External Column", special_handling=special_handling
    )


@pytest.mark.parametrize(
    "token",
    [
        member.string
        for member in EventLogSpecialHandling
        if member != EventLogSpecialHandling.EXTRACT_VALUE
    ],
    ids=[
        member.name
        for member in EventLogSpecialHandling
        if member != EventLogSpecialHandling.EXTRACT_VALUE
    ],
)
def test_bare_token_is_kept(token: str) -> None:
    proposal = _proposal([token])

    assert proposal.validate() == 0.0
    assert proposal.special_handling == [token]


def test_bare_extract_value_is_dropped() -> None:
    """EXTRACT_VALUE is parameterized-only; the bare token breaks the pipeline."""
    proposal = _proposal(["ffill", "EXTRACT_VALUE"])

    assert proposal.validate() == pytest.approx(-0.10)
    assert proposal.special_handling == ["ffill"]


def test_parameterized_extract_value_is_kept() -> None:
    entry = {"EXTRACT_VALUE": {"pattern": r"ø(\d+)", "type": "float"}}
    proposal = _proposal([entry])

    assert proposal.validate() == 0.0
    assert proposal.special_handling == [entry]


def test_parameterized_extract_value_without_parameters_is_dropped() -> None:
    proposal = _proposal(["ffill", {"EXTRACT_VALUE": {}}])

    assert proposal.validate() == pytest.approx(-0.10)
    assert proposal.special_handling == ["ffill"]


@pytest.mark.parametrize(
    "expression", ["+pd.Timedelta('30min')", "-pd.Timedelta('2h')"]
)
def test_timedelta_expression_is_kept(expression: str) -> None:
    proposal = _proposal([expression])

    assert proposal.validate() == 0.0
    assert proposal.special_handling == [expression]


def test_parameterized_group_values_embedding_is_kept() -> None:
    entry = {"GROUP_VALUES_EMBEDDING": {"similarity_threshold": 0.9}}
    proposal = _proposal([entry])

    assert proposal.validate() == 0.0
    assert proposal.special_handling == [entry]


@pytest.mark.parametrize(
    "entry",
    [
        "nonsense",
        5,
        ["ffill"],
        {"GROUP_VALUES": {"similarity_threshold": 0.9}},
        {"GROUP_VALUES_EMBEDDING": 5},
        {"GROUP_VALUES_EMBEDDING": {}, "ffill": None},
    ],
    ids=[
        "unknown_token",
        "non_string",
        "nested_list",
        "bare_token_with_parameters",
        "non_mapping_parameters",
        "multi_key_entry",
    ],
)
def test_invalid_entry_is_dropped_with_penalty(entry: object) -> None:
    proposal = _proposal(["ffill", entry])

    assert proposal.validate() == pytest.approx(-0.10)
    assert proposal.special_handling == ["ffill"]


def test_valid_handling_is_kept() -> None:
    proposal = ColumnMappingProposal(
        external_column="External Column", handling="Toggle"
    )

    assert proposal.validate() == 0.0
    assert proposal.handling == "Toggle"


def test_handling_still_uses_the_standard_handling_vocabulary() -> None:
    proposal = ColumnMappingProposal(
        external_column="External Column", handling="ffill"
    )

    assert proposal.validate() == pytest.approx(-0.20)
    assert proposal.handling is None
