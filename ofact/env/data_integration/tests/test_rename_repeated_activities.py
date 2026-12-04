# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite of the repeated-activity renaming in the DFG mining.

A Process executed more than once within a case is a loop iteration; the
mining renames the second and later executions ("<name>_1", ...) so their
directly-follows edges cannot merge with the first execution's edges into a
cycle.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_rename_repeated_activities.py
"""

from datetime import datetime

import pandas as pd

from ofact.env.data_integration.refinement_and_update.static_model_update.process_model import (
    _rename_repeated_activities,
)


def _frame(rows):
    return pd.DataFrame(
        [
            {"case_id": case, "activity": activity, "timestamp": stamp}
            for case, activity, stamp in rows
        ]
    )


def test_second_execution_gets_suffix():
    df = _frame(
        [
            (1, "Bearbeiten", datetime(2026, 1, 1, 8)),
            (1, "Bearbeiten", datetime(2026, 1, 2, 8)),
        ]
    )
    result = _rename_repeated_activities(df)
    assert result["activity"].tolist() == ["Bearbeiten", "Bearbeiten_1"]


def test_first_execution_keeps_its_name():
    df = _frame(
        [
            (1, "Bearbeiten", datetime(2026, 1, 1, 8)),
            (2, "Bearbeiten", datetime(2026, 1, 1, 9)),
        ]
    )
    result = _rename_repeated_activities(df)
    # one execution per case: both keep their name
    assert result["activity"].tolist() == ["Bearbeiten", "Bearbeiten"]


def test_third_execution_counts_up():
    df = _frame(
        [
            (1, "Kontrolle", datetime(2026, 1, 1, 8)),
            (1, "Kontrolle", datetime(2026, 1, 2, 8)),
            (1, "Kontrolle", datetime(2026, 1, 3, 8)),
        ]
    )
    result = _rename_repeated_activities(df)
    assert result["activity"].tolist() == [
        "Kontrolle",
        "Kontrolle_1",
        "Kontrolle_2",
    ]


def test_other_cases_are_not_affected():
    df = _frame(
        [
            (1, "Bearbeiten", datetime(2026, 1, 1, 8)),
            (1, "Bearbeiten", datetime(2026, 1, 2, 8)),
            (2, "Bearbeiten", datetime(2026, 1, 1, 9)),
            (2, "Montage", datetime(2026, 1, 2, 9)),
        ]
    )
    result = _rename_repeated_activities(df)
    assert result["activity"].tolist() == [
        "Bearbeiten",
        "Bearbeiten_1",
        "Bearbeiten",
        "Montage",
    ]


def test_rows_are_sorted_by_case_and_time():
    df = _frame(
        [
            (1, "Montage", datetime(2026, 1, 2, 8)),
            (1, "Bearbeiten", datetime(2026, 1, 1, 8)),
        ]
    )
    result = _rename_repeated_activities(df)
    assert result["activity"].tolist() == ["Bearbeiten", "Montage"]


def test_input_frame_is_not_mutated():
    df = _frame(
        [
            (1, "Bearbeiten", datetime(2026, 1, 1, 8)),
            (1, "Bearbeiten", datetime(2026, 1, 2, 8)),
        ]
    )
    _rename_repeated_activities(df)
    assert df["activity"].tolist() == ["Bearbeiten", "Bearbeiten"]
