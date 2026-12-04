# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""Unit tests for missing-value handling of process names in object collection.

This file is a test module for the process-name normalization that lets the
object-collection pipeline tolerate NaN/NaT/None entries in the process column.
Usage: pytest ofact/env/data_integration/tests/test_process_name_normalization.py
"""

import math

import pandas as pd

from ofact.env.data_integration.generation_and_integration.object_collection import (
    ObjectLevelPhase,
)


def test_nan_process_name_normalized_to_fallback():
    """A NaN process name is mapped to the fallback name."""
    assert (
        ObjectLevelPhase._normalize_process_name(math.nan, "Standard_src")
        == "Standard_src"
    )


def test_none_process_name_normalized_to_fallback():
    """A None process name is mapped to the fallback name."""
    assert (
        ObjectLevelPhase._normalize_process_name(None, "Standard_src") == "Standard_src"
    )


def test_nat_process_name_normalized_to_fallback():
    """A NaT process name is mapped to the fallback name."""
    assert (
        ObjectLevelPhase._normalize_process_name(pd.NaT, "Standard_src")
        == "Standard_src"
    )


def test_real_process_name_passes_through():
    """A real process name is returned unchanged."""
    assert (
        ObjectLevelPhase._normalize_process_name("Fertigdrehen", "Standard_src")
        == "Fertigdrehen"
    )
