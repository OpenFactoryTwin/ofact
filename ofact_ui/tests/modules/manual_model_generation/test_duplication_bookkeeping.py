# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that the duplication bookkeeping ends with its State Model (T-0314).

The bookkeeping was keyed by ``id(state_model)``: once a State Model was freed, a
new one could get the same id and inherit its duplications.

Usage example:
    pytest -q ofact_ui/tests/modules/manual_model_generation/test_duplication_bookkeeping.py
"""

import gc
from pathlib import Path

from ofact.twin.repository_services.persistence import deserialize_state_model
from ofact_ui.modules.manual_model_generation import resource_duplication as dup

_FACTORY = (
    Path(__file__).resolve().parents[4]
    / "projects/t_shirt/models/state/t_shirt_factory.xlsx"
)


def test_the_duplications_of_a_freed_state_model_are_dropped():
    state_model = deserialize_state_model(
        source_file_path=_FACTORY, deserialization_required=True
    )
    dup.duplications_of(state_model).append(("dtg_printer_ws", "dtg_printer2_ws"))
    entries = len(dup._DUPLICATIONS)

    del state_model
    gc.collect()

    assert len(dup._DUPLICATIONS) == entries - 1
