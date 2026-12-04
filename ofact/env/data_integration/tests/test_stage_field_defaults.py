# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is a test module for the data-source stage-field defaults.

Raw Preprocessing derives its preprocessor from the adapter type
(step_executor) — no per-source building block exists. The dead
"Raw Preprocesssing" stage field and the process_minings YAML section are
gone; Standardization and Preprocessing keep their first-key defaults.

Usage: pytest ofact/env/data_integration/tests/test_stage_field_defaults.py
"""

from ofact.env.data_integration.config import META_PIPELINE_CONFIG, SRC_COLS
from ofact.env.data_integration.helper import (
    load_stage_field_defaults,
    new_data_source_entry,
)


def test_src_cols_do_not_contain_the_dead_raw_preprocessing_field() -> None:
    assert "Raw Preprocesssing" not in SRC_COLS


def test_building_blocks_have_no_process_mining_section() -> None:
    assert "process_minings" not in META_PIPELINE_CONFIG


def test_stage_field_defaults_cover_standardization_and_preprocessing_only() -> None:
    assert load_stage_field_defaults() == {
        "Standardization": "EventLogStandardization",
        "Preprocessing": "Preprocessing",
    }


def test_new_data_source_entry_skips_the_raw_preprocessing_field() -> None:
    entry = new_data_source_entry("orders", adapter="Excel")

    assert "Raw Preprocesssing" not in entry
    assert entry["Standardization"] == "EventLogStandardization"
    assert entry["Preprocessing"] == "Preprocessing"
