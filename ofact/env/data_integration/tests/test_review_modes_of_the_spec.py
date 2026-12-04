# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests how the pipeline reads the review keys of its spec.

The keys 'Availability Review' and 'Process Time Model Review' exist only in a
YAML spec; an Excel data source model (e.g. of the tutorial) keeps both reviews
disabled instead of failing on its binary content.

Usage example:
    pytest -q ofact/env/data_integration/tests/test_review_modes_of_the_spec.py
"""

from ofact.env.data_integration.pipeline import (
    _availability_review_mode,
    _process_time_model_review_mode,
)


def test_an_excel_spec_disables_both_reviews(tmp_path):
    excel_spec = tmp_path / "dsm.xlsx"
    excel_spec.write_bytes(b"PK\x03\x04\xc3\x28 binary workbook")

    assert _availability_review_mode(excel_spec) is None
    assert _process_time_model_review_mode(excel_spec) is None


def test_a_missing_spec_disables_both_reviews(tmp_path):
    missing_spec = tmp_path / "spec.yaml"

    assert _availability_review_mode(missing_spec) is None
    assert _process_time_model_review_mode(missing_spec) is None


def test_a_yaml_spec_sets_the_review_modes(tmp_path):
    yaml_spec = tmp_path / "spec.yaml"
    yaml_spec.write_text(
        "general:\n"
        "  Availability Review: interactive\n"
        "  Process Time Model Review: auto\n"
    )

    assert _availability_review_mode(yaml_spec) == "interactive"
    assert _process_time_model_review_mode(yaml_spec) == "auto"
