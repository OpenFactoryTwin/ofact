# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the pipeline spec listing per data set (E-023 T-0196).

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_spec_files.py
"""

from pathlib import Path

from ofact_ui.modules.data_driven_model_generation.utils.pipeline_runner import (
    spec_label,
)
from ofact_ui.modules.data_driven_model_generation.utils.spec_files import (
    pipeline_spec_files,
    spec_options,
)


def _generation(tmp_path: Path) -> Path:
    generation = tmp_path / "models" / "generation"
    for name in (
        "pipeline_spec.yaml",
        "wsc.yml",
        "baseline/pipeline_spec.yaml",
        "changed_features/pipeline_spec.yaml",
        "subtype_review/subtype_overrides.yml",
        "baseline/subtype_review/subtype_overrides.yml",
    ):
        (generation / name).parent.mkdir(parents=True, exist_ok=True)
        (generation / name).write_text("general: {}\n")
    return generation


def test_specs_of_the_data_set_folders_are_listed(tmp_path):
    labels = [o["label"] for o in spec_options(_generation(tmp_path))]
    assert labels == [
        "pipeline_spec.yaml",
        "wsc.yml",
        "baseline/pipeline_spec.yaml",
        "changed_features/pipeline_spec.yaml",
    ]


def test_review_artifacts_are_no_specs(tmp_path):
    names = {f.name for f in pipeline_spec_files(_generation(tmp_path))}
    assert "subtype_overrides.yml" not in names


def test_missing_folder_lists_nothing(tmp_path):
    assert pipeline_spec_files(tmp_path / "nope") == []


def test_a_data_set_spec_is_named_after_its_folder(tmp_path):
    generation = _generation(tmp_path)
    assert spec_label(generation / "changed_features" / "pipeline_spec.yaml") == (
        "changed_features"
    )
    assert spec_label(generation / "pipeline_spec.yaml") == "pipeline_spec"
    assert spec_label(None) == "pipeline"
