# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test suite for the pipeline building blocks path resolution.

It covers ``_resolve_pipeline_building_blocks_path``: unset values fall back
to the packaged building-blocks yml, a ``${ROOT_DIR}`` token expands against
the repo root, absolute paths pass through and relative paths resolve
against the project folder.
Usage: pytest ofact/env/data_integration/tests/test_blocks_path_resolution.py
"""

import pandas as pd

from ofact.env.data_integration.mapper_initialization import (
    _resolve_pipeline_building_blocks_path,
)
from ofact.paths import ROOT_DIR, ROOT_DIR_TOKEN


def _general_df(value):
    """Build a one-row general DataFrame carrying the given blocks path."""
    return pd.DataFrame([{"Pipeline Building Blocks Path": value}])


def test_unset_value_falls_back_to_packaged_blocks_file():
    """A null or empty value resolves to the packaged pipeline_building_blocks.yaml."""
    resolved = _resolve_pipeline_building_blocks_path(
        _general_df(None), project_path="/nonexistent/project"
    )
    assert resolved.name == "pipeline_building_blocks.yaml"
    assert resolved.parent.name == "data_integration"


def test_root_dir_token_expands_against_the_repo_root():
    """A ${ROOT_DIR} token resolves to ROOT_DIR, not the project folder."""
    resolved = _resolve_pipeline_building_blocks_path(
        _general_df(
            f"{ROOT_DIR_TOKEN}/ofact/env/data_integration/pipeline_building_blocks.yaml"
        ),
        project_path="/nonexistent/project",
    )
    assert resolved == (
        ROOT_DIR / "ofact/env/data_integration/pipeline_building_blocks.yaml"
    )


def test_relative_value_resolves_against_the_project_folder(tmp_path):
    """A project-relative value stays relative to the project folder."""
    resolved = _resolve_pipeline_building_blocks_path(
        _general_df("models/generation/pipeline_building_blocks.yaml"),
        project_path=str(tmp_path),
    )
    assert resolved == (tmp_path / "models/generation/pipeline_building_blocks.yaml")
