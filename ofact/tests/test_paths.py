# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test suite for the ofact.paths path provider.

It covers the repo-root constants and the ``${ROOT_DIR}`` token round trip:
expansion of token-carrying configuration values against ``ROOT_DIR`` and
re-serialization of repo-root paths back into the portable token form.
Usage: pytest ofact/tests/test_paths.py
"""

from pathlib import Path

from ofact.paths import (
    ROOT_DIR,
    ROOT_DIR_TOKEN,
    expand_root_dir_token,
    to_root_dir_token,
)


def test_expand_replaces_token_with_root_dir():
    """A ${ROOT_DIR}-prefixed config value resolves below the repo root."""
    expanded = expand_root_dir_token(
        f"{ROOT_DIR_TOKEN}/ofact/env/data_integration/pipeline_building_blocks.yaml"
    )
    assert expanded == (
        ROOT_DIR / "ofact/env/data_integration/pipeline_building_blocks.yaml"
    )


def test_expand_leaves_token_free_values_unchanged():
    """Absolute, project-relative and blank values keep their content."""
    assert expand_root_dir_token("/etc/hosts") == Path("/etc/hosts")
    assert expand_root_dir_token("data/executions.xlsx") == Path("data/executions.xlsx")
    assert expand_root_dir_token("") == Path("")


def test_expand_replaces_every_token_occurrence():
    """Multiple tokens in one value all expand, not only the first."""
    expanded = expand_root_dir_token(f"{ROOT_DIR_TOKEN}/a/{ROOT_DIR_TOKEN}/b")
    assert expanded == Path(f"{ROOT_DIR}/a/{ROOT_DIR}/b")


def test_to_token_expresses_repo_paths_portably():
    """An absolute path under ROOT_DIR serializes with the token."""
    assert to_root_dir_token(ROOT_DIR / "projects" / "tk_uhde") == (
        f"{ROOT_DIR_TOKEN}/projects/tk_uhde"
    )


def test_to_token_keeps_outside_and_relative_paths_plain():
    """Paths outside the repo root and relative paths stay plain strings."""
    assert to_root_dir_token("/etc/hosts") == "/etc/hosts"
    assert to_root_dir_token("data/executions.xlsx") == "data/executions.xlsx"


def test_round_trip_preserves_the_token_form():
    """expand -> to_token reproduces the original token-carrying value."""
    token_form = f"{ROOT_DIR_TOKEN}/projects/bicycle_world"
    assert to_root_dir_token(expand_root_dir_token(token_form)) == token_form


def test_round_trip_passes_token_through_save_and_load():
    """A value that already carries the token survives save and load."""
    assert to_root_dir_token(token_form := f"{ROOT_DIR_TOKEN}/ofact") == token_form
    assert expand_root_dir_token(token_form).is_absolute()
