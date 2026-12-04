# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test module for the shared project discovery helpers.

Usage example:
    pytest -q ofact_ui/tests/modules/shared/test_project_discovery.py
"""

import pytest

from ofact_ui.modules.shared import project_discovery


@pytest.fixture()
def projects_base(tmp_path):
    return tmp_path / "projects"


# ── sanitize_project_name ─────────────────────────────────────────────────────
def test_sanitize_strips_and_underscores_spaces():
    assert project_discovery.sanitize_project_name("  My Project 1 ") == "My_Project_1"


def test_sanitize_rejects_empty_name():
    with pytest.raises(ValueError):
        project_discovery.sanitize_project_name("   ")


def test_sanitize_rejects_dotted_and_underscore_prefix():
    with pytest.raises(ValueError):
        project_discovery.sanitize_project_name(".hidden")
    with pytest.raises(ValueError):
        project_discovery.sanitize_project_name("_private")


@pytest.mark.parametrize("char", list('/\\:*?"<>|'))
def test_sanitize_rejects_path_breaking_chars(char):
    with pytest.raises(ValueError):
        project_discovery.sanitize_project_name(f"bad{char}name")


# ── create_project ───────────────────────────────────────────────────────────
def test_create_project_builds_mandatory_folders(projects_base):
    project_dir = project_discovery.create_project(projects_base, "My Factory")

    assert project_dir == projects_base / "My_Factory"
    for folder in (
        "data",
        "models",
        "models/agents",
        "models/generation",
        "models/state",
    ):
        assert (project_dir / folder).is_dir()


def test_created_project_appears_in_scan_options(projects_base):
    project_discovery.create_project(projects_base, "demo_plant")

    values = [o["value"] for o in project_discovery.scan_project_options(projects_base)]
    assert "demo_plant" in values


def test_create_project_rejects_existing_project(projects_base):
    project_discovery.create_project(projects_base, "demo_plant")

    with pytest.raises(ValueError, match="already exists"):
        project_discovery.create_project(projects_base, "demo_plant")


def test_create_project_rejects_invalid_name(projects_base):
    with pytest.raises(ValueError):
        project_discovery.create_project(projects_base, "../escape")


def test_new_project_option_is_scan_sentinel():
    assert project_discovery.NEW_PROJECT_OPTION["value"] == (
        project_discovery.NEW_PROJECT_VALUE
    )
