# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test module for the current StateModel registry (T-0141).

Usage example:
    pytest -q ofact_ui/tests/modules/shared/test_current_state_model.py
"""

from pathlib import Path

import pytest

from ofact_ui.modules.shared import current_state_model as registry


@pytest.fixture(autouse=True)
def _empty_registry():
    registry.clear()
    yield
    registry.clear()


def test_unsaved_model_is_returned_by_its_ref():
    model = object()
    ref = registry.set_current(model, label="pipeline")
    assert ref.startswith(registry.UNSAVED_PREFIX)
    assert registry.get_current(ref) is model


def test_loaded_model_ref_is_the_file_name():
    ref = registry.set_current(object(), "t_shirt", "models/state/t_shirt.xlsx")
    assert ref == "t_shirt.xlsx"


def test_unknown_or_missing_ref_returns_none():
    registry.set_current(object(), "pipeline")
    assert registry.get_current("other.xlsx") is None
    assert registry.get_current(None) is None
    assert registry.describe("other.xlsx") is None


def test_new_model_replaces_the_previous_one():
    old_ref = registry.set_current(object(), "first")
    new_model = object()
    new_ref = registry.set_current(new_model, "second")
    assert registry.get_current(old_ref) is None
    assert registry.get_current(new_ref) is new_model


def test_two_unsaved_models_with_the_same_label_get_different_refs():
    first = registry.set_current(object(), "pipeline")
    second = registry.set_current(object(), "pipeline")
    assert first != second


def test_describe_reports_label_source_and_saved_flag():
    unsaved = registry.describe(registry.set_current(object(), "pipeline"))
    assert (unsaved.label, unsaved.source_path, unsaved.saved) == (
        "pipeline",
        None,
        False,
    )
    loaded = registry.describe(registry.set_current(object(), "t", "a/t.pkl"))
    assert (loaded.source_path, loaded.saved) == (Path("a/t.pkl"), True)


def test_mark_saved_switches_the_ref_to_the_file_name():
    model = object()
    ref = registry.set_current(model, "pipeline")
    new_ref = registry.mark_saved(ref, "models/state/generated.xlsx")
    assert new_ref == "generated.xlsx"
    assert registry.get_current(new_ref) is model
    assert registry.get_current(ref) is None
    assert registry.describe(new_ref).saved


def test_mark_saved_with_stale_ref_changes_nothing():
    ref = registry.set_current(object(), "pipeline")
    assert registry.mark_saved("stale", "x.xlsx") is None
    assert registry.describe(ref).saved is False


def test_get_current_ref_returns_the_ref_of_the_current_model():
    assert registry.get_current_ref() is None
    ref = registry.set_current(object(), "pipeline")
    assert registry.get_current_ref() == ref
