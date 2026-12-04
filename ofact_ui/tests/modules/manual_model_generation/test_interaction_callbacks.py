# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite of the level 3 interaction callbacks (step 6).

Importing ``callbacks.py`` registers all callbacks on the shared Dash app, so
collection doubles as a registration check. Callback bodies stay free of
``dash.ctx`` and are called as plain functions; the one ``dash.ctx`` consumer
(``open_edit_modal``) is covered through its payload builder
``build_edit_modal``. Mutating tests build their own state model via
``control_adaption.new_state_model`` in a tmp project (fast empty ``.pkl``
instead of re-deserializing the t_shirt workbook) and reset the control
afterwards.

Usage example:
    pytest ofact_ui/tests/modules/manual_model_generation -q
"""

from __future__ import annotations

import sys
import types

import dash
import pytest
from dash.exceptions import PreventUpdate

from ofact_ui.modules.manual_model_generation import callbacks, process_editing
from ofact_ui.modules.manual_model_generation.callbacks import (
    apply_edit,
    build_edit_modal,
    cascade_target_options,
    close_edit_modal,
    on_create_state_model,
    on_state_model_selected,
    open_unsaved_popup,
    replay_pending_state_model_action,
    open_context_menu,
    save_state_model,
    show_node_info,
    toggle_new_panel,
    update_state_model_options,
)
from ofact_ui.modules.manual_model_generation.control_adaption import control_adaption
from ofact_ui.modules.data_driven_model_generation.dash_app import app
from ofact_ui.modules.shared.state.store import STORE_STATE_MODEL_REF
from styles import COL_DANGER

PROJECT_DIR_NAME = "proj"


# ── Local helpers (no cross-test imports; step 2 dummy pattern) ───────────────


def _make_vap(name):
    """Build a real ValueAddedProcess with unset controllers (dummy pattern)."""
    from ofact.twin.state_model.processes import ValueAddedProcess

    return ValueAddedProcess(
        name=name,
        lead_time_controller=None,
        transition_controller=None,
        quality_controller=None,
        transformation_controller=None,
        resource_controller=None,
        feature=None,
        predecessors=[],
        successors=[],
    )


def _fake_missing_state_model(monkeypatch):
    """Make ``get_state_model`` return None without importing MG pipelines."""
    monkeypatch.setattr(control_adaption, "_state_model", None)

    class _NoModelState:
        def get_state_model(self):
            return None

    fake_module = types.ModuleType(
        "ofact_ui.modules.data_driven_model_generation.control_generation"
    )
    fake_module.control_generation = _NoModelState()
    monkeypatch.setitem(
        sys.modules,
        "ofact_ui.modules.data_driven_model_generation.control_generation",
        fake_module,
    )


def _assert_error_span(item, text: str) -> None:
    """Assert *item* is the danger-coloured message span with *text*."""
    assert item.style["color"] == COL_DANGER
    assert item.children == text


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def adaption_project(tmp_path, monkeypatch):
    """Tmp project under a tmp projects base, bound to the callbacks module."""
    project = tmp_path / PROJECT_DIR_NAME
    (project / "models" / "state").mkdir(parents=True)
    monkeypatch.setattr(callbacks, "find_projects_base", lambda: tmp_path)
    yield project
    control_adaption.reset()


@pytest.fixture
def mad_model(adaption_project):
    """Fresh MAD state model with independent processes ``a``, ``b``, ``c``."""
    assert control_adaption.new_state_model("mad_test", str(adaption_project)) == "ok"
    model = control_adaption.get_state_model()
    from ofact.twin.state_model.processes import Process, ValueAddedProcess

    model.processes = {
        Process: [],
        ValueAddedProcess: [_make_vap("a"), _make_vap("b"), _make_vap("c")],
    }
    yield model


@pytest.fixture
def grouped_model(mad_model):
    """Model where process ``a`` has the predecessor groups ``[(b,), (c,), ()]``."""
    a = process_editing.find_process(mad_model, "a")
    b = process_editing.find_process(mad_model, "b")
    c = process_editing.find_process(mad_model, "c")
    a.predecessors = [(b,), (c,), ()]
    return mad_model


# ── Registration (documented duplicate-writer schema) ─────────────────────────


class TestInteractionCallbackRegistration:
    """Step 6 outputs register with exactly the planned writer counts.

    The shared header made the level 3 picker the single writer of the
    picker cluster (options/value), the msg line and the shared
    state-model reference; the retired nav-grid picker callbacks are
    gone, so no ``allow_duplicate`` second writers exist for them. The
    remaining duplicates (refresh store, msg line, ctx menu, modal)
    follow the documented duplicate-writer schema.
    """

    def _outputs_with(self, needle: str) -> list:
        return [e for e in app._callback_list if needle in e["output"]]

    def test_msg_children_has_seven_writers(self):
        # T-0248: the deferred-switch replay watcher writes a seventh msg
        assert len(self._outputs_with("mg-ma-msg.children")) == 7

    def test_store_refresh_has_two_writers(self):
        assert len(self._outputs_with("mg-ma-store-refresh.data")) == 2

    def test_state_model_ref_has_single_plain_writer(self):
        """Other pages may set the current StateModel only as
        ``allow_duplicate`` writers (ADR 0026 rule 7, T-0131)."""
        needle = f"{STORE_STATE_MODEL_REF}.data"
        entries = self._outputs_with(needle)
        plain = [e for e in entries if f"{needle}@" not in e["output"]]
        assert len(plain) == 1

    def test_nav_grid_selection_has_single_writer(self):
        entries = self._outputs_with("mg-nav-grid-selection.children")
        assert len(entries) == 1
        assert "@" not in entries[0]["output"]

    def test_dd_options_and_value_have_single_plain_writers(self):
        """Only the options callback owns the picker; the create flow only
        re-lists/selects, T-0248 adds the loader's dirty bounce (value) and
        the deferred-create replay (options + value) — all
        ``allow_duplicate`` writers."""
        expected = {"options": 3, "value": 4}
        for prop in ("options", "value"):
            needle = f"mg-ma-dd-state-model.{prop}"
            entries = self._outputs_with(needle)
            plain = [e for e in entries if f"{needle}@" not in e["output"]]
            assert len(entries) == expected[prop]
            assert len(plain) == 1

    def test_ctx_menu_style_has_three_writers(self):
        assert len(self._outputs_with("mg-ma-ctx-menu.style")) == 3

    def test_modal_edit_style_has_three_writers(self):
        assert len(self._outputs_with("mg-ma-modal-edit.style")) == 3

    def test_store_rc_has_two_clientside_writers(self):
        entries = self._outputs_with("mg-ma-store-rc.data")
        assert len(entries) == 2
        assert all(e["clientside_function"] for e in entries)

    def test_store_rc_setup_js_resolves_inner_plotly_div(self):
        """Dash 4 wraps the Plotly div; the setup must not wait on the wrapper.

        Element with the component id is only a wrapper: waiting for its
        ``_fullLayout`` never terminates and the listeners never attach.
        """
        script = next(s for s in app._inline_scripts if "mg-ma-process-network" in s)
        assert "querySelector('.js-plotly-plot')" in script
        assert "host.addEventListener('contextmenu'" in script
        assert "_fullLayout" not in script

    def test_store_refresh_keeps_single_input_writer(self):
        entries = [
            e
            for e in app._callback_list
            if any(
                i["id"] == "mg-ma-store-refresh" and i["property"] == "data"
                for i in e["inputs"]
            )
        ]
        assert len(entries) == 1

    def test_process_model_tile_registers_duplicate_url_pathname_writer(self):
        entries = [
            e
            for e in app._callback_list
            if "url.pathname" in e["output"]
            and any(
                '"mg-nav-sub-button"' in str(i["id"])
                and '"index":["ALL"]' in str(i["id"])
                and i["property"] == "n_clicks"
                for i in e["inputs"]
            )
        ]
        assert len(entries) == 1
        assert "@" in entries[0]["output"]


# ── StateModel picker options ────────────────────────────────────────────────


class TestUpdateStateModelOptions:
    """The picker lists the project's files plus the *__new__* row.

    A shared ref naming one of the files preselects it; it never
    triggers the *__new__* sentinel or restores files from other
    projects.
    """

    @pytest.mark.parametrize("project_value", [None, ""])
    def test_without_project_only_hint(self, project_value):
        options, value, msg = update_state_model_options(project_value, None)
        assert options == [] and value is None
        assert msg == "Select a project first (sidebar project picker)."

    def test_missing_project_dir_keeps_sentinel_row(self, monkeypatch, tmp_path):
        monkeypatch.setattr(callbacks, "find_projects_base", lambda: tmp_path)
        options, value, msg = update_state_model_options("ghost", None)
        assert options == [callbacks._NEW_OPTION]
        assert value is None
        assert msg == "Project directory not found: ghost"

    def test_files_sorted_before_new_option_without_autoselect(
        self, monkeypatch, tmp_path
    ):
        state_dir = tmp_path / "proj" / "models" / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "b_model.xlsx").write_text("x")
        (state_dir / "a_model.pkl").write_bytes(b"x")
        monkeypatch.setattr(callbacks, "find_projects_base", lambda: tmp_path)
        options, value, msg = update_state_model_options("proj", None)
        assert [o["value"] for o in options] == [
            "a_model.pkl",
            "b_model.xlsx",
            callbacks._NEW_VALUE,
        ]
        assert value is None
        assert msg == ""

    def test_shared_ref_preselects_loaded_file(self, monkeypatch, tmp_path):
        state_dir = tmp_path / "proj" / "models" / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "a_model.pkl").write_bytes(b"x")
        monkeypatch.setattr(callbacks, "find_projects_base", lambda: tmp_path)
        _, value, msg = update_state_model_options("proj", "a_model.pkl")
        assert value == "a_model.pkl"
        assert msg == ""

    def test_ref_preselect_with_sentinel_present_no_implicit_first_file(
        self, monkeypatch, tmp_path
    ):
        state_dir = tmp_path / "proj" / "models" / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "a_model.pkl").write_bytes(b"x")
        (state_dir / "b_model.pkl").write_bytes(b"x")
        monkeypatch.setattr(callbacks, "find_projects_base", lambda: tmp_path)
        options, value, msg = update_state_model_options("proj", "b_model.pkl")
        assert options[-1]["value"] == callbacks._NEW_VALUE
        assert value == "b_model.pkl"
        assert msg == ""

    def test_stale_ref_selects_nothing(self, monkeypatch, tmp_path):
        state_dir = tmp_path / "proj" / "models" / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "a_model.pkl").write_bytes(b"x")
        monkeypatch.setattr(callbacks, "find_projects_base", lambda: tmp_path)
        _, value, _ = update_state_model_options("proj", "gone.pkl")
        assert value is None


class TestToggleNewPanel:
    """The inline create row follows the *__new__* sentinel."""

    def test_sentinel_shows_panel(self):
        assert toggle_new_panel(callbacks._NEW_VALUE)["display"] == "flex"

    def test_any_other_value_hides_panel(self):
        assert toggle_new_panel("model.pkl")["display"] == "none"
        assert toggle_new_panel(None)["display"] == "none"


# ── Loading and creating state models ────────────────────────────────────────


class TestOnStateModelSelected:
    """Picking a file loads it, bumps the refresh signal, publishes the ref."""

    @pytest.mark.parametrize("file_name", [None, callbacks._NEW_VALUE])
    def test_guard_values_do_not_load(self, file_name):
        with pytest.raises(PreventUpdate):
            on_state_model_selected(file_name, "proj", None, None, None, None)

    def test_without_project_reports_error(self):
        refresh, msg, ref, _b, _p, _l = on_state_model_selected(
            "m.pkl", None, None, None, None, None
        )
        assert refresh is dash.no_update
        _assert_error_span(msg, "Select a project first.")
        assert ref is dash.no_update

    def test_missing_file_reports_error(self, adaption_project):
        refresh, msg, ref, _b, _p, _l = on_state_model_selected(
            "ghost.pkl", PROJECT_DIR_NAME, None, None, None, None
        )
        assert refresh is dash.no_update
        _assert_error_span(msg, "File not found: ghost.pkl")
        assert ref is dash.no_update

    def test_broken_pkl_reports_error(self, adaption_project):
        (adaption_project / "models" / "state" / "broken.pkl").write_bytes(b"junk")
        refresh, msg, ref, _b, _p, _l = on_state_model_selected(
            "broken.pkl", PROJECT_DIR_NAME, None, None, None, None
        )
        assert refresh is dash.no_update
        assert msg.style["color"] == COL_DANGER
        assert isinstance(msg.children, str) and msg.children
        assert ref is dash.no_update

    def test_select_loads_model_bumps_refresh_and_publishes_ref(self, adaption_project):
        assert (
            control_adaption.new_state_model("sm", str(adaption_project)) == "ok"
        )  # double-load accepted (plan deviations)
        refresh, msg, ref, _b, _p, loaded = on_state_model_selected(
            "sm.pkl", PROJECT_DIR_NAME, None, None, None, None
        )
        assert isinstance(refresh, float) and refresh > 0
        assert msg == "Loaded sm.pkl"
        assert ref == "sm.pkl"
        assert control_adaption.get_state_model() is not None
        assert loaded == "sm.pkl"


class TestOnStateModelSelectedUnsavedGuard:
    """While a surface is dirty the pick is deferred (ADR 0049)."""

    def test_dirty_pick_bounces_and_defers_without_loading(self, adaption_project):
        refresh, msg, ref, bounce, pending, loaded = on_state_model_selected(
            "fresh.pkl",
            PROJECT_DIR_NAME,
            {"mg-ma-btn-save": True},
            "old.pkl",
            [{"label": "old", "value": "old.pkl"}],
            "old.pkl",
        )
        assert refresh is dash.no_update and msg is dash.no_update
        assert ref is dash.no_update and loaded is dash.no_update
        assert bounce == "old.pkl"
        assert pending == {
            "kind": "action",
            "action": "mg-ma-load",
            "file": "fresh.pkl",
        }

    def test_dirty_pick_bounces_to_none_when_ref_is_no_option(self):
        _, _, _, bounce, _, _ = on_state_model_selected(
            "fresh.pkl",
            PROJECT_DIR_NAME,
            {"mg-ma-btn-save": True},
            "unsaved:beyond:3",
            [{"label": "old", "value": "old.pkl"}],
            "old.pkl",
        )
        assert bounce is None

    def test_picking_the_loaded_file_never_reloads(self):
        with pytest.raises(PreventUpdate):
            on_state_model_selected(
                "old.pkl",
                PROJECT_DIR_NAME,
                {"mg-ma-btn-save": True},
                "old.pkl",
                [],
                "old.pkl",
            )


class TestOnCreateStateModel:
    """Create writes the file, selects it and lets the cascade load it."""

    def test_empty_name_is_rejected_without_writing(self, adaption_project):
        options, value, msg, input_value, _p = on_create_state_model(
            1, "  ", "proj", None
        )
        assert options is dash.no_update and value is dash.no_update
        _assert_error_span(msg, "Enter a state model name first.")
        assert input_value is dash.no_update
        assert process_editing.list_state_model_files(str(adaption_project)) == []

    def test_empty_name_hint_wins_over_missing_project(self):
        _, _, msg, _, _p = on_create_state_model(1, "", None, None)
        _assert_error_span(msg, "Enter a state model name first.")

    def test_without_project_reports_error(self):
        _, _, msg, _, _p = on_create_state_model(1, "fresh", None, None)
        _assert_error_span(msg, "Select a project first.")

    def test_create_writes_file_selects_and_clears_input(self, adaption_project):
        options, value, msg, input_value, _p = on_create_state_model(
            1, "fresh", PROJECT_DIR_NAME, None
        )
        assert value == "fresh.pkl"
        assert "fresh.pkl" in [o["value"] for o in options]
        assert msg == "Created fresh.pkl"
        assert input_value == ""
        assert (adaption_project / "models" / "state" / "fresh.pkl").is_file()
        assert control_adaption.get_state_model() is not None

    def test_dirty_create_defers_without_writing(self, adaption_project):
        options, value, msg, input_value, pending = on_create_state_model(
            1, "fresh", PROJECT_DIR_NAME, {"mg-ma-btn-save": True}
        )
        assert options is dash.no_update and value is dash.no_update
        assert msg is dash.no_update and input_value is dash.no_update
        assert pending == {
            "kind": "action",
            "action": "mg-ma-create",
            "name": "fresh",
        }
        assert process_editing.list_state_model_files(str(adaption_project)) == []

    def test_create_keeps_explicit_pkl_suffix(self, adaption_project):
        _, value, _, _, _p = on_create_state_model(
            1, "weird.pkl", PROJECT_DIR_NAME, None
        )
        assert value == "weird.pkl"
        assert (adaption_project / "models" / "state" / "weird.pkl").is_file()


# ── Right-click context menu ─────────────────────────────────────────────────


class TestOpenContextMenu:
    """The menu opens at the cursor only for existing processes."""

    def test_none_payload_prevents_update(self, mad_model):
        with pytest.raises(PreventUpdate):
            open_context_menu(None)

    def test_payload_without_name_prevents_update(self, mad_model):
        with pytest.raises(PreventUpdate):
            open_context_menu({"x": 5, "y": 5})

    def test_missing_model_prevents_update(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        with pytest.raises(PreventUpdate):
            open_context_menu({"cd": ["a"], "x": 1, "y": 2})

    def test_unknown_process_prevents_update(self, mad_model):
        with pytest.raises(PreventUpdate):
            open_context_menu({"cd": ["ghost"], "x": 1, "y": 2})

    def test_menu_opens_at_cursor_position(self, mad_model):
        style = open_context_menu({"cd": ["a"], "x": 12, "y": 34})
        assert style["display"] == "block"
        assert style["left"] == "12px" and style["top"] == "34px"
        assert style["position"] == "fixed" and style["zIndex"] == "1100"

    def test_scalar_customdata_also_opens_menu(self, mad_model):
        assert open_context_menu({"cd": "a", "x": 0, "y": 0})["display"] == "block"


# ── Edit modal payload (dropdown matrix) ─────────────────────────────────────


class TestBuildEditModal:
    """``build_edit_modal`` maps every action onto the dropdown matrix."""

    def test_missing_model_yields_error(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        assert "error" in build_edit_modal("add_successor", {"cd": ["a"]})

    def test_missing_payload_yields_error(self, mad_model):
        assert build_edit_modal("add_successor", None) == {
            "error": "No process under the cursor"
        }

    def test_unknown_process_yields_error(self, mad_model):
        assert build_edit_modal("add_successor", {"cd": ["ghost"]}) == {
            "error": "Process not found: ghost"
        }

    def test_add_successor_payload(self, mad_model):
        payload = build_edit_modal("add_successor", {"cd": ["a"]})
        assert payload["title"] == "Add successor — a"
        assert [o["value"] for o in payload["target_options"]] == ["b", "c"]
        assert payload["target_value"] is None
        assert payload["target_style"] is callbacks._DD_SHOW
        assert payload["target_multi"] is False and payload["target_clearable"] is False
        assert payload["group_options"] == []
        assert payload["group_style"]["display"] == "none"
        assert payload["group_value"] is None
        assert payload["pending"] == {"action": "add_successor", "process": "a"}

    def test_delete_successor_lists_only_existing_successors(self, mad_model):
        process_editing.find_process(mad_model, "a").successors.append(
            process_editing.find_process(mad_model, "b")
        )
        payload = build_edit_modal("delete_successor", {"cd": ["a"]})
        assert payload["title"] == "Delete successor — a"
        assert [o["value"] for o in payload["target_options"]] == ["b"]

    def test_add_predecessor_group_is_multi_and_clearable(self, mad_model):
        payload = build_edit_modal("add_predecessor_group", {"cd": ["a"]})
        assert payload["target_multi"] is True and payload["target_clearable"] is True
        assert [o["value"] for o in payload["target_options"]] == ["b", "c"]
        assert payload["group_style"]["display"] == "none"

    def test_delete_predecessor_group_lists_groups(self, grouped_model):
        payload = build_edit_modal("delete_predecessor_group", {"cd": ["a"]})
        assert [o["value"] for o in payload["group_options"]] == [0, 1, 2]
        assert [o["label"] for o in payload["group_options"]] == [
            "Group 0: b",
            "Group 1: c",
            "Group 2: (empty group)",
        ]
        assert payload["group_value"] == 0
        assert payload["group_style"] is callbacks._DD_SHOW
        assert payload["target_style"]["display"] == "none"
        assert payload["target_style"]["display"] == "none"
        assert payload["target_options"] == []

    def test_add_predecessor_to_group_defaults_to_first_group(self, grouped_model):
        payload = build_edit_modal("add_predecessor_to_group", {"cd": ["a"]})
        assert payload["group_value"] == 0
        assert payload["target_multi"] is False
        assert [o["value"] for o in payload["target_options"]] == ["c"]

    def test_remove_predecessor_from_group_lists_members(self, grouped_model):
        payload = build_edit_modal("remove_predecessor_from_group", {"cd": ["a"]})
        assert [o["value"] for o in payload["target_options"]] == ["b"]


class TestCascadeTargetOptions:
    """The group dropdown cascades into the target dropdown."""

    def test_without_pending_prevents_update(self, grouped_model):
        with pytest.raises(PreventUpdate):
            cascade_target_options(0, None)

    def test_non_member_action_prevents_update(self, grouped_model):
        with pytest.raises(PreventUpdate):
            cascade_target_options(0, {"action": "add_successor", "process": "a"})

    def test_missing_model_prevents_update(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        with pytest.raises(PreventUpdate):
            cascade_target_options(
                0, {"action": "add_predecessor_to_group", "process": "a"}
            )

    def test_missing_process_prevents_update(self, grouped_model):
        with pytest.raises(PreventUpdate):
            cascade_target_options(
                0, {"action": "add_predecessor_to_group", "process": "ghost"}
            )

    def test_options_follow_picked_group(self, grouped_model):
        options, value = cascade_target_options(
            1, {"action": "add_predecessor_to_group", "process": "a"}
        )
        assert [o["value"] for o in options] == ["b"]
        assert value is None

    def test_remove_action_lists_group_members(self, grouped_model):
        options, _ = cascade_target_options(
            0, {"action": "remove_predecessor_from_group", "process": "a"}
        )
        assert [o["value"] for o in options] == ["b"]

    def test_invalid_group_index_yields_empty_options(self, grouped_model):
        options, _ = cascade_target_options(
            99, {"action": "add_predecessor_to_group", "process": "a"}
        )
        assert options == []


# ── Applying the pending edit ────────────────────────────────────────────────


def _pending(action, process="a"):
    return {"action": action, "process": process}


class TestApplyEditGuards:
    """Missing selections keep the modal open with an error message."""

    def test_without_pending_keeps_modal_and_reports(self):
        msg, style, refresh, _dirty = apply_edit(1, None, 0, "b", None)
        _assert_error_span(msg, "No pending edit.")
        assert style is dash.no_update and refresh is dash.no_update

    def test_missing_model_keeps_modal_and_reports(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_successor"), 0, "b", None
        )
        _assert_error_span(msg, "State model not loaded.")
        assert style is dash.no_update and refresh is dash.no_update

    def test_group_action_needs_group_selection(self, grouped_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_predecessor_to_group"), None, "b", None
        )
        _assert_error_span(msg, "Select a predecessor group first.")
        assert style is dash.no_update and refresh is dash.no_update

    def test_required_action_needs_target_selection(self, grouped_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("delete_successor"), None, None, None
        )
        _assert_error_span(msg, "Select a target process first.")
        assert style is dash.no_update and refresh is dash.no_update

    def test_unknown_action_keeps_modal_and_reports(self, mad_model):
        msg, style, _, _dirty = apply_edit(1, _pending("foo"), None, None, None)
        _assert_error_span(msg, "Unknown action: foo")
        assert style is dash.no_update

    def test_apply_play_stays_idle_on_a_renderer_page_mount(self, mad_model):
        with pytest.raises(PreventUpdate):
            apply_edit(None, _pending("add_successor"), None, "b", None)

    def test_unchanged_edit_keeps_modal_open_without_refresh(self, mad_model):
        apply_edit(1, _pending("add_successor"), None, "b", None)
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_successor"), None, "b", None
        )
        _assert_error_span(msg, "b is already a successor of a")
        assert style is dash.no_update and refresh is dash.no_update


class TestApplyEditMutations:
    """Applied edits mutate the model, bump refresh and close the modal."""

    def test_add_successor_bumps_refresh_and_closes(self, mad_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_successor"), None, "b", None
        )
        assert msg == "Added successor b to a"
        assert style["display"] == "none"
        assert isinstance(refresh, float)
        a = process_editing.find_process(mad_model, "a")
        assert [s.name for s in a.successors] == ["b"]

    def test_delete_successor_removes_edge(self, mad_model):
        a = process_editing.find_process(mad_model, "a")
        a.successors.append(process_editing.find_process(mad_model, "b"))
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("delete_successor"), None, "b", None
        )
        assert msg == "Removed successor b from a"
        assert a.successors == []
        assert style["display"] == "none" and isinstance(refresh, float)

    def test_add_predecessor_group_with_list_target(self, mad_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_predecessor_group"), None, ["b", "c"], None
        )
        assert msg == "Added predecessor group (b or c) to a"
        a = process_editing.find_process(mad_model, "a")
        assert [m.name for m in a.predecessors[-1]] == ["b", "c"]
        assert style["display"] == "none" and isinstance(refresh, float)

    def test_add_predecessor_group_accepts_string_target(self, mad_model):
        apply_edit(1, _pending("add_predecessor_group"), None, "c", None)
        a = process_editing.find_process(mad_model, "a")
        assert [m.name for m in a.predecessors[-1]] == ["c"]

    def test_add_predecessor_group_accepts_empty_selection(self, mad_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_predecessor_group"), None, [], None
        )
        assert msg == "Added predecessor group ((empty group)) to a"
        assert process_editing.find_process(mad_model, "a").predecessors[-1] == ()
        assert style["display"] == "none" and isinstance(refresh, float)

    def test_delete_predecessor_group_removes_picked_group(self, grouped_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("delete_predecessor_group"), "1", None, None
        )
        assert msg == "Removed predecessor group (c) from a"
        a = process_editing.find_process(grouped_model, "a")
        assert [sorted(m.name for m in group) for group in a.predecessors] == [
            ["b"],
            [],
        ]
        assert style["display"] == "none" and isinstance(refresh, float)

    def test_add_predecessor_to_group_appends_member(self, grouped_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("add_predecessor_to_group"), 0, "c", None
        )
        assert msg == "Added c to predecessor group 0"
        a = process_editing.find_process(grouped_model, "a")
        assert sorted(m.name for m in a.predecessors[0]) == ["b", "c"]
        assert style["display"] == "none" and isinstance(refresh, float)

    def test_remove_predecessor_keeps_empty_group(self, grouped_model):
        msg, style, refresh, _dirty = apply_edit(
            1, _pending("remove_predecessor_from_group"), 0, "b", None
        )
        assert msg == "Removed b from predecessor group 0"
        assert process_editing.find_process(grouped_model, "a").predecessors[0] == ()
        assert style["display"] == "none" and isinstance(refresh, float)


# ── Modal close, node info and save ─────────────────────────────────────────


class TestCloseEditModal:
    def test_cancel_closes_modal(self):
        assert close_edit_modal(1, 0)["display"] == "none"


class TestShowNodeInfo:
    """A node click lists the process's predecessor groups."""

    def test_none_click_prevents_update(self, mad_model):
        with pytest.raises(PreventUpdate):
            show_node_info(None)

    def test_empty_points_prevent_update(self, mad_model):
        with pytest.raises(PreventUpdate):
            show_node_info({"points": []})

    def test_missing_model_prevents_update(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        with pytest.raises(PreventUpdate):
            show_node_info({"points": [{"customdata": ["a"]}]})

    def test_unknown_process_prevents_update(self, mad_model):
        with pytest.raises(PreventUpdate):
            show_node_info({"points": [{"customdata": ["ghost"]}]})

    def test_click_lists_predecessor_groups(self, grouped_model):
        name, children, style, ctx_style = show_node_info(
            {"points": [{"customdata": ["a"]}]}
        )
        assert name == "a"
        assert children[0].children == "Predecessor groups — a"
        assert [li.children for li in children[1].children] == [
            "Group 0: b",
            "Group 1: c",
            "Group 2: (empty group)",
        ]
        assert style["display"] == "block"
        assert ctx_style["display"] == "none"

    def test_click_without_groups_shows_placeholder(self, mad_model):
        _, children, _, _ = show_node_info({"points": [{"customdata": ["a"]}]})
        assert children[1].children == "No predecessor groups"

    def test_scalar_customdata_still_resolves_process(self, mad_model):
        name, _, _, _ = show_node_info({"points": [{"customdata": "c"}]})
        assert name == "c"


class TestSaveStateModel:
    """The save button writes the model back to its source file."""

    def test_without_model_reports_error(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        _assert_error_span(save_state_model(1, None, None)[0], "No state model loaded.")

    def test_save_stays_idle_for_a_foreign_popup_request(self, monkeypatch):
        _fake_missing_state_model(monkeypatch)
        with pytest.raises(PreventUpdate):
            save_state_model(1, {"keys": ["mg-btn-save-src"]}, None)

    def test_save_stays_idle_on_a_renderer_page_mount(self, monkeypatch):
        # ADR 0049: a page switch fires save flows with the layout default
        _fake_missing_state_model(monkeypatch)
        with pytest.raises(PreventUpdate):
            save_state_model(None, None, None)

    def test_save_writes_back_to_source_pkl(self, mad_model, adaption_project):
        msg, dirty_out, request_out = save_state_model(
            1, None, {"mg-ma-btn-save": True}
        )
        assert isinstance(msg, str)
        assert "mad_test.pkl" in msg
        # ADR 0049: the successful save leaves the Manully surface clean
        assert dirty_out == {}
        assert request_out is None
        from ofact.twin.state_model.model import StateModel

        reloaded = StateModel.from_pickle(
            str(adaption_project / "models" / "state" / "mad_test.pkl")
        )
        assert process_editing.find_process(reloaded, "a") is not None


# ── customdata normalization helpers ─────────────────────────────────────────


class TestCustomdataNormalization:
    def test_list_customdata_takes_first_element(self):
        assert callbacks._process_name(["a", "ignored"]) == "a"

    def test_scalar_customdata_passes_through(self):
        assert callbacks._process_name("a") == "a"

    def test_missing_customdata_returns_none(self):
        assert callbacks._process_name(None) is None
        assert callbacks._process_name([]) is None

    def test_click_data_without_points_returns_none(self):
        assert callbacks._click_name({"points": []}) is None
        assert callbacks._click_name({}) is None


# ── Unsaved-changes guard watcher (ADR 0049) ─────────────────────────────────


class TestUnsavedGuardPopupOpener:
    """The popup opener reacts only to action pendings."""

    def test_action_pending_opens_the_popup(self):
        assert (
            open_unsaved_popup({"kind": "action", "action": "mg-ma-load"}, False)
            is True
        )

    def test_nav_open_and_missing_pendings_stay_idle(self):
        with pytest.raises(PreventUpdate):
            open_unsaved_popup({"kind": "nav", "pathname": "/x"}, False)
        with pytest.raises(PreventUpdate):
            open_unsaved_popup({"kind": "action", "action": "mg-ma-load"}, True)
        with pytest.raises(PreventUpdate):
            open_unsaved_popup(None, False)


class TestReplayPendingStateModelAction:
    """The deferred Manully switch applies once the popup resolved."""

    ACTION_LOAD = {"kind": "action", "action": "mg-ma-load", "file": "fresh.pkl"}
    ACTION_CREATE = {"kind": "action", "action": "mg-ma-create", "name": "cloud"}

    def test_waits_while_a_requested_save_is_still_dirty(self):
        with pytest.raises(PreventUpdate):
            replay_pending_state_model_action(
                {"mg-ma-btn-save": True},
                {"keys": ["mg-ma-btn-save"]},
                self.ACTION_LOAD,
                PROJECT_DIR_NAME,
            )

    def test_ignores_nav_foreign_and_missing_pendings(self):
        with pytest.raises(PreventUpdate):
            replay_pending_state_model_action(
                {}, {"keys": []}, {"kind": "nav", "pathname": "/x"}, PROJECT_DIR_NAME
            )
        with pytest.raises(PreventUpdate):
            replay_pending_state_model_action(
                {}, None, {"kind": "action", "action": "mg-frobnicate"}, None
            )
        with pytest.raises(PreventUpdate):
            replay_pending_state_model_action({}, None, None, PROJECT_DIR_NAME)

    def test_applies_a_pending_load_after_the_save(self, adaption_project):
        options, pending, is_open, value, msg = replay_pending_state_model_action(
            {}, None, self.ACTION_LOAD, PROJECT_DIR_NAME
        )
        assert options is dash.no_update and msg is dash.no_update
        assert pending is None and is_open is False
        assert value == "fresh.pkl"

    def test_applies_a_pending_create_after_the_save(self, adaption_project):
        options, pending, is_open, value, msg = replay_pending_state_model_action(
            {}, None, self.ACTION_CREATE, PROJECT_DIR_NAME
        )
        assert pending is None and is_open is False
        assert value == "cloud.pkl"
        assert "cloud.pkl" in [o["value"] for o in options]
        assert (adaption_project / "models" / "state" / "cloud.pkl").is_file()
