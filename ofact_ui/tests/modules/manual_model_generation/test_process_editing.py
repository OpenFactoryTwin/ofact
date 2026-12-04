# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""Behaviour tests for the pure process editing functions (plan step 2).

This file is the test suite for ``process_editing.py``: file listing,
process lookup, predecessor group rendering and the six context-menu
operations. All fixtures are real domain objects — ``ValueAddedProcess``
instances with unset controllers (the domain's own dummy pattern) and a
real minimal ``StateModel`` (construction mirrors
``control_adaption.new_state_model``).
"""

from __future__ import annotations

from ofact_ui.modules.manual_model_generation import process_editing


def _make_state_model(processes=None):
    """Build a real, minimal StateModel holding the given VAP list."""
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import Process, ValueAddedProcess

    return StateModel(
        entity_types=[],
        plant=None,
        parts={},
        obstacles=[],
        stationary_resources={},
        passive_moving_resources={},
        active_moving_resources={},
        entity_transformation_nodes=[],
        processes=processes or {Process: [], ValueAddedProcess: []},
        process_executions=[],
        order_pool=[],
        customer_base=[],
        features=[],
        feature_clusters={},
        name="process_editing_test_model",
    )


def _make_vap(name, predecessors=None, successors=None):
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
        predecessors=predecessors if predecessors is not None else [],
        successors=successors if successors is not None else [],
    )


def _three_process_model():
    """StateModel with independent processes ``a``, ``b``, ``c``."""
    vap_a, vap_b, vap_c = _make_vap("a"), _make_vap("b"), _make_vap("c")
    from ofact.twin.state_model.processes import Process, ValueAddedProcess

    model = _make_state_model()
    model.processes = {Process: [], ValueAddedProcess: [vap_a, vap_b, vap_c]}
    return model, vap_a, vap_b, vap_c


# ── list_state_model_files ────────────────────────────────────────────────────


class TestListStateModelFiles:
    """``list_state_model_files`` scans ``models/state`` non-recursively."""

    def test_missing_project_returns_empty_list(self, tmp_path):
        assert process_editing.list_state_model_files(str(tmp_path)) == []

    def test_lists_pkl_and_xlsx_sorted(self, tmp_path):
        state_dir = tmp_path / "models" / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "b.pkl").touch()
        (state_dir / "a.xlsx").touch()
        assert process_editing.list_state_model_files(str(tmp_path)) == [
            "a.xlsx",
            "b.pkl",
        ]

    def test_ignores_subfolders_and_other_suffixes(self, tmp_path):
        state_dir = tmp_path / "models" / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "keep.pkl").touch()
        (state_dir / "notes.txt").touch()
        archive = state_dir / "archive"
        archive.mkdir()
        (archive / "hidden.pkl").touch()
        assert process_editing.list_state_model_files(str(tmp_path)) == ["keep.pkl"]


# ── find_process ──────────────────────────────────────────────────────────────


class TestFindProcess:
    """``find_process`` matches ValueAddedProcess names exactly."""

    def test_finds_process_by_exact_name(self):
        model, vap_a, _, _ = _three_process_model()
        assert process_editing.find_process(model, "a") is vap_a

    def test_unknown_name_returns_none(self):
        model, _, _, _ = _three_process_model()
        assert process_editing.find_process(model, "nope") is None

    def test_exact_match_not_case_insensitive(self):
        model, _, _, _ = _three_process_model()
        assert process_editing.find_process(model, "A") is None


# ── predecessor_group_summary ────────────────────────────────────────────────


class TestPredecessorGroupSummary:
    """``predecessor_group_summary`` renders CNF groups as 'or' lines."""

    def test_no_groups_yields_no_lines(self):
        assert process_editing.predecessor_group_summary(_make_vap("a")) == []

    def test_single_group_joins_members_with_or(self):
        vap_a, vap_b = _make_vap("a"), _make_vap("b")
        target = _make_vap("t", predecessors=[(vap_a, vap_b)])
        assert process_editing.predecessor_group_summary(target) == ["a or b"]

    def test_two_groups_render_two_lines(self):
        vap_a, vap_b = _make_vap("a"), _make_vap("b")
        target = _make_vap("t", predecessors=[(vap_a,), (vap_b,)])
        assert process_editing.predecessor_group_summary(target) == ["a", "b"]

    def test_empty_group_renders_placeholder(self):
        target = _make_vap("t", predecessors=[()])
        assert process_editing.predecessor_group_summary(target) == ["(empty group)"]


# ── add_successor / delete_successor ─────────────────────────────────────────


class TestAddSuccessor:
    """``add_successor`` appends one successor edge."""

    def test_adds_successor(self):
        model, vap_a, vap_b, _ = _three_process_model()
        msg, changed = process_editing.add_successor(model, "a", "b")
        assert changed
        assert vap_b in vap_a.successors
        assert vap_a.name in msg and vap_b.name in msg

    def test_existing_successor_is_unchanged(self):
        model, vap_a, vap_b, _ = _three_process_model()
        vap_a.successors.append(vap_b)
        msg, changed = process_editing.add_successor(model, "a", "b")
        assert not changed
        assert vap_a.successors == [vap_b]

    def test_missing_target_is_unchanged(self):
        model, vap_a, _, _ = _three_process_model()
        msg, changed = process_editing.add_successor(model, "a", "nope")
        assert not changed
        assert vap_a.successors == []

    def test_missing_source_is_unchanged(self):
        model, _, vap_b, _ = _three_process_model()
        msg, changed = process_editing.add_successor(model, "nope", "b")
        assert not changed
        assert vap_b.successors == []


class TestDeleteSuccessor:
    """``delete_successor`` removes one successor edge."""

    def test_removes_successor(self):
        model, vap_a, vap_b, _ = _three_process_model()
        vap_a.successors.append(vap_b)
        msg, changed = process_editing.delete_successor(model, "a", "b")
        assert changed
        assert vap_a.successors == []

    def test_not_a_successor_is_unchanged(self):
        model, vap_a, vap_b, _ = _three_process_model()
        msg, changed = process_editing.delete_successor(model, "a", "b")
        assert not changed
        assert vap_a.successors == []

    def test_missing_target_is_unchanged(self):
        model, vap_a, vap_b, _ = _three_process_model()
        vap_a.successors.append(vap_b)
        msg, changed = process_editing.delete_successor(model, "a", "nope")
        assert not changed
        assert vap_a.successors == [vap_b]


# ── add_predecessor_group / delete_predecessor_group ──────────────────────────


class TestAddPredecessorGroup:
    """``add_predecessor_group`` appends one CNF alternative group."""

    def test_adds_group_with_members(self):
        model, vap_a, vap_b, _ = _three_process_model()
        msg, changed = process_editing.add_predecessor_group(model, "c", ["a", "b"])
        assert changed
        assert vap_a.predecessors == []
        target = process_editing.find_process(model, "c")
        assert [tuple(m.name for m in g) for g in target.predecessors] == [("a", "b")]

    def test_empty_member_list_creates_empty_group(self):
        model, _, _, vap_c = _three_process_model()
        msg, changed = process_editing.add_predecessor_group(model, "c", [])
        assert changed
        assert vap_c.predecessors == [()]

    def test_none_member_list_creates_empty_group(self):
        model, _, _, vap_c = _three_process_model()
        msg, changed = process_editing.add_predecessor_group(model, "c", None)
        assert changed
        assert vap_c.predecessors == [()]

    def test_missing_member_name_is_rejected(self):
        model, _, _, vap_c = _three_process_model()
        msg, changed = process_editing.add_predecessor_group(model, "c", ["a", "nope"])
        assert not changed
        assert vap_c.predecessors == []

    def test_missing_process_is_rejected(self):
        model, _, _, _ = _three_process_model()
        msg, changed = process_editing.add_predecessor_group(model, "nope", ["a"])
        assert not changed


class TestDeletePredecessorGroup:
    """``delete_predecessor_group`` removes one group by position."""

    def test_removes_group_by_index(self):
        model, vap_a, vap_b, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,), (vap_b,)]
        msg, changed = process_editing.delete_predecessor_group(model, "c", 0)
        assert changed
        assert vap_c.predecessors == [(vap_b,)]

    def test_removes_empty_group(self):
        model, _, _, vap_c = _three_process_model()
        vap_c.predecessors = [()]
        msg, changed = process_editing.delete_predecessor_group(model, "c", 0)
        assert changed
        assert vap_c.predecessors == []

    def test_index_out_of_range_is_unchanged(self):
        model, _, _, vap_c = _three_process_model()
        vap_c.predecessors = [()]
        msg, changed = process_editing.delete_predecessor_group(model, "c", 1)
        assert not changed
        assert vap_c.predecessors == [()]

    def test_negative_index_is_rejected(self):
        model, _, _, vap_c = _three_process_model()
        vap_c.predecessors = [()]
        msg, changed = process_editing.delete_predecessor_group(model, "c", -1)
        assert not changed
        assert vap_c.predecessors == [()]


# ── add_predecessor_to_group / remove_predecessor_from_group ──────────────────


class TestAddPredecessorToGroup:
    """``add_predecessor_to_group`` extends one existing group."""

    def test_adds_member_to_group(self):
        model, vap_a, vap_b, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.add_predecessor_to_group(model, "c", 0, "b")
        assert changed
        assert [tuple(m.name for m in g) for g in vap_c.predecessors] == [("a", "b")]

    def test_existing_member_is_unchanged(self):
        model, vap_a, _, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.add_predecessor_to_group(model, "c", 0, "a")
        assert not changed
        assert vap_c.predecessors == [(vap_a,)]

    def test_self_predecessor_is_rejected(self):
        model, _, _, vap_c = _three_process_model()
        vap_c.predecessors = [()]
        msg, changed = process_editing.add_predecessor_to_group(model, "c", 0, "c")
        assert not changed
        assert vap_c.predecessors == [()]

    def test_wrong_group_index_is_unchanged(self):
        model, vap_a, _, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.add_predecessor_to_group(model, "c", 1, "b")
        assert not changed
        assert vap_c.predecessors == [(vap_a,)]

    def test_missing_member_is_unchanged(self):
        model, vap_a, _, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.add_predecessor_to_group(model, "c", 0, "nope")
        assert not changed
        assert vap_c.predecessors == [(vap_a,)]


class TestRemovePredecessorFromGroup:
    """``remove_predecessor_from_group`` takes one member out of a group."""

    def test_removes_member(self):
        model, vap_a, vap_b, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a, vap_b)]
        msg, changed = process_editing.remove_predecessor_from_group(model, "c", 0, "b")
        assert changed
        assert [tuple(m.name for m in g) for g in vap_c.predecessors] == [("a",)]

    def test_removing_last_member_keeps_empty_group(self):
        model, vap_a, _, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.remove_predecessor_from_group(model, "c", 0, "a")
        assert changed
        assert vap_c.predecessors == [()]

    def test_member_not_in_group_is_unchanged(self):
        model, vap_a, vap_b, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.remove_predecessor_from_group(model, "c", 0, "b")
        assert not changed
        assert vap_c.predecessors == [(vap_a,)]

    def test_wrong_group_index_is_unchanged(self):
        model, vap_a, _, vap_c = _three_process_model()
        vap_c.predecessors = [(vap_a,)]
        msg, changed = process_editing.remove_predecessor_from_group(model, "c", 1, "a")
        assert not changed
        assert vap_c.predecessors == [(vap_a,)]


# ── context menu contract ─────────────────────────────────────────────────────


class TestContextMenuOperationsConstant:
    """``CONTEXT_MENU_OPERATIONS`` names the six context-menu actions."""

    def test_contains_exactly_the_six_actions(self):
        assert set(process_editing.CONTEXT_MENU_OPERATIONS) == {
            "add_successor",
            "delete_successor",
            "add_predecessor_group",
            "delete_predecessor_group",
            "add_predecessor_to_group",
            "remove_predecessor_from_group",
        }
