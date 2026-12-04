# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2022-2026
# This file was developed with AI assistance.
"""This file is the test module of the AvailabilityPlan.

Usage example:
    pytest -q ofact/twin/state_model/test/test_time.py
"""

# Imports Part 1: Standard Imports
import unittest

# Imports Part 2: PIP Imports
import numpy as np
import pytest

# Imports Part 3: Project Imports
import ofact.twin.state_model.time as t

_T0 = np.datetime64("2026-01-01T08:00:00", "ns")


def _at(minutes: float) -> np.datetime64:
    """Return the time stamp ``minutes`` after the fixed test start."""
    return _T0 + np.timedelta64(int(minutes * 60), "s")


def _minutes(minutes: float) -> np.timedelta64:
    """Return a duration of ``minutes``."""
    return np.timedelta64(int(minutes * 60), "s")


class TestAvailabilityPlanPlanner(unittest.TestCase):
    def test_check_clash(self):
        time_planner = t.AvailabilityPlan(name="Test")
        time_planner.block_period(
            start_time=_at(2),
            end_time=_at(4),
            blocker_name="Herbert",
            process_execution_id=42,
            work_order_id=32,
            issue_id=42,
        )

        def check_clash(start_minute, end_minute):
            return time_planner._check_clash(
                start_time=_at(start_minute),
                end_time=_at(end_minute),
                issue_id=None,
                time_slot_duration=_minutes(end_minute - start_minute),
            )

        clashing_blocker_names_before, clashing_process_execution_ids_before = (
            check_clash(0, 2)
        )
        clashing_blocker_names_after, clashing_process_execution_ids_after = (
            check_clash(4, 6)
        )
        clashing_blocker_names_in, clashing_process_execution_ids_in = check_clash(1, 5)
        (
            clashing_blocker_names_before_overlap,
            clashing_process_execution_ids_before_overlap,
        ) = check_clash(1, 3)
        (
            clashing_blocker_names_after_overlap,
            clashing_process_execution_ids_after_overlap,
        ) = check_clash(3, 5)

        self.assertEqual(
            clashing_blocker_names_before, [None], "INCORRECT clashing before"
        )
        self.assertEqual(
            clashing_blocker_names_after, [None], "INCORRECT clashing after"
        )
        self.assertEqual(
            clashing_blocker_names_in, ["Herbert"], "INCORRECT clashing in"
        )
        self.assertEqual(
            clashing_blocker_names_before_overlap,
            ["Herbert"],
            "INCORRECT clashing before_overlap",
        )
        self.assertEqual(
            clashing_blocker_names_after_overlap,
            ["Herbert"],
            "INCORRECT clashing after_overlap",
        )

    def test_block_period(self):
        time_planner = t.AvailabilityPlan(name="Test")
        # creation
        time_planner.block_period(
            start_time=_at(0),
            end_time=_at(1),
            blocker_name="Herbert",
            process_execution_id=42,
            work_order_id=32,
            issue_id=42,
        )

        self.assertEqual(
            time_planner.get_scheduled_time_slots().shape[0],
            1,
            "INCORRECT Time slot blocking creation",
        )

        # second creation
        time_planner.block_period(
            start_time=_at(1),
            end_time=_at(2),
            blocker_name="Cassandra",
            process_execution_id=43,
            work_order_id=32,
            issue_id=43,
        )

        self.assertEqual(
            time_planner.get_scheduled_time_slots().shape[0],
            2,
            "INCORRECT Time slot blocking second creation",
        )

        # overlap
        time_planner.block_period(
            start_time=_at(0),
            end_time=_at(3),
            blocker_name="Dieter",
            process_execution_id=44,
            work_order_id=32,
            issue_id=44,
        )

        self.assertEqual(
            time_planner.get_scheduled_time_slots().shape[0],
            2,
            "INCORRECT Time slot blocking overlap",
        )

        # same id
        time_planner.block_period(
            start_time=_at(3),
            end_time=_at(4),
            blocker_name="Sandra",
            process_execution_id=42,
            work_order_id=32,
            issue_id=45,
        )

        self.assertEqual(
            time_planner.get_scheduled_time_slots().shape[0],
            2,
            "INCORRECT Time slot blocking same process_execution_id",
        )

    def test_unblock_period(self):
        time_planner = t.AvailabilityPlan(name="Test")

        time_planner.block_period(
            start_time=_at(0),
            end_time=_at(1),
            blocker_name="Herbert",
            process_execution_id=42,
            work_order_id=32,
            issue_id=42,
        )

        self.assertEqual(
            time_planner.get_scheduled_time_slots().shape[0],
            1,
            "INCORRECT Time slot blocking creation",
        )

        successful = time_planner.unblock_period("Herbert", 43)

        self.assertEqual(
            successful,
            False,
            "INCORRECT Time slot unblocking false process_execution_id",
        )

        successful = time_planner.unblock_period("Herbert", 42)

        self.assertEqual(successful, True, "INCORRECT Time slot unblocking")

    def test_get_blocked_periods_calendar_extract(self):
        time_planner = t.AvailabilityPlan(name="Test")
        time_planner.block_period(
            start_time=_at(0),
            end_time=_at(1),
            blocker_name="Herbert",
            process_execution_id=42,
            work_order_id=32,
            issue_id=42,
        )
        calendar_extract = time_planner._get_blocked_periods_calendar_extract(
            start_time=_at(0), end_time=_at(15), time_slot_duration=_minutes(1)
        )
        self.assertEqual(type(calendar_extract), t.np.ndarray, "INCORRECT type")
        self.assertEqual(calendar_extract.shape, (1,), "INCORRECT length")
        self.assertEqual(calendar_extract.dtype.names, ("Start", "End"))
        self.assertEqual(calendar_extract["Start"][0], _at(0))
        self.assertEqual(calendar_extract["End"][0], _at(1))

    def test_get_free_periods_calendar_extract(self):
        time_planner = t.AvailabilityPlan(name="Test")

        time_planner.block_period(
            start_time=_at(10),
            end_time=_at(11),
            blocker_name="Herbert",
            process_execution_id=42,
            work_order_id=32,
            issue_id=42,
        )
        time_planner.block_period(
            start_time=_at(11.5),
            end_time=_at(13.5),
            blocker_name="Dieter",
            process_execution_id=43,
            work_order_id=33,
            issue_id=43,
        )
        time_planner.block_period(
            start_time=_at(14.5),
            end_time=_at(19.5),
            blocker_name="Hans-Peter",
            process_execution_id=44,
            work_order_id=34,
            issue_id=44,
        )

        calendar_extract = time_planner.get_free_periods_calendar_extract(
            start_time=_at(0),
            end_time=_at(15),
            time_slot_duration=_minutes(1),
        )

        self.assertEqual(type(calendar_extract), t.np.ndarray, "INCORRECT type")
        self.assertEqual(calendar_extract.shape, (2, 2), "INCORRECT length")


# Characterisation of the AvailabilityPlan (E-019 T-0163 step 2). Tests named
# "..._current_behaviour" pin a known defect; the later fix step flips them.


def _dt(minutes: float) -> t.datetime:
    """Return the fixed test start plus ``minutes`` as datetime."""
    return _at(minutes).astype("datetime64[s]").astype(t.datetime)


def _block(plan, start, end, process_execution_id, issue_id, **kwargs):
    """Block [start, end) minutes for a process execution, return the result."""
    return plan.block_period(
        start_time=_at(start),
        end_time=_at(end),
        blocker_name=kwargs.pop("blocker_name", "A"),
        process_execution_id=process_execution_id,
        work_order_id=1,
        issue_id=issue_id,
        **kwargs,
    )


def _rows(plan) -> list[tuple]:
    """Return (start, end, process execution id, event type) per row, in row order."""
    return [
        (
            (row["Start"] - _T0) / np.timedelta64(1, "m"),
            (row["End"] - _T0) / np.timedelta64(1, "m"),
            int(row["Process Execution ID"]),
            str(row["Event Type"]),
        )
        for row in plan.get_scheduled_time_slots()
    ]


def test_block_period_keeps_rows_sorted_by_start():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 600, 660, 1, 1)
    _block(plan, 480, 540, 2, 2)

    assert [row[0] for row in _rows(plan)] == [480, 600]


def test_block_period_returns_the_clashing_blocker_and_process_execution():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 1)

    assert _block(plan, 600, 720, 2, 2, blocker_name="B") == (False, ["A"], [1])


def test_block_period_allows_an_overlap_within_the_same_issue():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 7)

    assert _block(plan, 600, 720, 2, 7) == (True, [None], [None])


def test_block_period_before_adds_an_interim_row_for_the_waiting_time():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 5)
    _block(plan, 600, 660, 2, 5)
    _block(plan, 720, 780, 3, 5, block_before=True)

    assert _rows(plan)[2:] == [(660, 720, 3, "INTERIM"), (720, 780, 3, "PLAN")]


def test_block_period_before_skips_the_interim_row_at_row_index_one_current_behaviour():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 480, 540, 1, 5)
    _block(plan, 600, 660, 2, 5, block_before=True)

    assert _rows(plan) == [(480, 540, 1, "PLAN"), (600, 660, 2, "PLAN")]


def test_get_utilization_of_an_entry_inside_the_window():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 1)

    assert plan.get_utilization(_at(480), _at(720)) == pytest.approx(0.5)


def test_get_utilization_counts_the_part_of_an_entry_inside_the_window():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 1)

    assert plan.get_utilization(_at(600), _at(720)) == pytest.approx(0.5)


def test_get_utilization_counts_an_entry_covering_the_whole_window_fully():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 780, 1, 1)

    assert plan.get_utilization(_at(600), _at(720)) == pytest.approx(1.0)


def test_get_utilization_counts_overlapping_entries_once():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 7)
    _block(plan, 600, 720, 2, 7)

    assert plan.get_utilization(_at(480), _at(720)) == pytest.approx(0.75)


def test_get_utilization_counts_a_nested_entry_inserted_before_its_container_once():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 720, 1, 7)
    _block(plan, 600, 660, 2, 7)
    assert [row[0] for row in _rows(plan)] == [600, 540]

    assert plan.get_utilization(_at(480), _at(720)) == pytest.approx(0.75)


def test_get_utilization_does_not_count_a_failure_period_as_use():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    plan.block_failure_period(_at(600), _at(660))

    assert plan.get_utilization(_at(480), _at(720)) == pytest.approx(0.25)


def test_get_utilization_excludes_planner_time_from_the_available_time():
    plan = t.AvailabilityPlan(name="Test")
    plan.set_available_times([(t.time(10), t.time(17))], _dt(-480), horizont=0)
    _block(plan, 120, 180, 1, 1)

    assert plan.get_utilization(_at(0), _at(240)) == pytest.approx(0.5)


def test_update_period_by_actual_replaces_the_plan_row():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)

    plan.update_period_by_actual(_at(545), _at(610), 101, 1)

    assert _rows(plan) == [(545, 610, 101, "ACTUAL")]


def test_update_period_by_actual_refuses_a_clash_and_keeps_the_plan_row():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    _block(plan, 600, 660, 2, 2)

    assert plan.update_period_by_actual(_at(540), _at(630), 101, 1) is False
    assert _rows(plan) == [(540, 600, 1, "PLAN"), (600, 660, 2, "PLAN")]


def test_update_period_by_actual_ignores_an_already_stored_actual():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    plan.update_period_by_actual(_at(545), _at(610), 101, 1)

    plan.update_period_by_actual(_at(550), _at(620), 101, 1)

    assert _rows(plan) == [(545, 610, 101, "ACTUAL")]


def test_update_period_by_actual_keeps_the_schedule_sorted_by_start():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    _block(plan, 600, 660, 2, 2)

    plan.update_period_by_actual(_at(660), _at(720), 101, 1)

    assert [row[0] for row in _rows(plan)] == [600, 660]


def test_get_last_time_stamp_after_a_later_actual_is_its_end():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    _block(plan, 600, 660, 2, 2)
    plan.update_period_by_actual(_at(660), _at(720), 101, 1)

    assert plan.get_last_time_stamp() == _at(720)


def test_update_period_by_actual_replaces_the_interim_row_by_the_actual():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 480, 540, 1, 5)
    _block(plan, 600, 660, 2, 5)
    _block(plan, 720, 780, 3, 5, block_before=True)

    plan.update_period_by_actual(_at(725), _at(785), 103, 3)

    assert _rows(plan)[2:] == [(725, 785, 103, "ACTUAL")]


def test_get_free_periods_drops_gaps_shorter_than_the_time_slot_duration():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 10, 11, 1, 1)
    _block(plan, 11.5, 13.5, 2, 2)
    _block(plan, 14.5, 19.5, 3, 3)

    free = plan.get_free_periods_calendar_extract(_at(0), _at(15), None, _minutes(1))

    assert free.tolist() == [[_dt(0), _dt(10)], [_dt(13.5), _dt(14.5)]]


def test_get_free_periods_with_nested_blocks():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 0, 600, 1, 7)
    _block(plan, 120, 240, 2, 7)
    _block(plan, 720, 840, 3, 8)

    free = plan.get_free_periods_calendar_extract(_at(0), _at(960), None, _minutes(1))

    assert free.tolist() == [[_dt(600), _dt(720)], [_dt(840), _dt(960)]]


def test_get_free_periods_with_overlapping_blocks():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 60, 180, 1, 7)
    _block(plan, 120, 300, 2, 7)

    free = plan.get_free_periods_calendar_extract(_at(0), _at(360), None, _minutes(1))

    assert free.tolist() == [[_dt(0), _dt(60)], [_dt(300), _dt(360)]]


def test_get_free_time_from_ends_at_the_next_entry():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 600, 660, 1, 1)

    assert plan.get_free_time_from(_at(300)).tolist() == [
        _at(300).astype(int),
        _at(600).astype(int),
    ]


def test_get_free_time_from_inside_an_entry_is_empty():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 600, 660, 1, 1)

    assert plan.get_free_time_from(_at(630)).size == 0


def test_get_free_time_from_without_entries_is_open_until_2100():
    plan = t.AvailabilityPlan(name="Test")

    free = plan.get_free_time_from(_at(0))

    assert free[1] == np.datetime64("2100-01-01T00:00:00", "ns")


def test_get_last_time_stamp_ignores_planner_rows():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    _block(plan, 1020, 1440, 0, 0, blocker_name="Planner", event_type="ACTUAL")

    assert plan.get_last_time_stamp() == _at(600)


def test_get_last_time_stamp_of_an_empty_plan_is_none():
    assert t.AvailabilityPlan(name="Test").get_last_time_stamp() is None


def test_block_failure_period_may_overlap_a_process_execution():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 1)

    plan.block_failure_period(_at(600), _at(630))

    assert [(row[0], row[1]) for row in _rows(plan)] == [(540, 660), (600, 630)]
    assert plan.get_scheduled_time_slots()["Blocker Name"][1] == "ResourceFailure"


def test_block_failure_period_keeps_the_schedule_sorted_by_start():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 600, 1, 1)
    _block(plan, 700, 760, 2, 2)

    plan.block_failure_period(_at(650), _at(680))

    assert [row[0] for row in _rows(plan)] == [540, 650, 700]


def test_update_failure_period_end_corrects_the_entry():
    plan = t.AvailabilityPlan(name="Test")
    plan.block_failure_period(_at(600), _at(630))

    assert plan.update_failure_period_end(_at(600), _at(645)) is True
    assert _rows(plan)[0][:2] == (600, 645)
    assert plan.get_scheduled_time_slots()["Duration"][0] == 45 * 60


def test_update_failure_period_end_without_entry_returns_false():
    plan = t.AvailabilityPlan(name="Test")

    assert plan.update_failure_period_end(_at(600), _at(645)) is False


def test_get_utilization_counts_a_failure_overlapping_its_process_execution_once():
    plan = t.AvailabilityPlan(name="Test")
    _block(plan, 540, 660, 1, 1)
    plan.block_failure_period(_at(600), _at(630))

    assert plan.get_utilization(_at(480), _at(720)) == pytest.approx(0.5)


if __name__ == "__main__":
    unittest.main()
