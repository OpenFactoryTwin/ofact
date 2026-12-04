# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test suite of the Availability Plan cache of a column.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_plan_cache.py
"""

import os
import shutil
from pathlib import Path

from ofact_ui.modules.scenario_management.callbacks import files

_PLAN = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "t_shirt"
    / "models"
    / "state"
    / "resource"
    / "schedule_s1.xlsx"
)


def test_a_plan_is_read_once_per_file_version(tmp_path):
    plan = tmp_path / "plan.xlsx"
    shutil.copy(_PLAN, plan)
    files._plan_general.cache_clear()

    first = files._plan_general(*files._version(plan))
    again = files._plan_general(*files._version(plan))
    os.utime(plan, (plan.stat().st_atime, plan.stat().st_mtime + 10))
    files._plan_general(*files._version(plan))

    assert again is first
    assert files._plan_general.cache_info().misses == 2
