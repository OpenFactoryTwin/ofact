# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the test module of the v2 agent-control settings.

Usage example::

    pytest -q ofact/twin/agent_control_v2/tests/test_settings.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import ofact.twin.agent_control_v2.settings as settings


def test_settings_load_without_env_file(tmp_path: Path) -> None:
    copy = tmp_path / "settings.py"
    shutil.copy(settings.__file__, copy)
    result = subprocess.run(
        [sys.executable, str(copy)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr
