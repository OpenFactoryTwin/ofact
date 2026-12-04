# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the test module of the benchmark snapshot (old code for A/B runs).

Usage example:
    pytest -q ofact/twin/agent_control_v2/tests/test_benchmark_snapshot.py
"""

from pathlib import Path

from ofact.twin.agent_control_v2.benchmarks import t_shirt_v2_runtime

_OFACT = Path(t_shirt_v2_runtime.__file__).resolve().parents[3]


def test_snapshot_copies_code_and_config(tmp_path):
    t_shirt_v2_runtime.snapshot(tmp_path)

    for relative in ("twin/state_model/time.py", "env/simulation/v2/engine.py"):
        copied = tmp_path / "ofact" / relative
        assert copied.read_bytes() == (_OFACT / relative).read_bytes()


def test_snapshot_skips_data_and_bytecode(tmp_path):
    t_shirt_v2_runtime.snapshot(tmp_path)

    suffixes = {
        path.suffix for path in (tmp_path / "ofact").rglob("*") if path.is_file()
    }
    assert suffixes <= {".py", ".json", ".yaml", ".yml"}
