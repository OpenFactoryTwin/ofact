# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that the live LLM tests run only on explicit opt-in (E-028 T-0266).

The live module is run in a subprocess with an ``api_key`` in the environment (as a
``.env`` would provide it) and without ``OFACT_LIVE_LLM``: every live test must be
skipped. The endpoint points to an unreachable local address, so no request can leave
the machine even if the gate fails.

Usage example:
    pytest -q ofact/env/data_integration/integration_assistant/tests/test_live_llm_gate.py
"""

import os
import re
import subprocess
import sys
from pathlib import Path

_LIVE = Path(__file__).with_name("test_llm_integration.py")
_ROOT = Path(__file__).resolve().parents[5]


def _run_live_module(**variables: str) -> subprocess.CompletedProcess:
    environment = {
        k: v for k, v in os.environ.items() if k not in ("OFACT_LIVE_LLM", "api_key")
    }
    environment.update(
        api_key="gate-test-key",
        api_endpoint="http://127.0.0.1:9/v1",
        llm_max_retries="0",
        llm_timeout="2",
        PYTHONPATH=str(_ROOT),
        **variables,
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:warnings",
            _LIVE,
        ],
        cwd=_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_live_tests_are_skipped_without_opt_in_even_with_a_key():
    completed = _run_live_module()
    summary = next(
        line
        for line in reversed(completed.stdout.splitlines())
        if re.search(r"\d+ (passed|failed|skipped|error)", line)
    )
    assert "skipped" in summary and "passed" not in summary, completed.stdout[-800:]
    assert "failed" not in summary and "error" not in summary, completed.stdout[-800:]
    assert "OFACT_LIVE_LLM=1" in completed.stdout
