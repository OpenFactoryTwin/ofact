# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests that every module of the Assistant packages imports (E-028 T-0264).

A safety net for the moves of ADR 0046: a broken import shows up here even in a module
without tests. Each move task replaces the package path in ``PACKAGES``.

Usage example:
    pytest -q ofact/tests/test_assistant_modules_import.py
"""

import importlib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = [
    "ofact/cross_cutting",
    "ofact/planning_services/assistant",
    "ofact/env/data_integration/integration_assistant",
]
# scripts that run on import (no __main__ guard); main.py was deleted in T-0265
EXCLUDED: set[str] = set()


def _modules():
    for package in PACKAGES:
        for path in sorted((_ROOT / package).rglob("*.py")):
            relative = path.relative_to(_ROOT).as_posix()
            if "/tests/" in relative or relative in EXCLUDED:
                continue
            name = relative[: -len(".py")].replace("/", ".")
            yield name.removesuffix(".__init__")


@pytest.mark.parametrize("module", list(_modules()))
def test_module_imports(module):
    importlib.import_module(module)
