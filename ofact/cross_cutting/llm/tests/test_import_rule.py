# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the import rule of the cross-cutting package (ADR 0046 rule 1).

``ofact.cross_cutting`` imports nothing from ``twin``, ``env``, ``planning_services`` or
``ofact_ui``; every building block may import it.

Usage example:
    pytest -q ofact/cross_cutting/llm/tests/test_import_rule.py
"""

import ast
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[2]
_FORBIDDEN = ("ofact.twin", "ofact.env", "ofact.planning_services", "ofact_ui")


def _imported_modules(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_the_package_exists():
    assert (_PACKAGE / "__init__.py").is_file()


def test_cross_cutting_imports_no_domain_package():
    violations = [
        f"{path.relative_to(_PACKAGE)}: {module}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        if "__pycache__" not in path.parts
        for module in _imported_modules(path)
        if module.startswith(_FORBIDDEN)
    ]
    assert violations == []
