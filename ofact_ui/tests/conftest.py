# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.

"""This file is the pytest configuration for the central ofact_ui test packages.

It mirrors the production ``sys.path`` setup in ``ofact_ui/app.py`` so both the
``ofact_ui`` package (imported as ``ofact_ui.modules...``, ``ofact_ui.pages...``)
and the bare top-level modules (``styles``, ``modules.*``, ``pages.*``) resolve
when tests are collected from the repo root. The bootstrap applies recursively
to every test package below this directory.

Usage example:
    pytest -q ofact_ui/tests
"""

import os
import sys

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_OFACT_UI_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
for _path in (_REPO_ROOT, _OFACT_UI_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)
