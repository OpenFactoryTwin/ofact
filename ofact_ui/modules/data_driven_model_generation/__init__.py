# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the data_driven_model_generation Dash module (plugin).

Exposes the ADR 0003 plugin interface ``create_layout``,
``register_callbacks`` and ``get_stores`` so the module runs standalone
(``run_standalone.py``) and mounted in the combined app.

Usage example:
    from ofact_ui.modules.data_driven_model_generation import create_layout
    from ofact_ui.modules.data_driven_model_generation import register_callbacks
    from ofact_ui.modules.data_driven_model_generation import get_stores

    app.layout = create_layout()
    register_callbacks(app)
"""

import os
import sys

_MODULES_DIR = os.path.dirname(__file__)
_OFACT_UI_DIR = os.path.normpath(os.path.join(_MODULES_DIR, "..", ".."))
_REPO_ROOT = os.path.dirname(_OFACT_UI_DIR)

# sys.path layout (mirrors run_standalone.py):
# - repo root -> ofact, projects, ofact_ui
# - ofact_ui/ -> styles, modules (bare imports, e.g. ui/layout.py's factotum)
# The bootstrap lives here because ``python -m`` imports this package before
# run_standalone.py runs
for _path in (_REPO_ROOT, _OFACT_UI_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from .register import register_callbacks  # noqa: E402
from .layout import create_layout  # noqa: E402
from .stores import get_stores  # noqa: E402

__all__ = ["create_layout", "register_callbacks", "get_stores"]
