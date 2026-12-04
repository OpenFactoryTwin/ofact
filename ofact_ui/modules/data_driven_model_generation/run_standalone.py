# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the standalone entry point of the data_driven_model_generation plugin.

Thin wrapper (ADR 0003) that starts the data_driven_model_generation module as its own
Dash app on Port 8052 without a sidebar. It reuses the module-global Dash
instance from ``ofact_ui.modules.data_driven_model_generation.dash_app`` so the callback
decorators register on the running app.

Usage example:
    python -m ofact_ui.modules.data_driven_model_generation.run_standalone
"""

import os
import sys

_MODULES_DIR = os.path.dirname(__file__)
_OFACT_UI_DIR = os.path.normpath(os.path.join(_MODULES_DIR, "..", ".."))
_REPO_ROOT = os.path.dirname(_OFACT_UI_DIR)

# sys.path layout:
# - repo root -> ofact, projects, ofact_ui
# - ofact_ui/    -> styles, modules (shared, factotum, data_driven_model_generation, ...)
for _path in (_REPO_ROOT, _OFACT_UI_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from ofact_ui.modules.data_driven_model_generation import (  # noqa: E402
    create_layout,
    register_callbacks,
)
from ofact_ui.modules.data_driven_model_generation.dash_app import app  # noqa: E402
from ofact_ui.modules.manual_model_generation import (  # noqa: E402
    register_callbacks as register_mad,
)
from modules import factotum  # noqa: E402

from ofact_ui.modules.agent_model_adaption import (  # noqa: E402
    register_callbacks as register_ama,
)

register_callbacks(app)
register_mad(app, standalone=False)
# Control-tab adaption editor only ("mg-ctl", ADR 0039); no scenario
# editor prefixes are mounted on this page.
register_ama(app, standalone=False)
factotum.register(app)
app.layout = create_layout()

if __name__ == "__main__":
    app.run(debug=True, port=8052)
