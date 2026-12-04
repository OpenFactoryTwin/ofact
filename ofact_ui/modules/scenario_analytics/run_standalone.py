# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the standalone entry point of the scenario_analytics plugin.

Thin ADR 0003 wrapper that starts the scenario_analytics module as its own
Dash app on Port 8051 without a sidebar. After the ADR 0007 split (T-0030),
the full layout is owned by ``scenario_management``; the standalone app
registers SM callbacks first (layout + lifecycle) then SA callbacks
(analytics), then the factory_visualization callbacks backing the shared
physical-model modal (ADR 0016), and uses the SM layout.

Usage example:
    python -m ofact_ui.modules.scenario_analytics.run_standalone
"""

import os
import sys

_MODULES_DIR = os.path.dirname(__file__)
_OFACT_UI_DIR = os.path.normpath(os.path.join(_MODULES_DIR, "..", ".."))
_REPO_ROOT = os.path.dirname(_OFACT_UI_DIR)

# sys.path layout:
# - repo root -> ofact, projects, ofact_ui
# - ofact_ui/     -> styles, modules (shared, factotum, scenario_analytics, ...)
for _path in (_REPO_ROOT, _OFACT_UI_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from ofact_ui.modules.scenario_analytics import (  # noqa: E402
    create_layout,
    register_callbacks as register_sa,
)
from ofact_ui.modules.scenario_analytics.layout import _engine  # noqa: E402
from ofact_ui.modules.factory_visualization import (  # noqa: E402
    register_callbacks as register_fv,
)

app = _engine().app
register_sa(app)
register_fv(app)
# No editor mounts of agent_model_adaption here: the Control tab ("mg-ctl")
# lives on the Model Generation page; the SA columns' agent-control panels
# are wired by register_sa (scenario_analytics.register, ADR 0039).
app.layout = create_layout()

if __name__ == "__main__":
    app.run(debug=True, port=8051)
