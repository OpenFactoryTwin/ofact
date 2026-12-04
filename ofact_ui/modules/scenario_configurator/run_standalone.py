# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the standalone entry point of the scenario configurator (Port 8054).

Usage example:
    python -m ofact_ui.modules.scenario_configurator.run_standalone
"""

import os
import sys
from pathlib import Path

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import dash  # noqa: E402
import dash_bootstrap_components as dbc  # noqa: E402

from ofact_ui.modules.scenario_configurator import (  # noqa: E402
    create_layout,
    register_callbacks,
)

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True,  # the forms are rendered from the store
    title="Scenario configurator",
    # the single served assets folder of every entry point (agent
    # illustrations and brand assets live there)
    assets_folder=str(Path(__file__).resolve().parents[2] / "assets"),
)
app.layout = create_layout()
register_callbacks(app)

if __name__ == "__main__":
    app.run(debug=True, port=8054)
