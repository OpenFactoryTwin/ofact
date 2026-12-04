# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the standalone entry point of the factory_visualization plugin.

Thin ADR 0003 wrapper that starts the factory_visualization module as its own
Dash app on Port 8053 with a minimal sidebar and the React microfrontend
embedded via iframe (T-0015, T-0016).

Usage example:
    python -m ofact_ui.modules.factory_visualization.run_standalone
"""

import os
import sys

import dash
from dash import html

_MODULES_DIR = os.path.dirname(__file__)
_OFACT_UI_DIR = os.path.normpath(os.path.join(_MODULES_DIR, "..", ".."))
_REPO_ROOT = os.path.dirname(_OFACT_UI_DIR)

# FV has no legacy dependencies — only repo root (for ofact_ui, ofact) is needed.
for _path in (_REPO_ROOT,):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from ofact_ui.modules.factory_visualization import (  # noqa: E402
    create_layout,
    register_callbacks,
)

app = dash.Dash(__name__)
register_callbacks(app)
app.layout = html.Div(
    [
        html.Aside(
            [html.H3("Factory Visualization")],
            style={
                "position": "fixed",
                "width": "14rem",
                "height": "100vh",
                "top": "0",
                "left": "0",
                "background": "#222",
                "color": "#fff",
                "padding": "1rem",
            },
        ),
        html.Main(
            [create_layout()],
            style={"margin-left": "14rem", "height": "100vh"},
        ),
    ]
)

if __name__ == "__main__":
    app.run(debug=True, port=8053)
