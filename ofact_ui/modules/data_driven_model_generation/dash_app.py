# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Dash application instance.
Kept separate to avoid circular imports between layout and callbacks.

Dash 4 serves exactly one assets folder — fixed here to the package-wide
``ofact_ui/assets`` (the single point of truth: brand assets, the global
stylesheet and the agent illustrations all live there; every entry point
serves that same folder, nothing gets copied around).

Example::

    from ofact_ui.modules.data_driven_model_generation.dash_app import app
"""

from pathlib import Path

import dash
import dash_bootstrap_components as dbc

# ofact_ui/modules/data_driven_model_generation → ofact_ui/assets
_SERVED_ASSETS = Path(__file__).resolve().parents[2] / "assets"

app = dash.Dash(
    __name__,
    title="OFacT Generation Pipeline Modelling",
    update_title=None,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.FONT_AWESOME],
    assets_folder=str(_SERVED_ASSETS),
    suppress_callback_exceptions=True,
)
server = app.server
