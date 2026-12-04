# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the layout factory of the factory_visualization plugin.

Returns an ``html.Iframe`` embedding the React microfrontend (T-0015) — by
default the production bundle served under ``/fv/react/`` (``static.py``,
ADR 0015), with ``FV_REACT_DEV=1`` the Vite dev server on Port 3000 — plus
the ``dcc.Store`` components that back the postMessage bridge (ADR 0003,
T-0016) and the playback speed store with its control-bar slider (T-0023).
All component IDs are prefixed ``fv-``.

Usage example:
    from ofact_ui.modules.factory_visualization.layout import create_layout

    app.layout = create_layout()
"""

import os

from dash import dcc, html
from dash.development.base_component import Component

from .callbacks import (
    SIM_STEP,
    TICK_INTERVAL_MS,
    SPEED_SLIDER_MAX,
    SPEED_SLIDER_MIN,
    slider_from_speed,
)

REACT_DEV_URL = "http://localhost:3000"
REACT_STATIC_URL = "/fv/react/index.html"


def react_iframe_url() -> str:
    """Return the iframe source: built bundle by default, dev server via env."""
    if os.environ.get("FV_REACT_DEV") == "1":
        return REACT_DEV_URL
    return REACT_STATIC_URL


def create_layout() -> Component:
    """Return the factory_visualization top-level layout fragment."""
    return html.Div(
        [
            _create_controls(),
            html.Iframe(
                id="fv-iframe",
                src=react_iframe_url(),
                style={"width": "100%", "flex": "1", "border": "none"},
            ),
            dcc.Interval(
                id="fv-anim-interval",
                interval=TICK_INTERVAL_MS,
                disabled=True,
                n_intervals=0,
            ),
            *_create_stores(),
        ],
        style={
            "height": "60vh",
            "width": "100%",
            "display": "flex",
            "flexDirection": "column",
            "border": "1px solid #c8d0da",
            "borderRadius": "4px",
            "background": "#ffffff",
        },
    )


_BTN_STYLE = {
    "padding": "5px 14px",
    "border": "1px solid #c8d0da",
    "borderRadius": "4px",
    "background": "#fafbfc",
    "cursor": "pointer",
    "fontSize": "13px",
}


def _create_controls() -> html.Div:
    """Return the control bar: title, status line, playback buttons, speed slider.

    The speed slider is logarithmic: its value is log10 of the real-time
    factor, so -1 to 3 spans 0.1×–1000× with factor marks. ``save_speed``
    stores the simulation-seconds per 100 ms playback tick in the
    ``fv-speed-store`` (T-0023). The ``fv-status`` line
    makes the postMessage bridge observable without DevTools: a server
    callback echoes the last mirror-store message type (``state:init`` /
    ``simulation:frame``) so a blank iframe can be told apart from a missing
    data push.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Span(
                        "🏭  Factory Visualization (React)",
                        style={
                            "fontWeight": "600",
                            "fontSize": "15px",
                            "color": "#2c3e50",
                        },
                    ),
                    html.Span(
                        "waiting for state model (run Run All first)",
                        id="fv-status",
                        style={"fontSize": "13px", "color": "#6b7785"},
                    ),
                ],
                style={
                    "display": "flex",
                    "gap": "0.75rem",
                    "alignItems": "baseline",
                    "flexWrap": "wrap",
                },
            ),
            html.Button("Start", id="fv-btn-play", n_clicks=0, style=_BTN_STYLE),
            html.Button("Stop", id="fv-btn-stop", n_clicks=0, style=_BTN_STYLE),
            html.Button("Reset", id="fv-btn-reset", n_clicks=0, style=_BTN_STYLE),
            html.Span(
                "Speed:",
                style={
                    "fontSize": "13px",
                    "color": "#6b7785",
                    "whiteSpace": "nowrap",
                },
            ),
            html.Div(
                style={"flex": "1", "minWidth": "120px", "maxWidth": "240px"},
                children=[
                    dcc.Slider(
                        id="fv-speed-slider",
                        min=SPEED_SLIDER_MIN,
                        max=SPEED_SLIDER_MAX,
                        step=0.01,
                        value=slider_from_speed(SIM_STEP),
                        marks={
                            -1: "0.1×",
                            0: "1×",
                            1: "10×",
                            2: "100×",
                            3: "1000×",
                        },
                        tooltip={"placement": "bottom", "always_visible": False},
                    )
                ],
            ),
            html.Div(id="fv-sim-clock", children=""),
        ],
        style={
            "display": "flex",
            "gap": "0.5rem",
            "alignItems": "center",
            "flexWrap": "wrap",
            "padding": "0.5rem 0.5rem 0.25rem 0.5rem",
            "borderBottom": "1px solid #dce1e7",
        },
    )


def _create_stores() -> list[dcc.Store]:
    """Return the fv-local dcc.Store components: bridge mirrors and playback."""
    return [
        dcc.Store(id="fv-react-state-mirror", data=None),
        dcc.Store(id="fv-selection-state", data=None),
        dcc.Store(id="fv-position-state", data=None),
        dcc.Store(id="fv-incoming-message", data=None),
        dcc.Store(id="fv-bridge-installed", data=False),
        dcc.Store(id="fv-bridge-sent", data=False),
        dcc.Store(
            id="fv-anim-store",
            data={"elapsed_s": 0.0, "progress": 0.0, "current": None},
        ),
        dcc.Store(id="fv-speed-store", data=SIM_STEP),
    ]
