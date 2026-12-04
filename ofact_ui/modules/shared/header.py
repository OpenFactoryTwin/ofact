# This file was developed with AI assistance.
"""Shared Header — logo, title, optional Factotum widget and config placeholder.

Used by the sub-apps (dashboard, model generation) when they run standalone
or embedded in the sidebar iframe. The sidebar (port 8050) owns the main
branding; sub-apps repeat the logo only so a standalone tab still looks right.
Set ``show_logo=False`` when the logo is already visible in the surrounding
shell.

Example::

    from ofact_ui.modules.shared.header import create_header
    from ofact_ui.modules import factotum
    create_header(title="Scenario Analytics",
                  projects_btn_id="settings-btn",
                  factotum_widget=factotum.agent_widget(),
                  config_placeholder=True,
                  show_logo=False)
"""

import dash_bootstrap_components as dbc
from dash import dcc, html

from styles import TITLE_COLOR


def create_header(
    title: str,
    projects_btn_id: str = None,
    logo_src: str = "/assets/ofact-logo.png",
    factotum_widget: html.Div = None,
    config_placeholder: bool = False,
    extra_children: list = None,
    show_logo: bool = True,
) -> html.Div:
    """Render a shared app header: logo + title on the left, extras on the right.

    Args:
        title: Heading text shown next to the logo.
        projects_btn_id: If given, render a "Projects" button with this ID
            (wired by the caller's callback to open a settings/modal).
        logo_src: Path to the logo image served from ``/assets/``.
        factotum_widget: Optional ``factotum.agent_widget()`` to embed on the right.
        config_placeholder: If True, render a disabled config dropdown as a
            visual placeholder only (no callback wired).
        extra_children: Optional list of additional html elements appended to
            the right side (before the factotum widget). Used by apps that need
            custom dropdowns or pickers in the header row.
        show_logo: If True (default), render the logo image. Set False when
            the logo is already shown in the surrounding shell (sidebar).
    """
    left_children = []
    if show_logo:
        left_children.append(
            html.Img(
                src=logo_src,
                style={
                    "height": "48px",
                    "width": "auto",
                    "objectFit": "contain",
                    "flexShrink": "0",
                },
            )
        )
    left_children.append(
        html.H1(
            title,
            style={
                "margin": "0",
                "fontSize": "26px",
                "lineHeight": "1.2",
                "color": TITLE_COLOR,
            },
        )
    )

    left = html.Div(
        style={"display": "flex", "alignItems": "center", "gap": "14px"},
        children=left_children,
    )

    right_children = []
    if projects_btn_id:
        right_children.append(
            dbc.Button(
                [html.I(className="fas fa-folder-open me-2"), "Projects"],
                id=projects_btn_id,
                color="outline-primary",
                size="sm",
                n_clicks=0,
                className="fw-semibold px-3",
            )
        )
    if config_placeholder:
        right_children.append(
            dcc.Dropdown(
                id="dd-config-placeholder",
                options=[{"label": "Config (placeholder)", "value": "_placeholder"}],
                value="_placeholder",
                disabled=True,
                clearable=False,
                style={"width": "240px", "fontSize": "13px"},
            )
        )
    if extra_children:
        right_children.extend(extra_children)
    if factotum_widget is not None:
        right_children.append(factotum_widget)

    right = (
        html.Div(
            style={"display": "flex", "alignItems": "flex-start", "gap": "12px"},
            children=right_children,
        )
        if right_children
        else html.Div()
    )

    return html.Div(
        style={
            "display": "flex",
            "alignItems": "flex-start",
            "justifyContent": "space-between",
            "flexWrap": "wrap",
            "gap": "12px",
            "marginTop": "8px",
            "marginBottom": "4px",
        },
        children=[left, right],
    )
