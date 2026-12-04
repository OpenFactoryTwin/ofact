# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the landing page of the app (user, 2026-12-02).

The start of the twin workflow: the active project and two steps — Model
Generation (the State Model of the factory) and Scenario Analytics (simulate and
compare Scenarios) — each with the number of saved models. The factory
visualization is part of both steps, so it has no card of its own.

Usage example:
    from pages.general import create_layout

    layout = create_layout()
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, ctx, dcc, html
from dash.exceptions import PreventUpdate
from dash.development.base_component import Component

from modules import factotum

NAV_ID = "nav-home"
ROUTES = ("/", "/home")
IS_DEFAULT = True

# the creation modes of Model Generation, as in the sidebar: (label, icon, mode)
MODEL_GENERATION_MODES = (
    ("Manually", "fa-solid fa-screwdriver-wrench", "manual"),
    ("Data-Driven", "fa-solid fa-database", "from_data"),
)
_MODE_BUTTON = "home-mg-mode"

# the steps of the twin workflow: (id, icon, title, info, route)
STEPS = (
    (
        "model-generation",
        "📦",
        "Model Generation",
        "Create the State Model of the factory, from data or by hand.",
        "/model-generation",
    ),
    (
        "scenario-analytics",
        "📊",
        "Scenario Analytics",
        "Simulate Scenarios of the factory and compare their results.",
        "/scenario-analytics",
    ),
)

# the slogan under the title, one line per sentence (user, 2026-12-02)
SLOGAN = (
    "From Event Data to Digital Twin Model.",
    "From Digital Twin Model to Decision Support.",
)
# the highlighted parts of the slogan in the order their background appears,
# after the words are in (user, 2026-12-02): (phrase, colour)
HIGHLIGHTS = (
    ("Event Data", "#bde0fe"),
    ("Decision Support", "#ffe8a3"),
    ("Digital Twin Model", "#b7e4c7"),
)
# seconds between two highlights
_HIGHLIGHT_STEP = 0.6
# seconds between two words of the slogan and the pause between its lines
_WORD_STEP = 0.12
_LINE_PAUSE = 0.4

_CARD_STYLE = {
    "minWidth": "260px",
    "maxWidth": "340px",
    "flex": "1",
    "boxShadow": "0 6px 20px rgba(0, 0, 0, 0.35)",
    "borderRadius": "0",
}

# the look of Factotum's "Start chat" button (modules/factotum/panel.py)
_OPEN_STYLE = {
    "backgroundColor": "#2980b9",
    "color": "#ffffff",
    "padding": "6px 12px",
    "borderRadius": "4px",
    "fontSize": "13px",
    "textDecoration": "none",
    "border": "none",
    "cursor": "pointer",
}

# the project photo, also the hero image of the docs site (docs/overrides/home.html)
BACKGROUND_IMAGE = "/assets/home_background.jpg"
_HERO_STYLE = {
    "backgroundImage": (
        # the photo at alpha 0.5 on white (user, 2026-12-02)
        "linear-gradient(rgba(255, 255, 255, 0.5), rgba(255, 255, 255, 0.5)), "
        f"url('{BACKGROUND_IMAGE}')"
    ),
    "backgroundSize": "cover",
    "backgroundPosition": "center 35%",
    "minHeight": "calc(100vh - 32px)",
    # no rounded corners (user, 2026-12-02)
    "padding": "48px 40px",
    "color": "#212529",
    # title, project line and cards in the middle (user, 2026-12-02)
    "display": "flex",
    "flexDirection": "column",
    "alignItems": "center",
    "justifyContent": "center",
    "textAlign": "center",
    "textShadow": "0 0 6px rgba(255, 255, 255, 0.9)",
}


def project_counts(project_dir: Optional[Path]) -> dict[str, int]:
    """Number of saved models of a project.

    Args:
        project_dir: The project folder (holds ``models/``), or None.

    Returns:
        ``state_models``, ``agent_models`` and ``scenarios`` (0 without project).
    """
    if project_dir is None:
        return {"state_models": 0, "agent_models": 0, "scenarios": 0}
    models = project_dir / "models"

    def count(folder: str, pattern: str) -> int:
        path = models / folder
        return len(list(path.glob(pattern))) if path.is_dir() else 0

    return {
        "state_models": count("state", "*.xlsx"),
        "agent_models": count("agents", "*_v2.yaml"),
        "scenarios": count("scenarios", "*.yaml"),
    }


def project_dir_of(projects_base: Path, project_value: Optional[str]) -> Optional[Path]:
    """The folder of the selected project (``project`` or ``project/scenarios/x``).

    Args:
        projects_base: The folder that holds the projects.
        project_value: Value of the sidebar project selection.

    Returns:
        The existing project folder inside ``projects_base``, or None.
    """
    if not project_value:
        return None
    project = str(project_value).split("/scenarios/", 1)[0]
    base = projects_base.resolve()
    folder = (projects_base / project).resolve()
    if base not in folder.parents or not folder.is_dir():
        return None
    return folder


def _step_actions(step_id: str, route: str) -> html.Div:
    """The buttons of a card, styled like Factotum's "Start chat" button.

    Model Generation offers its two creation modes (user, 2026-12-02); the
    other steps one "Open" link.
    """
    if step_id == "model-generation":
        buttons = [
            html.Button(
                [html.I(className=f"{icon} me-2"), label],
                id={"type": _MODE_BUTTON, "mode": mode},
                n_clicks=0,
                style=_OPEN_STYLE,
            )
            for label, icon, mode in MODEL_GENERATION_MODES
        ]
    else:
        buttons = [
            dcc.Link(
                [html.I(className="fa-solid fa-chart-line me-2"), "Analytics"],
                href=route,
                className="d-inline-block",
                style=_OPEN_STYLE,
            )
        ]
    return html.Div(buttons, className="d-flex justify-content-center gap-2 mt-3")


def _word(word: str, delay: float) -> html.Span:
    return html.Span(
        word, className="home-word", style={"animationDelay": f"{delay:.2f}s"}
    )


def _words(text: str, delay: float) -> tuple[list, float]:
    """Spans for the words of a text, separated by spaces, and the next delay."""
    children: list = []
    for word in text.split():
        if children:
            children.append(" ")
        children.append(_word(word, delay))
        delay += _WORD_STEP
    return children, delay


def _segments(sentence: str) -> list[tuple[str, int | None]]:
    """The sentence split into plain text and highlighted phrases.

    Returns:
        ``(text, index)`` pairs; ``index`` is the position of the phrase in
        :data:`HIGHLIGHTS`, ``None`` for plain text.
    """
    segments: list[tuple[str, int | None]] = []
    rest = sentence
    while rest:
        found = [
            (rest.find(phrase), index)
            for index, (phrase, _) in enumerate(HIGHLIGHTS)
            if phrase in rest
        ]
        if not found:
            segments.append((rest, None))
            break
        start, index = min(found)
        if start:
            segments.append((rest[:start], None))
        phrase = HIGHLIGHTS[index][0]
        segments.append((phrase, index))
        rest = rest[start + len(phrase) :]
    return segments


def slogan() -> html.Div:
    """The slogan, built up word by word (CSS ``home-word`` in assets/home.css).

    Once all words are in, the highlighted phrases get their coloured
    background one after another in the order of :data:`HIGHLIGHTS`
    (CSS ``home-highlight``, user 2026-12-02).

    Returns:
        One line per sentence; each word carries its animation delay, the
        second line starts after the first.
    """
    built = []
    delay = 0.3
    for sentence in SLOGAN:
        parts: list = []
        for text, index in _segments(sentence):
            words, delay = _words(text, delay)
            if parts and not text.startswith((".", ",")):
                parts.append(" ")
            if index is None:
                parts += words
            else:
                parts.append((index, words))
        built.append(parts)
        delay += _LINE_PAUSE
    # the highlights start after the last word
    start = delay
    lines = []
    for parts in built:
        children = []
        for part in parts:
            if isinstance(part, tuple):
                index, words = part
                colour = HIGHLIGHTS[index][1]
                part = html.Span(
                    words,
                    className="home-highlight",
                    style={
                        "animationDelay": f"{start + index * _HIGHLIGHT_STEP:.2f}s",
                        "backgroundImage": f"linear-gradient({colour}, {colour})",
                    },
                )
            children.append(part)
        lines.append(html.Div(children))
    return html.Div(
        lines,
        id="home-slogan",
        className="mb-3",
        style={"fontSize": "20px", "fontWeight": 500, "lineHeight": 1.7},
    )


def _step_card(step_id: str, icon: str, title: str, info: str, route: str) -> dbc.Card:
    info_id = f"home-info-{step_id}"
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    [
                        html.Span(icon, style={"fontSize": "28px"}),
                        html.H5(title, className="mb-0 ms-2"),
                        html.I(
                            className="fa-solid fa-circle-info ms-2",
                            id=info_id,
                            style={"color": "#6c757d", "cursor": "help"},
                        ),
                        dbc.Tooltip(info, target=info_id, placement="right"),
                    ],
                    className="d-flex align-items-center",
                ),
                html.Div(id=f"home-count-{step_id}", className="small text-muted mt-2"),
                _step_actions(step_id, route),
            ]
        ),
        style=_CARD_STYLE,
    )


def create_layout(standalone: bool = False) -> Component:
    """Return the landing page.

    Args:
        standalone: Kept for the page signature; the page has no standalone mode.

    Returns:
        The page: project line, then the workflow cards.
    """
    cards: list = []
    for index, step in enumerate(STEPS):
        if index:
            cards.append(
                html.I(
                    className="fa-solid fa-arrow-right",
                    style={"fontSize": "22px", "color": "#212529"},
                )
            )
        cards.append(_step_card(*step))
    hero = html.Div(
        [
            dcc.Store(id="home-mounted", data=True),
            html.H2("Open Factory Twin", className="mb-1 fw-bold"),
            slogan(),
            html.Div(id="home-project", className="mb-5", style={"opacity": 0.9}),
            html.Div(
                cards,
                className="d-flex align-items-center justify-content-center "
                "flex-wrap gap-3",
                style={"textAlign": "left", "textShadow": "none"},
            ),
        ],
        id="home-hero",
        style=_HERO_STYLE,
    )
    # Factotum outside the hero, so it keeps its own text style
    return html.Div([hero, factotum.launcher(), factotum.chat_window()])


def register_callbacks(app, projects_base: Path) -> None:
    """Fill the project line and the counts of the cards from the active project.

    Args:
        app: The Dash app.
        projects_base: The folder that holds the projects.
    """
    from ofact_ui.modules.shared.state.store import STORE_PROJECT

    @app.callback(
        Output("home-project", "children"),
        Output("home-count-model-generation", "children"),
        Output("home-count-scenario-analytics", "children"),
        Input("home-mounted", "data"),
        Input(STORE_PROJECT, "data"),
    )
    def show_project(_mounted, project_value):
        folder = project_dir_of(projects_base, project_value)
        if folder is None:
            return "Select a project in the sidebar.", "", ""
        counts = project_counts(folder)
        return (
            html.Span(["Project: ", html.Strong(folder.name)]),
            f"{counts['state_models']} State Models",
            f"{counts['scenarios']} Scenarios · {counts['agent_models']} Agent Models",
        )

    @app.callback(
        Output("url", "pathname", allow_duplicate=True),
        Output("nav-mg-mode-request", "data", allow_duplicate=True),
        Input({"type": _MODE_BUTTON, "mode": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def open_model_generation(clicks):
        # the same request as the sidebar sub-items (index.py, 3c)
        if not any(clicks or []) or not isinstance(ctx.triggered_id, dict):
            raise PreventUpdate
        return mode_request(ctx.triggered_id["mode"])


def mode_request(mode: str) -> tuple[str, str]:
    """Pathname and mode request that open Model Generation in one mode.

    Args:
        mode: ``manual`` or ``from_data``.

    Returns:
        The pathname and the value of the ``nav-mg-mode-request`` store.
    """
    if mode not in {m for _, _, m in MODEL_GENERATION_MODES}:
        raise PreventUpdate
    return "/model-generation", mode
