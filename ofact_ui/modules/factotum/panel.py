# This file was developed with AI assistance.
"""
factotum/panel.py – Factotum UI: agent button, speech bubble, chat window.

Example: agent_widget() -> inline button with bubble; chat_window() -> fixed chat panel.

Component IDs (all module-scoped)
  factotum-btn                agent button (blinks until first interaction)
  factotum-bubble             speech bubble (open on startup)
  factotum-btn-close-bubble   dismiss bubble
  factotum-btn-open-chat      open chat window
  factotum-chat               chat panel container
  factotum-chat-messages      scrollable message list
  factotum-chat-input         text input (Enter sends)
  factotum-btn-send
  factotum-btn-close-chat
  factotum-scroll-anchor      clientside scroll sink
  factotum-store-history      list of {"role", "text"}
"""

from __future__ import annotations

import shutil
from pathlib import Path

from dash import dcc, html

_ICON = Path(__file__).parent / "assets" / "llm_agent.png"
_ICON_URL = "/assets/llm_agent.png"

# Scoped CSS – shipped with the module, no global assets folder needed.
_CSS = """
@keyframes factotum-pulse {
    0%   { box-shadow: 0 0 0 0 rgba(41,128,185,0.70); }
    70%  { box-shadow: 0 0 0 8px rgba(41,128,185,0.00); }
    100% { box-shadow: 0 0 0 0 rgba(41,128,185,0.00); }
}
.factotum-blink { animation: factotum-pulse 1.4s ease-out infinite;
                  border-color: #2980b9 !important; }
"""

_BTN = {
    "border": "1px solid #dce1e7",
    "background": "#fff",
    "cursor": "pointer",
    "padding": "4px",
    "display": "flex",
    "alignItems": "center",
    "justifyContent": "center",
    "borderRadius": "4px",
}

_BUBBLE = {
    "display": "block",
    "position": "absolute",
    "top": "45px",
    "right": "0",
    "backgroundColor": "#fff",
    "padding": "16px 20px",
    "borderRadius": "10px",
    "boxShadow": "0 4px 12px rgba(0,0,0,0.15)",
    "zIndex": "1050",
    "width": "300px",
    "border": "1px solid #dce1e7",
    "textAlign": "left",
}

# Bottom-anchored variant (launcher at the lower screen edge): the bubble
# opens upwards instead of downwards.
_BUBBLE_UP = {
    **_BUBBLE,
    "top": "auto",
    "bottom": "45px",
}

_CHAT = {
    "display": "none",
    "position": "fixed",
    "bottom": "20px",
    "right": "20px",
    "width": "360px",
    "height": "480px",
    "backgroundColor": "#fff",
    "border": "1px solid #dce1e7",
    "borderRadius": "10px",
    "boxShadow": "0 8px 24px rgba(0,0,0,0.18)",
    "zIndex": "1100",
    "flexDirection": "column",
    "overflow": "hidden",
}


def icon_src() -> str:
    """Return the agent icon URL, or "" if the source file is missing."""
    if not _ICON.is_file():
        return ""
    return _ICON_URL


def ensure_icon(app) -> None:
    """Copy the agent icon into the app's served assets folder (idempotent)."""
    if not _ICON.is_file():
        return
    assets_dir = Path(app.config["assets_folder"])
    assets_dir.mkdir(exist_ok=True)
    dst = assets_dir / _ICON.name
    if not dst.exists() or dst.stat().st_size != _ICON.stat().st_size:
        shutil.copy2(_ICON, dst)


def _arrow(up: bool = False) -> list[html.Div]:
    """Bubble arrow: outer (border) + inner (fill).

    Args:
        up: Point downwards (bubble opens upwards, launcher at the bottom).
    """
    base = {"position": "absolute", "width": "0", "height": "0"}
    if up:
        outer = {
            **base,
            "bottom": "-11px",
            "right": "15px",
            "borderLeft": "10px solid transparent",
            "borderRight": "10px solid transparent",
            "borderTop": "11px solid #dce1e7",
        }
        inner = {
            **base,
            "bottom": "-10px",
            "right": "16px",
            "borderLeft": "9px solid transparent",
            "borderRight": "9px solid transparent",
            "borderTop": "10px solid #fff",
        }
        return [html.Div(style=outer), html.Div(style=inner)]
    return [
        html.Div(
            style={
                **base,
                "top": "-11px",
                "right": "15px",
                "borderLeft": "10px solid transparent",
                "borderRight": "10px solid transparent",
                "borderBottom": "11px solid #dce1e7",
            }
        ),
        html.Div(
            style={
                **base,
                "top": "-10px",
                "right": "16px",
                "borderLeft": "9px solid transparent",
                "borderRight": "9px solid transparent",
                "borderBottom": "10px solid #fff",
            }
        ),
    ]


def _bubble_btn(label: str, btn_id: str, primary: bool) -> html.Button:
    return html.Button(
        label,
        id=btn_id,
        n_clicks=0,
        style={
            "backgroundColor": "#2980b9" if primary else "#ecf0f1",
            "color": "#fff" if primary else "#2c3e50",
            "border": "none",
            "padding": "6px 12px",
            "borderRadius": "4px",
            "cursor": "pointer",
            "fontSize": "13px",
        },
    )


_CSS_MARKER = "<!-- factotum-css -->"


def inject_css(app) -> None:
    """Inline the module CSS into the app's index HTML (idempotent)."""
    if _CSS_MARKER in app.index_string:
        return
    if "{%css%}" not in app.index_string:
        raise RuntimeError(
            "Factotum CSS injection requires '{%css%}' in app.index_string."
        )
    app.index_string = app.index_string.replace(
        "{%css%}", f"{{%css%}}\n{_CSS_MARKER}\n<style>{_CSS}</style>"
    )


def launcher() -> html.Div:
    """Fixed bottom-right agent launcher (the one widget position).

    Every page mounts the agent button at the same spot — lower screen
    edge, right corner — so the Factotum widget never jumps between
    routes. The bubble opens upwards (``bubble_up=True``); the chat
    window (``chat_window``) opens directly above this spot.

    Returns:
        A ``position: fixed`` Div wrapping :func:`agent_widget`.
    """
    return html.Div(
        agent_widget(bubble_up=True),
        style={
            "position": "fixed",
            "bottom": "20px",
            "right": "20px",
            "zIndex": "900",
        },
    )


def agent_widget(bubble_up: bool = False) -> html.Div:
    """Inline agent button plus speech bubble (self-contained, position:relative).

    Args:
        bubble_up: Open the speech bubble upwards instead of downwards —
            for launchers anchored at the lower screen edge, where a
            downward bubble would leave the viewport.
    """
    return html.Div(
        style={
            "position": "relative",
            "display": "inline-flex",
            "alignItems": "center",
        },
        children=[
            html.Button(
                html.Img(
                    src=icon_src(),
                    style={"height": "24px", "width": "24px", "objectFit": "contain"},
                ),
                id="factotum-btn",
                className="factotum-blink",
                n_clicks=0,
                style=_BTN,
                title="Factotum – LLM Agent",
            ),
            html.Div(
                id="factotum-bubble",
                style=_BUBBLE_UP if bubble_up else _BUBBLE,
                children=[
                    *_arrow(up=bubble_up),
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "10px",
                            "marginBottom": "8px",
                        },
                        children=[
                            html.Img(
                                src=icon_src(),
                                style={
                                    "height": "36px",
                                    "width": "36px",
                                    "objectFit": "contain",
                                    "flexShrink": "0",
                                },
                            ),
                            html.H4(
                                "Hi, I'm Factotum",
                                style={
                                    "margin": "0",
                                    "color": "#2c3e50",
                                    "fontSize": "17px",
                                },
                            ),
                        ],
                    ),
                    html.P(
                        "your support for factory virtualisation and optimization.",
                        style={
                            "margin": "0 0 16px 0",
                            "color": "#7f8c8d",
                            "fontSize": "14px",
                        },
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "8px"},
                        children=[
                            _bubble_btn(
                                "💬  Start chat", "factotum-btn-open-chat", True
                            ),
                            _bubble_btn("Later", "factotum-btn-close-bubble", False),
                        ],
                    ),
                ],
            ),
        ],
    )


def message_bubble(role: str, text: str) -> html.Div:
    """Render a single chat message."""
    is_user = role == "user"
    return html.Div(
        style={
            "display": "flex",
            "justifyContent": "flex-end" if is_user else "flex-start",
            "marginBottom": "8px",
        },
        children=html.Div(
            text,
            style={
                "maxWidth": "78%",
                "padding": "8px 12px",
                "borderRadius": "12px",
                "fontSize": "13px",
                "lineHeight": "1.45",
                "whiteSpace": "pre-wrap",
                "backgroundColor": "#2c3e50" if is_user else "#f1f3f5",
                "color": "#fff" if is_user else "#2c3e50",
            },
        ),
    )


def proposal_card(card: dict) -> html.Div:
    """A proposal to confirm, rendered from its kind's schema (T-0221).

    Args:
        card: ``agent.proposal_card_data`` — title and rows (parameter, value, meaning).
    """
    rows = [
        html.Tr(
            [
                html.Td(
                    name,
                    title=meaning,
                    style={"fontWeight": "600", "paddingRight": "8px"},
                ),
                html.Td(
                    [
                        html.Div(
                            ", ".join(map(str, value))
                            if isinstance(value, (list, tuple))
                            else str(value)
                        ),
                        html.Div(
                            meaning, style={"fontSize": "10px", "color": "#6c757d"}
                        ),
                    ]
                ),
            ]
        )
        for name, value, meaning in card["rows"]
    ]
    warnings = [
        html.Div(f"⚠ {text}", style={"color": "#b35c00", "marginTop": "4px"})
        for text in card.get("warnings", [])
    ]
    return html.Div(
        [
            html.Div(card["title"], style={"fontWeight": "600", "marginBottom": "4px"}),
            html.Table(html.Tbody(rows), style={"fontSize": "12px"}),
            *warnings,
        ],
        className="factotum-proposal-card",
        style={
            "border": "1px solid #27ae60",
            "borderRadius": "8px",
            "padding": "8px 10px",
            "margin": "0 0 8px 4px",
            "backgroundColor": "#f4fbf6",
            "fontSize": "12px",
        },
    )


def sources_list(sources: list) -> html.Div:
    """The doc sections an answer rests on (path § heading), ADR 0044 Explain."""
    return html.Div(
        [
            html.Div("Sources", style={"fontWeight": "600"}),
            html.Ul(
                [
                    html.Li(f"{s.path}" + (f" § {s.heading}" if s.heading else ""))
                    for s in sources
                ],
                style={"margin": "2px 0", "paddingLeft": "18px"},
            ),
        ],
        style={"fontSize": "11px", "color": "#495057", "margin": "-4px 0 6px 4px"},
    )


def trace_details(trace: list) -> html.Details:
    """Collapsible list of the assistant's tool calls (ADR 0044 trace)."""
    return html.Details(
        [
            html.Summary(f"{len(trace)} tool call(s)", style={"cursor": "pointer"}),
            html.Ul(
                [
                    html.Li(
                        f"{entry.name}({entry.arguments})"
                        + (" — error" if entry.error else "")
                    )
                    for entry in trace
                ],
                style={"margin": "4px 0", "paddingLeft": "18px"},
            ),
        ],
        style={"fontSize": "11px", "color": "#6c757d", "margin": "-4px 0 8px 4px"},
    )


def chat_window() -> html.Div:
    """Root-level chat panel (position:fixed → DOM position is irrelevant)."""
    return html.Div(
        [
            dcc.Store(id="factotum-store-history", data=[]),
            # Bridge: app callbacks post requests here, e.g.
            # {"kind": "classify_source", "path": ..., "skiprows": ...}
            dcc.Store(id="factotum-store-request", data=None),
            dcc.Store(id="factotum-store-proposal", data=None),
            # StateModel adaption proposal waiting for confirmation (ADR 0043)
            dcc.Store(id="factotum-store-adaption", data=None),
            # browser page (path, title) for the assistant's page context (T-0214)
            dcc.Store(id="factotum-store-page", data=None),
            # running verification by Simulation and its 5 s poll (T-0222)
            dcc.Store(id="factotum-store-check", data=None),
            dcc.Interval(id="factotum-check-interval", interval=5000, disabled=True),
            html.Div(
                id="factotum-chat",
                style=_CHAT,
                children=[
                    # Header
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "10px",
                            "padding": "10px 14px",
                            "backgroundColor": "#2c3e50",
                            "flexShrink": "0",
                        },
                        children=[
                            html.Img(
                                src=icon_src(),
                                style={
                                    "height": "24px",
                                    "width": "24px",
                                    "objectFit": "contain",
                                },
                            ),
                            html.Span(
                                "Factotum",
                                style={
                                    "color": "#fff",
                                    "fontSize": "14px",
                                    "fontWeight": "600",
                                    "flex": "1",
                                },
                            ),
                            html.Button(
                                "✕",
                                id="factotum-btn-close-chat",
                                n_clicks=0,
                                style={
                                    "background": "none",
                                    "border": "none",
                                    "color": "#fff",
                                    "fontSize": "15px",
                                    "cursor": "pointer",
                                },
                            ),
                        ],
                    ),
                    # Message list
                    html.Div(
                        id="factotum-chat-messages",
                        style={
                            "flex": "1",
                            "overflowY": "auto",
                            "padding": "14px",
                            "backgroundColor": "#fff",
                        },
                        children=[
                            message_bubble(
                                "agent",
                                "Hi, I'm Factotum. How can I support you in your Factory virtualization and "
                                "analytics process?",
                            )
                        ],
                    ),
                    html.Div(id="factotum-scroll-anchor", style={"display": "none"}),
                    html.Div(
                        id="factotum-check-status",
                        style={
                            "fontSize": "11px",
                            "color": "#6c757d",
                            "padding": "0 14px",
                        },
                    ),
                    # Confirm / discard a StateModel adaption proposal (ADR 0043)
                    html.Div(
                        id="factotum-adaption-actions",
                        style={"display": "none"},
                        children=[
                            html.Button(
                                "Übernehmen",
                                id="factotum-btn-apply-adaption",
                                n_clicks=0,
                                style={
                                    "backgroundColor": "#27ae60",
                                    "color": "#fff",
                                    "border": "none",
                                    "borderRadius": "6px",
                                    "padding": "6px 12px",
                                    "marginRight": "6px",
                                    "cursor": "pointer",
                                },
                            ),
                            html.Button(
                                "Verwerfen",
                                id="factotum-btn-discard-adaption",
                                n_clicks=0,
                                style={
                                    "backgroundColor": "#95a5a6",
                                    "color": "#fff",
                                    "border": "none",
                                    "borderRadius": "6px",
                                    "padding": "6px 12px",
                                    "cursor": "pointer",
                                },
                            ),
                        ],
                    ),
                    # Input row
                    html.Div(
                        style={
                            "display": "flex",
                            "gap": "6px",
                            "padding": "10px",
                            "borderTop": "1px solid #eee",
                            "flexShrink": "0",
                        },
                        children=[
                            dcc.Input(
                                id="factotum-chat-input",
                                type="text",
                                placeholder="Write message…",
                                debounce=False,
                                style={
                                    "flex": "1",
                                    "border": "1px solid #dce1e7",
                                    "borderRadius": "6px",
                                    "padding": "7px 10px",
                                    "fontSize": "13px",
                                    "outline": "none",
                                },
                            ),
                            html.Button(
                                "➤",
                                id="factotum-btn-send",
                                n_clicks=0,
                                style={
                                    "backgroundColor": "#2980b9",
                                    "color": "#fff",
                                    "border": "none",
                                    "borderRadius": "6px",
                                    "padding": "7px 14px",
                                    "cursor": "pointer",
                                    "fontSize": "14px",
                                },
                            ),
                        ],
                    ),
                ],
            ),
        ]
    )
