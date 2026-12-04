# This file was developed with AI assistance.
"""
factotum/callbacks.py – Callback registration for the Factotum agent.

Example: register(app) -> bubble toggle, chat toggle and message handling active.
"""

from __future__ import annotations

from dash import Input, Output, State, callback_context, no_update
from dash.exceptions import PreventUpdate

from .agent import (
    adaption_reply,
    assistant_reply,
    button_label,
    decide_first,
    handle_request,
    proposal_card_data,
    proposal_queue,
    respond,
    verification_update,
)
from .panel import (
    ensure_icon,
    inject_css,
    message_bubble,
    proposal_card,
    sources_list,
    trace_details,
)


def register(app) -> None:
    """Attach all Factotum callbacks to `app` and inject the module CSS."""
    ensure_icon(app)
    inject_css(app)

    @app.callback(
        Output("factotum-bubble", "style"),
        Output("factotum-btn", "className"),
        Input("factotum-btn", "n_clicks"),
        Input("factotum-btn-close-bubble", "n_clicks"),
        Input("factotum-btn-open-chat", "n_clicks"),
        State("factotum-bubble", "style"),
        prevent_initial_call=True,
    )
    def toggle_bubble(agent_clicks, close_clicks, chat_clicks, style):
        style = dict(style or {})
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]

        if trigger == "factotum-btn":
            style["display"] = "none" if style.get("display") == "block" else "block"
        else:
            style["display"] = "none"

        return style, ""  # drop blink class after first interaction

    @app.callback(
        Output("factotum-chat", "style"),
        Input("factotum-btn-open-chat", "n_clicks"),
        Input("factotum-btn-close-chat", "n_clicks"),
        State("factotum-chat", "style"),
        prevent_initial_call=True,
    )
    def toggle_chat(open_clicks, close_clicks, style):
        style = dict(style or {})
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        style["display"] = "flex" if trigger == "factotum-btn-open-chat" else "none"
        return style

    # browser page for the page context, captured when the chat opens
    app.clientside_callback(
        """function(n) {
            return {path: window.location.pathname, title: document.title};
        }""",
        Output("factotum-store-page", "data"),
        Input("factotum-btn-open-chat", "n_clicks"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("factotum-chat-messages", "children"),
        Output("factotum-store-history", "data"),
        Output("factotum-chat-input", "value"),
        Output("factotum-store-adaption", "data"),
        Output("factotum-adaption-actions", "style"),
        Output("factotum-btn-apply-adaption", "children"),
        Input("factotum-btn-send", "n_clicks"),
        Input("factotum-chat-input", "n_submit"),
        State("factotum-chat-input", "value"),
        State("factotum-store-history", "data"),
        State("factotum-chat-messages", "children"),
        State("factotum-store-page", "data"),
        running=[(Output("factotum-btn-send", "disabled"), True, False)],
        prevent_initial_call=True,
    )
    def send_message(n_clicks, n_submit, text, history, rendered, page):
        text = (text or "").strip()
        if not text:
            return no_update, no_update, no_update, no_update, no_update, no_update

        history = list(history or [])
        # a StateModel adaption request gets a proposal to confirm (ADR 0043)
        adaption = adaption_reply(text)
        trace, sources = [], []
        if adaption is not None:
            answer, payload = adaption
            payloads = [payload] if payload else []
        else:
            # the assistant loop (ADR 0044); without an LLM the deterministic replies
            assisted = assistant_reply(text, history, page)
            answer, trace, sources, payloads = (
                assisted
                if assisted is not None
                else (respond(text, history), [], [], [])
            )
        history += [{"role": "user", "text": text}, {"role": "agent", "text": answer}]

        children = list(rendered or [])
        children += [message_bubble("user", text), message_bubble("agent", answer)]
        for payload in payloads:  # every proposal as a card (T-0221, T-0227)
            children.append(proposal_card(proposal_card_data(payload)))
        if sources:
            children.append(sources_list(sources))
        if trace:
            children.append(trace_details(trace))
        actions = (
            {"display": "flex", "padding": "6px 14px"}
            if payloads
            else {"display": "none"}
        )
        label = button_label(payloads[0] if payloads else None)
        return children, history, "", payloads or None, actions, label

    @app.callback(
        Output("factotum-chat-messages", "children", allow_duplicate=True),
        Output("factotum-store-history", "data", allow_duplicate=True),
        Output("factotum-store-adaption", "data", allow_duplicate=True),
        Output("factotum-adaption-actions", "style", allow_duplicate=True),
        Output("factotum-store-check", "data"),
        Output("factotum-check-interval", "disabled"),
        Output("factotum-btn-apply-adaption", "children", allow_duplicate=True),
        Input("factotum-btn-apply-adaption", "n_clicks"),
        Input("factotum-btn-discard-adaption", "n_clicks"),
        State("factotum-store-adaption", "data"),
        State("factotum-store-history", "data"),
        State("factotum-chat-messages", "children"),
        prevent_initial_call=True,
    )
    def decide_adaption(apply_clicks, discard_clicks, stored, history, rendered):
        """Decide the first waiting proposal; the next one is offered afterwards."""
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        queue = proposal_queue(stored)
        if not queue or not callback_context.triggered[0].get("value"):
            raise PreventUpdate
        answer, rest, check_id = decide_first(
            queue, confirm=trigger == "factotum-btn-apply-adaption"
        )
        history = list(history or []) + [{"role": "agent", "text": answer}]
        children = list(rendered or []) + [message_bubble("agent", answer)]
        actions = (
            {"display": "flex", "padding": "6px 14px"} if rest else {"display": "none"}
        )
        return (
            children,
            history,
            rest or None,
            actions,
            check_id,
            check_id is None,
            button_label(rest[0] if rest else None),
        )

    @app.callback(
        Output("factotum-chat-messages", "children", allow_duplicate=True),
        Output("factotum-store-history", "data", allow_duplicate=True),
        Output("factotum-check-status", "children"),
        Output("factotum-store-check", "data", allow_duplicate=True),
        Output("factotum-check-interval", "disabled", allow_duplicate=True),
        Input("factotum-check-interval", "n_intervals"),
        State("factotum-store-check", "data"),
        State("factotum-store-history", "data"),
        State("factotum-chat-messages", "children"),
        prevent_initial_call=True,
    )
    def poll_verification(_, check_id, history, rendered):
        """Every 5 s: progress of a running verification; its result once finished."""
        if not check_id:
            return no_update, no_update, "", None, True
        line, final = verification_update(check_id)
        if final is None:
            return no_update, no_update, line, no_update, no_update
        history = list(history or []) + [{"role": "agent", "text": final}]
        children = list(rendered or []) + [message_bubble("agent", final)]
        return children, history, "", None, True

    # Keep the message list scrolled to the newest entry.
    app.clientside_callback(
        """
        function(children) {
            const el = document.getElementById('factotum-chat-messages');
            if (el) { el.scrollTop = el.scrollHeight; }
            return '';
        }
        """,
        Output("factotum-scroll-anchor", "children"),
        Input("factotum-chat-messages", "children"),
    )

    @app.callback(
        Output("factotum-chat-messages", "children", allow_duplicate=True),
        Output("factotum-store-history", "data", allow_duplicate=True),
        Output("factotum-store-proposal", "data"),
        Output("factotum-btn", "className", allow_duplicate=True),
        Input("factotum-store-request", "data"),
        State("factotum-chat-messages", "children"),
        State("factotum-store-history", "data"),
        State("factotum-store-proposal", "data"),
        State("factotum-chat", "style"),
        prevent_initial_call=True,
    )
    def handle_bridge_request(request, rendered, history, previous, chat_style):
        """Answer an app-posted request; blink the button while the chat is closed."""
        if not request:
            raise PreventUpdate

        answer, payload = handle_request(request)
        if not answer:
            raise PreventUpdate

        # Bridge requests carry no user turn — only the agent reply is logged.
        history = list(history or []) + [{"role": "agent", "text": answer}]
        children = list(rendered or []) + [message_bubble("agent", answer)]

        chat_open = (chat_style or {}).get("display") == "flex"
        # Keep the previous proposal when this request produced none.
        return (
            children,
            history,
            payload or previous or {},
            "" if chat_open else "factotum-blink",
        )
