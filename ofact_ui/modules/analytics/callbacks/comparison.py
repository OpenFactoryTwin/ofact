# This file was developed with AI assistance.
"""comparison — Compare All modal that aggregates every scenario's results."""

from typing import Dict

import dash_bootstrap_components as dbc
from dash import Input, Output, State, html
from dash.exceptions import PreventUpdate

from modules.scenario_analytics.utils.colors import hex_to_rgba
from modules.shared.context import Ctx


def register(ctx: Ctx):
    _register_central_modal_callbacks(ctx)


def _register_central_modal_callbacks(ctx: Ctx):
    prefixes = ctx.prefixes

    @ctx.app.callback(
        Output("sa-all-scenarios-results-store", "data"),
        [Input(f"{p}-simulation-results-store", "data") for p in prefixes],
        # No State on per-scenario inputs: columns are built lazily, so those
        # ids do not exist for unused scenarios. The run's setup is part of
        # the results dict (written by simulation.py).
        State("sa-scenarios-state-store", "data"),
        State("sa-all-scenarios-results-store", "data"),
        prevent_initial_call=True,
    )
    def aggregate_results(*args):
        n = len(prefixes)
        results_list = args[0:n]
        scenario_state = args[n] or {}
        current = args[n + 1] or {}

        created_dict = scenario_state.get("created", {})
        updated = {k: v for k, v in current.items() if k in created_dict}

        for i, prefix in enumerate(prefixes):
            results = results_list[i]
            if prefix in created_dict and results and "error" not in results:
                info = created_dict[prefix]
                updated[prefix] = {
                    "label": info.get("label", prefix),
                    "color": info.get("color", "#6c757d"),
                    "schedule": results.get("schedule_name"),
                    "start_time": results.get("start_datetime"),
                    "hours": results.get("hours"),
                    "results": results,
                }
        return updated

    @ctx.app.callback(
        Output("sa-central-modal", "is_open"),
        Input("sa-header-compare-all-btn", "n_clicks"),
        Input("sa-central-modal-close", "n_clicks"),
        State("sa-central-modal", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_modal(compare_n, close_n, is_open):
        from dash import ctx as dash_ctx

        return dash_ctx.triggered_id != "sa-central-modal-close"

    @ctx.app.callback(
        Output("sa-scenarios-modal-tabs", "children"),
        Input("sa-all-scenarios-results-store", "data"),
        prevent_initial_call=True,
    )
    def update_tabs(all_results):
        if not all_results:
            raise PreventUpdate
        tabs = [
            dbc.Tab(
                html.Div(
                    _build_modal_content(prefix, data, data.get("color", "#6c757d")),
                    id=f"modal-{prefix}-content",
                ),
                label=f"🕐 {data.get('label', prefix)}",
                tab_id=f"tab-{prefix}",
            )
            for prefix, data in all_results.items()
        ]
        if not tabs:
            return [
                dbc.Tab(
                    html.P("No simulations run yet.", className="text-muted mt-3"),
                    label="No data",
                    tab_id="tab-empty",
                )
            ]
        return tabs


def _of(results: Dict, on_time_key: str, orders_key: str) -> str:
    """ " (x/y)" of on-time and considered Orders; empty for older results."""
    if on_time_key not in results or orders_key not in results:
        return ""
    return f" ({results[on_time_key]}/{results[orders_key]})"


def _build_modal_content(prefix: str, data: Dict, color_hex: str) -> html.Div:
    results = data.get("results", {})
    schedule = data.get("schedule", "—")
    start = data.get("start_time", "—")
    hours = data.get("hours", "—")
    # results of runs before T-0326 have the mixed value only
    mixed = results.get("delivery_reliability", 0)
    delivery = float(results.get("delivery_reliability_relevant", mixed)) * 100
    delivery_finished = float(results.get("delivery_reliability_finished", mixed)) * 100
    relevant_text = _of(results, "delivery_on_time_relevant", "orders_relevant")
    finished_text = _of(results, "delivery_on_time_finished", "orders_delivered")
    orders_f = results.get("orders_finished", 0)
    total_o = results.get("total_orders", 0)
    actual_h = results.get("actual_hours", 0)
    planned_h = results.get("planned_hours", 0)
    efficiency = results.get("efficiency", 0)

    title_sty = {"color": color_hex, "fontWeight": "bold", "marginTop": "8px"}
    val_sty = {
        "color": color_hex,
        "fontSize": "1.4rem",
        "fontWeight": "bold",
        "marginBottom": "0",
    }
    card_sty = {"border": f"1px solid {hex_to_rgba(color_hex, 0.4)}"}
    bg_sty = {"backgroundColor": hex_to_rgba(color_hex, 0.06)}

    interpretations = []
    if delivery >= 100:
        interpretations.append(("success", "✔ All orders delivered on time"))
    elif delivery >= 80:
        interpretations.append(("warning", f"⚠ {delivery:.0f}% of orders on time"))
    else:
        interpretations.append(("danger", f"✘ Only {delivery:.0f}% met the deadline"))

    if efficiency >= 95:
        interpretations.append(("success", f"✔ Highly efficient ({efficiency:.0f}%)"))
    elif efficiency >= 80:
        interpretations.append(
            ("warning", f"⚠ Moderate efficiency ({efficiency:.0f}%)")
        )
    else:
        interpretations.append(("danger", f"✘ Low efficiency ({efficiency:.0f}%)"))

    if orders_f == total_o:
        interpretations.append(("success", f"✔ All {total_o} orders completed"))
    else:
        interpretations.append(("warning", f"⚠ {orders_f} of {total_o} completed"))

    def _kpi_card(value_str, label_str):
        return dbc.Col(
            dbc.Card(
                dbc.CardBody(
                    [
                        html.Div(value_str, style=val_sty),
                        html.Small(label_str, className="text-muted"),
                    ],
                    className="text-center p-2",
                    style=bg_sty,
                ),
                style=card_sty,
            ),
        )

    return html.Div(
        [
            html.H6(
                [html.I(className="fas fa-cog me-2"), "Simulation Setup"],
                style=title_sty,
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Small("📅 Schedule", className="text-muted d-block"),
                            html.Strong(schedule or "—"),
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            html.Small("🕐 Start", className="text-muted d-block"),
                            html.Strong(str(start)),
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            html.Small("⏱ Duration", className="text-muted d-block"),
                            html.Strong(f"{hours}h" if hours else "—"),
                        ],
                        width=4,
                    ),
                ],
                className="mb-3",
            ),
            html.Hr(),
            html.H6(
                [html.I(className="fas fa-chart-bar me-2"), "Key Results"],
                style=title_sty,
            ),
            dbc.Row(
                [
                    _kpi_card(
                        f"{delivery:.0f}%{relevant_text}", "Delivery Reliability"
                    ),
                    _kpi_card(
                        f"{delivery_finished:.0f}%{finished_text}",
                        "Delivery Reliability (finished)",
                    ),
                    _kpi_card(f"{orders_f}/{total_o}", "Orders Completed"),
                    _kpi_card(f"{actual_h:.1f}h", "Actual Hours"),
                    _kpi_card(f"{planned_h:.1f}h", "Planned Hours"),
                ],
                className="mb-3",
            ),
            html.Hr(),
            html.H6(
                [html.I(className="fas fa-lightbulb me-2"), "Interpretation"],
                style=title_sty,
            ),
            html.Div(
                [
                    dbc.Alert(msg, color=c, className="py-1 px-3 mb-1")
                    for c, msg in interpretations
                ]
            ),
        ]
    )
