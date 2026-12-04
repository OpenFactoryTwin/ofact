"""data_viewer — schedule table popup: enable button, modal, table, CSV export."""

import pandas as pd
from dash import Input, Output, State, dash_table, dcc, html, no_update
from dash.exceptions import PreventUpdate

from modules.scenario_analytics.utils.colors import hex_to_rgba
from modules.shared.context import Ctx


def register(ctx: Ctx):
    _register_view_buttons(ctx)
    _register_modal_toggle(ctx)
    _register_table(ctx)
    _register_export(ctx)


# ── 1. Enable the view button once data is available ──────────────────────────


def _register_view_buttons(ctx: Ctx):
    for p in ctx.prefixes:

        @ctx.app.callback(
            Output(f"{p}-view-data-btn", "disabled"),
            Input(f"{p}-schedule-data-store", "data"),
            prevent_initial_call=True,
        )
        def toggle_view_btn(data):
            return not bool(data)


# ── 2. Toggle modal and remember which scenario to show ───────────────────────


def _register_modal_toggle(ctx: Ctx):
    prefixes = ctx.prefixes

    @ctx.app.callback(
        Output("sa-data-viewer-modal", "is_open"),
        Output("sa-data-viewer-current-prefix", "data"),
        [Input(f"{p}-view-data-btn", "n_clicks", allow_optional=True) for p in prefixes]
        + [Input("sa-data-viewer-close", "n_clicks")],
        State("sa-data-viewer-modal", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_modal(*args):
        """Open the modal only on a real click (E-003 guard).

        The renderer fires ``n_clicks=0`` once per dynamically mounted
        button (initial value, not a click — ``prevent_initial_call``
        covers app load only); that mount dispatch is filtered out.
        """
        from dash import ctx as dash_ctx

        triggered = dash_ctx.triggered_id
        if triggered == "sa-data-viewer-close":
            return False, no_update
        clicks = next((t["value"] for t in dash_ctx.triggered), None)
        if not isinstance(clicks, int) or clicks < 1:
            raise PreventUpdate
        for p in prefixes:
            if triggered == f"{p}-view-data-btn":
                return True, p
        raise PreventUpdate


# ── 3. Build the data table for the selected scenario ─────────────────────────


def _register_table(ctx: Ctx):
    prefixes = ctx.prefixes

    @ctx.app.callback(
        Output("sa-data-viewer-modal-title", "children"),
        Output("sa-data-viewer-table-container", "children"),
        Input("sa-data-viewer-current-prefix", "data"),
        [State(f"{p}-schedule-data-store", "data") for p in prefixes],
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def populate_table(current_prefix, *args):
        if not current_prefix:
            raise PreventUpdate

        schedule_data_list = list(args[: len(prefixes)])
        scenarios_state = args[len(prefixes)] or {}
        idx = prefixes.index(current_prefix) if current_prefix in prefixes else 0
        data = schedule_data_list[idx]
        info = scenarios_state.get("created", {}).get(current_prefix, {})
        label = info.get("label", current_prefix)
        color_hex = info.get("color", "#0d6efd")

        if not data:
            return (
                [
                    html.I(className="fas fa-table me-2"),
                    f"Resource Availability Plan — 🕐 {label}",
                    html.Span(" (no data)", className="text-muted small ms-2"),
                ],
                html.Div(
                    [
                        html.I(className="fas fa-inbox me-2 text-muted"),
                        html.Span("No plan uploaded yet.", className="text-muted"),
                    ],
                    className="text-center py-4",
                ),
            )

        df = pd.DataFrame(data)
        title = [
            html.I(className="fas fa-table me-2"),
            f"Resource Availability Plan — 🕐 {label}",
            html.Span(
                f"  {len(df)} rows × {len(df.columns)} columns",
                className="text-muted small ms-2 fw-normal",
            ),
        ]
        return title, _build_schedule_table(data, df, color_hex)


# ── 4. Export the table as a CSV download ─────────────────────────────────────


def _register_export(ctx: Ctx):
    prefixes = ctx.prefixes

    @ctx.app.callback(
        Output("sa-data-viewer-download", "data"),
        Input("sa-data-viewer-export-btn", "n_clicks"),
        State("sa-data-viewer-current-prefix", "data"),
        [State(f"{p}-schedule-data-store", "data") for p in prefixes],
        State("sa-scenarios-state-store", "data"),
        prevent_initial_call=True,
    )
    def export_csv(n_clicks, current_prefix, *args):
        if not current_prefix:
            raise PreventUpdate

        schedule_data_list = list(args[: len(prefixes)])
        scenarios_state = args[len(prefixes)] or {}
        idx = prefixes.index(current_prefix) if current_prefix in prefixes else 0
        data = schedule_data_list[idx]
        if not data:
            raise PreventUpdate

        label = (
            scenarios_state.get("created", {})
            .get(current_prefix, {})
            .get("label", current_prefix)
            .replace(":", "-")
        )
        df = pd.DataFrame(data)
        return dcc.send_data_frame(
            df.to_csv, filename=f"schedule_{label}.csv", index=False
        )


# ── Builder (pure) ────────────────────────────────────────────────────────────


def _build_schedule_table(records: list, df: pd.DataFrame, color_hex: str):
    return dash_table.DataTable(
        id="sa-data-viewer-datatable",
        data=records,
        columns=[{"name": col, "id": col, "deletable": False} for col in df.columns],
        page_size=10,
        page_action="native",
        filter_action="native",
        sort_action="native",
        sort_mode="multi",
        style_table={"overflowX": "auto", "minWidth": "100%"},
        style_cell={
            "textAlign": "left",
            "padding": "8px 14px",
            "fontSize": "13px",
            "fontFamily": "inherit",
            "minWidth": "80px",
            "maxWidth": "220px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
            "border": "1px solid #dee2e6",
        },
        style_header={
            "backgroundColor": hex_to_rgba(color_hex, 0.10),
            "fontWeight": "700",
            "fontSize": "12px",
            "textTransform": "uppercase",
            "letterSpacing": "0.5px",
            "borderBottom": f"2px solid {color_hex}",
            "color": "#212529",
        },
        style_filter={
            "backgroundColor": hex_to_rgba(color_hex, 0.04),
            "fontSize": "12px",
        },
        style_data_conditional=[
            {
                "if": {"row_index": "odd"},
                "backgroundColor": hex_to_rgba(color_hex, 0.03),
            },
            {
                "if": {"state": "selected"},
                "backgroundColor": hex_to_rgba(color_hex, 0.12),
                "border": f"1px solid {color_hex}",
            },
        ],
        tooltip_data=[
            {
                col: {"value": str(row.get(col, "")), "type": "markdown"}
                for col in df.columns
            }
            for row in records
        ],
        tooltip_duration=None,
    )
