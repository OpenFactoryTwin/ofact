# This file was developed with AI assistance.
"""charts — KPI cards, chart callbacks and clientside resize trigger."""

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output
from dash.exceptions import PreventUpdate

from modules.shared.context import Ctx
from modules.shared.helpers import find_component_by_type, find_components_by_type


def register(ctx: Ctx):
    prefixes = ctx.prefixes
    _register_kpis(ctx, prefixes)
    _register_charts(ctx, prefixes)
    _register_resize(ctx, prefixes)


# ── KPI cards — per-prefix single-output (Dash 4.4.1 safe) ─────────────────────


def _register_kpis(ctx: Ctx, prefixes):
    kpi_section = find_component_by_type(ctx.config, "kpi_row")
    if not kpi_section:
        return

    for kpi in kpi_section.get("kpis", []):
        kpi_cfg = kpi
        kpi_id = kpi["id"]

        for prefix in prefixes:

            @ctx.app.callback(
                Output(f"{prefix}-{kpi_id}-value", "children"),
                Input(f"{prefix}-simulation-results-store", "data"),
                prevent_initial_call=True,
            )
            def update_kpi(results, _kpi=kpi_cfg, _ctx=ctx):
                if not results:
                    raise PreventUpdate

                if "data_source" in _kpi:
                    value = results
                    for key in _kpi["data_source"].replace("results.", "").split("."):
                        value = value.get(key, 0) if isinstance(value, dict) else 0
                elif "calculation" in _kpi:
                    try:
                        value = eval(
                            _kpi["calculation"],
                            {"__builtins__": {}},
                            {"results": results},
                        )
                    except Exception as e:
                        _ctx.logger.error(f"KPI calc error: {e}")
                        value = 0
                else:
                    value = 0

                if _kpi.get("percent"):  # shares 0..1 shown in percent
                    try:
                        value = float(value) * 100.0
                    except (TypeError, ValueError):
                        value = 0.0

                try:
                    return _kpi.get("format", "{:.2f}").format(value)
                except (ValueError, TypeError):
                    return str(value)


# ── Charts — per-prefix single-output (Dash 4.4.1 safe) ───────────────────────


def _register_charts(ctx: Ctx, prefixes):
    for chart_type in ["timeline_chart", "bar_chart", "line_chart"]:
        for chart_cfg in find_components_by_type(ctx.config, chart_type):
            chart_id = chart_cfg["id"]

            for prefix in prefixes:

                @ctx.app.callback(
                    Output(f"{prefix}-{chart_id}-graph", "figure"),
                    Input(f"{prefix}-simulation-results-store", "data"),
                    prevent_initial_call=True,
                )
                def update_chart(results, _cfg=chart_cfg, _ctx=ctx):
                    if not results:
                        return go.Figure()

                    data = results
                    for key in (
                        _cfg.get("data_source", "").replace("results.", "").split(".")
                    ):
                        data = data.get(key, []) if isinstance(data, dict) else []

                    if not data:
                        return go.Figure()

                    df = pd.DataFrame(data)
                    ctype = _cfg["type"]

                    if ctype == "timeline_chart":
                        return _create_timeline_chart(df, _cfg, _ctx.logger)
                    elif ctype == "bar_chart":
                        return _create_bar_chart(df, _cfg, _ctx.logger)
                    elif ctype == "line_chart":
                        return _create_line_chart(df, _cfg, _ctx.logger)
                    return go.Figure()


# ── Clientside resize — was 15 callbacks, now 1 ─────────────────────────────────


def _register_resize(ctx: Ctx, prefixes):
    n = len(prefixes)
    ctx.app.clientside_callback(
        """
        function() {
            var args = Array.prototype.slice.call(arguments);
            var triggered = args.some(function(v) { return !!v; });
            if (triggered) {
                setTimeout(function() {
                    document.querySelectorAll('.js-plotly-plot').forEach(function(g) {
                        Plotly.relayout(g, {autosize: true});
                    });
                }, 500);
            }
            return Array(%d).fill('');
        }
        """
        % n,
        [Output(f"{p}-dummy-resize", "children") for p in prefixes],
        [Input(f"{p}-simulation-results-store", "data") for p in prefixes],
        prevent_initial_call=True,
    )


# ── Chart creators (pure functions, unchanged) ──────────────────────────────────


def _create_timeline_chart(df: pd.DataFrame, config: Dict, logger) -> go.Figure:
    try:
        import plotly.io as pio

        pio.templates.default = "plotly"

        x_start = config.get("x_start", "start")
        x_end = config.get("x_end", "end")
        y_col = config.get("y", "resource")
        color = config.get("color", "activity")

        missing = [c for c in [x_start, x_end, y_col] if c not in df.columns]
        if missing:
            logger.error(f"Timeline: missing columns {missing}")
            return go.Figure()

        for col in [x_start, x_end]:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            if hasattr(df[col].dtype, "tz") and df[col].dtype.tz is not None:
                df[col] = df[col].dt.tz_localize(None)

        before = len(df)
        df = df.dropna(subset=[x_start, x_end])
        if len(df) < before:
            logger.warning(f"Timeline: dropped {before - len(df)} rows")

        df = df[df[x_end] > df[x_start]]
        if df.empty:
            return go.Figure()

        df[x_start] = df[x_start].dt.strftime("%Y-%m-%d %H:%M:%S")
        df[x_end] = df[x_end].dt.strftime("%Y-%m-%d %H:%M:%S")

        color_col = color if (color and color in df.columns) else None
        # the hover names the Process of the bar (T-0323)
        hover_data = [c for c in ("process", "order") if c in df.columns]
        # the card header carries the title; none in the figure (T-0323)
        fig = px.timeline(
            df,
            x_start=x_start,
            x_end=x_end,
            y=y_col,
            color=color_col,
            template="plotly",
            hover_data=hover_data or None,
        )
        fig.update_layout(
            height=config.get("height", 600),
            autosize=True,
            showlegend=True,
            xaxis_title="Time",
            yaxis_title="Resource",
        )
        return fig

    except Exception as e:
        import traceback

        logger.error(f"Timeline error: {e}\n{traceback.format_exc()}")
        return go.Figure()


def _create_bar_chart(df: pd.DataFrame, config: Dict, logger) -> go.Figure:
    try:
        x_col = config.get("x", df.columns[0] if len(df.columns) > 0 else None)
        y_col = config.get("y", df.columns[1] if len(df.columns) > 1 else None)
        if y_col and y_col in df.columns:
            df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
        df = df.dropna(subset=[c for c in [x_col, y_col] if c in df.columns])
        if df.empty:
            return go.Figure()
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=config.get("color"),
        )
        fig.update_layout(height=config.get("height", 600), autosize=True)
        return fig
    except Exception as e:
        logger.error(f"Bar chart error: {e}")
        return go.Figure()


def _create_line_chart(df: pd.DataFrame, config: Dict, logger) -> go.Figure:
    try:
        fig = px.line(
            df,
            x=config.get("x", df.columns[0] if len(df.columns) > 0 else None),
            y=config.get("y", df.columns[1] if len(df.columns) > 1 else None),
            title=config.get("title", "Line Chart"),
            color=config.get("color"),
        )
        fig.update_layout(height=config.get("height", 600), autosize=True)
        return fig
    except Exception as e:
        logger.error(f"Line chart error: {e}")
        return go.Figure()
