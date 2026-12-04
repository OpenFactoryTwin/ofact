from dash import dcc, html
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from typing import Dict, Any


class TabsComponent:
    """Render tabbed interface for multiple charts/components"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.tabs = config.get("tabs", [])

    def render(self):
        """Render tabs with nested components"""
        if not self.tabs:
            return html.Div("No tabs configured", className="text-muted")

        # Create tab list
        tab_list = []
        for tab in self.tabs:
            tab_item = dbc.Tab(
                label=tab["label"],
                tab_id=tab["id"],
                # Icon wird bereits im Label sein
            )
            tab_list.append(tab_item)

        # Create tab content
        tab_contents = []
        from ..components import ComponentFactory

        for tab in self.tabs:
            # Get nested component

            nested_component = ComponentFactory.create(tab["component"])

            tab_content = html.Div(
                nested_component, id=f"tab-content-{tab['id']}", className="p-3"
            )
            tab_contents.append(tab_content)

        return html.Div(
            [
                dbc.Tabs(tab_list, id="sa-results-tabs", active_tab=self.tabs[0]["id"]),
                html.Div(tab_contents),
            ]
        )


class TimelineChart:
    """Timeline/Gantt chart component using Plotly"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render timeline chart container"""
        return dbc.Card(
            [
                dbc.CardHeader(html.H5(self.config.get("title", "Timeline Chart")))
                if self.config.get("title")
                else None,
                dbc.CardBody(
                    [
                        dcc.Graph(
                            id=f"{self.component_id}-graph",
                            config={
                                "displayModeBar": True,
                                "displaylogo": False,
                                "modeBarButtonsToRemove": ["pan2d", "lasso2d"],
                            },
                            style={"height": f"{self.config.get('height', 600)}px"},
                        )
                    ]
                ),
            ],
            className="shadow-sm",
            id=f"{self.component_id}-card",  # toggled by config_apply
        )

    def create_figure(self, df):
        """
        Create Plotly timeline figure from dataframe

        Expected columns from config:
        - x_start: Start time column
        - x_end: End time column
        - y: Resource/category column
        - color: Color grouping column

        """
        import plotly.express as px
        import pandas as pd

        if df.empty:
            # Return empty figure
            fig = go.Figure()
            fig.update_layout(title="No data available", template="plotly_white")
            return fig

        # Convert to DataFrame if needed
        if isinstance(df, dict):
            df = pd.DataFrame(df)

        # Get config parameters
        x_start = self.config.get("x_start", "start")
        x_end = self.config.get("x_end", "end")
        y_col = self.config.get("y", "resource")
        color_col = self.config.get("color", "order")

        # Ensure datetime columns
        if x_start in df.columns:
            df[x_start] = pd.to_datetime(df[x_start])
        if x_end in df.columns:
            df[x_end] = pd.to_datetime(df[x_end])

        # Create timeline
        fig = px.timeline(
            df,
            x_start=x_start,
            x_end=x_end,
            y=y_col,
            color=color_col,
            title=self.config.get("title", ""),
            hover_data=df.columns.tolist(),
        )

        # Update layout
        fig.update_layout(
            template="plotly_white",
            xaxis_title="Time",
            yaxis_title=y_col.title(),
            showlegend=True,
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
            margin=dict(l=20, r=20, t=60, b=20),
            hovermode="closest",
        )

        # Update xaxis
        fig.update_xaxes(type="date", tickformat="%H:%M\n%d.%m")

        return fig


class BarChart:
    """Bar chart component using Plotly"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render bar chart container"""
        return dbc.Card(
            [
                dbc.CardHeader(html.H5(self.config.get("title", "Bar Chart")))
                if self.config.get("title")
                else None,
                dbc.CardBody(
                    [
                        dcc.Graph(
                            id=f"{self.component_id}-graph",
                            config={"displayModeBar": True, "displaylogo": False},
                            style={"height": f"{self.config.get('height', 600)}px"},
                        )
                    ]
                ),
            ],
            className="shadow-sm",
            id=f"{self.component_id}-card",  # toggled by config_apply
        )

    def create_figure(self, df):
        """
        Create Plotly bar chart from dataframe

        Expected config:
        - x: X-axis column
        - y: Y-axis column
        - aggregation: sum, mean, count, etc.

        """
        import plotly.express as px
        import pandas as pd

        if df.empty:
            fig = go.Figure()
            fig.update_layout(title="No data available", template="plotly_white")
            return fig

        # Convert to DataFrame if needed
        if isinstance(df, dict):
            df = pd.DataFrame(df)

        # Get config parameters
        x_col = self.config.get("x", df.columns[0])
        y_col = self.config.get(
            "y", df.columns[1] if len(df.columns) > 1 else df.columns[0]
        )
        aggregation = self.config.get("aggregation", "sum")
        color_col = self.config.get("color", None)

        # Apply aggregation if specified
        if aggregation and aggregation != "none":
            if color_col:
                df_agg = (
                    df.groupby([x_col, color_col])[y_col].agg(aggregation).reset_index()
                )
            else:
                df_agg = df.groupby(x_col)[y_col].agg(aggregation).reset_index()
        else:
            df_agg = df

        # Create bar chart
        fig = px.bar(
            df_agg,
            x=x_col,
            y=y_col,
            color=color_col,
            title=self.config.get("title", ""),
            labels={
                x_col: x_col.replace("_", " ").title(),
                y_col: y_col.replace("_", " ").title(),
            },
        )

        # Update layout
        fig.update_layout(
            template="plotly_white",
            showlegend=bool(color_col),
            margin=dict(l=20, r=20, t=60, b=20),
            hovermode="x unified",
        )

        # Update traces
        fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")

        return fig


class LineChart:
    """Line chart component using Plotly"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render line chart container"""
        return dbc.Card(
            [
                dbc.CardHeader(html.H5(self.config.get("title", "Line Chart")))
                if self.config.get("title")
                else None,
                dbc.CardBody(
                    [
                        dcc.Graph(
                            id=f"{self.component_id}-graph",
                            config={"displayModeBar": True, "displaylogo": False},
                            style={"height": f"{self.config.get('height', 600)}px"},
                        )
                    ]
                ),
            ],
            className="shadow-sm",
            id=f"{self.component_id}-card",  # toggled by config_apply
        )

    def create_figure(self, df):
        """Create plotly line chart from dataframe"""
        import plotly.graph_objects as go
        import pandas as pd

        if df.empty:
            return go.Figure()

        if isinstance(df, dict):
            df = pd.DataFrame(df)

        x_col = self.config.get("x_column")
        y_cols = self.config.get("y_columns", [])

        fig = go.Figure()
        for y_col in y_cols:
            if y_col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df[x_col], y=df[y_col], mode="lines+markers", name=y_col
                    )
                )

        fig.update_layout(
            template="plotly_white",
            title=self.config.get("title", ""),
            xaxis_title=x_col,
            margin=dict(l=20, r=20, t=40, b=20),
            hovermode="x unified",
        )

        return fig
