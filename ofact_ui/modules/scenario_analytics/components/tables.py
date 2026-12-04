from dash import dash_table, html
import dash_bootstrap_components as dbc
from typing import Dict, Any


class DataTable:
    """Data table component using Dash DataTable"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render data table container"""
        page_size = self.config.get("page_size", 20)
        sortable = self.config.get("sortable", True)
        filterable = self.config.get("filterable", True)

        table = dash_table.DataTable(
            id=f"{self.component_id}-table",
            page_size=page_size,
            page_action="native",
            sort_action="native" if sortable else "none",
            filter_action="native" if filterable else "none",
            style_table={
                "overflowX": "auto",
                "maxHeight": "600px",
                "overflowY": "auto",
            },
            style_cell={
                "textAlign": "left",
                "padding": "12px",
                "fontSize": "14px",
                "fontFamily": "Segoe UI, sans-serif",
            },
            style_header={
                "backgroundColor": "rgb(230, 230, 230)",
                "fontWeight": "bold",
                "textAlign": "left",
                "padding": "12px",
            },
            style_data={"backgroundColor": "white", "border": "1px solid #dee2e6"},
            style_data_conditional=[
                {"if": {"row_index": "odd"}, "backgroundColor": "rgb(248, 249, 250)"},
                {
                    "if": {"state": "active"},
                    "backgroundColor": "rgba(0, 116, 217, 0.1)",
                    "border": "1px solid rgb(0, 116, 217)",
                },
            ],
            export_format="xlsx",
            export_headers="display",
            merge_duplicate_headers=True,
        )

        # Wrap in card if title specified
        if self.config.get("title"):
            return dbc.Card(
                [dbc.CardHeader(html.H5(self.config["title"])), dbc.CardBody([table])],
                className="shadow-sm",
            )

        return table


class SimpleTable:
    """Simple HTML table component"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render simple HTML table"""
        return html.Div(
            id=f"{self.component_id}-container",
            children=html.P("No data", className="text-muted"),
            className="table-responsive",
        )

    def create_table(self, df):
        """Create HTML table from dataframe"""
        import pandas as pd

        if df.empty:
            return html.P("No data available", className="text-muted")

        if isinstance(df, dict):
            df = pd.DataFrame(df)

        return dbc.Table.from_dataframe(
            df,
            striped=True,
            bordered=True,
            hover=True,
            responsive=True,
            className="mb-0",
        )
