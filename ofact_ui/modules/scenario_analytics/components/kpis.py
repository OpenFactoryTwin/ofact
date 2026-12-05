# This file was developed with AI assistance.
import dash_bootstrap_components as dbc
from dash import html
from typing import Dict, Any


class KPIRow:
    """Render a row of KPI cards"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.kpis = config.get("kpis", [])

    def render(self):
        """Render KPI cards in a row"""
        if not self.kpis:
            return html.Div("No KPIs configured", className="text-muted")

        cards = []
        for kpi in self.kpis:
            card = self._create_kpi_card(kpi)
            cards.append(card)

        return html.Div(dbc.Row(cards, className="g-4"), className="kpi-container mb-4")

    def _create_kpi_card(self, kpi: Dict[str, Any]) -> dbc.Col:
        """Create a single KPI card"""
        kpi_id = kpi["id"]
        title = kpi["title"]
        color = kpi.get("color", "primary")

        label = [title]
        if kpi.get("info"):
            # short explanation on hover (T-0326)
            label += [
                html.I(
                    className="fas fa-circle-info ms-1",
                    id=f"{kpi_id}-info",
                    style={"cursor": "help"},
                ),
                dbc.Tooltip(kpi["info"], target=f"{kpi_id}-info", placement="top"),
            ]

        # Card content
        card_content = [
            html.H3(
                id=f"{kpi_id}-value",
                children="Loading...",
                className=f"text-{color} mb-2",
            ),
            html.P(label, className="text-muted mb-0 small"),
        ]

        # Optional subtitle
        if kpi.get("subtitle_template"):
            card_content.append(
                html.Small(id=f"{kpi_id}-subtitle", children="", className="text-muted")
            )

        return dbc.Col(
            [
                dbc.Card(
                    [dbc.CardBody(card_content)],
                    className="text-center h-100 shadow-sm",
                )
            ],
            id=f"{kpi_id}-card",  # toggled by config_apply
            md=True,  # equal widths for any number of cards
        )


class MetricCard:
    """Single metric card component"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.component_id = config["id"]

    def render(self):
        """Render single metric card"""
        return dbc.Card(
            [
                dbc.CardBody(
                    [
                        html.Div(
                            [
                                html.H6(
                                    self.config.get("icon", "📊")
                                    + " "
                                    + self.config["title"],
                                    className="text-muted mb-3",
                                ),
                                html.H3(
                                    id=f"{self.component_id}-value",
                                    children="Loading...",
                                    className="mb-0",
                                ),
                            ]
                        )
                    ]
                )
            ],
            className="h-100 shadow-sm",
        )
