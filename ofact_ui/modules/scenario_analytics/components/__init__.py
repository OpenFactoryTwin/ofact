# This file was developed with AI assistance.
from typing import Dict, Any

from dash import dcc, html


def _scenario_prefix(comp_id: str, field: str) -> str:
    """Scenario prefix of a prefixed field id.

    Example: _scenario_prefix("sa-s1-order-source", "order-source") -> "sa-s1"
    """
    suffix = f"-{field}"
    return comp_id[: -len(suffix)] if comp_id.endswith(suffix) else ""


class ComponentFactory:
    @staticmethod
    def create(config: Dict[str, Any]):
        """Factory method to create components"""
        comp_type = config["type"]

        if comp_type == "file_upload":
            from .upload import FileUploadComponent

            return FileUploadComponent(config).render()

        elif comp_type in ["text_input", "number_input", "datetime_input"]:
            from .inputs import InputComponent

            return InputComponent(config).render()

        elif comp_type in ("radio_order_source", "radio_stop_criterion"):
            # The component id is the prefixed field (e.g. "sa-s1-order-source");
            # the pickers take the scenario prefix and derive their own ids.
            from .pickers import order_source_picker, stop_criterion_picker

            if comp_type == "radio_order_source":
                return order_source_picker(
                    _scenario_prefix(config["id"], "order-source")
                )
            return stop_criterion_picker(
                _scenario_prefix(config["id"], "stop-criterion")
            )

        elif comp_type == "dropdown_input":
            from .pickers import unit_dropdown

            comp_id = config["id"]
            if comp_id.endswith("time-limit-unit"):
                dropdown = unit_dropdown(
                    _scenario_prefix(comp_id, "time-limit-unit"),
                    config.get("default", "h"),
                )
            else:
                dropdown = dcc.Dropdown(id=comp_id, options=[], value=None)
            return html.Div(
                [
                    html.Label(
                        config.get("label", ""),
                        className="form-label small fw-semibold",
                    ),
                    dropdown,
                ]
            )

        elif comp_type == "action_button":
            from .inputs import ActionButton

            return ActionButton(config).render()

        # added this section

        elif comp_type == "run_button":
            from .inputs import ActionButton

            return ActionButton(config).render()

        elif comp_type == "kpi_row":
            from .kpis import KPIRow

            return KPIRow(config).render()

        elif comp_type == "metric_card":
            from .kpis import MetricCard

            return MetricCard(config).render()

        elif comp_type == "tabs":
            from .charts import TabsComponent

            return TabsComponent(config).render()

        elif comp_type == "timeline_chart":
            from .charts import TimelineChart

            return TimelineChart(config).render()

        elif comp_type == "bar_chart":
            from .charts import BarChart

            return BarChart(config).render()

        elif comp_type == "line_chart":
            from .charts import LineChart

            return LineChart(config).render()

        elif comp_type == "data_table":
            from .tables import DataTable

            return DataTable(config).render()

        elif comp_type == "simple_table":
            from .tables import SimpleTable

            return SimpleTable(config).render()

        else:
            raise ValueError(f"Unknown component type: {comp_type}")
