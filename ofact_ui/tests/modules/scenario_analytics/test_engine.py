from ofact_ui.modules.scenario_analytics.components.kpis import KPIRow
from ofact_ui.modules.scenario_analytics.components.charts import (
    TimelineChart,
)
from ofact_ui.modules.scenario_analytics.components.tables import DataTable


def test_kpi_row():
    config = {"kpis": [{"id": "test-kpi", "title": "Test KPI", "color": "primary"}]}
    kpi = KPIRow(config)
    rendered = kpi.render()
    assert rendered is not None


def test_timeline_chart():
    config = {
        "id": "test-chart",
        "title": "Test Chart",
        "x_start": "start",
        "x_end": "end",
        "y": "resource",
    }
    chart = TimelineChart(config)
    rendered = chart.render()
    assert rendered is not None


def test_data_table():
    config = {"id": "test-table", "page_size": 10}
    table = DataTable(config)
    rendered = table.render()
    assert rendered is not None
