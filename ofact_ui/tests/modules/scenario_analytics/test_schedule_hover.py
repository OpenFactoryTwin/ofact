# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the hover and titles of the Resource charts (T-0323).

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_schedule_hover.py
"""

import logging

import pandas as pd

from ofact_ui.modules.analytics.callbacks.charts import (
    _create_bar_chart,
    _create_timeline_chart,
)

_CONFIG = {"x_start": "start", "x_end": "end", "y": "resource", "color": "order"}


def _schedule(**extra) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "resource": ["DTG Printer"],
            "order": [347],
            "start": ["2026-12-07 07:00:00"],
            "end": ["2026-12-07 07:07:00"],
            "duration": [7 / 60],
            **extra,
        }
    )


def test_the_hover_names_the_process():
    figure = _create_timeline_chart(
        _schedule(process=["dtg printing"]), _CONFIG, logging.getLogger()
    )

    assert "process=%{customdata[0]}" in figure.data[0].hovertemplate
    assert figure.data[0].customdata[0][0] == "dtg printing"


def test_without_process_column_the_chart_still_renders():
    figure = _create_timeline_chart(_schedule(), _CONFIG, logging.getLogger())

    assert len(figure.data) == 1


def test_the_schedule_figure_has_no_title_of_its_own():
    figure = _create_timeline_chart(
        _schedule(process=["dtg printing"]),
        {**_CONFIG, "title": "Resource Schedule"},
        logging.getLogger(),
    )

    assert not figure.layout.title.text


def test_the_utilization_figure_has_no_title_of_its_own():
    utilization = pd.DataFrame(
        {"Resource Name": ["DTG Printer"], "Resource Capacity Utilization": [92.0]}
    )
    figure = _create_bar_chart(
        utilization,
        {
            "x": "Resource Name",
            "y": "Resource Capacity Utilization",
            "title": "Resource Capacity Utilization",
        },
        logging.getLogger(),
    )

    assert not figure.layout.title.text
