# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the project function module of the bicycle scenario for Scenario Analytics.

Scenario Analytics loads the functions named in ``dashboard_config.yaml`` from
the ``show_case_code.py`` of the selected scenario and requires the file to
enable simulation. The schedule and KPI functions of the t_shirt scenario work
on any StateModel, so this module re-exports them (small solution, E-018).

Usage example:
    from projects.bicycle_world.scenarios.current.show_case_code import get_order_finished
    finished = get_order_finished(state_model)
"""

from projects.bicycle_world.scenarios.t_shirt.show_case_code import (  # noqa: F401
    create_utilization_chart,
    get_delivery_reliability,
    get_order_finished,
    get_schedule,
    get_schedule_dataframe,
    get_schedule_hours_value,
    plot_resource_schedule,
    update_simulation_input_parameters,
)
