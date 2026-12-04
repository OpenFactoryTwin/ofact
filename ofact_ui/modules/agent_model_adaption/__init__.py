# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the agent model adaption module (ADR 0003 plugin, ADR 0039):

The adaption surface of the Agent Model — every scenario form section
except ``scenario`` plus the ResourceAgent table, built on the editor
core of the scenario configurator (imported, no duplicated forms).
Mounted as the Control tab of Data-Driven Model Generation (``mg-ctl``)
and as the "agent-control" panel of every Scenario Analytics scenario
column (Agents Model Adaption area, ADR 0038). No own page or port —
the module only runs embedded.

Usage example:
    from ofact_ui.modules.agent_model_adaption import control_panel
    panel = control_panel("sa-s1")
"""

from ofact_ui.modules.agent_model_adaption.view import (
    CONTROL_PANEL_SUFFIX,
    CONTROL_PREFIX,
    CONTROL_SECTIONS,
    control_panel,
    create_layout,
    get_stores,
    register_callbacks,
    register_control_panels,
)

__all__ = [
    "CONTROL_PANEL_SUFFIX",
    "CONTROL_PREFIX",
    "CONTROL_SECTIONS",
    "control_panel",
    "create_layout",
    "get_stores",
    "register_callbacks",
    "register_control_panels",
]
