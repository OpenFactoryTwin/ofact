# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the scenario configurator module (ADR 0003 plugin, T-0115).

The generic editor core for the v2 scenario YAML (ADR 0021): one form per
section (parameters with rollover tooltips), a ResourceAgent table, load /
validate / download — mounted on the standalone page (plain ``sc-*`` ids)
or prefixed per scenario. The adaption surface of the Agent Model (Control
tab of Data-Driven Model Generation and the ``agent-control`` panels of the
Scenario Analytics columns) lives in
``ofact_ui.modules.agent_model_adaption`` (ADR 0039) and reuses this core.

Example:
    from ofact_ui.modules.scenario_configurator import create_layout, register_callbacks
    app.layout = create_layout()
    register_callbacks(app)
"""

from ofact_ui.modules.scenario_configurator.view import (
    create_layout,
    get_stores,
    register_callbacks,
    register_editors,
    save_scenario_button,
)

__all__ = [
    "create_layout",
    "get_stores",
    "register_callbacks",
    "register_editors",
    "save_scenario_button",
]
