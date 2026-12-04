# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the callback registration of the scenario_analytics plugin.

After the ADR 0007 split (T-0030 + T-0031), scenario_analytics is a thin
compatibility wrapper. It delegates to the two ADR 0003 plugins:
``scenario_management`` (layout + lifecycle callbacks) and ``analytics``
(simulation→results→KPI pipeline). Factotum is registered exactly once
by analytics. Callers only need ``register_callbacks(app)`` — both SM
and AN are wired internally.

Usage example:
    from ofact_ui.modules.scenario_analytics.register import register_callbacks

    register_callbacks(app)
"""

from dash import Dash


def register_callbacks(app: Dash, standalone: bool = True) -> None:
    """Register scenario_management + analytics callbacks on *app*.

    When *standalone* is False the in-module project picker is never
    shown (the sidebar owns project selection).
    """
    from ofact_ui.modules.analytics import register_callbacks as register_an
    from ofact_ui.modules.scenario_management import (
        register_callbacks as register_sm,
    )
    from ofact_ui.modules.agent_model_adaption import register_control_panels

    from ofact_ui.modules.scenario_analytics.config_picker import (
        register_config_picker,
    )
    from ofact_ui.modules.scenario_analytics.utils.colors import MAX_SCENARIOS

    register_sm(app, standalone=standalone)
    register_an(app, standalone=standalone)
    register_config_picker(app)  # project config: picker, form, apply
    # Agent model adaption editor of every scenario column (ADR 0039) —
    # the "agent-control" panel of the Agents Model Adaption area.
    # Registered here with the SA module because only its columns mount
    # the panel. Mirrors the Builder prefixes (sa-s1 … sa-s15).
    register_control_panels(app, [f"sa-s{i}" for i in range(1, MAX_SCENARIOS + 1)])
