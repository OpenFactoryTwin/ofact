# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the callback registration of the scenario_management plugin.

SM registers project -> scenarios -> files (per ADR 0007 registration order).
Factotum is registered by scenario_analytics (exactly once).

Usage example:
    from ofact_ui.modules.scenario_management.register import register_callbacks

    register_callbacks(app)
"""

from dash import Dash

from ofact_ui.modules.scenario_analytics.layout import _engine


def register_callbacks(app: Dash, standalone: bool = True) -> None:
    """Register all scenario_management callbacks on *app*.

    When *standalone* is False the in-module project picker is never
    shown (the sidebar owns project selection).
    """
    from ofact_ui.modules.shared.callback_factory import CallbackFactory

    from .callbacks import files, project, scenarios

    engine = _engine()
    factory = CallbackFactory(
        app,
        engine.config,
        engine.project_root,
        engine,
        engine.projects_base,
        standalone=standalone,
    )
    ctx = factory.ctx

    project.register(ctx)  # settings-state-store must come first
    scenarios.register(ctx)  # lifecycle + layout
    files.register(ctx)  # dropdowns + schedule upload
