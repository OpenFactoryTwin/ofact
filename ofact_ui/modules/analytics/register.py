# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the callback registration of the analytics plugin.

Registers the 6 analytics callback modules (charts, comparison,
data_viewer, order_pool, physical_model, simulation) plus factotum on
the given Dash app, using the shared ``CallbackFactory`` to build the
``Ctx`` (per ADR 0006/0007). The engine is shared from
``scenario_analytics`` (temporary coupling, retained until the engine
itself is split or moved).

Usage example:
    from ofact_ui.modules.analytics.register import register_callbacks

    register_callbacks(app)
"""

from dash import Dash


def register_callbacks(app: Dash, standalone: bool = True) -> None:
    """Register all analytics callbacks on *app*.

    When *standalone* is False the in-module project picker is never
    shown (the sidebar owns project selection).
    """
    from ofact_ui.modules import factotum
    from ofact_ui.modules.shared.callback_factory import CallbackFactory

    from .callbacks import (
        charts,
        comparison,
        data_viewer,
        order_pool,
        simulation,
    )
    from .callbacks import physical_model as physical_model_cb
    from .callbacks import progress as progress_cb
    from ..scenario_analytics.layouts import (
        failure_model,
        process_model,
        resource_duplication,
    )
    from ofact_ui.modules.scenario_analytics.layout import _engine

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

    order_pool.register(ctx)  # avisierungen + viewer modal
    data_viewer.register(ctx)  # schedule table viewer
    comparison.register(ctx)  # Compare All modal
    simulation.register(ctx)  # button, run, save-scenario, poll
    progress_cb.register(ctx)  # live progress of a running simulation (T-0208)
    physical_model_cb.register(ctx)  # 3D/2D view per scenario
    charts.register(ctx)  # KPIs + charts + resize
    resource_duplication.register(ctx)  # Resource Area duplication + variants
    failure_model.register(ctx)  # resource failures (MTTF / MTTR) + variants
    process_model.register(ctx)  # successors / predecessor groups of VAPs

    factotum.register(app)
