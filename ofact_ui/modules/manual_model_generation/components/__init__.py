# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Reusable editor UI components for model adaption.

This package provides Dash-based components that consume
``editor_settings.py`` to render parameter forms and object selectors.
Components live here; layout integration happens in ``data_driven_model_generation/``.

Usage example:
    from ofact_ui.modules.manual_model_generation.components.form import ParameterForm

    form = ParameterForm("Part", id_prefix="edit-part")
    layout_div = form.render()

@contact persons: Christian Schwede & Adrian Freiter
@last update: 2026-09-07
"""
