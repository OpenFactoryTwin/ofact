# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file is the view of the agent model adaption module (ADR 0039):

The adaption surface of the Agent Model — every scenario form section
except ``scenario`` plus the ResourceAgent table, built on the editor
core of the scenario configurator (imported — one set of edit forms, no
duplication). Mounted as the Control tab of Data-Driven Model Generation
(``mg-ctl``) and as the "agent-control" panel of every Scenario Analytics
scenario column (Agents Model Adaption area, ADR 0038).

Usage example:
    from ofact_ui.modules.agent_model_adaption import control_panel
    register_control_panels(app, ["sa-s1"])  # Scenario Analytics columns
"""

from dash import html

from ofact_ui.modules.scenario_configurator import (
    create_layout as _editor_layout,
    logic as _editor_logic,
    register_editors,
)

# Prefix of the Control-tab mount (Model Generation page): ids "mg-ctl-sc-*".
CONTROL_PREFIX = "mg-ctl"

# Suffix on a Scenario Analytics prefix for the "agent-control" panel of a
# scenario column (Agents Model Adaption area): ids "{prefix}-ctl-sc-*".
CONTROL_PANEL_SUFFIX = "ctl"

CONTROL_SECTIONS = tuple(
    section for section in _editor_logic.FORM_SECTIONS if section != "scenario"
)
"""The adaption sections (ADR 0035 §4): every form section except ``scenario`` —
the scenario section lives in the scenario files (``models/scenarios/``) and is
written by the "Save scenario" button at the end of the Scenario Creation card."""


def create_layout(standalone: bool = True, prefix: str = CONTROL_PREFIX) -> html.Div:
    """The adaption editor fragment (Control tab of Model Generation).

    Args:
        standalone: Wrap in padding (ADR 0003 signature; the Control tab
            passes False).
        prefix: Mount prefix; the Control tab keeps ``mg-ctl`` so the ids
            stay ``mg-ctl-sc-*``.

    Returns:
        The editor fragment: toolbar, messages, one parameter box per
        section (the uniform box design of the Scenario Creation card
        instead of tabs — user, 2026-11-19).
    """
    return _editor_layout(
        standalone=standalone,
        prefix=prefix,
        sections=CONTROL_SECTIONS,
        save_to_scenario=False,
        save_agent_model=True,
        stacked=True,
    )


def register_callbacks(app, standalone: bool = True) -> None:
    """Wire the Control-tab adaption editor (ADR 0003 signature).

    The Control-tab "Save" writes ``models/agents/<name>_agents_v2.yaml``
    next to the Static State Model (T-0146 Part A) and registers the
    agent model as the current one for the Scenario Analytics dropdown;
    "Derive from current model" registers it in-memory.

    Args:
        app: The Dash app.
        standalone: Kept for the ADR 0003 signature; the mounted layout
            decides the styling.
    """
    register_editors(
        app,
        [CONTROL_PREFIX],
        sections=CONTROL_SECTIONS,
        save_to_scenario=False,
        save_agent_model=True,
        stacked=True,
    )


def control_panel(prefix: str) -> html.Div:
    """The adaption editor of one Scenario Analytics scenario column.

    Mounted as the "agent-control" panel of the Agents Model Adaption
    area (ADR 0038): every form section except ``scenario`` in its own
    ``{prefix}-ctl-sc-*`` id namespace so the column's "Save scenario"
    button keeps the plain ``{prefix}-sc-*`` ids. "Save" downloads the
    YAML; the scenario file is written by the column's "Save scenario"
    button, which builds the scenario from the whole column.

    Args:
        prefix: Scenario prefix (e.g. ``"sa-s1"``).

    Returns:
        The editor fragment: toolbar, messages, one parameter box per
        section (the uniform box design of the Scenario Creation card
        instead of tabs — user, 2026-11-19).
    """
    return _editor_layout(
        standalone=False,
        prefix=f"{prefix}-{CONTROL_PANEL_SUFFIX}",
        sections=CONTROL_SECTIONS,
        save_to_scenario=False,
        stacked=True,
    )


def register_control_panels(app, prefixes) -> None:
    """Wire the adaption editors of the Scenario Analytics columns.

    Args:
        app: The Dash app.
        prefixes: Scenario prefixes with a panel mount (e.g.
            ``["sa-s1", "sa-s2"]``).
    """
    register_editors(
        app,
        [f"{prefix}-{CONTROL_PANEL_SUFFIX}" for prefix in prefixes],
        sections=CONTROL_SECTIONS,
        save_to_scenario=False,
        stacked=True,
    )


def get_stores() -> list:
    """No module-global stores: every editor mount owns its store."""
    return []
