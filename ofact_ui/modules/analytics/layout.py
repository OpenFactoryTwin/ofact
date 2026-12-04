# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the layout of the analytics plugin.

Analytics owns no visible layout of its own (per ADR 0007). The
``LayoutBuilder`` lives in ``scenario_management``; analytics content is
rendered into SM's placeholder containers by callbacks. The ADR 0003
interface requires a ``create_layout()`` so the module can in principle
run standalone, but it returns an empty ``html.Div()`` (mirroring the
``manual_model_generation`` pattern from E-004 T-0027).

Usage example:
    from ofact_ui.modules.analytics.layout import create_layout

    layout = create_layout()
"""

from dash import html


def create_layout(standalone: bool = True) -> html.Div:
    """Return an empty container — analytics has no own layout.

    The *standalone* flag is accepted for ADR 0003 interface compliance
    and is a no-op: analytics never renders its own page.
    """
    return html.Div()
