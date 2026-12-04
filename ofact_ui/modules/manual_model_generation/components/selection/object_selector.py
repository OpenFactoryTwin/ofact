# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Object selector dropdown for choosing DigitalTwinObject instances.

This module provides ``ObjectSelector``, which queries the StateModel for
all objects of a given class and renders a ``dcc.Dropdown`` listing them
by name. Used in the Model Generation panel to select which object to edit.

Usage example:
    from ofact_ui.modules.manual_model_generation.components.selection.object_selector import ObjectSelector

    selector = ObjectSelector(
        state_model=state_model,
        class_name="Part",
        component_id="select-part",
    )
    dropdown = selector.render()

@contact persons: Christian Schwede & Adrian Freiter
@last update: 2026-09-07
"""

from __future__ import annotations

from dash import dcc, html

from styles import DD_STYLE

from ..base import EditorComponent, field


class ObjectSelector(EditorComponent):
    """Dropdown for selecting a DigitalTwinObject from the StateModel.

    Args:
        state_model: The ``StateModel`` instance to query.
        class_name: DigitalTwinObject class name (e.g. ``"Part"``).
        component_id: Unique ID for the ``dcc.Dropdown`` element.
        label: Optional label text. Defaults to ``class_name``.

    Attributes:
        state_model: The StateModel instance.
        class_name: The target class name.
        component_id: The dropdown element ID.
        label: The display label.
        objects: List of DT objects returned by ``get_objects_by_class_name()``.

    Example:
        >>> selector = ObjectSelector(sm, "Part", "select-part")
        >>> dropdown = selector.render()
    """

    def __init__(
        self,
        state_model,
        class_name: str,
        component_id: str,
        label: str | None = None,
    ):
        super().__init__(component_id)
        self.state_model = state_model
        self.class_name = class_name
        self.label = label or class_name
        self.objects: list = []
        if state_model is not None:
            try:
                self.objects = state_model.get_objects_by_class_name(class_name)
            except (NotImplementedError, KeyError):
                self.objects = []

    def get_options(self) -> list[dict]:
        """Return dropdown options from the StateModel objects.

        Returns:
            List of ``{"label": name, "value": name}`` dicts.
        """
        return self._build_options()

    def _build_options(self) -> list[dict]:
        """Build dropdown options from the StateModel objects."""
        options = []
        for obj in self.objects:
            name = getattr(obj, "name", None) or str(obj)
            options.append({"label": name, "value": name})
        return options

    def render(self) -> html.Div:
        """Render the object selector dropdown.

        Returns:
            ``html.Div`` containing a label and a ``dcc.Dropdown``.
        """
        return field(
            self.label,
            dcc.Dropdown(
                id=self.component_id,
                options=self._build_options(),
                value=None,
                placeholder=f"Select {self.class_name}…",
                clearable=True,
                searchable=True,
                style={**DD_STYLE, "width": "100%"},
            ),
        )
