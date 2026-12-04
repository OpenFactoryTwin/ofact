# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""
Parameter form component for editing DigitalTwinObject attributes.

This module provides ``ParameterForm``, which consumes
``editor_settings.get_editor_settings()`` to generate a Dash form with the
correct input widgets for each parameter. It replaces the Tkinter-based
``SingleObjectEditor`` from ``factory_planner``.

Usage example:
    from ofact_ui.modules.manual_model_generation.components.form import ParameterForm

    form = ParameterForm("Part", id_prefix="edit-part")
    form_div = form.render()

@contact persons: Christian Schwede & Adrian Freiter
@last update: 2026-09-08
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from dash import dcc, html

from styles import DD_STYLE

from .base import EditorComponent, INPUT_FULL, field
from .selection.object_selector import ObjectSelector
from ..editor_settings import (
    DTObjectParameterSettings,
    EditorTypes,
    get_editor_settings,
)
from ofact.twin.state_model.basic_elements import DigitalTwinObject


class ParameterForm(EditorComponent):
    """Generate a Dash form for editing DigitalTwinObject parameters.

    Reads type hints and default values via ``editor_settings.py`` and
    renders one input widget per parameter, choosing the widget type
    from the ``EditorTypes`` enum.

    Args:
        digital_twin_class: Class name string or class object (e.g. ``"Part"``).
        id_prefix: Unique prefix for all field IDs (e.g. ``"edit-part"``).
            Each field ID is a dict ``{"type": f"{id_prefix}-param", "param": param_name}``
            to support Dash pattern-matching callbacks.
        state_model: Optional ``StateModel`` instance for populating
            DigitalTwinObject reference dropdowns via ``ObjectSelector``.

    Attributes:
        digital_twin_class: The resolved class.
        id_prefix: The ID prefix.
        state_model: The StateModel instance (or ``None``).
        settings: Dict of parameter name -> ``DTObjectParameterSettings``.

    Example:
        >>> form = ParameterForm("Part", id_prefix="edit-part")
        >>> layout = form.render()
        >>> # layout is an html.Div with dcc.Input / dcc.Dropdown children
    """

    def __init__(
        self,
        digital_twin_class: str | type,
        id_prefix: str,
        state_model=None,
    ):
        super().__init__(id_prefix)
        self.digital_twin_class = digital_twin_class
        self.id_prefix = id_prefix
        self.state_model = state_model
        self.settings: dict[str, DTObjectParameterSettings] | None = (
            get_editor_settings(digital_twin_class)
        )

    def _field_id(self, param_name: str) -> dict:
        """Build a pattern-matching Dash component ID for a parameter.

        Returns a dict ``{"type": f"{id_prefix}-param", "param": param_name}``
        so callbacks can collect all form fields via ``dash.ALL``.
        """
        return {"type": f"{self.id_prefix}-param", "param": param_name}

    def _render_entry_field(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a text input for ``ENTRY_FIELD`` type."""
        return field(
            s.name,
            dcc.Input(
                id=self._field_id(param_name),
                type="text",
                value=self._format_default(s.default_value),
                placeholder=s.name,
                debounce=True,
                style=INPUT_FULL,
            ),
            tooltip=s.info_description,
        )

    def _render_entry_field_tuple(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a text input for ``ENTRY_FIELD_TUPLE`` (comma-separated)."""
        return field(
            s.name,
            dcc.Input(
                id=self._field_id(param_name),
                type="text",
                value=self._format_tuple_default(s.default_value),
                placeholder="val1, val2",
                debounce=True,
                style=INPUT_FULL,
            ),
            tooltip=s.info_description,
        )

    def _render_entry_field_datetime(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a text input for ``ENTRY_FIELD_DATETIME`` (ISO format)."""
        return field(
            s.name,
            dcc.Input(
                id=self._field_id(param_name),
                type="text",
                value=self._format_datetime_default(s.default_value),
                placeholder="YYYY-MM-DD HH:MM:SS",
                debounce=True,
                style=INPUT_FULL,
            ),
            tooltip=s.info_description,
        )

    def _render_dropdown(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a dropdown for ``DROPDOWN`` type (Enum or DTObject subclass)."""
        options = self._build_dropdown_options(s)
        return field(
            s.name,
            dcc.Dropdown(
                id=self._field_id(param_name),
                options=options,
                value=None,
                placeholder=s.name,
                clearable=not s.required,
                searchable=True,
                style={**DD_STYLE, "width": "100%"},
            ),
            tooltip=s.info_description,
        )

    def _render_toggle_switch(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a checklist for ``TOGGLE_SWITCH`` (boolean) type."""
        return field(
            s.name,
            dcc.Checklist(
                id=self._field_id(param_name),
                options=[{"label": s.name, "value": True}],
                value=[True] if s.default_value is True else [],
                style={"padding": "6px 0"},
                inputStyle={"marginRight": "6px"},
            ),
            tooltip=s.info_description,
        )

    def _render_list_placeholder(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a placeholder for ``LIST`` type (full editor in later phase)."""
        return field(
            s.name,
            html.Div(
                f"[{s.editor_type.value} — not yet implemented]",
                style={
                    "fontSize": "12px",
                    "color": "#999",
                    "padding": "6px 0",
                    "fontStyle": "italic",
                },
            ),
            tooltip=s.info_description,
        )

    def _render_dict_placeholder(
        self, param_name: str, s: DTObjectParameterSettings
    ) -> html.Div:
        """Render a placeholder for ``DICT`` type (full editor in later phase)."""
        return field(
            s.name,
            html.Div(
                f"[{s.editor_type.value} — not yet implemented]",
                style={
                    "fontSize": "12px",
                    "color": "#999",
                    "padding": "6px 0",
                    "fontStyle": "italic",
                },
            ),
            tooltip=s.info_description,
        )

    def render(self) -> html.Div:
        """Render the complete parameter form.

        Returns:
            ``html.Div`` containing one input widget per editable parameter.
            Returns an empty ``html.Div`` if no settings are available.
        """
        if not self.settings:
            return html.Div(
                "No editable parameters for this class.",
                style={"fontSize": "12px", "color": "#999", "padding": "8px 0"},
            )

        _RENDERERS = {
            EditorTypes.ENTRY_FIELD: self._render_entry_field,
            EditorTypes.ENTRY_FIELD_TUPLE: self._render_entry_field_tuple,
            EditorTypes.ENTRY_FIELD_DATETIME: self._render_entry_field_datetime,
            EditorTypes.DROPDOWN: self._render_dropdown,
            EditorTypes.TOGGLE_SWITCH: self._render_toggle_switch,
            EditorTypes.LIST: self._render_list_placeholder,
            EditorTypes.COMPLEMENTARY_LIST: self._render_list_placeholder,
            EditorTypes.DICT: self._render_dict_placeholder,
        }

        children = []
        for param_name, s in self.settings.items():
            renderer = _RENDERERS.get(s.editor_type, self._render_entry_field)
            children.append(renderer(param_name, s))

        return html.Div(
            id=f"{self.id_prefix}-form",
            style={"width": "100%"},
            children=children,
        )

    @staticmethod
    def _format_default(value: Any) -> str | None:
        """Format a default value for display in a text input."""
        if value is None or value == "empty":
            return None
        return str(value)

    @staticmethod
    def _format_tuple_default(value: Any) -> str | None:
        """Format a tuple default value as comma-separated string."""
        if value is None or value == "empty":
            return None
        if isinstance(value, (tuple, list)):
            return ", ".join(str(v) for v in value)
        return str(value)

    @staticmethod
    def _format_datetime_default(value: Any) -> str | None:
        """Format a datetime default value as ISO string."""
        if value is None or value == "empty":
            return None
        if isinstance(value, datetime):
            return value.isoformat(sep=" ", timespec="seconds")
        return str(value)

    def _build_dropdown_options(self, s: DTObjectParameterSettings) -> list[dict]:
        """Build dropdown options from ``allowed_types``.

        For Enum types, lists the enum members.
        For DigitalTwinObject subclasses, uses ``ObjectSelector`` to query
        the StateModel for existing instances when ``state_model`` is set.

        Args:
            s: Parameter settings containing ``allowed_types``.

        Returns:
            List of ``{"label": name, "value": value}`` dicts.
        """
        options: list[dict] = []
        for allowed_type in s.allowed_types:
            if not isinstance(allowed_type, type):
                continue
            if issubclass(allowed_type, Enum):
                for member in allowed_type:
                    options.append({"label": member.name, "value": member.value})
            elif issubclass(allowed_type, DigitalTwinObject):
                if self.state_model is not None:
                    selector = ObjectSelector(
                        self.state_model,
                        allowed_type.__name__,
                        component_id=str(self._field_id(s.name)),
                    )
                    options.extend(selector.get_options())
        return options
