# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the layout rules of the automatic decisions review modal.

The tab "Entities" follows "Classification", every section starts collapsed and
only the section of the pending review opens; explanations sit in info icons
and name no design documents.

Usage example:
    pytest -q ofact_ui/tests/modules/data_driven_model_generation/test_decisions_review_layout.py
"""

from dash import html

from ofact_ui.modules.data_driven_model_generation.callbacks import (
    decisions_review_callbacks as callbacks,
)
from ofact_ui.modules.data_driven_model_generation.ui.panels import (
    decisions_review_modal,
)

_REVIEWED = {"status": "reviewed", "proposal": {}, "overrides": {}}


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if child is not None and not isinstance(child, (str, int, float)):
            yield from _walk(child)


def _modal_components():
    return [
        component
        for root in decisions_review_modal.decisions_review_modal()
        for component in _walk(root)
    ]


def test_entities_follow_classification():
    tabs = next(
        component
        for component in _modal_components()
        if getattr(component, "id", None) == "mg-adr-tabs"
    )

    assert [tab.label for tab in tabs.children][:2] == ["Classification", "Entities"]


def test_every_section_starts_collapsed():
    sections = [c for c in _modal_components() if isinstance(c, html.Details)]

    assert {section.id for section in sections} == {
        f"mg-adr-sec-{key}" for key in decisions_review_modal.SECTION_KEYS
    }
    assert not any(section.open for section in sections)


def test_only_the_section_of_the_pending_review_opens():
    sections = callbacks._open_sections(
        _REVIEWED,
        _REVIEWED,
        _REVIEWED,
        {"status": "pending"},
        _REVIEWED,
    )

    assert [key for key, is_open in sections.items() if is_open] == ["tmr"]


def test_a_pending_subtype_review_opens_its_families():
    sections = callbacks._open_sections(
        {"status": "pending", "proposal": {"resource": {"agv": "x"}}},
        _REVIEWED,
        _REVIEWED,
        _REVIEWED,
        _REVIEWED,
    )

    assert [key for key, is_open in sections.items() if is_open] == ["resource"]


def test_without_a_pending_review_nothing_is_decided():
    assert (
        callbacks._open_sections(_REVIEWED, _REVIEWED, _REVIEWED, _REVIEWED, _REVIEWED)
        is None
    )


def test_explanations_name_no_design_documents():
    texts = [
        str(component.children)
        for component in _modal_components()
        if isinstance(component, (html.Div, html.Span))
        and isinstance(component.children, str)
    ]
    infos = list(decisions_review_modal._SECTION_INFOS.values())

    assert infos
    assert not [text for text in texts + infos if "ADR" in text]


def test_every_review_status_sits_in_its_section_header():
    msg_ids = {
        component.id
        for section in _modal_components()
        if isinstance(section, html.Details)
        for component in _walk(section.children[0])
        if getattr(component, "id", "").endswith("-msg")
        or getattr(component, "id", "").startswith("mg-str-msg")
    }

    assert msg_ids == {
        "mg-str-msg",
        "mg-str-msg-resource",
        "mg-ptm-msg",
        "mg-tmr-msg",
        "mg-rmr-msg",
        "mg-avr-msg",
    }


def test_a_reviewed_status_shows_only_the_review_time():
    msg = callbacks._ptm_msg_for(
        {"status": "reviewed", "reviewed_at": "2026-12-04T15:06:03"}
    )

    assert msg.children == "✅  Reviewed at 2026-12-04T15:06:03"
