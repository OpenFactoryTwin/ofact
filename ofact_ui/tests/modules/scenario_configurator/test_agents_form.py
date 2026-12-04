# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the infoboxes of the scenario configurator (step 4 of the
Scenario Analytics control view): every configuration option carries a
rollover help — the section fields via ``logic.FIELD_HELP``, the agents tab
via ``logic.AGENTS_HELP``, and the fields of a composite release gate too.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_configurator/test_agents_form.py
"""

from ofact_ui.modules.scenario_configurator import logic, view


def _flatten(node, out):
    if isinstance(node, (list, tuple)):
        for item in node:
            _flatten(item, out)
        return out
    out.append(node)
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return out
    return _flatten(children, out)


def _tooltips(fragment):
    return [
        str(node.children)
        for node in _flatten(fragment, [])
        if type(node).__name__ == "Tooltip"
    ]


def test_agents_form_has_an_infobox_on_every_control():
    tooltips = _tooltips(view._agents_form("sa-s1", logic.default_scenario()))
    assert logic.AGENTS_HELP["order_pool"] in tooltips
    assert logic.AGENTS_HELP["add_agent"] in tooltips


def test_agents_table_columns_are_explained():
    caption = [
        node
        for node in _flatten(view._agents_form("", logic.default_scenario()), [])
        if type(node).__name__ == "P"
    ]
    assert any(logic.AGENTS_HELP["columns"] in str(p.children) for p in caption)


def test_composite_criterion_fields_carry_help():
    data = logic.apply_fields(
        logic.default_scenario(),
        {
            "release.criterion.type": "COMPOSITE",
            "release.criterion.mode": "AND_STRICT",
            "release.criterion.criteria": "[{type: CONWIP}]",
            "release.criterion.max_overload": "2",
            "release.criterion.urgency.threshold": "2",
            "release.criterion.target_con_wip": None,
            "release.criterion.wip_measure": None,
        },
    )
    release = view._section_form("", logic.normalize(data), "release")
    for path in (
        "release.criterion.mode",
        "release.criterion.criteria",
        "release.criterion.max_overload",
        "release.criterion.urgency.threshold",
    ):
        assert logic.field_help(path), path
        assert any(
            tooltip.startswith(logic.field_help(path)) for tooltip in _tooltips(release)
        ), path


def test_every_section_field_of_the_default_scenario_has_an_infobox():
    data = logic.default_scenario()
    for section in logic.FORM_SECTIONS:
        form = view._section_form("", data, section)
        paths = [path for path, _ in logic.section_fields(data, section)]
        tooltips = _tooltips(form)
        for path in paths:
            assert any(
                tooltip.startswith(logic.field_help(path)) for tooltip in tooltips
            ), path


def test_agents_form_opens_with_the_agent_overview_cards():
    """One card per agent role above the table (user, 2026-11-19).

    The cards carry the role name, the description and the goal badges
    of ``logic.AGENT_OVERVIEW`` — the content of ``ofact_ui/agents``.
    """
    form = view._agents_form("sa-s1", logic.default_scenario())
    nodes = _flatten(form, [])
    names = [
        node.children
        for node in nodes
        if type(node).__name__ == "Div"
        and isinstance(getattr(node, "style", None), dict)
        and "fontWeight" in node.style
    ]
    assert names == [agent["name"] for agent in logic.AGENT_OVERVIEW]
    for agent in logic.AGENT_OVERVIEW:
        assert any(
            type(p).__name__ == "P" and p.children == agent["description"]
            for p in nodes
        ), agent["name"]
        badges = []
        for span in nodes:
            if type(span).__name__ != "Span":
                continue
            style = getattr(span, "style", None)
            if isinstance(style, dict) and style.get("border") == (
                f"1.5px solid {agent['color']}"
            ):
                badges.append(span.children)
        assert [text for text, _, _ in agent["goals"]] <= badges, agent["name"]


def test_agent_overview_images_use_the_served_assets_folder():
    """The illustrations ride as plain asset URLs (single point of truth).

    ``ofact_ui/assets`` is the sole served assets folder of every entry
    point (combined app and standalines alike), so ``/assets/…`` URLs
    work on all mounts — the data-URI detour is gone. Skipped when the
    SVGs are missing.
    """
    import pytest

    if not (view._AGENTS_ASSETS / logic.AGENT_OVERVIEW[0]["image"]).exists():
        pytest.skip("agent illustrations missing in ofact_ui/assets")

    form = view._agents_form("", logic.default_scenario())
    srcs = [
        img.src
        for img in _flatten(form, [])
        if type(img).__name__ == "Img" and getattr(img, "src", None)
    ]
    assert len(srcs) == len(logic.AGENT_OVERVIEW)
    expected = [f"/assets/{agent['image']}" for agent in logic.AGENT_OVERVIEW]
    assert sorted(srcs) == sorted(expected)


def test_agents_overview_adds_no_component_ids():
    """The cards are passive: no ids, so collect() and the save flows
    are untouched."""
    overview_ids = [
        node.id
        for node in _flatten(view._agent_overview(), [])
        if getattr(node, "id", None) is not None
    ]
    assert overview_ids == []
