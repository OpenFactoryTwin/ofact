# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the Scenario Creation card section blocks.

files.py fills the schedule, order-notification, State Model and Agents
Model dropdowns in one callback, so every mode must keep all four in the DOM.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_config_section_blocks.py
"""

import pytest
from dash import dcc

from ofact_ui.modules.scenario_analytics.config.catalog import building_blocks
from ofact_ui.modules.scenario_analytics.config_apply import (
    use_case_styles,
    use_case_targets,
)
from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder
from ofact_ui.modules.scenario_analytics.utils.templates import (
    arrange_areas,
    config_fields,
)

_PREFIX = "sa-s1"
_FIELDS = (
    "factory-file",
    "agents-file",
    "availability-plan",
    "order-source",
    "order-notification-file",
)
_DROPDOWN_IDS = (
    f"{_PREFIX}-factory-file",
    f"{_PREFIX}-agents-file",
    f"{_PREFIX}-schedule-dropdown",
    f"{_PREFIX}-avisierungen-dropdown",
)


def _ids(node, out):
    if isinstance(node, (list, tuple)):
        for item in node:
            _ids(item, out)
        return out
    component_id = getattr(node, "id", None)
    if isinstance(component_id, str):
        out.add(component_id)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        _ids(children, out)
    return out


@pytest.mark.parametrize("mode", ["replay", "plan_validation", "simulation"])
def test_all_file_dropdowns_are_in_the_dom(mode):
    configs = [{"id": f"{_PREFIX}-{field}"} for field in _FIELDS]
    components = [dcc.Dropdown(id=cfg["id"]) for cfg in configs]
    blocks = LayoutBuilder({}, None)._config_section_blocks(
        _PREFIX, components, configs, config_fields(mode)
    )
    assert set(_DROPDOWN_IDS) <= _ids(blocks, set())


def test_replay_hides_fields_outside_its_mode():
    configs = [{"id": f"{_PREFIX}-{field}"} for field in _FIELDS]
    components = [dcc.Dropdown(id=cfg["id"]) for cfg in configs]
    blocks = LayoutBuilder({}, None)._config_section_blocks(
        _PREFIX, components, configs, config_fields("replay")
    )
    cols = {}
    for row in blocks:
        for col in getattr(row, "children", None) or []:
            if isinstance(getattr(col, "id", None), str):
                cols[col.id] = col
    assert getattr(cols[f"{_PREFIX}-cfg-factory-file"], "style", None) is None
    assert cols[f"{_PREFIX}-cfg-agents-file"].style == {"display": "none"}


def _panels(mode):
    configs = [
        {"type": "text_input", "id": f"{_PREFIX}-{field}", "label": field}
        for field in _FIELDS
    ]
    card = LayoutBuilder({}, None)._create_section(
        {"id": f"{_PREFIX}-config", "title": "x", "icon": "fa", "components": configs},
        visible_fields=config_fields(mode),
    )
    body = card.children[1].children
    return next(
        child
        for child in body
        if _ids(child, set()) >= {f"{_PREFIX}-dup-source"}
        and getattr(child, "id", None) is None
    )


@pytest.mark.parametrize("mode", ["replay", "plan_validation"])
def test_load_modes_hide_the_editing_panels(mode):
    assert _panels(mode).style == {"display": "none"}


def test_simulation_shows_the_editing_panels():
    assert getattr(_panels("simulation"), "style", None) is None


# ── Use Case Template layout (ADR 0038 §5/§6, T-0172) ────────────────────────

_LAYOUT = {
    "sales": ["order-amount"],
    "resource": ["process-model", "availability-plan"],
}


@pytest.fixture(scope="module")
def engine_config():
    from ofact_ui.modules.scenario_analytics.layout import _engine

    return _engine().config


def _column(engine_config, mode, layout=_LAYOUT):
    per_scenario = sorted(
        [s for s in engine_config["sections"] if s.get("per_scenario")],
        key=lambda s: s.get("order", 999),
    )
    return LayoutBuilder(engine_config, None)._build_scenario_column(
        _PREFIX, per_scenario, mode, layout
    )


def _find(node, component_id):
    if isinstance(node, (list, tuple)):
        for item in node:
            found = _find(item, component_id)
            if found is not None:
                return found
        return None
    if getattr(node, "id", None) == component_id:
        return node
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return None
    return _find(children, component_id)


def _visible_ids(node, out, hidden=False):
    if isinstance(node, (list, tuple)):
        for item in node:
            _visible_ids(item, out, hidden)
        return out
    hidden = (
        hidden
        or (getattr(node, "style", None) or {}).get("display") == "none"
        or "d-none" in str(getattr(node, "className", None) or "").split()
    )
    component_id = getattr(node, "id", None)
    if isinstance(component_id, str) and not hidden:
        out.add(component_id)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        _visible_ids(children, out, hidden)
    return out


def test_arrange_areas_puts_placed_elements_first():
    areas = dict(arrange_areas(_LAYOUT))
    assert areas["sales"] == ["order-amount", "order-source", "order-notification-file"]
    assert areas["resource"][:2] == ["process-model", "availability-plan"]
    assert "process-model" not in areas["process"]


def test_every_assignable_element_has_an_area():
    blocks = building_blocks()
    arranged = {e for _, ids in arrange_areas({}) for e in ids}
    assert arranged == set(blocks.assignable("input")) | set(blocks.assignable("panel"))


def test_simulation_shows_only_placed_elements_and_their_areas(engine_config):
    config_card = _find(_column(engine_config, "simulation"), f"{_PREFIX}-step-config")
    visible = _visible_ids(config_card, set())
    dom = _ids(config_card, set())
    assert f"{_PREFIX}-panel-process-model" in visible
    # order-amount is placed — in the DOM, but hidden per the time_limit
    # default of the stopping criterion (files.py swaps it in)
    assert f"{_PREFIX}-order-amount" in dom
    assert f"{_PREFIX}-order-amount" not in visible
    assert f"{_PREFIX}-order-source" not in visible
    assert f"{_PREFIX}-area-simulation_parameters" not in visible
    assert f"{_PREFIX}-area-process" not in visible


def _ordered_ids(node, out):
    if isinstance(node, (list, tuple)):
        for item in node:
            _ordered_ids(item, out)
        return out
    component_id = getattr(node, "id", None)
    if isinstance(component_id, str):
        out.append(component_id)
    children = getattr(node, "children", None)
    if children is not None and not isinstance(children, str):
        _ordered_ids(children, out)
    return out


def test_panel_appears_in_its_assigned_area(engine_config):
    column = _column(engine_config, "simulation")
    group = _find(column, f"{_PREFIX}-area-state_model_adaption")
    ids = _ordered_ids(group, [])
    assert (
        ids.index(f"{_PREFIX}-area-resource")
        < ids.index(f"{_PREFIX}-panel-process-model")
        < ids.index(f"{_PREFIX}-area-process")
    )


@pytest.mark.parametrize("mode", ["replay", "plan_validation"])
def test_load_modes_show_base_models_only(engine_config, mode):
    visible = _visible_ids(
        _find(_column(engine_config, mode), f"{_PREFIX}-step-config"), set()
    )
    assert f"{_PREFIX}-factory-file" in visible
    assert f"{_PREFIX}-area-base_models" in visible
    assert not {i for i in visible if "-area-" in i} - {f"{_PREFIX}-area-base_models"}
    assert f"{_PREFIX}-order-amount" not in visible


@pytest.mark.parametrize("mode", ["replay", "plan_validation", "simulation"])
def test_every_callback_id_of_the_column_exists(engine_config, mode):
    import dash

    from ofact_ui.modules.scenario_analytics.register import register_callbacks

    app = dash.Dash("test-callback-ids", suppress_callback_exceptions=True)
    builder = LayoutBuilder(engine_config, None)
    present = _ids(builder.build(), set()) | _ids(_column(engine_config, mode), set())
    register_callbacks(app, standalone=True)

    referenced = set()
    for key, entry in app.callback_map.items():
        outputs = [o.split(".")[0] for o in key.strip(".").split("...")]
        inputs = [i["id"] for i in entry["inputs"] + entry.get("state", [])]
        referenced |= {
            i
            for i in outputs + inputs
            if isinstance(i, str) and i.startswith(f"{_PREFIX}-")
        }
    # The data-viewer button rides in the Availability Plan box again
    # (restored 2026-11-19) — no known-absent exceptions remain
    assert referenced - present == set()


def test_added_element_is_shown_in_its_default_area():
    info = {"mode": "simulation", "use_case": "u", "layout": _LAYOUT}
    styles = use_case_styles(
        info, {"scenario_creation": {**_LAYOUT, "process": ["agent-control"]}}
    )
    assert styles["panel-agent-control"] == {}
    # agent-control lives in the Agents Model Adaption area
    assert styles["area-agents_model"] == {}


def test_removed_element_and_empty_area_are_hidden():
    info = {"mode": "simulation", "use_case": "u", "layout": _LAYOUT}
    styles = use_case_styles(
        info, {"scenario_creation": {"resource": ["availability-plan"]}}
    )
    assert styles["cfg-order-amount"] == {"display": "none"}
    assert styles["area-sales"] == {"display": "none"}


def test_toggled_targets_cover_every_style_key():
    info = {"mode": "simulation", "use_case": "u", "layout": _LAYOUT}
    assert set(use_case_styles(info, {"scenario_creation": _LAYOUT})) == set(
        use_case_targets()
    )


# ── Area hierarchy (letters, grouping areas, structural placeholders) ────────


def _header_title(node):
    child = getattr(node, "children", None)
    while child is not None and not isinstance(child, str):
        if isinstance(child, (list, tuple)):
            child = " ".join(c for c in child if isinstance(c, str))
            break
        child = getattr(child, "children", None)
    return child


def _accordion_item(node):
    """The single AccordionItem of one top-level area wrapper."""
    return node.children.children[0]


def test_areas_carry_letter_prefixes(engine_config):
    column = _column(engine_config, "simulation")

    def top_title(area):
        item = _accordion_item(_find(column, f"{_PREFIX}-area-{area}"))
        return _header_title(item.title)

    def sub_title(area):
        # sub-areas fold in native <details>; the header rides in the summary
        return _header_title(_find(column, f"{_PREFIX}-area-{area}").children[0])

    assert top_title("base_models") == "A. Base Models"
    assert top_title("state_model_adaption") == "B. State Model Adaption"
    assert sub_title("sales") == "B.1 Sales Area"
    assert sub_title("resource") == "B.2 Resource Area"
    assert sub_title("process") == "B.3 Process Area"
    assert top_title("agents_model") == "C. Agents Model Adaption"
    assert top_title("simulation_parameters") == "D. Simulation Configuration"


def _header_span(node):
    child = getattr(node, "children", None)
    while getattr(child, "className", None) is None and not isinstance(child, str):
        child = getattr(child, "children", None)
    return child


def test_top_level_headers_share_one_style_and_sub_areas_another(engine_config):
    column = _column(engine_config, "simulation")

    def top_span(area_id):
        return _accordion_item(_find(column, f"{_PREFIX}-area-{area_id}")).title

    def sub_span(area_id):
        return _header_span(_find(column, f"{_PREFIX}-area-{area_id}").children[0])

    top_level = {
        top_span(a).className
        for a in (
            "base_models",
            "state_model_adaption",
            "agents_model",
            "simulation_parameters",
        )
    }
    assert len(top_level) == 1
    assert "fw-bold" in top_span("base_models").className

    sub_level = {sub_span(a).className for a in ("sales", "resource", "process")}
    assert len(sub_level) == 1
    # graded hierarchy (user, 2026-11-19): bold and not upper case, in the
    # title colour (one shared style, still below the top level)
    assert "fw-bold" in sub_span("sales").className
    assert "text-uppercase" not in sub_span("sales").className
    assert "text-secondary" not in sub_span("sales").className


def test_section_titles_carry_their_prefix_icon(engine_config):
    column = _column(engine_config, "simulation")

    def top_span(area_id):
        return _accordion_item(_find(column, f"{_PREFIX}-area-{area_id}")).title

    def sub_span(area_id):
        return _header_span(_find(column, f"{_PREFIX}-area-{area_id}").children[0])

    assert top_span("base_models").children[0].className == "fas fa-cubes me-2"
    assert sub_span("sales").children[0].className == "fas fa-cart-shopping me-2"
    assert (
        top_span("simulation_parameters").children[0].className == "fas fa-gears me-2"
    )


def test_top_level_areas_fold_their_sub_areas_inside(engine_config):
    group = _find(
        _column(engine_config, "simulation"), f"{_PREFIX}-area-state_model_adaption"
    )

    assert _ids(group, set()) >= {
        f"{_PREFIX}-area-sales",
        f"{_PREFIX}-area-resource",
        f"{_PREFIX}-area-process",
    }


def test_sub_areas_fold_their_fields_in_native_details(engine_config):
    """Sub-areas collapse at first, their fields ride inside (user, 2026-11-19)."""
    details = _find(_column(engine_config, "simulation"), f"{_PREFIX}-area-sales")

    assert type(details).__name__ == "Details"
    assert not getattr(details, "open", False)
    assert f"{_PREFIX}-order-amount" in _ids(details, set())


def test_sub_area_summaries_carry_the_title_colour(engine_config):
    """Sub-area headers are black like the top-level areas (user, 2026-12-01)."""
    summary = _find(
        _column(engine_config, "simulation"), f"{_PREFIX}-area-sales"
    ).children[0]

    assert type(summary).__name__ == "Summary"
    assert summary.style["color"] == "#212529"


def test_top_level_areas_start_collapsed_in_simulation(engine_config):
    wrapper = _find(_column(engine_config, "simulation"), f"{_PREFIX}-area-base_models")

    assert wrapper.children.start_collapsed is True
    assert wrapper.children.always_open is True


def test_top_level_areas_start_expanded_in_load_modes(engine_config):
    wrapper = _find(_column(engine_config, "replay"), f"{_PREFIX}-area-base_models")

    assert wrapper.children.start_collapsed is False


def test_parent_area_shows_in_simulation(engine_config):
    visible = _visible_ids(
        _find(_column(engine_config, "simulation"), f"{_PREFIX}-step-config"), set()
    )
    assert f"{_PREFIX}-area-state_model_adaption" in visible


def test_unplaced_control_panel_is_in_the_dom_but_hidden(engine_config):
    config_step = _find(_column(engine_config, "simulation"), f"{_PREFIX}-step-config")
    ids = _ids(config_step, set())
    assert {f"{_PREFIX}-panel-agent-control", f"{_PREFIX}-ctl-sc-validate"} <= ids
    assert f"{_PREFIX}-panel-agent-control" not in _visible_ids(config_step, set())


def test_placed_control_panel_is_visible(engine_config):
    layout = {**_LAYOUT, "agents_model": ["agent-control"]}
    visible = _visible_ids(
        _find(_column(engine_config, "simulation", layout), f"{_PREFIX}-step-config"),
        set(),
    )
    assert {f"{_PREFIX}-area-agents_model", f"{_PREFIX}-panel-agent-control"} <= visible
    assert f"{_PREFIX}-ctl-sc-validate" in visible


@pytest.mark.parametrize("mode", ["replay", "plan_validation"])
def test_parent_and_agents_areas_stay_hidden_in_load_modes(engine_config, mode):
    visible = _visible_ids(
        _find(_column(engine_config, mode), f"{_PREFIX}-step-config"), set()
    )
    assert f"{_PREFIX}-area-state_model_adaption" not in visible
    assert f"{_PREFIX}-area-agents_model" not in visible


# ── The column's scenario row moved to the slot header (ADR 0052) ────────────


def _creation_card_body(engine_config, mode):
    return (
        _find(_column(engine_config, mode), f"{_PREFIX}-step-config")
        .children.children[1]
        .children
    )


@pytest.mark.parametrize("mode", ["replay", "plan_validation", "simulation"])
def test_a_column_s_creation_card_has_no_scenario_row(engine_config, mode):
    """The slot header chooses, copies and deletes the scenario (ADR 0052)."""
    body = _creation_card_body(engine_config, mode)
    ids = set()
    for child in body:
        _ids(child, ids)
    assert not ids & {
        f"{_PREFIX}-scenario-pick",
        f"{_PREFIX}-save-scenario",
        f"{_PREFIX}-duplicate-btn",
        "sa-scenario-pick",
    }


def test_run_simulation_card_saves_before_it_runs(engine_config):
    """ "Save scenario" and the message line precede "Start Simulation" (T-0280)."""
    run_card = _find(_column(engine_config, "simulation"), f"{_PREFIX}-step-simulation")
    order = _ids_in_order(run_card)

    assert order.index(f"{_PREFIX}-sc-messages") < order.index(f"{_PREFIX}-sc-save")
    assert order.index(f"{_PREFIX}-sc-save") < order.index(
        f"{_PREFIX}-run-simulation-btn"
    )


def _ids_in_order(component) -> list:
    found = []
    if isinstance(getattr(component, "id", None), str):
        found.append(component.id)
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, (str, int, float)):
            found += _ids_in_order(child)
    return found


@pytest.mark.parametrize("mode", ["replay", "plan_validation", "simulation"])
def test_unplaced_control_panel_hides_itself_and_its_area(mode):
    info = {"mode": mode, "use_case": "u", "layout": _LAYOUT}
    styles = use_case_styles(info, {"scenario_creation": _LAYOUT})
    assert styles["area-agents_model"] == {"display": "none"}
    assert styles["panel-agent-control"] == {"display": "none"}


def test_placed_control_panel_shows_itself_and_its_area():
    info = {"mode": "simulation", "use_case": "u", "layout": _LAYOUT}
    template = {"scenario_creation": {**_LAYOUT, "agents_model": ["agent-control"]}}
    styles = use_case_styles(info, template)
    assert styles["area-agents_model"] == {}
    assert styles["panel-agent-control"] == {}


def test_availability_plan_box_carries_the_view_button(engine_config):
    """The Resource Area box re-offers the plan viewer (user, restored 2026-11-19)."""
    button = _find(_column(engine_config, "simulation"), f"{_PREFIX}-view-data-btn")

    assert button.children[1] == "View Availability Plan"
    assert button.disabled is True  # data_viewer enables it on plan select


def test_an_area_without_elements_stays_a_structural_placeholder():
    from ofact_ui.modules.scenario_analytics.utils.templates import area_shown

    assert area_shown("future_area", [], "simulation", set()) is True
    assert area_shown("future_area", [], "replay", set()) is False


def test_the_changes_info_precedes_save_scenario(engine_config):
    """The model changes show on hover before "Save scenario" (T-0287)."""
    run_card = _find(_column(engine_config, "simulation"), f"{_PREFIX}-step-simulation")
    order = _ids_in_order(run_card)

    assert order.index(f"{_PREFIX}-changes-info") < order.index(f"{_PREFIX}-sc-save")


def test_every_parameter_carries_its_info_icon(engine_config):
    """Short explanations next to each parameter, no text blocks (T-0288)."""
    from ofact_ui.modules.scenario_analytics.utils.parameter_info import (
        PARAMETER_INFO,
    )

    ids = {
        i for part in _column(engine_config, "simulation") for i in _ids_in_order(part)
    }
    icons = {
        i.removeprefix(f"{_PREFIX}-info-")
        for i in ids
        if i.startswith(f"{_PREFIX}-info-")
    }
    expected = set(PARAMETER_INFO) - {"reset-orders"}  # its icon sits by its checkbox

    assert expected <= icons
    assert f"{_PREFIX}-reset-orders-info" in ids


def test_new_resource_comes_before_the_availability_plan():
    from ofact_ui.modules.scenario_analytics.utils.templates import DEFAULT_AREAS

    resource = DEFAULT_AREAS["resource"]
    assert resource.index("resource-duplication") < resource.index("availability-plan")


def test_the_stopping_criterion_hides_whole_parameter_boxes():
    from ofact_ui.modules.scenario_analytics.layouts.builder import (
        criterion_field_class,
    )

    shown = {
        criterion: [
            field
            for field in ("time-limit", "time-limit-unit", "order-amount")
            if criterion_field_class(field, criterion) == ""
        ]
        for criterion in ("time_limit", "order_count", "time_limit_or_order_count")
    }

    assert shown == {
        "time_limit": ["time-limit", "time-limit-unit"],
        "order_count": ["order-amount"],
        "time_limit_or_order_count": ["time-limit", "time-limit-unit", "order-amount"],
    }


def test_a_new_column_hides_the_order_count_box_with_its_info_icon(engine_config):
    def find(node, wanted):
        if getattr(node, "id", None) == wanted:
            return node
        children = getattr(node, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            if child is not None and not isinstance(child, (str, int, float)):
                hit = find(child, wanted)
                if hit is not None:
                    return hit
        return None

    column = _column(engine_config, "simulation")
    box = next(
        hit
        for part in column
        if (hit := find(part, f"{_PREFIX}-cfg-order-amount")) is not None
    )

    assert box.className == "d-none"
    assert find(box, f"{_PREFIX}-info-order-amount") is not None


def test_the_agent_areas_share_the_black_sub_area_header_style():
    from ofact_ui.modules.scenario_analytics.layouts import builder
    from ofact_ui.modules.scenario_configurator import view

    assert view._AREA_HEADER_CLASSES == builder._SUB_LEVEL_HEADER_CLASSES
    assert "text-secondary" not in view._AREA_HEADER_CLASSES


def test_both_slot_headers_start_hidden_until_a_scenario_is_open(engine_config):
    row = LayoutBuilder(engine_config, None)._create_slot_header_row()
    styles = {
        slot: _find(row, slot).style for slot in ("sa-slot1-header", "sa-slot2-header")
    }

    assert styles == {
        "sa-slot1-header": {"display": "none"},
        "sa-slot2-header": {"display": "none"},
    }
