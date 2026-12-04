# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the new-scenario dialog and the SA navigation.

A new scenario column is bound to a Use Case Template of the active version-2
project config and to one of its Scenario Types (ADR 0038 §5, T-0171); the
sidebar sub-items and the in-view card list the Use Case Templates (§7,
T-0177). The dispatch tests send real ``/_dash-update-component`` requests
through the Flask test client.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_management/test_scenario_dialog.py
"""

import json
import logging
from pathlib import Path

import dash
import pytest
from dash import html

from ofact_ui.modules.scenario_management.callbacks.scenarios import (
    allowed_scenario_types,
    find_use_case,
    register,
)
from ofact_ui.modules.shared.context import Ctx

_STAFF = {
    "id": "staff_planning",
    "label": "Staff Planning",
    "lifecycle_phases": ["planning"],
    "scenario_types": ["simulation", "replay"],
}
_STORE = {"path": "cfg.yaml", "version": 2, "use_cases": [_STAFF]}


def test_find_use_case_by_id():
    assert find_use_case(_STORE, "staff_planning") == _STAFF


def test_find_use_case_without_v2_config():
    assert find_use_case(None, "staff_planning") is None


def test_allowed_types_follow_the_use_case():
    assert allowed_scenario_types(_STAFF) == {"simulation", "replay"}


def test_no_type_without_use_case():
    assert allowed_scenario_types(None) == set()


# ── Dispatch ─────────────────────────────────────────────────────────────────


def _poster(app):
    """Return ``post(output_key, changed, values)`` for the registered *app*.

    *values* maps ``"<id>.<property>"`` to a value; a wildcard input is sent
    as the list ``values["<pattern type>"]`` of ``(index, value)`` pairs.
    """
    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)

    def item(entry, values):
        if entry["id"].startswith("{"):
            pattern = json.loads(entry["id"])
            return [
                {
                    "id": {"type": pattern["type"], "index": index},
                    "property": entry["property"],
                    "value": value,
                }
                for index, value in values.get(pattern["type"], [])
            ]
        return {
            "id": entry["id"],
            "property": entry["property"],
            "value": values.get(f"{entry['id']}.{entry['property']}"),
        }

    def output(spec):
        component_id, prop = spec.rsplit(".", 1)
        return {"id": component_id, "property": prop.split("@")[0]}

    def post(output_key, changed, values):
        # several callbacks may write the output: take the one *changed* triggers
        matching = [d for d in deps if output_key in d["output"]]
        changed_id, changed_prop = changed.rsplit(".", 1)
        dep = next(
            (
                d
                for d in matching
                if any(
                    e["id"] == changed_id and e["property"] == changed_prop
                    for e in d["inputs"]
                )
            ),
            matching[0],
        )
        body = {
            "output": dep["output"],
            # a single-output callback takes one output, not a list
            "outputs": (
                [output(o) for o in dep["output"].strip(".").split("...")]
                if dep["output"].startswith("..")
                else output(dep["output"])
            ),
            "inputs": [item(e, values) for e in dep["inputs"]],
            "changedPropIds": [changed],
            "state": [item(e, values) for e in dep.get("state", [])],
        }
        resp = client.post("/_dash-update-component", json=body)
        data = json.loads(resp.data)["response"] if resp.status_code == 200 else None
        return resp.status_code, data

    post.app = app
    return post


@pytest.fixture()
def dispatch():
    """Post one callback dispatch of the module app; returns ``(status, response)``."""
    app = dash.Dash("test-scenario-dialog")
    app.layout = html.Div("test")
    register(
        Ctx(
            app=app,
            config={},
            logger=logging.getLogger("test-scenario-dialog"),
            project_root=Path("."),
            projects_base=Path("."),
            engine=None,
            prefixes=["sa-s1", "sa-s2"],
            standalone=True,
        )
    )
    return _poster(app)


def _create(dispatch, button, use_case_id, store):
    return dispatch(
        "sa-scenarios-state-store.data",
        f"{button}.n_clicks",
        {
            f"{button}.n_clicks": 1,
            "sa-use-case-select.value": use_case_id,
            "sa-use-case-config-store.data": store,
        },
    )


def test_new_column_is_bound_to_use_case_and_type(dispatch):
    status, out = _create(dispatch, "sa-mode-replay-btn", "staff_planning", _STORE)
    assert status == 200
    created = out["sa-scenarios-state-store"]["data"]["created"]["sa-s1"]
    assert (created["mode"], created["use_case"]) == ("replay", "staff_planning")


def test_nothing_is_created_without_v2_config(dispatch):
    status, _ = _create(dispatch, "sa-mode-simulation-btn", None, None)
    assert status == 204


def test_type_outside_the_use_case_is_refused(dispatch):
    status, _ = _create(
        dispatch, "sa-mode-plan-validation-btn", "staff_planning", _STORE
    )
    assert status == 204


def test_dialog_names_the_missing_v2_config(dispatch):
    status, out = dispatch(
        "sa-use-case-select.options",
        "sa-use-case-config-store.data",
        {"sa-use-case-config-store.data": None},
    )
    assert status == 200
    assert "version-2" in out["sa-use-case-hint"]["children"]


def test_dialog_lists_the_use_cases(dispatch):
    status, out = dispatch(
        "sa-use-case-select.options",
        "sa-use-case-config-store.data",
        {"sa-use-case-config-store.data": _STORE},
    )
    assert out["sa-use-case-select"]["options"] == [
        {"label": "Staff Planning", "value": "staff_planning"}
    ]
    assert out["sa-use-case-select"]["value"] == "staff_planning"


def test_config_change_does_not_rebuild_an_open_column(dispatch):
    state = {"created": {"sa-s1": {"mode": "simulation", "use_case": "staff_planning"}}}
    status, _ = dispatch(
        "sa-s1-col.children",
        "sa-scenarios-state-store.data",
        {
            "sa-scenarios-state-store.data": state,
            "sa-s1-col.children": [{"props": {}, "type": "Div", "namespace": "x"}],
        },
    )
    assert status == 204


def test_filter_offers_only_the_types_of_the_use_case(dispatch):
    status, out = dispatch(
        "sa-mode-replay-btn.style",
        "sa-use-case-select.value",
        {
            "sa-use-case-select.value": "staff_planning",
            "sa-use-case-config-store.data": _STORE,
        },
    )
    assert status == 200
    assert out["sa-mode-plan-validation-btn"]["style"]["display"] == "none"
    assert out["sa-mode-replay-btn"]["style"]["display"] == "block"


def test_sidebar_store_is_optional_for_the_standalone_app(dispatch):
    inputs = [
        inp
        for entry in dispatch.app.callback_map.values()
        for inp in entry.get("raw_inputs", [])
        if getattr(inp, "component_id", "") == "nav-sa-active-use-case"
    ]
    assert inputs and all(inp.allow_optional for inp in inputs)


def test_new_column_copies_the_area_structure(dispatch):
    layout = {"sales": ["order-amount"]}
    store = {**_STORE, "use_cases": [{**_STAFF, "scenario_creation": layout}]}
    _, out = _create(dispatch, "sa-mode-simulation-btn", "staff_planning", store)
    created = out["sa-scenarios-state-store"]["data"]["created"]["sa-s1"]
    assert created["layout"] == layout


# ── Use Case Template choice (T-0177) ────────────────────────────────────────

_CHOICE = "sa-use-case-select.value"
_BTN = '{"index":"staff_planning","type":"sa-use-case-btn"}.n_clicks'


def test_card_click_preselects_and_opens_the_dialog(dispatch):
    status, out = dispatch(_CHOICE, _BTN, {"sa-use-case-btn": [("staff_planning", 1)]})
    assert status == 200
    assert out["sa-use-case-select"]["value"] == "staff_planning"
    assert out["sa-scenario-type-modal"]["is_open"] is True


def test_rendered_card_button_is_not_a_click(dispatch):
    status, _ = dispatch(_CHOICE, _BTN, {"sa-use-case-btn": [("staff_planning", 0)]})
    assert status == 204


def test_sidebar_choice_preselects_and_opens_the_dialog(dispatch):
    status, out = dispatch(
        _CHOICE,
        "nav-sa-active-use-case.data",
        {"nav-sa-active-use-case.data": "staff_planning"},
    )
    assert out["sa-use-case-select"]["value"] == "staff_planning"
    assert out["sa-scenario-type-modal"]["is_open"] is True


def test_card_lists_the_use_cases_while_no_scenario_exists(dispatch):
    status, out = dispatch(
        "sa-use-case-buttons.children",
        "sa-use-case-config-store.data",
        {"sa-use-case-config-store.data": _STORE},
    )
    button = out["sa-use-case-buttons"]["children"][0]["props"]
    assert button["id"] == {"type": "sa-use-case-btn", "index": "staff_planning"}
    assert out["sa-sub-area-card"]["style"].get("display") != "none"


def test_card_hides_once_a_scenario_exists(dispatch):
    _, out = dispatch(
        "sa-use-case-buttons.children",
        "sa-scenarios-state-store.data",
        {
            "sa-use-case-config-store.data": _STORE,
            "sa-scenarios-state-store.data": {"created": {"sa-s1": {}}},
        },
    )
    assert out["sa-sub-area-card"]["style"]["display"] == "none"


# ── Sidebar (combined shell) ─────────────────────────────────────────────────


@pytest.fixture()
def shell(tmp_path, monkeypatch):
    """The combined shell callbacks; projects base redirected to *tmp_path*."""
    import index

    from ofact_ui.modules.scenario_analytics.config.use_case_config import (
        ProjectUseCaseConfig,
        UseCaseTemplate,
        save_project_config,
    )

    project = tmp_path / "demo" / "models" / "scenario_analytics" / "cfg.yaml"
    save_project_config(
        project, ProjectUseCaseConfig(use_cases=[UseCaseTemplate(**_STAFF)])
    )
    monkeypatch.setattr(index, "find_projects_base", lambda: tmp_path)
    app = dash.Dash("test-shell", suppress_callback_exceptions=True)
    app.layout = html.Div("test")
    index.register_callbacks(app)
    return _poster(app)


_NAV_BTN = '{"index":"staff_planning","type":"nav-sa-use-case"}.n_clicks'


def _first(children):
    """Props of the first child; Dash sends a one-element list as the element."""
    return (children[0] if isinstance(children, list) else children)["props"]


def test_sidebar_lists_the_use_cases_of_the_active_config(shell):
    status, out = shell(
        "nav-sa-use-cases.children",
        "project-select.value",
        {"project-select.value": "demo"},
    )
    item = _first(out["nav-sa-use-cases"]["children"])
    assert item["id"] == {"type": "nav-sa-use-case", "index": "staff_planning"}


def test_sidebar_highlights_the_chosen_use_case(shell):
    _, out = shell(
        "nav-sa-use-cases.children",
        "nav-sa-active-use-case.data",
        {
            "project-select.value": "demo",
            "nav-sa-active-use-case.data": "staff_planning",
        },
    )
    style = _first(out["nav-sa-use-cases"]["children"])["style"]
    assert style["borderLeft"].startswith("3px solid #")
    assert "transparent" not in style["borderLeft"]


def test_sidebar_click_opens_scenario_analytics(shell):
    status, out = shell(
        "nav-sa-active-use-case.data",
        _NAV_BTN,
        {"nav-sa-use-case": [("staff_planning", 1)]},
    )
    assert out["url"]["pathname"] == "/scenario-analytics"
    assert out["nav-sa-active-use-case"]["data"] == "staff_planning"


def test_rendered_sidebar_item_is_not_a_click(shell):
    status, _ = shell(
        "nav-sa-active-use-case.data",
        _NAV_BTN,
        {"nav-sa-use-case": [("staff_planning", 0)]},
    )
    assert status == 204


def test_old_phase_link_selects_nothing(shell):
    _, out = shell(
        "url.search",
        "url.pathname",
        {"url.pathname": "/scenario-analytics", "project-select.value": "demo"},
    )
    assert "mode=" not in out["url"]["search"]


# ── Scenario picker of the Creation card (T-0249; user, 2026-11-28) ──────────


_PICK_YAML = """\
version: 1

scenario:
  name: t_shirt
  state_model: ../state/t_shirt_factory.xlsx
  agent_model: ../agents/printer_v2.yaml
  start: 2025-07-04T07:00:00
  end: {time_limit: 10h}

release:
  criterion: {type: CONWIP, target_con_wip: 4}
  termination: {max_released_orders: 5}
"""

_SETTINGS = {"path_segments": ["demo"]}
_BUILT = [{"props": {}, "type": "Div", "namespace": "x"}]

_CONFIG = {
    "sections": [
        {
            "id": "config",
            "components": [
                {"id": "start-datetime", "default": "2025-07-04T07:00"},
                {"id": "time-limit", "default": 10},
                {"id": "time-limit-unit", "default": "h"},
                {"id": "order-amount", "default": 10},
            ],
        }
    ]
}


@pytest.fixture()
def pick_dispatch(tmp_path):
    """The column callbacks with a demo project holding saved Scenarios.

    The project carries ``models/scenarios/t_shirt.yaml`` (a valid
    Scenario) and ``broken.yaml`` (unreadable), plus the Static State
    Model the valid one references — so the Creation card lists two and
    a pick resolves completely or degrades to a warning.
    """
    from ofact_ui.modules.scenario_management.callbacks import files as files_cb

    scenarios = tmp_path / "demo" / "models" / "scenarios"
    agents = tmp_path / "demo" / "models" / "agents"
    state = tmp_path / "demo" / "models" / "state"
    scenarios.mkdir(parents=True)
    agents.mkdir(parents=True)
    state.mkdir(parents=True)
    (scenarios / "t_shirt.yaml").write_text(_PICK_YAML, encoding="utf-8")
    (scenarios / "broken.yaml").write_text("version: 1\n", encoding="utf-8")
    # a bare agent model file: listed by the Agents Model dropdown, but
    # no Scenario — the picker must not offer it
    (agents / "printer_v2.yaml").write_text(
        "order_pool:\n  name: opa\nresource_agents: []\n", encoding="utf-8"
    )
    (state / "t_shirt_factory.xlsx").touch()
    app = dash.Dash("test-scenario-pick")
    app.layout = html.Div("test")
    ctx = Ctx(
        app=app,
        config=_CONFIG,
        logger=logging.getLogger("test-scenario-pick"),
        project_root=Path("."),
        projects_base=tmp_path,
        engine=None,
        prefixes=["sa-s1", "sa-s2"],
        standalone=True,
    )
    register(ctx)
    files_cb.register(ctx)
    poster = _poster(app)
    poster.scenarios_dir = scenarios
    return poster


def _column(mode="simulation", layout=None):
    entry = {"mode": mode, "label": "x"}
    if layout is not None:
        entry["layout"] = layout
    return {"created": {"sa-s1": entry}, "slot1": "sa-s1", "next_id": 2}


def _open(pick_dispatch, scenario_file, store=None, options=_BUILT):
    """Dispatch the fill of a column opened with *scenario_file* (ADR 0052)."""
    from ofact_ui.modules.scenario_management.callbacks import scenarios

    if scenario_file is not None:
        scenarios._PENDING_PICKS["sa-s1"] = scenario_file
    return pick_dispatch(
        "sa-s1-creation-errors.children",
        "sa-s1-agents-file.options",
        {
            "sa-s1-agents-file.options": options,
            "sa-settings-state-store.data": _SETTINGS,
            "sa-scenarios-state-store.data": store or _column(),
        },
    )


@pytest.fixture(autouse=True)
def _no_pending():
    from ofact_ui.modules.scenario_management.callbacks import scenarios

    yield
    scenarios._PENDING_PICKS.clear()
    scenarios._PENDING_MODELS.clear()


def test_populate_references_no_other_column(pick_dispatch):
    """Guard the Dash 4.4.1 renderer quirk (index.py §7).

    The renderer silently drops a callback when one of its referenced
    components is absent from the layout, so populate (which fills the
    Base Models dropdowns) must never reference ids of other columns —
    those exist only once the column is built.
    """
    client = pick_dispatch.app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(d for d in deps if "sa-s1-agents-file.options" in d["output"])
    foreign = [
        input_id
        for entry in dep["inputs"]
        if "sa-s2" in (input_id := json.dumps(entry["id"]))
    ]
    assert foreign == []


def test_opening_a_scenario_sets_the_column_values(pick_dispatch):
    status, out = _open(pick_dispatch, "t_shirt.yaml")
    assert status == 200
    assert out["sa-s1-factory-file"]["value"] == "t_shirt_factory"
    # the column works on the agent model the scenario references (T-0290)
    assert out["sa-s1-agents-file"]["value"] == "printer_v2.yaml"
    assert out["sa-s1-order-source"]["value"] == "state_model"
    assert out["sa-s1-start-datetime"]["value"] == "2025-07-04T07:00:00"
    assert out["sa-s1-stop-criterion"]["value"] == "time_limit_or_order_count"
    assert out["sa-s1-time-limit"]["value"] == 10.0
    assert out["sa-s1-time-limit-unit"]["value"] == "h"
    assert out["sa-s1-order-amount"]["value"] == 5
    assert "sa-s1-creation-errors" not in out


def test_an_unreadable_scenario_warns_in_the_column(pick_dispatch):
    status, out = _open(pick_dispatch, "broken.yaml")
    assert status == 200
    assert out["sa-s1-agents-file"]["value"] == "broken.yaml"
    # the State Model stayed untouched: the broken Scenario names none
    assert "sa-s1-factory-file" not in out
    assert "could not be read" in json.dumps(out["sa-s1-creation-errors"]["children"])


def test_a_not_placed_field_keeps_the_column_default(pick_dispatch):
    """The template decides: only placed simulation parameters apply."""
    store = _column(layout={"simulation_parameters": ["start-datetime"]})
    status, out = _open(pick_dispatch, "t_shirt.yaml", store)
    assert status == 200
    # base models always apply, start-datetime is placed
    assert out["sa-s1-factory-file"]["value"] == "t_shirt_factory"
    assert out["sa-s1-start-datetime"]["value"] == "2025-07-04T07:00:00"
    # the not placed parameters keep their defaults
    assert "sa-s1-stop-criterion" not in out
    assert "sa-s1-order-amount" not in out


def test_a_column_without_a_scenario_to_open_stays(pick_dispatch):
    status, _ = _open(pick_dispatch, None)
    assert status == 204


def test_the_column_waits_for_its_options(pick_dispatch):
    from ofact_ui.modules.scenario_management.callbacks import scenarios

    status, _ = _open(pick_dispatch, "t_shirt.yaml", options=[])
    assert status == 204
    assert scenarios._PENDING_PICKS["sa-s1"] == "t_shirt.yaml"


# ── Slot header (ADR 0052) ───────────────────────────────────────────────────


def _choose(pick_dispatch, value, store=None):
    return pick_dispatch(
        "sa-scenarios-state-store.data",
        "sa-slot1-scenario.value",
        {
            "sa-slot1-scenario.value": value,
            "sa-scenarios-state-store.data": store or _column(),
            "sa-use-case-config-store.data": _STORE,
            "sa-use-case-select.value": "staff_planning",
        },
    )


def _two_columns():
    store = _column()
    store["created"]["sa-s1"].update(use_case="staff_planning", color="#0d6efd")
    store["created"]["sa-s2"] = {
        "mode": "simulation",
        "label": "t_shirt",
        "use_case": "staff_planning",
        "color": "#dc3545",
    }
    store["slot2"] = "sa-s2"
    store["next_id"] = 3
    return store


def test_choosing_an_open_column_shows_it_and_swaps_the_slots(pick_dispatch):
    status, out = _choose(pick_dispatch, "open:sa-s2", _two_columns())
    assert status == 200
    store = out["sa-scenarios-state-store"]["data"]
    assert (store["slot1"], store["slot2"]) == ("sa-s2", "sa-s1")


def test_choosing_a_saved_scenario_opens_it_in_the_slot(pick_dispatch):
    from ofact_ui.modules.scenario_management.callbacks import scenarios

    store = _column()
    store["created"]["sa-s1"].update(use_case="staff_planning", color="#0d6efd")
    status, out = _choose(pick_dispatch, "file:simulation:flex.yaml", store)
    assert status == 200
    new = out["sa-scenarios-state-store"]["data"]
    assert new["slot1"] == "sa-s2"
    assert new["created"]["sa-s2"]["file"] == "flex.yaml"
    assert new["created"]["sa-s2"]["label"] == "flex"
    assert "sa-s1" in new["created"]  # the previous column stays open
    assert scenarios._PENDING_PICKS["sa-s2"] == "flex.yaml"


def test_choosing_an_open_file_shows_its_column(pick_dispatch):
    status, out = _choose(pick_dispatch, "file:simulation:t_shirt.yaml", _two_columns())
    assert status == 200
    store = out["sa-scenarios-state-store"]["data"]
    assert store["slot1"] == "sa-s2"
    assert set(store["created"]) == {"sa-s1", "sa-s2"}


def test_choosing_a_model_opens_a_replay_column(pick_dispatch):
    from ofact_ui.modules.scenario_management.callbacks import scenarios

    store = _column()
    store["created"]["sa-s1"].update(use_case="staff_planning", color="#0d6efd")
    status, out = _choose(pick_dispatch, "file:replay:t_shirt_factory", store)
    assert status == 200
    column = out["sa-scenarios-state-store"]["data"]["created"]["sa-s2"]
    assert (column["mode"], column["file"]) == ("replay", "t_shirt_factory")
    assert scenarios._PENDING_MODELS["sa-s2"] == "t_shirt_factory"


def test_new_opens_its_own_name_field(pick_dispatch):
    status, out = pick_dispatch(
        "sa-slot1-new-name.value",
        "sa-slot1-scenario.value",
        {
            "sa-slot1-scenario.value": "new",
            "sa-scenarios-state-store.data": _column(),
        },
    )
    assert status == 200
    assert out["sa-slot1-new-panel"]["style"]["display"] == "flex"
    assert out["sa-slot1-new-name"]["value"] == "new_scenario"
    assert out["sa-slot1-duplicate-panel"]["style"] == {"display": "none"}


def test_duplicate_opens_its_own_name_field(pick_dispatch):
    status, out = pick_dispatch(
        "sa-slot1-duplicate-name.value",
        "sa-slot1-duplicate-btn.n_clicks",
        {
            "sa-slot1-duplicate-btn.n_clicks": 1,
            "sa-scenarios-state-store.data": _column(),
        },
    )
    assert status == 200
    assert out["sa-slot1-duplicate-panel"]["style"]["display"] == "flex"
    assert out["sa-slot1-duplicate-name"]["value"] == "x (copy)"
    assert out["sa-slot1-new-panel"]["style"] == {"display": "none"}


def test_create_new_starts_the_type_choice_for_the_slot(pick_dispatch):
    status, out = pick_dispatch(
        "sa-slot-new-request.data",
        "sa-slot1-new-create.n_clicks",
        {"sa-slot1-new-create.n_clicks": 1, "sa-slot1-new-name.value": "flex_test"},
    )
    assert status == 200
    assert out["sa-slot-new-request"]["data"] == {"slot": "slot1", "label": "flex_test"}
    assert out["sa-scenario-type-modal"]["is_open"] is True


def _callback(app, input_id):
    """The registered function a click on *input_id* runs (pattern outputs)."""
    return next(
        entry["callback"].__wrapped__
        for entry in app.callback_map.values()
        if any(i["id"] == input_id for i in entry["inputs"])
    )


_REQUEST_IDS = [
    {"type": "sa-dup-request", "index": "sa-s1"},
    {"type": "sa-dup-request", "index": "sa-s2"},
]


def test_create_copy_requests_the_copy_of_the_shown_column(pick_dispatch):
    create_copy = _callback(pick_dispatch.app, "sa-slot1-duplicate-create")

    requests, panel, message = create_copy(1, "x_copy", _column(), _REQUEST_IDS)

    assert requests[0] == {"prefix": "sa-s1", "name": "x_copy", "slot": "slot1", "n": 1}
    assert requests[1] is dash.no_update  # only the shown column's store
    assert panel == {"display": "none"} and message == ""


def test_a_path_as_name_is_refused(pick_dispatch):
    status, out = pick_dispatch(
        "sa-slot-new-request.data",
        "sa-slot1-new-create.n_clicks",
        {"sa-slot1-new-create.n_clicks": 1, "sa-slot1-new-name.value": "a/b"},
    )
    assert status == 200
    assert "no file name" in json.dumps(out["sa-slot1-slot-msg"]["children"])
    assert "sa-slot-new-request" not in out


def test_the_type_choice_creates_the_column_in_the_requested_slot(pick_dispatch):
    status, out = pick_dispatch(
        "sa-scenarios-state-store.data",
        "sa-mode-simulation-btn.n_clicks",
        {
            "sa-mode-simulation-btn.n_clicks": 1,
            "sa-use-case-select.value": "staff_planning",
            "sa-use-case-config-store.data": _STORE,
            "sa-scenarios-state-store.data": _two_columns(),
            "sa-slot-new-request.data": {"slot": "slot2", "label": "flex_test"},
        },
    )
    assert status == 200
    store = out["sa-scenarios-state-store"]["data"]
    assert store["slot2"] == "sa-s3"
    assert store["created"]["sa-s3"]["label"] == "flex_test"
    assert out["sa-slot-new-request"]["data"] is None


def test_delete_after_confirm_removes_the_shown_column(pick_dispatch):
    status, out = pick_dispatch(
        "sa-scenarios-state-store.data",
        "sa-slot2-remove-confirm.submit_n_clicks",
        {
            "sa-slot2-remove-confirm.submit_n_clicks": 1,
            "sa-scenarios-state-store.data": _two_columns(),
        },
    )
    assert status == 200
    store = out["sa-scenarios-state-store"]["data"]
    assert set(store["created"]) == {"sa-s1"}
    assert store["slot2"] is None


def _toggle(pick_dispatch, source, amount):
    # dispatch via the message area — unique to the order-source toggle
    # (the order-amount field has the pre-fill as its other writer)
    return pick_dispatch(
        "sa-s1-order-source-msg.children",
        "sa-s1-order-source.value",
        {
            "sa-s1-order-source.value": source,
            "sa-s1-order-amount.value": amount,
        },
    )


def test_switching_to_the_state_model_clears_the_order_count(pick_dispatch):
    """Default null (user, 2026-11-29): every existing Order runs."""
    status, out = _toggle(pick_dispatch, "state_model", 10)
    assert status == 200
    assert out["sa-s1-order-amount"]["value"] is None
    # the explanation sits in the info icon of the parameter (T-0288)
    assert out["sa-s1-order-source-msg"]["children"] == ""
    from ofact_ui.modules.scenario_analytics.utils.parameter_info import (
        PARAMETER_INFO,
    )

    assert "an empty Order Count produces all of them" in PARAMETER_INFO["order-source"]


def test_the_generator_keeps_a_set_order_count(pick_dispatch):
    status, out = _toggle(pick_dispatch, "generator", 50)
    assert status == 200
    assert "sa-s1-order-amount" not in out


def test_the_generator_refills_the_card_default_when_empty(pick_dispatch):
    status, out = _toggle(pick_dispatch, "generator", None)
    assert status == 200
    assert out["sa-s1-order-amount"]["value"] == 10


def test_the_existing_source_leaves_the_order_count(pick_dispatch):
    status, out = _toggle(pick_dispatch, "existing", 7)
    assert status == 200
    assert "sa-s1-order-amount" not in out


# ── "Duplicate Scenario" dialog (T-0286) ─────────────────────────────────────


def test_the_dialog_offers_every_simulation_scenario(pick_dispatch):
    store = _two_columns()
    store["created"]["sa-s3"] = {"mode": "replay", "label": "r", "file": "m"}
    status, out = pick_dispatch(
        "sa-duplicate-source.options",
        "sa-duplicate-scenario-btn.n_clicks",
        {
            "sa-duplicate-scenario-btn.n_clicks": 1,
            "sa-scenarios-state-store.data": store,
            "sa-settings-state-store.data": _SETTINGS,
        },
    )
    assert status == 200
    values = [o["value"] for o in out["sa-duplicate-source"]["options"]]
    assert "open:sa-s1" in values and "open:sa-s2" in values
    assert "open:sa-s3" not in values  # replay is not copied
    assert "file:simulation:broken.yaml" in values
    assert out["sa-duplicate-source"]["value"] == "open:sa-s1"
    assert out["sa-duplicate-scenario-modal"]["is_open"] is True


def test_the_dialog_proposes_the_copy_name(pick_dispatch):
    status, out = pick_dispatch(
        "sa-duplicate-modal-name.value",
        "sa-duplicate-source.value",
        {
            "sa-duplicate-source.value": "open:sa-s1",
            "sa-scenarios-state-store.data": _column(),
        },
    )
    assert status == 200
    assert out["sa-duplicate-modal-name"]["value"] == "x (copy)"


def _dialog_create(pick_dispatch, value, name, store=None):
    create = _callback(pick_dispatch.app, "sa-duplicate-modal-create")
    return create(
        1, value, name, store or _column(), _STORE, "staff_planning", _REQUEST_IDS
    )


def test_copying_an_open_column_requests_it_next_to_the_original(pick_dispatch):
    _, requests, is_open, message = _dialog_create(pick_dispatch, "open:sa-s1", "flex")
    assert requests[0] == {
        "prefix": "sa-s1",
        "name": "flex",
        "target": "slot2",
        "n": 1,
    }
    assert requests[1] is dash.no_update
    assert is_open is False and message == ""


def test_copying_a_saved_file_opens_it_under_the_new_name(pick_dispatch):
    from ofact_ui.modules.scenario_management.callbacks import scenarios

    store = _column()
    store["created"]["sa-s1"].update(use_case="staff_planning", color="#0d6efd")
    new, requests, is_open, _ = _dialog_create(
        pick_dispatch, "file:simulation:t_shirt.yaml", "flex", store
    )
    assert new["slot2"] == "sa-s2"
    assert new["created"]["sa-s2"]["label"] == "flex"
    assert "file" not in new["created"]["sa-s2"]  # unsaved until "Save scenario"
    assert scenarios._PENDING_PICKS["sa-s2"] == "t_shirt.yaml"
    assert all(r is dash.no_update for r in requests) and is_open is False


def test_the_dialog_refuses_a_path_as_name(pick_dispatch):
    _, requests, is_open, message = _dialog_create(pick_dispatch, "open:sa-s1", "a/b")
    assert "no file name" in message
    assert all(r is dash.no_update for r in requests) and is_open is dash.no_update


def test_opening_a_scenario_sets_its_failures_switch():
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        ScenarioCreationInput,
    )
    from ofact_ui.modules.scenario_management.callbacks.scenarios import (
        _prefill_values,
    )

    values = _prefill_values(
        ScenarioCreationInput(failures_enabled=True, failures_seed=3), set()
    )

    assert values["fail-enabled"] == ["on"]
    assert values["fail-seed"] == 3


def test_opening_a_scenario_sets_its_availability_plan():
    from ofact_ui.modules.scenario_analytics.utils.scenario_creation import (
        ScenarioCreationInput,
    )
    from ofact_ui.modules.scenario_management.callbacks.scenarios import (
        _prefill_values,
    )

    inp = ScenarioCreationInput(availability_plan="schedule_s1.xlsx")

    assert _prefill_values(inp, None)["schedule-dropdown"] == "schedule_s1.xlsx"
    assert "schedule-dropdown" not in _prefill_values(inp, {"start-datetime"})
