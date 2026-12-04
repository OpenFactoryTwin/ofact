# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the Use Case Template editor (T-0175, T-0176).

The dispatch tests send real ``/_dash-update-component`` requests through the
Flask test client; the global store is redirected to a temporary folder.

Usage example:
    pytest -q ofact_ui/tests/modules/scenario_analytics/test_config_form.py
"""

import json
import logging
from pathlib import Path

import dash
import pytest
from dash import html
from pydantic import ValidationError

from ofact_ui.modules.scenario_analytics.config import use_case_config as ucc
from ofact_ui.modules.scenario_analytics.config_form import (
    _detail_fields,
    add_new_to_project,
    analytics_with,
    area_options,
    create_global,
    details_of,
    new_template,
    register_config_form,
    remove_from_project,
    rename_global,
    rename_in_project,
    template_with_details,
)
from ofact_ui.modules.scenario_analytics.config.use_case_config import (
    ProjectUseCaseConfig,
    load_project_config,
    save_project_config,
)
from ofact_ui.modules.scenario_management.callbacks import scenarios
from ofact_ui.modules.shared.context import Ctx


def _staff():
    return new_template(
        "staff_planning", "Staff Planning", ["planning"], ["simulation"]
    )


def test_new_template_needs_phases_and_types():
    with pytest.raises(ValidationError):
        new_template("x", "X", [], [])


def test_new_template_has_no_areas_or_results():
    template = _staff()
    assert template.scenario_creation == {}
    assert template.results.kpis == []


def test_project_ids_stay_unique():
    cfg = add_new_to_project(ProjectUseCaseConfig(), _staff())
    with pytest.raises(ValidationError, match="id twice"):
        add_new_to_project(cfg, _staff())


def test_rename_changes_the_label_only():
    cfg = rename_in_project(
        add_new_to_project(ProjectUseCaseConfig(), _staff()), "staff_planning", "Staff"
    )
    assert (cfg.use_cases[0].id, cfg.use_cases[0].label) == ("staff_planning", "Staff")


def test_rename_to_an_empty_label_is_refused():
    cfg = add_new_to_project(ProjectUseCaseConfig(), _staff())
    with pytest.raises(ValidationError):
        rename_in_project(cfg, "staff_planning", "  ")


def test_remove_from_project():
    cfg = add_new_to_project(ProjectUseCaseConfig(), _staff())
    assert remove_from_project(cfg, "staff_planning").use_cases == []


def test_global_create_rename_delete(tmp_path):
    create_global(_staff(), tmp_path)
    rename_global("staff_planning", "Staff", tmp_path)
    assert ucc.load_template("staff_planning", tmp_path).label == "Staff"
    ucc.delete_template("staff_planning", tmp_path)
    assert ucc.list_templates(tmp_path) == []


def test_global_create_refuses_an_existing_id(tmp_path):
    create_global(_staff(), tmp_path)
    with pytest.raises(ValueError, match="exists"):
        create_global(_staff(), tmp_path)


# ── Dispatch ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Registered editor, a v2 project config on disk and a temporary store."""
    store_dir = tmp_path / "store"
    monkeypatch.setattr(ucc, "TEMPLATE_STORE", store_dir)
    cfg_path = tmp_path / "project.yaml"
    save_project_config(cfg_path, ProjectUseCaseConfig())

    app = dash.Dash("test-config-form")
    app.layout = html.Div("test")
    register_config_form(app)
    # The new-scenario dialog too: a saved change must reach a new column
    scenarios.register(
        Ctx(
            app=app,
            config={},
            logger=logging.getLogger("test-config-form"),
            project_root=Path("."),
            projects_base=Path("."),
            engine=None,
            prefixes=["sa-s1"],
            standalone=True,
        )
    )
    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)

    def post(output_key, changed, values):
        dep = next(d for d in deps if output_key in d["output"])

        def items(entries):
            return [
                {
                    "id": e["id"],
                    "property": e["property"],
                    "value": values.get(f"{e['id']}.{e['property']}"),
                }
                for e in entries
            ]

        body = {
            "output": dep["output"],
            "outputs": [
                {"id": o.split(".")[0], "property": o.split(".")[1].split("@")[0]}
                for o in dep["output"].strip(".").split("...")
            ],
            "inputs": items(dep["inputs"]),
            "changedPropIds": [changed],
            "state": items(dep.get("state", [])),
        }
        resp = client.post("/_dash-update-component", json=body)
        return json.loads(resp.data)["response"]

    store = {"path": str(cfg_path), **ProjectUseCaseConfig().model_dump()}
    return post, cfg_path, store_dir, store


def _project(post, store, button, **values):
    key = "sa-use-case-config-store.data"
    return post(
        key,
        f"sa-cfgform-project-{button}.n_clicks",
        {
            f"sa-cfgform-project-{button}.n_clicks": 1,
            key: store,
            **{f"sa-cfgform-project-{k}.value": v for k, v in values.items()},
        },
    )


def test_project_create_writes_and_publishes(env):
    post, cfg_path, _, store = env
    out = _project(
        post,
        store,
        "create",
        **{"new-id": "staff", "new-label": "Staff", "new-phases": ["planning"]},
        **{"new-types": ["replay"]},
    )
    assert out["sa-use-case-config-store"]["data"]["use_cases"][0]["id"] == "staff"
    assert load_project_config(cfg_path).use_cases[0].id == "staff"


def test_invalid_project_action_writes_nothing(env):
    post, cfg_path, _, store = env
    before = cfg_path.read_text()
    out = _project(post, store, "create", **{"new-id": "../bad", "new-label": "Bad"})
    message = out["sa-cfgform-project-msg"]["children"]["props"]
    assert message["children"].startswith("❌")
    assert "sa-use-case-config-store" not in out
    assert cfg_path.read_text() == before


def test_add_global_template_as_copy(env):
    post, cfg_path, store_dir, store = env
    create_global(_staff(), store_dir)
    out = _project(post, store, "add", **{"global": "staff_planning"})
    added = out["sa-use-case-config-store"]["data"]["use_cases"][0]
    assert added["based_on"] == "staff_planning"
    assert load_project_config(cfg_path).use_cases[0].based_on == "staff_planning"


def test_global_create_lists_the_template(env):
    post, _, store_dir, _ = env
    out = post(
        "sa-cfgform-global-msg.children",
        "sa-cfgform-global-create.n_clicks",
        {
            "sa-cfgform-global-create.n_clicks": 1,
            "sa-cfgform-global-new-id.value": "staff_planning",
            "sa-cfgform-global-new-label.value": "Staff Planning",
            "sa-cfgform-global-new-phases.value": ["planning"],
            "sa-cfgform-global-new-types.value": ["simulation"],
        },
    )
    assert ucc.list_templates(store_dir) == ["staff_planning"]
    assert out["sa-cfgform-project-global"]["options"] == [
        {"label": "Staff Planning (staff_planning)", "value": "staff_planning"}
    ]


# ── Details (T-0176) ─────────────────────────────────────────────────────────


def _details(**changes):
    values = {
        "phases": ["planning"],
        "types": ["simulation"],
        "areas": {"sales": ["order-amount"], "resource": [], "process": []},
        "kpis": ["orders_completed", "delivery_reliability"],
        "charts": ["schedule-timeline"],
        "process_visualization": False,
    }
    values |= changes
    return template_with_details(_staff().model_dump(), **values)


def test_element_of_another_area_is_not_offered():
    options = area_options({"sales": ["order-amount"], "resource": []})
    assert "order-amount" not in [o["value"] for o in options["resource"]]
    assert "order-amount" in [o["value"] for o in options["sales"]]


def test_base_models_are_not_offered():
    options = area_options({})
    assert "base_models" not in options
    assert "factory-file" not in [o["value"] for o in options["sales"]]


def test_details_keep_the_order_and_drop_empty_areas():
    template = _details()
    assert template.scenario_creation == {"sales": ["order-amount"]}
    assert template.results.kpis == ["orders_completed", "delivery_reliability"]
    assert template.results.process_visualization is False


@pytest.mark.parametrize("field", ["phases", "types"])
def test_details_need_a_phase_and_a_type(field):
    with pytest.raises(ValidationError):
        _details(**{field: []})


def test_details_round_trip():
    template = _details().model_dump()
    phases, types, *rest = details_of(template)
    assert (phases, types) == (["planning"], ["simulation"])
    assert rest[0] == ["order-amount"]
    assert rest[-3:] == [
        ["orders_completed", "delivery_reliability"],
        ["schedule-timeline"],
        False,
    ]


def _save_values(store, **details):
    values = {
        "sa-cfgform-project-save.n_clicks": 1,
        "sa-cfgform-project-select.value": "staff_planning",
        "sa-cfgform-project-phases.value": ["planning"],
        "sa-cfgform-project-types.value": ["simulation"],
        "sa-cfgform-project-area-sales.value": ["order-source", "order-amount"],
        "sa-cfgform-project-kpis.value": ["delivery_reliability"],
        "sa-cfgform-project-charts.value": [],
        "sa-cfgform-project-viz.value": True,
        "sa-use-case-config-store.data": store,
    }
    values.update({f"sa-cfgform-project-{k}.value": v for k, v in details.items()})
    return values


@pytest.fixture()
def staff_env(env):
    post, cfg_path, store_dir, store = env
    cfg = add_new_to_project(ProjectUseCaseConfig(), _staff())
    save_project_config(cfg_path, cfg)
    return post, cfg_path, {"path": str(cfg_path), **cfg.model_dump()}


def test_saved_details_are_written_and_published(staff_env):
    post, cfg_path, store = staff_env
    out = post(
        "sa-cfgform-project-details-msg.children",
        "sa-cfgform-project-save.n_clicks",
        _save_values(store),
    )
    published = out["sa-use-case-config-store"]["data"]["use_cases"][0]
    assert published["scenario_creation"] == {"sales": ["order-source", "order-amount"]}
    saved = load_project_config(cfg_path).use_cases[0]
    assert saved.results.kpis == ["delivery_reliability"]


def test_invalid_details_write_nothing(staff_env):
    post, cfg_path, store = staff_env
    before = cfg_path.read_text()
    out = post(
        "sa-cfgform-project-details-msg.children",
        "sa-cfgform-project-save.n_clicks",
        _save_values(store, types=[]),
    )
    assert "sa-use-case-config-store" not in out
    assert cfg_path.read_text() == before


def test_saved_change_appears_in_a_new_column(staff_env):
    post, _, store = staff_env
    published = post(
        "sa-cfgform-project-details-msg.children",
        "sa-cfgform-project-save.n_clicks",
        _save_values(store),
    )["sa-use-case-config-store"]["data"]
    out = post(
        "sa-scenarios-state-store.data",
        "sa-mode-simulation-btn.n_clicks",
        {
            "sa-mode-simulation-btn.n_clicks": 1,
            "sa-use-case-select.value": "staff_planning",
            "sa-use-case-config-store.data": published,
        },
    )
    created = out["sa-scenarios-state-store"]["data"]["created"]["sa-s1"]
    assert created["layout"] == {"sales": ["order-source", "order-amount"]}


def test_selecting_a_template_loads_its_details(staff_env):
    post, _, store = staff_env
    out = post(
        "sa-cfgform-project-phases.value",
        "sa-cfgform-project-select.value",
        {
            "sa-cfgform-project-select.value": "staff_planning",
            "sa-use-case-config-store.data": store,
        },
    )
    assert out["sa-cfgform-project-phases"]["value"] == ["planning"]
    assert out["sa-cfgform-project-rename-label"]["value"] == "Staff Planning"


def test_selecting_a_template_snapshots_its_details(staff_env):
    post, _, store = staff_env
    out = post(
        "sa-cfgform-project-phases.value",
        "sa-cfgform-project-select.value",
        {
            "sa-cfgform-project-select.value": "staff_planning",
            "sa-use-case-config-store.data": store,
        },
    )
    loaded = [
        out[f"sa-cfgform-project-{name}"]["value"] for name, _ in _detail_fields()
    ]
    assert out["sa-cfgform-project-details-snapshot"]["data"] == loaded


# ── Analytics block (E-022 T-0183) ───────────────────────────────────────────


def test_analytics_lines_become_lists():
    cfg = analytics_with(
        ProjectUseCaseConfig(),
        ["WorkStation"],
        "Screen Printer\n\n Label Attacher ",
        "",
    )
    assert cfg.analytics.model_dump() == {
        "reference_resource_types": ["WorkStation"],
        "shown_resources": ["Screen Printer", "Label Attacher"],
        "relevant_processes": [],
    }


def _save_analytics(post, store, types):
    return post(
        "sa-cfgform-project-analytics-msg.children",
        "sa-cfgform-project-analytics-save.n_clicks",
        {
            "sa-cfgform-project-analytics-save.n_clicks": 1,
            "sa-cfgform-project-analytics-types.value": types,
            "sa-cfgform-project-analytics-resources.value": "Screen Printer",
            "sa-cfgform-project-analytics-processes.value": "",
            "sa-use-case-config-store.data": store,
        },
    )


def test_saved_analytics_are_written_and_published(env):
    post, cfg_path, _, store = env
    out = _save_analytics(post, store, ["WorkStation"])
    published = out["sa-use-case-config-store"]["data"]["analytics"]
    assert published["shown_resources"] == ["Screen Printer"]
    assert load_project_config(cfg_path).analytics.reference_resource_types == [
        "WorkStation"
    ]


def test_invalid_analytics_write_nothing(env):
    post, cfg_path, _, store = env
    before = cfg_path.read_text()
    out = _save_analytics(post, store, ["Machine"])
    assert "sa-use-case-config-store" not in out
    assert cfg_path.read_text() == before


def test_analytics_of_the_active_config_are_shown(env):
    post, _, _, store = env
    store = store | {"analytics": {"shown_resources": ["A", "B"]}}
    out = post(
        "sa-cfgform-project-analytics-types.value",
        "sa-use-case-config-store.data",
        {"sa-use-case-config-store.data": store},
    )
    assert out["sa-cfgform-project-analytics-resources"]["value"] == "A\nB"


# ── Unsaved-changes guard (ADR 0049, E-026 T-0246) ─────────────────────────────


def test_popup_save_request_cleans_the_details_surface(staff_env):
    post, cfg_path, store = staff_env
    values = _save_values(store)
    values.update(
        {
            "shared-save-request.data": {"keys": ["sa-cfgform-project-save"]},
            "shared-dirty.data": {"sa-cfgform-project-save": True},
        }
    )
    out = post(
        "sa-cfgform-project-details-msg.children",
        "shared-save-request.data",
        values,
    )
    assert out["shared-dirty"]["data"] == {}
    assert out["shared-save-request"]["data"] is None
    assert load_project_config(cfg_path).use_cases[0].results.kpis == [
        "delivery_reliability"
    ]


def test_popup_save_request_cleans_the_analytics_surface(env):
    post, cfg_path, _, store = env
    out = post(
        "sa-cfgform-project-analytics-msg.children",
        "shared-save-request.data",
        {
            "shared-save-request.data": {"keys": ["sa-cfgform-project-analytics-save"]},
            "shared-dirty.data": {"sa-cfgform-project-analytics-save": True},
            "sa-cfgform-project-analytics-save.n_clicks": 1,
            "sa-cfgform-project-analytics-types.value": ["WorkStation"],
            "sa-cfgform-project-analytics-resources.value": "Screen Printer",
            "sa-cfgform-project-analytics-processes.value": "",
            "sa-use-case-config-store.data": store,
        },
    )
    assert out["shared-dirty"]["data"] == {}
    assert out["shared-save-request"]["data"] is None
    assert load_project_config(cfg_path).analytics.reference_resource_types == [
        "WorkStation"
    ]


# ── Selection after create (usability fix) ───────────────────────────────────


def test_created_project_template_is_selected(env):
    post, _, _, store = env
    out = _project(
        post,
        store,
        "create",
        **{"new-id": "staff", "new-label": "Staff", "new-phases": ["planning"]},
        **{"new-types": ["replay"]},
    )
    assert out["sa-cfgform-project-select"]["value"] == "staff"
    assert out["sa-cfgform-project-select"]["options"] == [
        {"label": "Staff (staff)", "value": "staff"}
    ]


def test_created_global_template_is_selected(env):
    post, _, _, _ = env
    out = post(
        "sa-cfgform-global-msg.children",
        "sa-cfgform-global-create.n_clicks",
        {
            "sa-cfgform-global-create.n_clicks": 1,
            "sa-cfgform-global-new-id.value": "staff_planning",
            "sa-cfgform-global-new-label.value": "Staff Planning",
            "sa-cfgform-global-new-phases.value": ["planning"],
            "sa-cfgform-global-new-types.value": ["simulation"],
        },
    )
    assert out["sa-cfgform-global-select"]["value"] == "staff_planning"


def test_saving_details_without_selection_points_to_the_new_section(env):
    post, _, _, _ = env
    out = post(
        "sa-cfgform-global-details-msg.children",
        "sa-cfgform-global-save.n_clicks",
        {
            "sa-cfgform-global-save.n_clicks": 1,
            "sa-cfgform-global-phases.value": ["planning"],
            "sa-cfgform-global-types.value": ["simulation"],
        },
    )
    message = out["sa-cfgform-global-details-msg"]["children"]["props"]["children"]
    assert "New Use Case Template" in message
