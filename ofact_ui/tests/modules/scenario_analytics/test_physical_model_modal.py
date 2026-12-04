# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the shared physical-model popup wiring.

E-003 T-0023 / ADR 0016: in both apps (combined and SA standalone) all
scenario launcher buttons must open the ONE shared
``sa-physical-model-modal`` whose body hosts the React
factory_visualization fragment; there are no per-prefix legacy modals
any more. ``share_scenario`` hands a scenario's replay events to the
shared singleton (empty prefix).

The mount-trigger tests dispatch real ``/_dash-update-component`` POSTs
through the Flask test client — the same wire format dash_renderer
sends — because the spurious mount dispatch only exists browser-side
(E-003 run-17).
"""

import json
import logging
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
import pytest
from dash import html

from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact_ui.modules.shared.context import Ctx
from ofact_ui.modules.shared.replay_instance import drop_replay, get_replay
from ofact_ui.modules.analytics.callbacks.physical_model import (
    open_outputs,
    register,
    share_scenario,
)
from ofact_ui.modules.analytics.callbacks.runtime import PHYSICAL_RESOURCES
from ofact_ui.modules.scenario_analytics.layouts.builder import LayoutBuilder

_PREFIX = "sa-s1"
_SUFFIX_MODAL = f"{_PREFIX}-physical-model-modal"


def _find_by_id(node, component_id):
    """Return the first component in *node*'s tree carrying *component_id*.

    Children may be a bare component, a string, or arbitrarily nested lists;
    strings carry no id and no children.
    """
    if isinstance(node, (list, tuple)):
        for item in node:
            found = _find_by_id(item, component_id)
            if found is not None:
                return found
        return None
    if getattr(node, "id", None) == component_id:
        return node
    children = getattr(node, "children", None)
    if children is None or isinstance(children, str):
        return None
    return _find_by_id(children, component_id)


def _find_all_by_id(node, component_id):
    """Return every component in *node*'s tree carrying *component_id*."""
    matches = []

    def _walk(current):
        if isinstance(current, (list, tuple)):
            for item in current:
                _walk(item)
            return
        if getattr(current, "id", None) == component_id:
            matches.append(current)
        children = getattr(current, "children", None)
        if children is not None and not isinstance(children, str):
            _walk(children)

    _walk(node)
    return matches


def _column_launcher(builder):
    """The column children built with a minimal Results & Analysis block."""
    results = {
        "id": "results",
        "title": "Results & Analysis",
        "icon": "fas fa-chart-bar",
        "show_condition": "simulation_completed",
        "components": [],
    }
    return builder._build_scenario_column(_PREFIX, [results], None)


# ── Builder gating — combined app (standalone=False) ─────────────────────────


def test_combined_build_has_one_shared_modal_with_fv_body():
    built = LayoutBuilder({}, None, standalone=False).build()
    shared = _find_all_by_id(built, "sa-physical-model-modal")
    assert len(shared) == 1
    modal = shared[0]
    assert isinstance(modal, dbc.Modal)
    assert modal.enforceFocus is False
    body = next(part for part in modal.children if isinstance(part, dbc.ModalBody))
    assert _find_by_id(body, "fv-iframe") is not None
    assert _find_by_id(body, "fv-speed-slider") is not None
    assert _find_by_id(modal, "sa-physical-model-close") is not None
    assert _find_by_id(modal, "sa-physical-model-title") is not None


def test_combined_build_has_no_legacy_per_prefix_modals():
    built = LayoutBuilder({}, None, standalone=False).build()
    assert _find_by_id(built, _SUFFIX_MODAL) is None


def test_labels_say_process_visualization():
    """User-visible launcher and modal title use the renamed label.

    The label was renamed from "Physical Model" to "Process Visualization"
    (user request, run-14); component IDs stay ``sa-physical-model-*``.
    """
    builder = LayoutBuilder({}, None, standalone=False)
    built = builder.build()
    title = _find_by_id(built, "sa-physical-model-title")
    assert "Process Visualization" in title.children
    launcher = _column_launcher(builder)
    button = _find_by_id(launcher, f"{_PREFIX}-open-physical-btn")
    assert "Process Visualization" in button.children[-1]


def test_combined_column_launcher_has_button_wrap_only():
    builder = LayoutBuilder({}, None, standalone=False)
    launcher = _column_launcher(builder)
    wraps = _find_all_by_id(launcher, f"{_PREFIX}-physical-model-wrap")
    assert len(wraps) == 1
    assert wraps[0].style["display"] == "block"
    assert "order-last" in wraps[0].className
    assert _find_by_id(wraps[0], f"{_PREFIX}-open-physical-btn") is not None
    assert _find_by_id(launcher, _SUFFIX_MODAL) is None


# ── Builder — SA standalone wrapper (standalone=True) ─────────────────────────


def test_standalone_build_uses_same_shared_modal():
    built = LayoutBuilder({}, None, standalone=True).build()
    assert len(_find_all_by_id(built, "sa-physical-model-modal")) == 1
    assert _find_by_id(built, _SUFFIX_MODAL) is None


def test_standalone_column_launcher_has_button_wrap_only():
    builder = LayoutBuilder({}, None, standalone=True)
    launcher = _column_launcher(builder)
    wraps = _find_all_by_id(launcher, f"{_PREFIX}-physical-model-wrap")
    assert len(wraps) == 1
    assert _find_by_id(wraps[0], f"{_PREFIX}-open-physical-btn") is not None
    assert _find_by_id(launcher, _SUFFIX_MODAL) is None


def test_column_launcher_rides_inside_the_results_block():
    """The launcher shows only with Block 3 — Results & Analysis.

    The wrap lives inside the hidden ``{prefix}-results-section`` (user,
    2026-11-24): that section is revealed together with the results of a
    run, so the Process Visualization and Export OCEL buttons cannot
    appear before it.
    """
    builder = LayoutBuilder({}, None, standalone=False)
    launcher = _column_launcher(builder)
    section = _find_by_id(launcher, f"{_PREFIX}-results-section")
    assert section is not None
    assert section.style["display"] == "none"
    assert _find_by_id(section, f"{_PREFIX}-physical-model-wrap") is not None
    assert _find_by_id(section, f"{_PREFIX}-open-physical-btn") is not None
    assert _find_by_id(section, f"{_PREFIX}-export-ocel-btn") is not None
    assert len(_find_all_by_id(launcher, f"{_PREFIX}-physical-model-wrap")) == 1


# ── open_outputs — click always reacts (MG Layout sub-tab parity) ─────────────


def test_open_outputs_with_resources_sends_scenario_snapshot():
    is_open, title, mirror, anim, interval_disabled, clock = open_outputs(
        "S1", {"stationary": [{"id": "st-1"}], "moving": []}
    )
    assert is_open is True
    assert title == "Process Visualization — S1"
    assert mirror["type"] == "state:init"
    assert mirror["payload"]["snapshot"]["stationary"] == [{"id": "st-1"}]
    assert anim == {"elapsed_s": 0.0, "progress": 0.0, "current": None}
    assert interval_disabled is True
    assert clock == ""


def test_open_outputs_without_resources_still_opens_with_no_data_state():
    is_open, title, mirror, *_ = open_outputs("S1", None)
    assert is_open is True
    assert title == "Process Visualization — S1 — no data, run the scenario first"
    assert mirror["payload"]["snapshot"] == {"stationary": [], "moving": []}


# ── share_scenario — replay hand-off to the shared singleton ─────────────────


def test_share_scenario_copies_events_and_resets_cursor():
    try:
        scenario = get_replay("sa-s9")
        shared = get_replay("")
        scenario._process_executions = ["pe-1", "pe-2"]
        scenario._events = [{"event": 1}, {"event": 2}]
        scenario._cursor = 5
        shared._events = [{"event": "old"}]

        share_scenario("sa-s9")

        assert shared._process_executions == ["pe-1", "pe-2"]
        assert shared._events == [{"event": 1}, {"event": 2}]
        assert shared._cursor == 0
    finally:
        drop_replay("sa-s9")
        drop_replay("")


_TOGGLE_OUTPUTS = [
    {"id": "sa-physical-model-modal", "property": "is_open"},
    {"id": "sa-physical-model-title", "property": "children"},
    {"id": "fv-react-state-mirror", "property": "data"},
    {"id": "fv-anim-store", "property": "data"},
    {"id": "fv-anim-interval", "property": "disabled"},
    {"id": "fv-sim-clock", "property": "children"},
]


def _registered_app():
    """A minimal Dash app with the shared-modal callbacks registered.

    Mirrors the registration wiring of both real apps (combined and SA
    standalone): ``register`` receives a ``Ctx`` with all prefixes. Used
    by the registration test and the dispatch tests below.
    """
    app = dash.Dash("test-fv-modal-dispatch")
    app.layout = html.Div("test")
    ctx = Ctx(
        app=app,
        config={},
        logger=logging.getLogger("test-fv-modal"),
        project_root=Path("."),
        projects_base=Path("."),
        engine=None,
        prefixes=["sa-s1", "sa-s2", "sa-s3"],
        standalone=False,
    )
    register(ctx)

    client = app.server.test_client()
    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(
        d for d in deps if "sa-physical-model-modal.is_open" in json.dumps(d["output"])
    )
    return app, client, dep


# ── Registration — renderer-safe launcher inputs ──────────────────────────────


def test_launcher_inputs_are_optional_for_absent_buttons():
    """Every launcher Input must be ``allow_optional`` (renderer regression).

    Only created scenarios render launcher buttons, but the shared-modal
    callback declares Inputs for ALL prefixes. A plain Input for an
    absent button makes dash_renderer abort the click client-side with a
    ReferenceError — before any request reaches the server (E-003
    defect 4, run-16).
    """
    app, client, dep = _registered_app()

    launcher_inputs = [
        inp
        for entry in app.callback_map.values()
        for inp in entry.get("raw_inputs", [])
        if getattr(inp, "component_id", "").endswith("-open-physical-btn")
    ]
    assert len(launcher_inputs) == 3
    assert all(inp.allow_optional for inp in launcher_inputs)


# ── Mount dispatch — only a real click may open (run-17) ─────────────────────


@pytest.fixture()
def dispatch_env():
    """Registered app + test client + the toggle dependency entry.

    Seeds the server-side state of a created scenario (empty resources,
    prepared replay, scenario label) and clears it again afterwards.
    """
    app, client, dep = _registered_app()
    PHYSICAL_RESOURCES[_PREFIX] = {"stationary": [], "moving": []}
    get_replay(_PREFIX)
    yield app, client, dep
    PHYSICAL_RESOURCES.pop(_PREFIX, None)
    drop_replay(_PREFIX)
    drop_replay("")


def _toggle_request_body(dep, changed_id, value_for_changed):
    """Build the renderer-style POST body for one toggle_fv_modal dispatch.

    ``changedPropIds`` names only *changed_id*; all launcher inputs carry
    their (initial) values — a dynamically added button dispatches with
    its initial ``n_clicks``, a real click with the incremented value.
    """
    inputs = [
        {
            "id": i["id"],
            "property": i["property"],
            "value": value_for_changed if i["id"] == changed_id else 0,
        }
        for i in dep["inputs"]
    ]
    state = [
        {
            "id": s["id"],
            "property": s["property"],
            "value": (
                {"created": {_PREFIX: {"label": "S1"}}}
                if s["id"] == "sa-scenarios-state-store"
                else None
            ),
        }
        for s in dep.get("state", [])
    ]
    return {
        "output": dep["output"],
        "outputs": _TOGGLE_OUTPUTS,
        "inputs": inputs,
        "changedPropIds": [f"{changed_id}.n_clicks"],
        "state": state,
    }


def test_mount_dispatch_is_ignored(dispatch_env):
    """Mounting the launcher button must not open the modal (run-17).

    Creating a scenario selects a mode and rebuilds the scenario column;
    the renderer dispatches the watched callback once for the newly
    added launcher button — with its initial ``n_clicks=0``, not a
    click. That dispatch must be a 204 (PreventUpdate), so the popup
    stays closed until the user actually clicks "Process Visualization".
    """
    _app, client, dep = dispatch_env
    body = _toggle_request_body(dep, f"{_PREFIX}-open-physical-btn", 0)

    resp = client.post("/_dash-update-component", json=body)

    assert resp.status_code == 204


def test_real_click_opens_the_modal(dispatch_env):
    """A real launcher click (``n_clicks >= 1``) opens the modal.

    Guards against over-blocking: filtering out the mount dispatch must
    not swallow a genuine click on the same button.
    """
    _app, client, dep = dispatch_env
    body = _toggle_request_body(dep, f"{_PREFIX}-open-physical-btn", 1)

    resp = client.post("/_dash-update-component", json=body)

    assert resp.status_code == 200
    out = json.loads(resp.data)["response"]
    assert out["sa-physical-model-modal"]["is_open"] is True
    assert out["sa-physical-model-title"]["children"] == "Process Visualization — S1"


def test_close_click_closes_the_modal(dispatch_env):
    """The close button still closes — the guard only gates opening."""
    _app, client, dep = dispatch_env
    body = _toggle_request_body(dep, "sa-physical-model-close", 1)

    resp = client.post("/_dash-update-component", json=body)

    assert resp.status_code == 200
    out = json.loads(resp.data)["response"]
    assert out["sa-physical-model-modal"]["is_open"] is False


# ── Replay event type (T-0178) ───────────────────────────────────────────────

_T_SHIRT = (Path(__file__).resolve().parents[4] / "projects") / "t_shirt"


@pytest.fixture(scope="module")
def models():
    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )

    return {
        "plan_only": deserialize_state_model(
            _T_SHIRT / "data" / "generated_model.pkl", dynamics=True
        ),
        "executed": deserialize_state_model(
            _T_SHIRT / "results" / "t_shirt_factory.pkl", dynamics=True
        ),
    }


def _replayed_types(state_model, mode):
    from ofact_ui.modules.analytics.callbacks.physical_model import prepare_scenario

    prefix = "sa-s9"
    try:
        prepare_scenario(prefix, state_model, mode, logging.getLogger("test"))
        return {pe.event_type for pe in get_replay(prefix)._process_executions}
    finally:
        PHYSICAL_RESOURCES.pop(prefix, None)
        drop_replay(prefix)


def test_replay_of_a_plan_only_model_animates_the_plan(models):
    assert _replayed_types(models["plan_only"], "replay") == {
        ProcessExecutionTypes.PLAN
    }


def test_replay_of_an_executed_model_animates_the_actuals(models):
    assert _replayed_types(models["executed"], "replay") == {
        ProcessExecutionTypes.ACTUAL
    }


def test_plan_validation_keeps_animating_the_plan(models):
    assert _replayed_types(models["executed"], "plan_validation") == {
        ProcessExecutionTypes.PLAN
    }
