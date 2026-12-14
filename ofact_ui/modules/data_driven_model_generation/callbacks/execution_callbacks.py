# This file was developed with AI assistance.
# callbacks/execution_callbacks.py
"""Run-button callbacks, DAG status refresh, and store-results export."""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import dash
from dash import Input, Output, State, html

from ..dag.builder import build_dag_figure
from ..dash_app import app
from ..ui.components import ok
from ..utils import pipeline_runner
from ofact.env.data_integration.pipeline import StepStatus
from ofact_ui.modules.shared import current_state_model
from ofact_ui.modules.shared.state.store import STORE_STATE_MODEL_REF

# ── Concurrency state ─────────────────────────────────────────────────────────
_exec_running = False
_last_result: dict = {}

_init_running = False
_init_result: dict = {}
_init_start_time = 0.0
_INIT_TIMEOUT_S = 120  # 2 min; set higher if create_step_executor is slow

_store_running = False
_store_result: dict = {}

# ── Node key → pipeline step ──────────────────────────────────────────────────
_NODE_TO_STEP: dict[str, str] = {
    "Adapter": "Adapter",
    "RawPreprocessing": "RawPreprocessing",
    "Standardization": "Standardization",
    "Preprocessing": "Preprocessing",
    "Aggregation": "Aggregation",
    "ObjectsCollection": "ObjectsCollection",
    "StateModelCreation": "StateModelCreation",
    "StateModelUpdate": "StateModelCreation",
    "ProcessModelUpdate": "ProcessModelUpdate",
    "StateModelRefinement": "ProcessModelUpdate",
    "ControlModelCreation": "ControlModelCreation",
    "ControlModelUpdate": "ControlModelCreation",
    "ValidationAndVerification": "ValidationAndVerification",
}

# ── _PREREQ_CHECK ─────────────────────────────────────────────────────────────
_PREREQ_CHECK: dict[str, tuple[str, str]] = {
    "Aggregation": ("Preprocessing", "done"),
    "ObjectsCollection": ("Aggregation", "done"),
    "StateModelCreation": ("Aggregation", "done"),
    "ProcessModelUpdate": ("StateModelCreation", "done"),
    "ControlModelCreation": ("StateModelRefinement", "done"),
    "ValidationAndVerification": ("StateModelRefinement", "done"),
}

# ── _ALL_STEPS_ORDERED ────────────────────────────────────────────────────────
_ALL_STEPS_ORDERED = [
    "Adapter",
    "RawPreprocessing",
    "Standardization",
    "Preprocessing",
    "Aggregation",
    "SubtypeReview",
    "ObjectsCollection",
    "ProcessModelUpdate",
    "AvailabilityReview",
    "ProcessTimeModelReview",
    "TransitionModelReview",
    "ResourceModelReview",
    "ControlModelCreation",
    "ValidationAndVerification",
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _check_prereq(step: str) -> str | None:
    check = _PREREQ_CHECK.get(step)
    if check is None:
        return None
    req_step, req_status = check
    if (
        req_step == "StateModelCreation"
        and pipeline_runner.pipeline_mode() == "DATA_INTEGRATION"
    ):
        req_step = "StateModelUpdate"
    actual = pipeline_runner.get_status().get(req_step, "idle")
    if actual != req_status:
        return f"⚠️ Run '{req_step}' first  (currently: {actual})"
    return None


def _make_error_div(r: dict) -> html.Div | html.Span:
    msg = r.get("msg", "Unknown error")
    lines = msg.split("\n", 1)
    if len(lines) > 1:
        return html.Div(
            [
                html.Span(
                    f"❌  {lines[0]}", style={"color": "#c0392b", "fontWeight": "bold"}
                ),
                html.Details(
                    [
                        html.Summary(
                            "Show traceback",
                            style={
                                "cursor": "pointer",
                                "fontSize": "11px",
                                "color": "#888",
                                "marginTop": "4px",
                            },
                        ),
                        html.Pre(
                            lines[1],
                            style={
                                "fontSize": "10px",
                                "color": "#555",
                                "backgroundColor": "#f8f8f8",
                                "padding": "8px",
                                "borderRadius": "4px",
                                "maxHeight": "200px",
                                "overflow": "auto",
                                "whiteSpace": "pre-wrap",
                            },
                        ),
                    ]
                ),
            ]
        )
    return html.Span(f"❌  {msg}", style={"color": "#c0392b", "fontWeight": "bold"})


def _store_success_message(r: dict) -> list:
    """Build the save confirmation from the store result.

    Returns structured Dash children: one line per saved model (Static /
    Dynamic State Model) with a styled inline file-path chip. Falls back to the
    raw ``msg`` string when the structured fields are missing or a target is not
    relative to the project path.
    """
    targets = r.get("targets") or ([r["target"]] if r.get("target") else [])
    project = r.get("project_path", "")
    if targets and project:
        try:
            lines = [_saved_line(Path(target), Path(project)) for target in targets]
            return [html.Div(lines)]
        except ValueError:
            pass
    return [html.Div(r.get("msg", "State Model saved."))]


def _saved_line(target: Path, project: Path) -> html.Div:
    kind = "Dynamic" if target.suffix == ".pkl" else "Static"
    return html.Div(
        style={
            "display": "flex",
            "flexWrap": "wrap",
            "alignItems": "baseline",
            "gap": "6px",
        },
        children=[
            html.Span(f"{kind} State Model saved in "),
            html.Code(
                str(target.relative_to(project)),
                style={
                    "fontFamily": (
                        "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
                    ),
                    "fontSize": "13px",
                    "color": "#0F7A62",
                    "backgroundColor": "#E3F1ED",
                    "border": "1px solid #BFE3D8",
                    "borderRadius": "4px",
                    "padding": "2px 8px",
                },
            ),
            html.Span(f" of the {project.name} project folder."),
        ],
    )


def _running_msg(label: str) -> html.Span:
    return html.Span(
        f"⏳ Running: {label}…", style={"color": "#d4a017", "fontWeight": "bold"}
    )


def _launch_step(step: str) -> None:
    global _exec_running, _last_result
    _last_result = {}
    _exec_running = True

    def _thread():
        global _exec_running, _last_result
        try:
            _last_result = pipeline_runner.run_step(step)
        except Exception as exc:
            _last_result = {
                "step": step,
                "status": "error",
                "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        finally:
            _exec_running = False

    threading.Thread(target=_thread, daemon=True).start()


def _launch_all() -> None:
    global _exec_running, _last_result
    _last_result = {}
    _exec_running = True

    def _thread():
        global _exec_running, _last_result
        try:
            for step in _ALL_STEPS_ORDERED:
                r = pipeline_runner.run_step(step)
                _last_result = r
                if r.get("status") == "error":
                    return
                if r.get("status") == "review-pending":
                    # A review step pauses the chain (ADR 0041 subtype /
                    # ADR 0045 availability / ADR 0048 process time models)
                    # — the modal opens via the exec-state poll; resume via
                    # Run All
                    return
        except Exception as exc:
            _last_result = {
                "status": "error",
                "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        finally:
            _exec_running = False

    threading.Thread(target=_thread, daemon=True).start()


def launch_review_resume() -> None:
    """Continue a run that a review step paused (ADR 0041 subtype, ADR 0045
    availability, ADR 0048 process time models).

    Runs every chain step that is not already completed — the exec poller
    picks up the status updates as usual.
    """
    global _exec_running, _last_result
    if _exec_running:
        return
    _last_result = {}
    _exec_running = True

    def _thread():
        global _exec_running, _last_result
        try:
            status = pipeline_runner.get_status()
            for step in _ALL_STEPS_ORDERED:
                if status.get(step) in StepStatus.COMPLETED:
                    continue
                r = pipeline_runner.run_step(step)
                _last_result = r
                if r.get("status") == "error":
                    return
                if r.get("status") == "review-pending":
                    return
        except Exception as exc:
            _last_result = {
                "status": "error",
                "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        finally:
            _exec_running = False

    threading.Thread(target=_thread, daemon=True).start()


def _launch_store(
    file_name: str, static: bool = True, dynamic: bool = False, update: bool = False
) -> None:
    global _store_running, _store_result
    _store_running = True
    _store_result = {}

    def _thread():
        global _store_running, _store_result
        try:
            _store_result = (
                pipeline_runner.store_update_results()
                if update
                else pipeline_runner.store_results(
                    file_name, static=static, dynamic=dynamic
                )
            )
        except Exception as exc:
            _store_result = {
                "status": "error",
                "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        finally:
            _store_running = False

    threading.Thread(target=_thread, daemon=True).start()


# ── Init ──────────────────────────────────────────────────────────────────────


@app.callback(
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-pipeline-init", "children", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Output("mg-store-pipeline-ready", "data"),
    Input("mg-store-reload-trigger", "data"),
    Input("mg-store-filepath", "data"),
    Input("mg-pipeline-mode", "value"),
    Input("mg-update-state-model", "value"),
    State("mg-store-project-path", "data"),
    prevent_initial_call=True,
)
def init_pipeline_on_load(
    _reload_trigger, filepath, mode, update_state_model, project_path
):
    global _init_running, _init_result, _init_start_time
    if not filepath:
        raise dash.exceptions.PreventUpdate
    mode = mode or "MODEL_GENERATION"
    if mode == "DATA_INTEGRATION" and not update_state_model:
        # Model Update waits for the State Model to update (T-0309)
        return {}, "", True, False

    resolved = (
        project_path.strip()
        if project_path and project_path.strip()
        else str(Path(filepath).parent)
    )

    _init_running = True
    _init_result = {}
    _init_start_time = time.time()

    print(f"[init] Starting  cfg={filepath}  project={resolved}")

    def _thread():
        global _init_running, _init_result
        try:
            result = pipeline_runner.init(filepath, resolved, mode, update_state_model)
            _init_result = (
                {"status": "ok", "msg": f"Pipeline ready — {Path(filepath).name}"}
                if result == "ok"
                else {"status": "error", "msg": result}
            )
            print(f"[init] Finished  status={_init_result['status']}")
        except Exception as exc:
            _init_result = {
                "status": "error",
                "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        finally:
            _init_running = False

    threading.Thread(target=_thread, daemon=True).start()
    return {}, "", False, False  # ← False: not ready now


# ── Run All ───────────────────────────────────────────────────────────────────


@app.callback(
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-run-step", "children", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-run-all", "n_clicks"),
    prevent_initial_call=True,
)
def run_all(_):
    _launch_all()
    return pipeline_runner.get_status(), _running_msg("All steps"), False


@app.callback(
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-run-step", "children", allow_duplicate=True),
    Output("mg-msg-dag-gen", "children", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-run-dag-gen-step", "n_clicks"),
    State("mg-store-dag-node-key", "data"),
    prevent_initial_call=True,
)
def run_step_from_gen_panel(_, node_key):
    if not node_key:
        raise dash.exceptions.PreventUpdate
    step = _NODE_TO_STEP.get(node_key)
    if not step:
        msg = html.Span(f"⚠️ No executor for '{node_key}'", style={"color": "#e67e22"})
        return dash.no_update, msg, msg, True
    err = _check_prereq(step)
    if err:
        msg = html.Span(err, style={"color": "#e67e22", "fontWeight": "bold"})
        return dash.no_update, msg, msg, True
    _launch_step(step)
    m = _running_msg(node_key)
    return pipeline_runner.get_status(), m, m, False


@app.callback(
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-run-step", "children", allow_duplicate=True),
    Output("mg-msg-run-node", "children", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-store-dag-run-trigger", "data"),
    prevent_initial_call=True,
)
def run_on_node_click(trigger_data):
    if not trigger_data or not isinstance(trigger_data, dict):
        raise dash.exceptions.PreventUpdate
    node_key = trigger_data.get("key")
    if not node_key:
        raise dash.exceptions.PreventUpdate
    step = _NODE_TO_STEP.get(node_key)
    if not step:
        msg = html.Span(
            f"⚠️ No method for '{node_key}'",
            style={"color": "#e67e22", "fontWeight": "bold"},
        )
        return dash.no_update, msg, msg, True
    err = _check_prereq(step)
    if err:
        msg = html.Span(err, style={"color": "#e67e22", "fontWeight": "bold"})
        return dash.no_update, msg, msg, True
    _launch_step(step)
    return (
        pipeline_runner.get_status(),
        _running_msg(node_key),
        _running_msg(node_key),
        False,
    )


@app.callback(
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-run-step", "children", allow_duplicate=True),
    Output("mg-msg-run-node", "children", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-run-node-step", "n_clicks"),
    State("mg-store-dag-node-key", "data"),
    prevent_initial_call=True,
)
def run_node_step_button(_, node_key):
    if not node_key:
        raise dash.exceptions.PreventUpdate
    step = _NODE_TO_STEP.get(node_key)
    if not step:
        msg = html.Span(f"⚠️ No executor for '{node_key}'", style={"color": "#e67e22"})
        return dash.no_update, msg, msg, True
    err = _check_prereq(step)
    if err:
        msg = html.Span(err, style={"color": "#e67e22", "fontWeight": "bold"})
        return dash.no_update, msg, msg, True
    _launch_step(step)
    m = _running_msg(node_key)
    return pipeline_runner.get_status(), m, m, False


# ── Main poller ───────────────────────────────────────────────────────────────


@app.callback(
    Output("mg-dag-graph", "figure", allow_duplicate=True),
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-run-step", "children", allow_duplicate=True),
    Output("mg-msg-pipeline-init", "children"),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Output("mg-store-pipeline-ready", "data", allow_duplicate=True),
    Input("mg-interval-exec-poll", "n_intervals"),
    State("mg-tbl-src", "data"),
    prevent_initial_call=True,
)
def poll_exec_status(_, src_data):
    global _init_running, _init_result, _init_start_time
    nu = dash.no_update

    try:
        status = pipeline_runner.get_status()
    except Exception as exc:
        print(f"[poll] get_status exception: {exc}")
        status = {}

    # single source of truth: executor exists AND init not in progress
    ready_now = (not _init_running) and (pipeline_runner._executor is not None)

    # Timeout guard
    if _init_running:
        elapsed = time.time() - _init_start_time
        if elapsed > _INIT_TIMEOUT_S:
            print(f"[poll] Init timed out after {elapsed:.0f}s")
            _init_running = False
            _init_result = {
                "status": "error",
                "msg": f"Init timed out after {elapsed:.0f}s.",
            }

    # still initializing
    if _init_running:
        try:
            fig = build_dag_figure(src_data or [], exec_state={})
        except Exception:
            fig = nu
        return fig, {}, nu, "", False, nu

    # init just finished
    if _init_result:
        try:
            fig = build_dag_figure(src_data or [], exec_state=status)
        except Exception:
            fig = nu
        r = dict(_init_result)
        _init_result.clear()

        ready = pipeline_runner._executor is not None  # ← NOT the status string
        init_msg = "" if ready else _make_error_div(r)
        return fig, status, nu, init_msg, (not _exec_running), ready

    # normal execution polling
    if not _exec_running:
        # Re-read final status: the thread sets all status fields before
        # _exec_running=False (finally block), but the read at the top of
        # this tick may have captured stale values before the thread finished.
        try:
            status = pipeline_runner.get_status()
        except Exception:
            pass
        try:
            fig = build_dag_figure(src_data or [], exec_state=status)
        except Exception:
            fig = nu
        r = _last_result
        if r.get("status") == "done":
            msg = ok(r.get("msg", "Step completed."))
        elif r.get("status") == "skipped":
            msg = html.Span(
                f"⏭️  {r.get('msg', 'Step skipped.')}",
                style={"color": "#7f8c8d", "fontWeight": "bold"},
            )
        elif r.get("status") == "review-pending":
            msg = html.Span(
                "⏸️  Subtype review pending — correct and approve the "
                "proposed subtypes.",
                style={"color": "#8e44ad", "fontWeight": "bold"},
            )
        elif r.get("status") == "error" or r:
            msg = _make_error_div(r)
        else:
            msg = nu
        return fig, status, msg, nu, True, ready_now  # stop polling

    # ← step still running → keep polling, refresh figure only
    try:
        fig = build_dag_figure(src_data or [], exec_state=status)
    except Exception:
        fig = nu
    return fig, status, nu, nu, False, ready_now


@app.callback(
    Output("mg-btn-run-all", "disabled"),
    Output("mg-btn-run-dag-gen-step", "disabled"),
    Output("mg-btn-run-node-step", "disabled"),
    Input("mg-store-pipeline-ready", "data"),
)
def toggle_run_buttons(is_ready: bool):
    ready = bool(is_ready)
    return (not ready, not ready, not ready)


@app.callback(
    Output("mg-dag-graph", "figure", allow_duplicate=True),
    Input("mg-store-exec-state", "data"),
    State("mg-tbl-src", "data"),
    prevent_initial_call=True,
)
def refresh_dag_on_status(exec_state, src_data):
    try:
        return build_dag_figure(src_data or [], exec_state=exec_state or {})
    except Exception:
        return dash.no_update


@app.callback(
    Output("mg-store-exec-state", "data", allow_duplicate=True),
    Output("mg-msg-run-step", "children", allow_duplicate=True),
    Output("mg-interval-exec-poll", "disabled", allow_duplicate=True),
    Input("mg-btn-reset-pipeline", "n_clicks"),
    prevent_initial_call=True,
)
def reset_pipeline(_):
    global _last_result, _exec_running
    _last_result = {}
    _exec_running = False

    if pipeline_runner._executor is not None:
        pipeline_runner._executor.reset()

    return (
        {s: "idle" for s in pipeline_runner.get_status()},
        html.Span(
            "🔄 Pipeline reset.", style={"color": "#1a6fa8", "fontWeight": "bold"}
        ),
        True,
    )


# ── Store Results ─────────────────────────────────────────────────────────────


@app.callback(
    Output("mg-btn-store-results", "disabled"),
    Input("mg-store-exec-state", "data"),
)
def toggle_store_button(exec_state):
    is_done = (
        bool(exec_state) and exec_state.get("StateModelRefinement", "idle") == "done"
    )
    return not is_done


@app.callback(
    Output("mg-msg-store-results", "children"),
    Output("mg-interval-store-poll", "disabled"),
    Input("mg-btn-store-results", "n_clicks"),
    State("mg-input-store-filename", "value"),
    State("mg-chk-store-models", "value"),
    State("mg-pipeline-mode", "value"),
    prevent_initial_call=True,
)
def on_store_click(_, filename, models, mode=None):
    if mode == "DATA_INTEGRATION":
        # Model Update overwrites the selected State Model, plus a .pkl (T-0309)
        _launch_store("", update=True)
        return (
            html.Span("⏳ Saving…", style={"color": "#d4a017", "fontWeight": "bold"}),
            False,
        )
    name = (filename or "generated_model").strip() or "generated_model"
    for suffix in (".xlsx", ".pkl"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    models = models or []
    if not models:
        return _make_error_div({"msg": "Select at least one model to save."}), True
    _launch_store(name, static="static" in models, dynamic="dynamic" in models)
    return (
        html.Span("⏳ Saving…", style={"color": "#d4a017", "fontWeight": "bold"}),
        False,
    )


@app.callback(
    Output("mg-msg-store-results", "children", allow_duplicate=True),
    Output("mg-interval-store-poll", "disabled", allow_duplicate=True),
    Output("mg-store-result-modal", "style", allow_duplicate=True),
    Output("mg-store-result-msg", "children", allow_duplicate=True),
    Output(STORE_STATE_MODEL_REF, "data", allow_duplicate=True),
    Input("mg-interval-store-poll", "n_intervals"),
    State(STORE_STATE_MODEL_REF, "data"),
    prevent_initial_call=True,
)
def poll_store_status(_, current_ref):
    nu = dash.no_update
    if _store_running:
        return nu, False, nu, nu, nu
    r = _store_result
    if not r:
        return nu, True, nu, nu, nu
    if r.get("status") == "done":
        new_ref = current_state_model.mark_saved(current_ref, r["target"])
        return (
            ok("Model saved"),
            True,
            {"display": "block"},
            _store_success_message(r),
            new_ref if new_ref is not None else nu,
        )
    return _make_error_div(r), True, {"display": "none"}, nu, nu


@app.callback(
    Output(STORE_STATE_MODEL_REF, "data", allow_duplicate=True),
    Output("mg-msg-data-gaps", "children"),
    Input("mg-store-exec-state", "data"),
    State(STORE_STATE_MODEL_REF, "data"),
    prevent_initial_call=True,
)
def publish_pipeline_result(exec_state, current_ref):
    """Make a finished pipeline result the current StateModel (ADR 0026 rule 7)."""
    if not exec_state or exec_state.get("StateModelRefinement") != "done":
        raise dash.exceptions.PreventUpdate
    new_ref = pipeline_runner.publish_current(current_ref)
    if new_ref is None:
        raise dash.exceptions.PreventUpdate
    gaps = pipeline_runner.data_gap_warnings(current_state_model.get_current(new_ref))
    return new_ref, [html.Div(f"⚠️  {gap}") for gap in gaps]


@app.callback(
    Output("mg-store-result-modal", "style", allow_duplicate=True),
    Input("mg-btn-close-store-result", "n_clicks"),
    Input("mg-store-result-backdrop", "n_clicks"),
    prevent_initial_call=True,
)
def close_store_result_modal(_, __):
    """Close the save-confirmation popup (OK button or backdrop click)."""
    return {"display": "none"}


@app.callback(
    Output("mg-store-pipeline-ready", "data", allow_duplicate=True),
    Input("mg-interval-startup", "n_intervals"),
    prevent_initial_call=True,
)
def restore_ready_on_reload(_):
    """After F5: restore ready-state if the pipeline executor is already live."""
    if pipeline_runner._executor is not None:
        return True
    return dash.no_update


app.clientside_callback(
    """
    function(figure) {
        var gd = document.getElementById('dag-graph');
        if (!gd) return window.dash_clientside.no_update;
        if (gd._rcContextHandler) {
            gd.removeEventListener('contextmenu', gd._rcContextHandler);
            gd._rcContextHandler = null;
        }
        gd._rcSetup = false;
        function doSetup() {
            if (!gd._fullLayout) { setTimeout(doSetup, 300); return; }
            if (gd._rcSetup) return;
            gd._rcSetup = true;
            gd.on('plotly_hover', function(data) {
                if (data && data.points && data.points[0])
                    window._dag_last_hover = data.points[0].customdata;
            });
            gd._rcContextHandler = function(e) {
                e.preventDefault();
                if (window._dag_last_hover)
                    window._dag_rc = { cd: window._dag_last_hover, ts: Date.now(), _used: false };
            };
            gd.addEventListener('contextmenu', gd._rcContextHandler);
        }
        doSetup();
        return window.dash_clientside.no_update;
    }
    """,
    Output("mg-store-dag-rc-setup", "data"),
    Input("mg-dag-graph", "figure"),
)

app.clientside_callback(
    """
    function(n) {
        if (window._dag_rc && !window._dag_rc._used) {
            window._dag_rc._used = true;
            return { cd: window._dag_rc.cd, ts: window._dag_rc.ts };
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output("mg-store-dag-right-click", "data"),
    Input("mg-interval-rightclick-poll", "n_intervals"),
)


@app.callback(
    Output("mg-update-state-model", "options"),
    Output("mg-update-state-model-wrap", "style"),
    Output("mg-update-state-model", "value"),
    Input("mg-pipeline-mode", "value"),
    State("mg-store-project-path", "data"),
)
def show_update_state_models(mode, project_path):
    """List the Static State Models of the project for a Model Update (T-0309)."""
    if mode != "DATA_INTEGRATION":
        return [], {"display": "none"}, None
    options = [
        {"label": Path(path).name, "value": path}
        for path in pipeline_runner.static_state_models(project_path)
    ]
    return options, {"display": "flex", "alignItems": "center"}, None
