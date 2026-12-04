# callbacks/state_model_bridge_callbacks.py
# This file was developed with AI assistance.
"""Bridge callbacks: sync pipeline executor results into Dash stores."""

from __future__ import annotations

from dash import Input, Output, State
from dash.exceptions import PreventUpdate

from ..dash_app import app
from ofact_ui.modules.factory_visualization import bridge
from ofact_ui.modules.shared.replay_instance import get_replay

_TRIGGER_STEPS = (
    "StateModelCreation",
    "StateModelRefinement",
    "StateModelUpdate",
)


def _get_state_model():
    from ..utils import pipeline_runner

    return getattr(pipeline_runner._executor, "state_model", None) or getattr(
        pipeline_runner._executor, "_state_model", None
    )


# ── Stationary + Moving Resources ────────────────────────────────────────────
@app.callback(
    Output("mg-store-state-model-resources", "data"),
    Input("mg-store-exec-state", "data"),
    State("mg-store-state-model-resources", "data"),
    prevent_initial_call=True,
)
def sync_state_model_resources(exec_state: dict, _current):
    if not exec_state:
        raise PreventUpdate
    if not any(exec_state.get(s) == "done" for s in _TRIGGER_STEPS):
        raise PreventUpdate

    state_model = _get_state_model()
    if state_model is None:
        raise PreventUpdate

    resources = bridge.extract_resources(state_model)
    # export_resources(resources)  # ToDo:
    if not resources["stationary"] and not resources["moving"]:
        raise PreventUpdate

    return resources


# ── Process Executions ────────────────────────────────────────────────────────


@app.callback(
    Output("mg-store-process-executions", "data"),
    Input("mg-store-exec-state", "data"),
    prevent_initial_call=True,
)
def sync_process_executions(exec_state: dict):
    # ── Checkpoint 1: Callback gefeuert? ─────────────────────────────────────
    print(f"[bridge_cb] sync_process_executions fired | exec_state={exec_state}")

    if not exec_state:
        print("[bridge_cb] ✗ exec_state is empty/None → PreventUpdate")
        raise PreventUpdate

    triggered = [s for s in _TRIGGER_STEPS if exec_state.get(s) == "done"]
    print(f"[bridge_cb] triggered steps: {triggered}")
    if not triggered:
        print("[bridge_cb] ✗ no trigger step done → PreventUpdate")
        raise PreventUpdate

    # ── Checkpoint 2: State Model vorhanden? ─────────────────────────────────
    state_model = _get_state_model()
    print(f"[bridge_cb] state_model = {state_model!r}")
    if state_model is None:
        print("[bridge_cb] ✗ state_model is None → PreventUpdate")
        raise PreventUpdate

    # ── Checkpoint 3: PE-Liste vorhanden? ────────────────────────────────────
    pe_list = state_model.get_process_executions_list()
    print(f"[bridge_cb] pe_list length = {len(pe_list) if pe_list else 0}")
    if not pe_list:
        print("[bridge_cb] ✗ pe_list is empty → PreventUpdate")
        raise PreventUpdate

    # ── Checkpoint 4: Sample-Check event_type + start_time ───────────────────
    sample = pe_list[:5]
    for i, pe in enumerate(sample):
        print(
            f"[bridge_cb]   pe[{i}] "
            f"event_type={getattr(pe, 'event_type', '??')} "
            f"start={getattr(pe, 'executed_start_time', '??')} "
            f"end={getattr(pe, 'executed_end_time', '??')}"
        )

    _replay = get_replay("")  # shared singleton used by factory_visualization
    _replay.initialize(pe_list)
    print(
        f"[bridge_cb] ✓ replay initialized: {len(_replay._events)} events "
        f"| bounds={_replay.time_bounds}"
    )

    if not _replay._events:
        print(
            "[bridge_cb] ✗ replay._events leer nach initialize() "
            "→ alle PEs gefiltert (kein ACTUAL oder kein start_time)"
        )
        raise PreventUpdate

    # _debug_replay_table(_replay)

    start, end = _replay.time_bounds
    return {
        "initialized": True,
        "count": len(_replay._events),
        "start": start.isoformat() if start else None,
        "end": end.isoformat() if end else None,
    }


def _debug_replay_table(replay) -> None:
    """Zeigt Positions-Vollständigkeit + Moving-Events in der Konsole."""
    df = replay._replay_table
    if df is None or df.empty:
        print("[layout_debug] ✗ replay_table ist leer")
        return

    print(f"\n{'=' * 60}")
    print(f"[layout_debug] Replay-Tabelle: {len(df)} Zeilen")
    print(f"{'=' * 60}")

    # 1. Stationary vs. Moving
    print(f"\n  Stationary : {df['stationary'].sum()}")
    print(f"  Moving     : {df['moving'].sum()}")

    # 2. Position-Vollständigkeit
    has_origin = df["origin_position"].notna() & df["origin_position"].ne(None)
    has_dest = df["destination_position"].notna() & df["destination_position"].ne(None)
    has_res = df["resource_position"].notna() & df["resource_position"].ne(None)
    print(f"\n  origin_position     gesetzt: {has_origin.sum()} / {len(df)}")
    print(f"  destination_position gesetzt: {has_dest.sum()} / {len(df)}")
    print(f"  resource_position   gesetzt: {has_res.sum()} / {len(df)}")

    # 3. Moving-Events mit Positionen (was tatsächlich animiert wird)
    moving_df = df[df["moving"].eq(True)]
    print(f"\n  Moving-Events gesamt: {len(moving_df)}")
    if not moving_df.empty:
        animatable = moving_df[
            moving_df["origin_position"].notna()
            & moving_df["destination_position"].notna()
        ]
        print(f"  Moving-Events animierbar (beide Pos. gesetzt): {len(animatable)}")
        print("\n  Animierbare Events:")
        cols = [
            "resource",
            "process",
            "start_time",
            "end_time",
            "origin",
            "destination",
            "origin_position",
            "destination_position",
        ]
        print(animatable[cols].to_string(index=False))
    else:
        print("  ✗ KEIN Event hat moving=True → NonStationaryResource fehlt!")

    # 4. Alle unique Ressourcen + Klasse
    print("\n  Alle Ressourcen in der Replay-Tabelle:")
    for _, row in (
        df[["resource", "stationary", "moving", "resource_position"]]
        .drop_duplicates()
        .iterrows()
    ):
        flag = "MOV" if row["moving"] else "STA"
        print(f"    [{flag}] {row['resource']:<30} pos={row['resource_position']}")

    print(f"{'=' * 60}\n")
