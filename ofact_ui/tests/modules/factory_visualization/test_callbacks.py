# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the test suite for the React-to-Dash bridge contract of T-0022.

Covers ``validate_fv_message`` for incoming ``position:change`` messages
(drag-to-reposition) and the ``dcc.Store`` inventory that routes validated
payloads into module state. T-0023 adds the playback speed store inventory.
``_reset_anim`` covers the Reset playback semantics (run-13 defect 3).
Run-19 defect 5b: ``_moving_id_domain`` derives the NAME → identification
map from the replay's process executions, ``_rekey_moving`` translates frame
entries into that id domain, and a ``/_dash-dependencies`` test pins
``send_frame`` to ``fv-anim-store`` alone so a drag cannot dispatch frames.

Usage example:
    pytest -q ofact_ui/tests/modules/factory_visualization/test_callbacks.py
"""

import json
from datetime import datetime, timezone

import dash
import pytest
from dash import html

from ofact.env.replay import Replay
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes
from ofact.twin.state_model.entities import (
    ActiveMovingResource,
    EntityType,
    PhysicalBody,
    StationaryResource,
)
from ofact.twin.state_model.processes import ProcessExecution
from ofact_ui.modules.factory_visualization.callbacks import (
    _DIAG_INTERVAL_S,
    _DIAG_STALE_S,
    _TICK_INTERVAL_S,
    _diag_line,
    _frame_positions,
    _moving_id_domain,
    _rekey_moving,
    _should_log_diag,
    SIM_STEP,
    _reset_anim,
    advance_anim,
    initial_speed,
    register_callbacks,
    speed_from_slider,
    validate_fv_message,
)
from ofact_ui.modules.factory_visualization.stores import get_stores
from ofact_ui.modules.shared.replay_instance import drop_replay, get_replay


def _position_message(object_id="stationary-1", x=1.5, y=2.5):
    return {
        "type": "position:change",
        "payload": {"objectId": object_id, "x": x, "y": y},
    }


def test_position_change_passes_validation():
    validated = validate_fv_message(
        _position_message(object_id="res-1", x=10.12, y=-3.4)
    )
    assert validated["payload"] == {"objectId": "res-1", "x": 10.12, "y": -3.4}


def test_position_change_rejects_non_string_object_id():
    with pytest.raises(ValueError, match="'objectId'"):
        validate_fv_message(_position_message(object_id=7))


def test_position_change_rejects_non_numeric_x():
    with pytest.raises(ValueError, match="numeric"):
        validate_fv_message(_position_message(x="12"))


def test_position_change_rejects_missing_y():
    message = {
        "type": "position:change",
        "payload": {"objectId": "res-1", "x": 1.0},
    }
    with pytest.raises(ValueError, match="numeric"):
        validate_fv_message(message)


def test_position_state_store_exists():
    assert "fv-position-state" in [store.id for store in get_stores()]


def test_fv_store_ids_are_unique():
    ids = [store.id for store in get_stores()]
    assert len(ids) == len(set(ids))


def test_speed_store_defaults_to_sim_step():
    stores = {store.id: store for store in get_stores()}
    assert stores["fv-speed-store"].data == SIM_STEP


# ── _reset_anim — Reset rewinds clock and start frame (run-13 defect 3) ─────


def _replay_with_execution(start: datetime, end: datetime) -> Replay:
    replay = Replay()
    replay._process_executions = [
        ProcessExecution(
            event_type=ProcessExecutionTypes.ACTUAL,
            process=None,
            executed_start_time=start,
            executed_end_time=end,
        )
    ]
    replay._events = [{"id": "pe-1"}]
    return replay


def test_reset_anim_rewinds_clock_to_replay_start():
    start, end = datetime(2026, 1, 5, 8, 0), datetime(2026, 1, 5, 9, 30)
    anim, clock = _reset_anim(_replay_with_execution(start, end))
    assert anim == {"elapsed_s": 0.0, "progress": 0.0, "current": start.isoformat()}
    assert clock == "2026-01-05 08:00:00"


def test_reset_anim_without_replay_blanks_the_clock():
    anim, clock = _reset_anim(None)
    assert anim == {"elapsed_s": 0.0, "progress": 0.0, "current": None}
    assert clock == ""


def test_reset_anim_without_events_blanks_the_clock():
    anim, clock = _reset_anim(Replay())
    assert anim == {"elapsed_s": 0.0, "progress": 0.0, "current": None}
    assert clock == ""


def test_reset_anim_with_zero_span_blanks_the_clock():
    instant = datetime(2026, 1, 5, 8, 0)
    anim, clock = _reset_anim(_replay_with_execution(instant, instant))
    assert anim == {"elapsed_s": 0.0, "progress": 0.0, "current": None}
    assert clock == ""


# ── Playback diagnostics (run-18): _diag_line formatting ─────────────────────


def test_diag_line_names_movers_with_positions():
    line = _diag_line(
        datetime(2026, 1, 5, 8, 0, 3),
        [(2.0, 3.0, "AGV-1"), (4.56, 5.67, "AGV-2")],
        SIM_STEP,
        0.5,
    )
    assert "[fv] 🏃 playback 08:00:03" in line
    assert "AGV-1 → (2.0, 3.0)" in line
    assert "AGV-2 → (4.6, 5.7)" in line
    assert f"factor {SIM_STEP / _TICK_INTERVAL_S:.4g}× configured" in line
    assert "0.5× measured" in line


def test_diag_line_without_movers_says_nothing_to_move():
    line = _diag_line(datetime(2026, 1, 5, 8, 0), [], SIM_STEP, None)
    assert "nothing to move" in line
    assert "measured" in line and "?" in line


def test_diag_line_with_missing_speed_reports_unknown_factor():
    line = _diag_line(datetime(2026, 1, 5, 8, 0), [], None, None)
    assert "factor ? configured" in line


# ── Playback diagnostics (run-18): _should_log_diag throttling ────────────────


def _fresh_diag_state():
    """A fresh module-shaped throttle state, without touching the real one."""
    return {"wall": None, "sim": None}


def test_should_log_diag_first_frame_always_logs_without_factor():
    log, factor = _should_log_diag(100.0, 50.0, {"wall": None, "sim": None})
    assert log is True
    assert factor is None


def test_should_log_diag_throttles_within_interval():
    state = {"wall": 100.0, "sim": 50.0}
    log, factor = _should_log_diag(100.0 + _DIAG_INTERVAL_S / 2, 50.5, state)
    assert log is False
    assert factor is None
    assert state["wall"] == 100.0  # untouched while throttled


def test_should_log_diag_second_frame_measures_the_factor():
    state = {"wall": 100.0, "sim": 50.0}
    log, factor = _should_log_diag(102.0, 51.0, state)
    assert log is True
    assert factor == pytest.approx(0.5)  # 1 simulated second per 2 wall seconds


def test_should_log_diag_clock_rewind_is_not_a_negative_factor():
    state = {"wall": 100.0, "sim": 70.0}
    log, factor = _should_log_diag(102.0, 60.0, state)
    assert log is True
    assert factor is None  # Reset rewound the clock; ratio undefined


def test_should_log_diag_stale_gap_resets_the_baseline():
    state = {"wall": 100.0, "sim": 50.0}
    log, factor = _should_log_diag(100.0 + _DIAG_STALE_S + 5, 300.0, state)
    assert log is True
    assert factor is None


def test_should_log_diag_logs_again_after_a_full_interval():
    state = _fresh_diag_state()
    first = _should_log_diag(100.0, 50.0, state)
    later = _should_log_diag(100.0 + _DIAG_INTERVAL_S, 50.4, state)
    assert first[0] is True and later[0] is True
    assert later[1] == pytest.approx(0.4)


# ── Frame id domain (run-19 defect 5b): name → identification re-keying ───────


def _replay_with_agv_event() -> tuple[Replay, list, ProcessExecution]:
    """A replay whose single event moves one AGV between two positions.

    The replay table's ``resource`` column carries the resource NAME
    ("Main Part AGV 5") — the domain frames were historically keyed in.
    The ``ProcessExecution`` is returned too, so tests can seed the
    shared replay singleton with the identical event.
    """
    start, end = (
        datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 1, 5, 8, 1, tzinfo=timezone.utc),
    )
    origin = StationaryResource(
        name="Station A",
        entity_type=EntityType(name="Station", identification=501),
        physical_body=PhysicalBody(position=(0.0, 0.0)),
        identification=501,
    )
    destination = StationaryResource(
        name="Station B",
        entity_type=EntityType(name="Station", identification=502),
        physical_body=PhysicalBody(position=(10.0, 0.0)),
        identification=502,
    )
    agv = ActiveMovingResource(
        name="Main Part AGV 5",
        entity_type=EntityType(name="AGV", identification=503),
        physical_body=PhysicalBody(position=(0.0, 0.0)),
        identification=12,
    )
    replay = Replay()
    pe = ProcessExecution(
        event_type=ProcessExecutionTypes.ACTUAL,
        process=None,
        executed_start_time=start,
        executed_end_time=end,
        origin=origin,
        destination=destination,
        resources_used=[(agv,)],
        etn_specification=False,
    )
    replay.initialize([pe], event_type=ProcessExecutionTypes.ACTUAL)
    return replay, [origin, destination, agv], pe


def _replay_using(resources_used: list) -> Replay:
    """A replay whose process executions use exactly *resources_used*.

    The executions are assigned directly (no ``initialize``) — the id
    domain map only reads ``_process_executions``.
    """
    start, end = (
        datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 1, 5, 8, 1, tzinfo=timezone.utc),
    )
    replay = Replay()
    replay._process_executions = [
        ProcessExecution(
            event_type=ProcessExecutionTypes.ACTUAL,
            process=None,
            executed_start_time=start,
            executed_end_time=end,
            resources_used=resources_used,
            etn_specification=False,
        )
    ]
    return replay


def test_moving_id_domain_maps_replay_moving_names_to_identifications():
    replay, _resources, _pe = _replay_with_agv_event()
    assert _moving_id_domain(replay) == {"Main Part AGV 5": "12"}


def test_moving_id_domain_without_usable_replay_returns_empty_map():
    assert _moving_id_domain(None) == {}
    assert _moving_id_domain(Replay()) == {}


def test_moving_id_domain_skips_stationary_resources():
    _replay, resources, _pe = _replay_with_agv_event()
    station, _destination, agv = resources
    replay = _replay_using([(agv,), (station,)])
    assert _moving_id_domain(replay) == {"Main Part AGV 5": "12"}


def test_rekey_moving_translates_names_into_the_id_domain():
    movers = [(5.0, 0.0, "Main Part AGV 5")]
    assert _rekey_moving(movers, {"Main Part AGV 5": "12"}) == [
        {"id": "12", "x": 5.0, "y": 0.0}
    ]


def test_rekey_moving_keeps_the_raw_name_without_a_mapping():
    assert _rekey_moving([(1.0, 2.0, "Ghost AGV")], {}) == [
        {"id": "Ghost AGV", "x": 1.0, "y": 2.0}
    ]


def test_frame_positions_returns_replay_name_domain():
    replay, _resources, _pe = _replay_with_agv_event()
    positions = _frame_positions(
        replay, datetime(2026, 1, 5, 8, 0, 30, tzinfo=timezone.utc)
    )
    assert [name for _, _, name in positions] == ["Main Part AGV 5"]
    ((x, y, _name),) = positions
    assert (x, y) == (5.0, 0.0)


# ── send_frame wiring (run-19 defect 5b): anim-store is the only Input ────────


def test_send_frame_depends_on_anim_store_only():
    """``send_frame`` must fire on ``fv-anim-store`` alone (run-19 defect 5b).

    The first fix routed ``fv-position-state`` in as an Input to observe
    ``state:init`` — but that store is written only for React
    ``position:change`` drags, so the id map stayed empty and the re-key
    was a silent no-op. Pin the dependency list itself: only the anim
    store may dispatch frames, and no drag may.
    """
    app = dash.Dash("test-fv-send-frame-deps")
    app.layout = html.Div("test")
    register_callbacks(app)

    deps = json.loads(app.server.test_client().get("/_dash-dependencies").data)
    mirror_writers = [
        d for d in deps if "fv-react-state-mirror" in json.dumps(d["output"])
    ]
    frame_dep = next(
        d for d in mirror_writers if d["inputs"][0]["id"] == "fv-anim-store"
    )
    assert frame_dep["inputs"] == [{"id": "fv-anim-store", "property": "data"}]
    assert frame_dep["state"] == [{"id": "fv-speed-store", "property": "data"}]
    assert all(
        "fv-position-state" not in json.dumps(d["inputs"]) for d in mirror_writers
    )


# ── send_frame dispatch (run-19 defect 5b): frames leave in the id domain ──────


def test_send_frame_dispatch_rekeys_names_into_identifications():
    """A real ``/_dash-update-component`` dispatch must id-re-key the frame.

    Seeding the SHARED replay singleton (``get_replay("")``) — the same
    instance ``send_frame``'s ``_load_replay()`` resolves — with the AGV
    event exercises the full server path: dispatch → anim-store payload →
    shared replay → name-domain movers → re-key → mirror response. If
    the re-key regresses to the raw name domain, ``id`` reads
    "Main Part AGV 5" instead of "12".
    """
    _replay, _resources, pe = _replay_with_agv_event()
    app = dash.Dash("test-fv-send-frame-dispatch")
    app.layout = html.Div("test")
    register_callbacks(app)
    client = app.server.test_client()

    deps = json.loads(client.get("/_dash-dependencies").data)
    dep = next(
        d
        for d in deps
        if "fv-react-state-mirror" in json.dumps(d["output"])
        and d["inputs"][0]["id"] == "fv-anim-store"
    )

    shared = get_replay("")
    shared.initialize([pe], event_type=ProcessExecutionTypes.ACTUAL)
    current = datetime(2026, 1, 5, 8, 0, 30, tzinfo=timezone.utc)
    try:
        body = {
            "output": dep["output"],
            "outputs": {"id": "fv-react-state-mirror", "property": "data"},
            "inputs": [
                {
                    "id": "fv-anim-store",
                    "property": "data",
                    "value": {
                        "elapsed_s": 30.0,
                        "progress": 0.5,
                        "current": current.isoformat(),
                    },
                }
            ],
            "state": [{"id": "fv-speed-store", "property": "data", "value": SIM_STEP}],
            "changedPropIds": ["fv-anim-store.data"],
        }
        resp = client.post("/_dash-update-component", json=body)

        assert resp.status_code == 200
        mirror = json.loads(resp.data)["response"]["fv-react-state-mirror"]["data"]
        assert mirror["type"] == "simulation:frame"
        (mover,) = mirror["payload"]["moving"]
        assert mover == {"id": "12", "x": 5.0, "y": 0.0}
    finally:
        drop_replay("")


def test_the_slider_value_is_the_log10_of_the_realtime_factor():
    assert speed_from_slider(0) == pytest.approx(_TICK_INTERVAL_S)
    assert speed_from_slider(3) == pytest.approx(1000 * _TICK_INTERVAL_S)


def test_a_missing_slider_value_keeps_the_default_speed():
    assert speed_from_slider(None) == SIM_STEP


# ── wall-clock playback (T-0315) ──────────────────────────────────────────────


def test_the_played_time_follows_the_wall_clock():
    speed = 50 * _TICK_INTERVAL_S  # real-time factor 50
    anim = advance_anim({"elapsed_s": 10.0, "wall": 100.0}, speed, 3600.0, 100.5)

    assert anim["elapsed_s"] == pytest.approx(35.0)
    assert anim["wall"] == 100.5


def test_a_dropped_tick_does_not_slow_the_playback():
    both = advance_anim(
        advance_anim({"elapsed_s": 0.0, "wall": 0.0}, 1.0, 3600.0, 0.1),
        1.0,
        3600.0,
        0.2,
    )
    one = advance_anim({"elapsed_s": 0.0, "wall": 0.0}, 1.0, 3600.0, 0.2)

    assert one["elapsed_s"] == pytest.approx(both["elapsed_s"])


def test_the_first_tick_after_start_plays_one_tick_interval():
    anim = advance_anim({"elapsed_s": 0.0, "wall": None}, 2.0, 3600.0, 500.0)

    assert anim["elapsed_s"] == pytest.approx(2.0)
    assert anim["wall"] == 500.0


def test_the_tick_pushes_the_frame_itself():
    app = dash.Dash("test-fv-tick-frame")
    app.layout = html.Div("test")
    register_callbacks(app)

    deps = json.loads(app.server.test_client().get("/_dash-dependencies").data)
    tick = next(d for d in deps if d["inputs"][0]["id"] == "fv-anim-interval")

    assert "fv-react-state-mirror.data" in tick["output"]


def test_the_initial_speed_shows_the_longest_drive_in_two_frames():
    replay, _resources, _pe = _replay_with_agv_event()

    # the only drive takes 60 s: two frames need the real-time factor 30
    assert initial_speed(replay) == pytest.approx(30 * _TICK_INTERVAL_S)


def test_without_drives_there_is_no_initial_speed():
    assert initial_speed(Replay()) is None


def test_one_frame_per_second():
    assert _TICK_INTERVAL_S == 1.0
