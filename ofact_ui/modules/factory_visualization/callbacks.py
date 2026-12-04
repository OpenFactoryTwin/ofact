# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""This file is the postMessage bridge callbacks of the factory_visualization plugin.

Registers the callbacks that translate between ``dcc.Store`` changes and
``postMessage`` calls across the iframe boundary (ADR 0003, T-0016):

- ``fv-react-state-mirror`` change → ``postMessage`` to the React iframe
  (Dash → React).
- a persistent ``window.message`` listener (installed once) writes incoming
  messages into ``fv-incoming-message`` and resizes the iframe on ``resize``
  (React → Dash).
- a Python server callback validates every incoming message with
  ``validate_fv_message`` and routes ``selection:change`` into
  ``fv-selection-state`` and ``position:change`` (T-0022 drag-to-reposition)
  into ``fv-position-state``; ``navigation:request`` has no target store in
  this task and is accepted but dropped.
- playback callbacks (T-0023): Start/Stop/Reset guard the tick interval,
  ``save_speed`` persists the ``fv-speed-slider`` value into
  ``fv-speed-store``, ``fl_tick`` advances the animation clock by the wall
  time since the last tick times that real-time factor and pushes the frame
  (T-0315), and ``send_frame`` (reset / open) re-keys the frame's
  moving resources from the replay NAME domain into the snapshot's
  identification domain so the React markers actually move (run-19
  defect 5b).

Usage example:
    from ofact_ui.modules.factory_visualization.callbacks import register_callbacks

    register_callbacks(app)
"""

import math
import time
from datetime import datetime, timedelta

import dash
from dash import Input, Output, State

from ofact.twin.state_model.entities import NonStationaryResource

from .static import register_static_routes

# default: real-time factor 0.5 (simulation seconds per tick at 1 s per tick)
SIM_STEP = 0.5

# the speed slider is logarithmic: its value is log10 of the real-time factor
SPEED_SLIDER_MIN = -1.0  # 0.1×
SPEED_SLIDER_MAX = 3.0  # 1000×

# Playback diagnostics (E-003 run-18): one server log line per wall-clock
# second while a simulation plays, naming what SHOULD move and measuring the
# real time-lapse factor. The throttle state is module-level, like the
# playback constants above.
# one frame per second is enough (user, 2026-12-04, T-0315)
_TICK_INTERVAL_S = 1.0
TICK_INTERVAL_MS = int(_TICK_INTERVAL_S * 1000)
# the longest drive shows this many frames at the initial speed
_FRAMES_PER_LONGEST_DRIVE = 2
_DIAG_INTERVAL_S = 1.0
_DIAG_STALE_S = 60 * 60


def speed_from_slider(value: object) -> float:
    """Return the simulation seconds per playback tick for a slider value.

    Args:
        value: log10 of the real-time factor, as set on ``fv-speed-slider``.

    Returns:
        The step width of one playback tick; ``SIM_STEP`` for a missing value.
    """
    if not isinstance(value, (int, float)):
        return SIM_STEP
    return _TICK_INTERVAL_S * 10 ** float(value)


def slider_from_speed(speed: float) -> float:
    """Return the slider value (log10 of the real-time factor) for a step width."""
    return round(math.log10(speed / _TICK_INTERVAL_S), 2)


_diag_state = {"wall": None, "sim": None}


def _should_log_diag(
    now: float, sim_s: float, state: dict
) -> tuple[bool, float | None]:
    """Throttling decision for the playback diagnostics (E-003 run-18).

    Returns ``(log, measured_factor)``: *log* is true on the first frame and
    at most once per ``_DIAG_INTERVAL_S`` wall-clock seconds afterwards;
    *measured_factor* is the simulated seconds elapsed per wall-clock second
    since the previous logged frame, or ``None`` when unknown (first frame,
    stale gap beyond ``_DIAG_STALE_S``, or a clock rewind such as Reset).

    Usage example:
        log, factor = _should_log_diag(time.monotonic(), sim.timestamp(), _diag_state)
    """
    wall_prev = state["wall"]
    if wall_prev is not None and (now - wall_prev) > _DIAG_STALE_S:
        wall_prev = None
        state["sim"] = None
    if wall_prev is not None and (now - wall_prev) < _DIAG_INTERVAL_S:
        return False, None
    factor = None
    if wall_prev is not None and state["sim"] is not None:
        sim_dt = sim_s - state["sim"]
        wall_dt = now - wall_prev
        if wall_dt > 0 and sim_dt >= 0:
            factor = sim_dt / wall_dt
    state["wall"] = now
    state["sim"] = sim_s
    return True, factor


_FV_MESSAGE_TYPES = frozenset(
    {
        "state:init",
        "state:update",
        "selection:change",
        "position:change",
        "navigation:request",
        "resize",
        "simulation:frame",
    }
)

# The JS handler runs in the browser; Dash cannot listen to window.message
# events directly, so a one-time clientside callback installs the listener.
_BRIDGE_INSTALL_JS = """
function(installed) {
    if (window.__fvMessageListenerInstalled) {
        return window.dash_clientside.no_update;
    }
    window.__fvMessageListenerInstalled = true;
    window.addEventListener('message', function(event) {
        var iframe = document.getElementById('fv-iframe');
        if (!iframe || !event.source || event.source !== iframe.contentWindow) return;
        var data = event.data;
        if (!data || typeof data !== 'object' || typeof data.type !== 'string') return;
        if (data.type === 'resize') {
            var height = data.payload && data.payload.height;
            if (typeof height === 'number' && height > 0) {
                iframe.style.height = height + 'px';
            }
            if (iframe !== window.__fvReadyFrame) {
                window.__fvReadyFrame = iframe;
                window.__fvReadySent = false;
            }
            if (!window.__fvReadySent && window.__fvLastStateInit) {
                window.__fvReadySent = true;
                iframe.contentWindow.postMessage(window.__fvLastStateInit, '*');
            }
            return;
        }
        window.dash_clientside.set_props('fv-incoming-message', {data: data});
    });
    return window.dash_clientside.no_update;
}
"""

# Dash → React: forward the mirror store contents as a postMessage payload.
# Only the last `state:init` is stashed (`__fvLastStateInit`) so it can be
# re-sent once a fresh React iframe has attached its message listener (first
# `resize` per iframe DOM element) — route hops in the combined app replace
# `page-content` and rebuild the iframe, and keying the ready flag per element
# covers exactly that. The stash sits before the iframe guard so a
# `state:init` fired while no iframe is mounted still seeds the later
# re-send. ContentWindow identity cannot be used as the flag key: with
# `FV_REACT_DEV=1` the dev server iframe is cross-origin and property access
# for comparison would throw a SecurityError. A stale `simulation:frame` is
# deliberately NOT stashed: it carries positions only, so a route-hopped
# iframe would render without the factory layout.
_DASH_TO_REACT_JS = """
function(data) {
    if (data && typeof data === 'object' && data.type === 'state:init') {
        window.__fvLastStateInit = data;
    }
    var iframe = document.getElementById('fv-iframe');
    if (!iframe || !iframe.contentWindow) return window.dash_clientside.no_update;
    if (!data || typeof data !== 'object') return window.dash_clientside.no_update;
    iframe.contentWindow.postMessage(data, '*');
    return window.dash_clientside.no_update;
}
"""


def validate_fv_message(payload: object) -> dict:
    """Validate an incoming React postMessage payload against the FvMessage contract.

    Mirrors ``react/src/types.ts``. Raises ``ValueError`` for unknown message
    types or malformed schemas.
    """
    if not isinstance(payload, dict):
        raise ValueError("message must be an object")
    msg_type = payload.get("type")
    inner = payload.get("payload")
    if msg_type not in _FV_MESSAGE_TYPES:
        raise ValueError(f"unknown message type: {msg_type!r}")
    if not isinstance(inner, dict):
        raise ValueError("'payload' must be an object")
    if msg_type == "state:init":
        if not isinstance(inner.get("stateModelRef"), str):
            raise ValueError("state:init requires string 'stateModelRef'")
    elif msg_type == "state:update":
        if not isinstance(inner.get("objectId"), str) or not isinstance(
            inner.get("changes"), list
        ):
            raise ValueError(
                "state:update requires string 'objectId' and list 'changes'"
            )
    elif msg_type == "selection:change":
        if inner.get("objectId") is not None and not isinstance(
            inner.get("objectId"), str
        ):
            raise ValueError("selection:change 'objectId' must be string or null")
    elif msg_type == "position:change":
        if (
            not isinstance(inner.get("objectId"), str)
            or not isinstance(inner.get("x"), (int, float))
            or not isinstance(inner.get("y"), (int, float))
        ):
            raise ValueError(
                "position:change requires string 'objectId' and numeric 'x'/'y'"
            )
    elif msg_type == "navigation:request":
        if not isinstance(inner.get("view"), str):
            raise ValueError("navigation:request requires string 'view'")
    elif msg_type == "resize":
        if not isinstance(inner.get("height"), (int, float)) or not isinstance(
            inner.get("width"), (int, float)
        ):
            raise ValueError("resize requires numeric 'height' and 'width'")
    elif msg_type == "simulation:frame":
        if not isinstance(inner.get("t"), str) or not isinstance(
            inner.get("moving"), list
        ):
            raise ValueError("simulation:frame requires string 't' and list 'moving'")
    return payload


def _load_replay() -> object | None:
    """Return the shared replay singleton (empty prefix) for FV playback.

    Wraps the canonical registry import (ADR 0016) behind the helper kept
    from the T-0020 port; callers still guard for ``None`` so the callback
    shapes stay unchanged.
    """
    from ofact_ui.modules.shared.replay_instance import get_replay

    return get_replay("")


def _reset_anim(replay: object | None) -> tuple[dict, str]:
    """Return the (anim-store frame, clock label) a Reset must write.

    With a usable replay the animation is staged at the replay start so
    ``send_frame`` immediately pushes the t0 frame into the React view and
    the clock label rewinds with it (run-13 defect 3). Otherwise both stay
    blank because ``send_frame`` skips frames without a ``current`` stamp.
    """
    start, end = replay.time_bounds if replay else (None, None)
    usable = (
        replay is not None
        and bool(getattr(replay, "_events", None))
        and start is not None
        and end is not None
        and (end - start).total_seconds() > 0
    )
    if not usable:
        return {"elapsed_s": 0.0, "progress": 0.0, "current": None}, ""
    return (
        {"elapsed_s": 0.0, "progress": 0.0, "current": start.isoformat()},
        start.strftime("%Y-%m-%d %H:%M:%S"),
    )


def _moving_id_domain(replay: object) -> dict[str, str]:
    """Map resource NAME → identification id for every moving resource in *replay*.

    Frames are keyed by the replay table's ``resource`` NAME column
    (T-0020), while ``bridge.extract_resources`` keys snapshot moving
    items by ``str(res.identification)`` — one lookup domain for both
    means frames must be re-keyed name → identification (run-19 defect
    5b fix). The map is derived from the same shared replay singleton
    the frames come from, so map and snapshot can never drift between
    scenarios: the flag mirrors the replay table's own ``moving`` column
    (``isinstance(resource, NonStationaryResource)``).
    """
    mapping: dict[str, str] = {}
    for pe in getattr(replay, "_process_executions", None) or []:
        for resource in pe.get_resources():
            if not isinstance(resource, NonStationaryResource):
                continue
            name = getattr(resource, "name", None)
            if isinstance(name, str) and name:
                mapping[name] = str(resource.identification)
    return mapping


def _rekey_moving(movers: list[tuple], mapping: dict[str, str]) -> list[dict]:
    """Re-key ``(x, y, resource_name)`` frame entries into the id domain.

    Names absent from *mapping* (degenerate replay rows without a usable
    resource) keep the raw name so the frame is never silently emptied.

    Usage example:
        _rekey_moving([(5.0, 0.0, "Main Part AGV 5")], {"Main Part AGV 5": "12"})
    """
    return [{"id": mapping.get(res, res), "x": x, "y": y} for (x, y, res) in movers]


def _frame_positions(replay: object, current: datetime) -> list[tuple]:
    """Interpolated positions of every active moving resource at *current*.

    Faithful port of ``physical_model.callbacks._get_replay_positions``
    (T-0020). Returns ``(x, y, resource_id)`` tuples for ``moving`` events
    only.
    """
    positions = []
    for event in replay.get_active_events_at(current):
        if not event.get("moving"):
            continue
        o_pos, d_pos = event.get("origin_position"), event.get("destination_position")
        start_t = event.get("start_time")
        end_t = event.get("end_time") or start_t
        if not (o_pos and d_pos and start_t):
            continue
        duration = (end_t - start_t).total_seconds() if end_t != start_t else 1.0
        frac = max(0.0, min(1.0, (current - start_t).total_seconds() / duration))
        positions.append(
            (
                o_pos[0] + frac * (d_pos[0] - o_pos[0]),
                o_pos[1] + frac * (d_pos[1] - o_pos[1]),
                event.get("resource", ""),
            )
        )
    return positions


def _diag_line(current: datetime, movers: list[tuple], speed, wall_fraction) -> str:
    """One readable playback-diagnostics line (E-003 run-18).

    Names what SHOULD move at *current* — resource names + interpolated
    positions in the replay table's NAME domain — and quantifies the clock:
    the configured factor is the slider value per tick interval, the
    measured factor is the simulated seconds that elapsed per wall-clock
    second between two diagnostics lines.

    Usage example:
        _diag_line(datetime(2026, 1, 5, 8, 0), [(2.0, 3.0, "AGV-1")], 0.05, 0.5)
    """
    names = [f"{name} → ({x:.1f}, {y:.1f})" for x, y, name in movers]
    mover_txt = ", ".join(names) if names else "nothing to move"
    cfg = speed / _TICK_INTERVAL_S if isinstance(speed, (int, float)) else None
    configured_txt = f"{cfg:.4g}×" if cfg is not None else "?"
    measured_txt = f"{wall_fraction:.1f}×" if wall_fraction is not None else "?"
    return (
        f"[fv] 🏃 playback {current.strftime('%H:%M:%S')} — {mover_txt} "
        f"| factor {configured_txt} configured, {measured_txt} measured"
    )


def initial_speed(replay: object) -> float | None:
    """Return the initial step width: the longest drive shows two frames (T-0315).

    Args:
        replay: The replay with its table (``moving``, positions, times).

    Returns:
        Simulation seconds per tick within the slider range, None without drives.

    Usage example:
        speed = initial_speed(get_replay(""))
    """
    table = getattr(replay, "_replay_table", None)
    if table is None or table.empty:
        return None
    longest = 0.0
    for row in table[table["moving"]].itertuples():
        origin, destination = row.origin_position, row.destination_position
        if not origin or not destination or tuple(origin) == tuple(destination):
            continue
        if row.start_time is None or row.end_time is None:
            continue
        longest = max(longest, (row.end_time - row.start_time).total_seconds())
    if longest <= 0:
        return None
    factor = longest / _FRAMES_PER_LONGEST_DRIVE
    factor = min(max(factor, 10**SPEED_SLIDER_MIN), 10**SPEED_SLIDER_MAX)
    return factor * _TICK_INTERVAL_S


def advance_anim(anim: object, speed: object, total_s: float, now: float) -> dict:
    """Return the animation state one tick later, driven by the wall clock (T-0315).

    Args:
        anim: The current ``fv-anim-store`` value (``elapsed_s``, ``wall``).
        speed: Simulation seconds per tick interval (``fv-speed-store``).
        total_s: Length of the replay in seconds; the playback wraps around.
        now: Wall-clock time in seconds (``time.time()``).

    Returns:
        ``elapsed_s``, ``progress`` and ``wall`` (the wall time of this tick).

    Usage example:
        advance_anim({"elapsed_s": 0.0, "wall": 100.0}, 5.0, 3600.0, 100.5)
    """
    state = anim if isinstance(anim, dict) else {}
    factor = (speed if isinstance(speed, (int, float)) else SIM_STEP) / _TICK_INTERVAL_S
    wall = state.get("wall")
    played = (now - wall) * factor if wall is not None else factor * _TICK_INTERVAL_S
    elapsed = (state.get("elapsed_s", 0.0) + max(played, 0.0)) % total_s
    return {"elapsed_s": elapsed, "progress": elapsed / total_s, "wall": now}


def _frame_message(replay: object, current: datetime, speed: object) -> dict:
    """The ``simulation:frame`` message at *current*, logs the diagnostics line."""
    movers = _frame_positions(replay, current)
    log, factor = _should_log_diag(time.monotonic(), current.timestamp(), _diag_state)
    if log:
        print(_diag_line(current, movers, speed, factor))
    moving = _rekey_moving(movers, _moving_id_domain(replay))
    return {
        "type": "simulation:frame",
        "payload": {"t": current.isoformat(), "moving": moving},
    }


_STATUS_JS = """
function(mirror) {
    if (!mirror || typeof mirror !== "object") {
        return window.dash_clientside.no_update;
    }
    if (mirror.type === "state:init") {
        const snapshot = (mirror.payload || {}).snapshot || {};
        const nStat = (snapshot.stationary || []).length;
        const nMove = (snapshot.moving || []).length;
        return "state model loaded \u2014 " + nStat + " stationary + " + nMove
            + " moving resources";
    }
    if (mirror.type === "simulation:frame") {
        return "playing simulation frames";
    }
    return "bridge message: " + mirror.type;
}
"""


def register_callbacks(app: dash.Dash) -> None:
    """Register the factory_visualization bridge callbacks on *app*."""
    register_static_routes(app)

    app.clientside_callback(
        _BRIDGE_INSTALL_JS,
        Output("fv-bridge-installed", "data"),
        Input("fv-bridge-installed", "data"),
    )

    app.clientside_callback(
        _DASH_TO_REACT_JS,
        Output("fv-bridge-sent", "data"),
        Input("fv-react-state-mirror", "data"),
    )

    @app.callback(
        Output("fv-react-state-mirror", "data"),
        Input("mg-store-state-model-resources", "data"),
    )
    def send_state_init(resources: object):
        """Forward extracted resources to the React view as a ``state:init`` message.

        Reads the data_driven_model_generation-owned ``mg-store-state-model-resources`` store
        (cross-module read, Option 1 — see progress.md). The callback only fires
        when that store changes, i.e. after a State Model is generated/refined;
        in standalone or Manually contexts the store never changes and this stays
        silent.
        """
        if not isinstance(resources, dict):
            return dash.no_update
        stationary = resources.get("stationary")
        moving = resources.get("moving")
        if not stationary and not moving:
            return dash.no_update
        snapshot = {"stationary": stationary or [], "moving": moving or []}
        return {
            "type": "state:init",
            "payload": {"stateModelRef": "", "snapshot": snapshot},
        }

    # clientside: no server round trip per played frame (T-0315)
    app.clientside_callback(
        _STATUS_JS,
        Output("fv-status", "children"),
        Input("fv-react-state-mirror", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("fv-selection-state", "data"),
        Output("fv-position-state", "data"),
        Input("fv-incoming-message", "data"),
    )
    def handle_incoming_message(payload: object):
        """Validate an incoming message and route it into module state."""
        if payload is None:
            return dash.no_update, dash.no_update
        try:
            message = validate_fv_message(payload)
        except ValueError:
            return dash.no_update, dash.no_update
        if message["type"] == "selection:change":
            return message["payload"], dash.no_update
        if message["type"] == "position:change":
            return dash.no_update, message["payload"]
        return dash.no_update, dash.no_update

    @app.callback(
        Output("fv-anim-interval", "disabled"),
        Output("fv-anim-store", "data"),
        Output("fv-sim-clock", "children", allow_duplicate=True),
        Output("fv-speed-slider", "value"),
        Input("fv-btn-play", "n_clicks"),
        Input("fv-btn-stop", "n_clicks"),
        Input("fv-btn-reset", "n_clicks"),
        State("fv-anim-store", "data"),
        State("fv-speed-store", "data"),
        prevent_initial_call=True,
    )
    def control_animation(
        _play: int, _stop: int, _reset: int, anim: object, speed: object = None
    ):
        """Start, stop or reset the playback from the control bar (T-0020).

        Reset rewinds the clock label to the replay start and marks the
        animation at that timestamp so ``send_frame`` pushes the t0 frame
        back into the React view (run-13 defect 3 — previously the clock
        and the moved resources stayed at their last playhead position).
        Without a usable replay reset only zeroes the animation state.
        """
        triggered = dash.ctx.triggered_id
        if triggered == "fv-btn-play":
            _diag_state.update({"wall": None, "sim": None})
            slider = dash.no_update
            first_start = not (isinstance(anim, dict) and anim.get("current"))
            if first_start and speed in (None, SIM_STEP):
                # speed untouched: derive it from the longest drive (T-0315)
                derived = initial_speed(_load_replay())
                if derived is not None:
                    slider = slider_from_speed(derived)
            if isinstance(anim, dict) and anim.get("wall") is not None:
                # a pause must not count as played time (T-0315)
                return False, {**anim, "wall": None}, dash.no_update, slider
            return False, dash.no_update, dash.no_update, slider
        if triggered == "fv-btn-stop":
            return True, dash.no_update, dash.no_update, dash.no_update
        if triggered == "fv-btn-reset":
            _diag_state.update({"wall": None, "sim": None})
            next_anim, clock = _reset_anim(_load_replay())
            return True, next_anim, clock, dash.no_update
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update

    @app.callback(
        Output("fv-speed-store", "data"),
        Input("fv-speed-slider", "value"),
        prevent_initial_call=True,
    )
    def save_speed(value: object):
        """Persist the step width of the speed slider value, else ``SIM_STEP``."""
        return speed_from_slider(value)

    @app.callback(
        Output("fv-anim-store", "data", allow_duplicate=True),
        Output("fv-sim-clock", "children"),
        Output("fv-react-state-mirror", "data", allow_duplicate=True),
        Input("fv-anim-interval", "n_intervals"),
        State("fv-anim-store", "data"),
        State("fv-speed-store", "data"),
        prevent_initial_call=True,
    )
    def fl_tick(_n_intervals: int, anim: object, speed: object):
        """Advance the animation clock, update the clock label, push the frame.

        The clock follows the wall clock (T-0315): the played time is the wall
        time since the last tick times the real-time factor of the speed slider
        (``fv-speed-store``, ``SIM_STEP`` if missing). Ticks the browser drops
        therefore no longer slow the playback down. The frame leaves with the
        tick (no extra round trip through ``send_frame``).
        """
        replay = _load_replay()
        if replay is None or not getattr(replay, "_events", None):
            raise dash.exceptions.PreventUpdate
        start, end = replay.time_bounds
        total_s = (end - start).total_seconds()
        if total_s <= 0:
            raise dash.exceptions.PreventUpdate
        next_anim = advance_anim(anim, speed, total_s, time.time())
        current = start + timedelta(seconds=next_anim["elapsed_s"])
        next_anim["current"] = current.isoformat()
        return (
            next_anim,
            current.strftime("%Y-%m-%d %H:%M:%S"),
            _frame_message(replay, current, speed),
        )

    @app.callback(
        Output("fv-react-state-mirror", "data", allow_duplicate=True),
        Input("fv-anim-store", "data"),
        State("fv-speed-store", "data"),
        prevent_initial_call=True,
    )
    def send_frame(anim: object, speed: object):
        """Push the current frame to the React view as ``simulation:frame``.

        Once per wall-clock second while playing, also emits the playback
        diagnostics line (E-003 run-18): what SHOULD move at the current
        simulation time and the measured real time-lapse factor between
        consecutive diagnostics — `nothing to move` names the exact
        data cause (no moving events at that time) and settles the
        slider question with numbers.

        Frames are re-keyed into the snapshot's identification domain via
        the shared replay (run-19 defect 5b fix): the replay's
        ``_process_executions`` yield exactly the moving resources the
        snapshot was built from, so the React markers resolve against
        the ids they were mounted with.
        """
        if not isinstance(anim, dict) or not anim.get("current"):
            return dash.no_update
        if anim.get("wall") is not None:
            return dash.no_update  # a tick: fl_tick has pushed this frame
        replay = _load_replay()
        if replay is None:
            return dash.no_update
        return _frame_message(replay, datetime.fromisoformat(anim["current"]), speed)
