"""
Backend for a time-based animation of process executions.

Workflow
--------
1. ``initialize(event_log)`` -> filter (ACTUAL), sort chronologically,
   precompute the flat replay table and the event stream.
2. Playback via ``get_next_event`` / ``peek_next_event`` / ``reset``.
3. Frame rendering via ``get_active_events_at`` / ``get_events_in_window``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional, TYPE_CHECKING

import pandas as pd

from ofact.twin.state_model.entities import StationaryResource, NonStationaryResource
from ofact.twin.state_model.basic_elements import ProcessExecutionTypes

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel
    from ofact.twin.state_model.processes import ProcessExecution


class Replay:
    def __init__(self):
        """Backend for a time-based animation of process executions.

        The ``Replay`` turns a raw event log (a list of :class:`ProcessExecution`
        objects coming e.g. from a simulation run or the shop floor) into a
        chronologically ordered, frame-renderable event stream that a frontend can
        play back like a video.

        Workflow
        --------
        1. ``initialize(event_log, value_added_processes)``
           Filters the log (by default to ``ProcessExecutionTypes.ACTUAL`` events
           that actually happened), sorts it chronologically by
           ``executed_start_time`` and precomputes:
             * ``_replay_table`` - a flat :class:`pandas.DataFrame` (one row per
               used resource, see :meth:`get_replay_table`),
             * ``_events`` - the same data as a list of dicts for fast cursor
               access,
             * ``_cursor`` - the current playback position.

        2. Playback
             * :meth:`get_next_event` - advance the cursor and return the next
               event (or ``None`` when finished) -> for Play / Step controls.
             * :meth:`peek_next_event` - look ahead without advancing.
             * :meth:`reset` - rewind to the beginning.

        3. Frame rendering
             * :meth:`get_active_events_at` - all events running at a given
               timestamp ``t`` (which resources are busy / moving right now).
             * :meth:`get_events_in_window` - all events overlapping a time window
               ``[start, end]`` (useful for buffered rendering).
             * :attr:`time_bounds` - ``(first_start, last_end)`` of the whole
               replay, e.g. to build a timeline slider.

        Replay table columns
        ---------------------
        Produced by :meth:`get_replay_table`; one row per resource used in a
        process execution:

        ======================  ===================================================
        Column                  Meaning
        ======================  ===================================================
        ``process_execution_id``  Identification of the source ProcessExecution.
        ``process``               Name of the executed process.
        ``event_type``            ``PLAN`` or ``ACTUAL`` (from ProcessExecutionTypes).
        ``start_time``            ``executed_start_time`` of the process execution.
        ``end_time``              ``executed_end_time`` of the process execution.
        ``resource``              Name of the used resource.
        ``stationary``            ``True`` if the resource is a StationaryResource
                                  (Storage, WorkStation, Warehouse, ConveyorBelt).
        ``moving``                ``True`` if the resource is a
                                  NonStationaryResource (Active/PassiveMoving).
        ``origin``                Name of the transition origin resource.
        ``destination``           Name of the transition destination resource.
        ``origin_position``       ``(x, y)`` position of the origin.
        ``destination_position``  ``(x, y)`` position of the destination.
        ``resource_position``     Current ``(x, y)`` position of the resource.
        ======================  ===================================================

        Animation semantics
        --------------------
        * ``stationary`` resources stay at ``resource_position``; render them once
          and only highlight activity during ``[start_time, end_time]``.
        * ``moving`` resources (NonStationaryResource) are animated along
          ``origin_position -> destination_position`` over their active interval.
          For exact intermediate positions use ``resource.get_positions(start, end)``
          instead of linear interpolation.

        Attributes
        ----------
        _process_executions : list[ProcessExecution]
            Filtered and chronologically sorted process executions.

        _replay_table : pandas.DataFrame | None
            Cached flat table (see above), or ``None`` before initialization.
        _events : list[dict]
            Row-dict representation of ``_replay_table`` for O(1) cursor access.
        _cursor : int
            Index of the next event returned by :meth:`get_next_event`.

        Notes
        -----
        The table build iterates over Python objects (attribute access on
        ProcessExecution / Resource); this is the runtime bottleneck, not the
        DataFrame construction. True numpy vectorization is not applicable here.
        """
        self._process_executions: list[ProcessExecution] = []
        self._replay_table: Optional[pd.DataFrame] = None
        self._events: list[dict] = []
        self._cursor: int = 0

    # ------------------------------------------------------------------ #
    # setup
    # ------------------------------------------------------------------ #
    def initialize(
        self,
        event_log: list[ProcessExecution],
        event_type: ProcessExecutionTypes = ProcessExecutionTypes.PLAN,
    ) -> None:
        """Prepare the replay: filter, sort and precompute the event stream."""
        # keep only the requested event type (PLAN = what is planned)
        self._process_executions = [
            pe
            for pe in event_log
            if pe.event_type == event_type and pe.executed_start_time is not None
        ]
        # chronological order (start time, then end time as tie breaker)
        self._process_executions.sort(
            key=lambda pe: (
                pe.executed_start_time,
                pe.executed_end_time or pe.executed_start_time,
            )
        )

        self._replay_table = self.get_replay_table(self._process_executions)
        self._events = self._replay_table.to_dict("records")
        self._cursor = 0

    # ------------------------------------------------------------------ #
    # table
    # ------------------------------------------------------------------ #
    def get_replay_table(
        self, process_executions: list[ProcessExecution]
    ) -> pd.DataFrame:
        """Build a replay table (one row per used resource) - performance oriented."""
        # column buffers
        pe_ids, process_names = [], []
        event_types, start_times, end_times = [], [], []
        resource_names, stationaries, moving = [], [], []
        origins, destinations = [], []
        origin_pos, destination_pos, resource_pos = [], [], []

        # local bindings (avoid repeated global/attr lookups in the loop)
        stationary_cls = StationaryResource
        moving_cls = NonStationaryResource

        for pe in process_executions:
            et = pe.event_type
            et = et.name if et is not None else None
            pe_id = pe.identification
            process_name = pe.get_process_name()
            start = pe.executed_start_time
            end = pe.executed_end_time
            origin = pe.origin
            destination = pe.destination
            origin_name = origin.name if origin is not None else None
            destination_name = destination.name if destination is not None else None
            o_pos = origin.get_position() if origin is not None else None
            d_pos = destination.get_position() if destination is not None else None

            for resource in pe.get_resources():
                pe_ids.append(pe_id)
                process_names.append(process_name)
                event_types.append(et)
                start_times.append(start)
                end_times.append(end)
                resource_names.append(resource.name)
                stationaries.append(isinstance(resource, stationary_cls))
                moving.append(isinstance(resource, moving_cls))
                origins.append(origin_name)
                destinations.append(destination_name)
                origin_pos.append(o_pos)
                destination_pos.append(d_pos)
                resource_pos.append(resource.get_position())

        return pd.DataFrame(
            {
                "process_execution_id": pe_ids,
                "process": process_names,
                "event_type": event_types,
                "start_time": start_times,
                "end_time": end_times,
                "resource": resource_names,
                "stationary": stationaries,
                "moving": moving,
                "origin": origins,
                "destination": destinations,
                "origin_position": origin_pos,
                "destination_position": destination_pos,
                "resource_position": resource_pos,
            }
        )

    # ------------------------------------------------------------------ #
    # animation stepping
    # ------------------------------------------------------------------ #
    def get_next_event(self) -> Optional[dict]:
        """Return the next event (as dict) or None when the replay is finished."""
        if self._cursor >= len(self._events):
            return None
        event = self._events[self._cursor]
        self._cursor += 1
        return event

    def peek_next_event(self) -> Optional[dict]:
        """Look at the next event without advancing the cursor."""
        if self._cursor >= len(self._events):
            return None
        return self._events[self._cursor]

    def reset(self) -> None:
        """Rewind the replay to the beginning."""
        self._cursor = 0

    # ------------------------------------------------------------------ #
    # snapshot / seeking
    # ------------------------------------------------------------------ #
    def get_events_in_window(self, start: datetime, end: datetime) -> list[dict]:
        """Return all events active within [start, end] (for frame-based rendering)."""
        return [
            e
            for e in self._events
            if e["start_time"] <= end and (e["end_time"] or e["start_time"]) >= start
        ]

    def get_active_events_at(self, at: datetime) -> list[dict]:
        """Return all events running at a given point in time."""
        return [
            e
            for e in self._events
            if e["start_time"] <= at <= (e["end_time"] or e["start_time"])
        ]

    @property
    def time_bounds(self) -> tuple[Optional[datetime], Optional[datetime]]:
        """Return (first_start, last_end) of the whole replay."""
        if not self._process_executions:
            return None, None
        first = self._process_executions[0].executed_start_time
        last = max(
            pe.executed_end_time or pe.executed_start_time
            for pe in self._process_executions
        )
        return first, last


if __name__ == "__main__":
    replay = Replay()

    state_model: StateModel
    process_executions = state_model.get_process_executions_list()
    replay.initialize(process_executions, event_type=ProcessExecutionTypes.ACTUAL)

    while True:
        event = replay.get_next_event()
        if event is None:
            break
        # render(event)

    replay.reset()
