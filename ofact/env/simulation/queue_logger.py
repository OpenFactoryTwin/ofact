"""
queue_logger.py
---------------
Geloggte Wrapper für PlannedEventsQueue, EntitiesEventsQueue und ConveyorBeltsQueue.
Jede Zustandsänderung (store, pop, update, replace, remove) wird über den
'queue_tracker'-Logger protokolliert.

Schnellstart:
    from ofact.env.simulation.queue_logger import setup_queue_logging
    setup_queue_logging()   # → Konsole + queue_changes.log
"""

from __future__ import annotations

import logging
from typing import Optional

from ofact.env.planned_event_queue import PlannedEventsQueue, EventsQueue
from ofact.env.simulation.entity_queue import EntitiesEventsQueue, ConveyorBeltsQueue

# ──────────────────────────────────────────────────────────────────────────────

# Logger-Setup

# ──────────────────────────────────────────────────────────────────────────────

_log = logging.getLogger("queue_tracker")


def setup_queue_logging(
    level: int = logging.DEBUG,
    log_file: Optional[str] = "queue_changes.log",
    console: bool = True,
) -> None:
    """
    Konfiguriert den 'queue_tracker'-Logger einmalig.

    Parameters
    ----------
    level    : Log-Level (default: DEBUG)
    log_file : Pfad zur Log-Datei; None → kein Datei-Logging
    console  : True → Ausgabe zusätzlich auf stdout
    """
    _log.setLevel(level)
    _log.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if console:
        _attach(_log, logging.StreamHandler(), level, fmt)
    if log_file:
        _attach(
            _log,
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            level,
            fmt,
        )


def _attach(
    logger: logging.Logger,
    handler: logging.Handler,
    level: int,
    formatter: logging.Formatter,
) -> None:
    """Handler nur einmalig hinzufügen (verhindert doppelte Einträge)."""
    if any(type(h) is type(handler) for h in logger.handlers):
        return
    handler.setLevel(level)
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# ──────────────────────────────────────────────────────────────────────────────

# Format-Helfer

# ──────────────────────────────────────────────────────────────────────────────


def _fmt(event) -> str:
    """Kurzdarstellung eines Events (ProcessExecution oder Order)."""
    if event is None:
        return "None"
    try:
        from ofact.twin.state_model.processes import ProcessExecution
        from ofact.twin.state_model.sales import Order

        if isinstance(event, ProcessExecution):
            try:
                name = event.get_process_name()
            except Exception:
                try:
                    name = event.get_name()
                except Exception:
                    name = "?"
            try:
                etype = event.event_type.name
            except Exception:
                etype = str(getattr(event, "event_type", "?"))
            try:
                order_id = event.order.identification
            except Exception:
                order_id = "?"
            return (
                f"PE(id={event.identification}"
                f"|{name}"
                f"|order={order_id}"
                f"|start={event.executed_start_time}"
                f"|end={event.executed_end_time}"
                f"|{etype})"
            )
        if isinstance(event, Order):
            return (
                f"Order(id={event.identification}|release={event.release_date_planned})"
            )
    except Exception as exc:
        return f"<fmt-err:{exc}>"
    return repr(event)


def _snap_pq(q: EventsQueue) -> str:
    """Kompakter Snapshot des PlannedEventsQueue-Zustands."""
    n = len(q._events_to_simulate)
    if n == 0:
        return "EMPTY"
    return f"len={n} [{q._event_time_stamps[0]} … {q._event_time_stamps[-1]}]"


def _snap_eq(q: EntitiesEventsQueue) -> str:
    """Kompakter Snapshot des EntitiesEventsQueue-Zustands (mit updated-Timestamps)."""
    n = len(q._events_to_simulate)
    if n == 0:
        return "EMPTY"
    parts = []
    for e in q._events_to_simulate:
        ts = q._event_time_stamps_updated.get(e, "?")
        try:
            name = e.get_process_name()
        except Exception:
            try:
                name = e.get_name()
            except Exception:
                name = repr(e)
        parts.append(f"{name}@{ts}")
    # bei vielen Events nur Anfang + Ende zeigen
    summary = " | ".join(parts) if len(parts) <= 4 else f"{parts[0]} … {parts[-1]}"
    return f"len={n} [{summary}]"


def dump_full_queue(q, label: str = "") -> None:
    """
    Gibt den **kompletten** Queue-Inhalt per DEBUG aus.
    Nützlich direkt vor/nach einem Fehler.

    Beispiel:
        from ofact.env.simulation.queue_logger import dump_full_queue
        dump_full_queue(self._planned_events_queue, "Nach store_process_execution")
    """
    sep = "=" * 60
    _log.debug("%s  FULL DUMP: %s  %s", sep, label, sep)
    for i, (ts, event) in enumerate(zip(q._event_time_stamps, q._events_to_simulate)):
        updated = ""
        if hasattr(q, "_event_time_stamps_updated"):
            updated = f"  updated_ts={q._event_time_stamps_updated.get(event, '?')}"
        _log.debug("  [%2d] plan_ts=%-35s  %s%s", i, str(ts), _fmt(event), updated)
    _log.debug(sep)


# ──────────────────────────────────────────────────────────────────────────────

# LoggedPlannedEventsQueue

# ──────────────────────────────────────────────────────────────────────────────


class LoggedPlannedEventsQueue(PlannedEventsQueue):
    """PlannedEventsQueue mit vollständigem Change-Logging."""

    def __init__(self, name: str = "PlannedEventsQueue"):
        super().__init__()
        self._qname = name

    # ── interner Log-Helper ───────────────────────────────────────────────────

    def _op(self, op: str, detail: str) -> None:
        _log.debug(
            "[%-26s] %-22s | %s | STATE: %s",
            self._qname,
            op,
            detail,
            _snap_pq(self),
        )

    # ── überschriebene Methoden ───────────────────────────────────────────────

    def store_order(self, order) -> None:
        before = _snap_pq(self)
        super().store_order(order)
        self._op("STORE_ORDER", f"{_fmt(order)} | was: {before}")

    def store_process_execution(
        self,
        process_execution,
        time_stamp=None,
        type_: str = "PLAN",
        deviation_tolerance_time_delta=None,
        notification_time_delta=None,
    ) -> None:
        before = _snap_pq(self)
        super().store_process_execution(
            process_execution=process_execution,
            time_stamp=time_stamp,
            type_=type_,
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
            notification_time_delta=notification_time_delta,
        )
        self._op(
            f"STORE_PE [{type_}]",
            f"{_fmt(process_execution)} ts={time_stamp} | was: {before}",
        )

    def pop_next_event(self, time_stamp=None):
        before = _snap_pq(self)
        result = super().pop_next_event(time_stamp)
        self._op("POP", f"{_fmt(result[0])} | was: {before}")
        return result

    def remove_event(self, event) -> None:
        before = _snap_pq(self)
        super().remove_event(event)
        self._op("REMOVE", f"{_fmt(event)} | was: {before}")


# ──────────────────────────────────────────────────────────────────────────────

# LoggedEntitiesEventsQueue

# ──────────────────────────────────────────────────────────────────────────────


class LoggedEntitiesEventsQueue(EntitiesEventsQueue):
    """EntitiesEventsQueue mit vollständigem Change-Logging."""

    def __init__(self, entity):
        super().__init__(entity=entity)
        self._qname = f"EEQ({getattr(entity, 'name', id(entity))})"

    def _op(self, op: str, detail: str) -> None:
        _log.debug(
            "[%-26s] %-22s | %s | STATE: %s",
            self._qname,
            op,
            detail,
            _snap_eq(self),
        )

    def store_process_execution(
        self,
        process_execution,
        time_stamp=None,
        type_: str = "PLAN",
        deviation_tolerance_time_delta=None,
    ) -> None:
        before = _snap_eq(self)
        super().store_process_execution(
            process_execution=process_execution,
            time_stamp=time_stamp,
            type_=type_,
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
        )
        self._op(
            f"STORE_PE [{type_}]",
            f"{_fmt(process_execution)} ts={time_stamp} | was: {before}",
        )

    def update_event(self, event, time_stamp) -> None:
        old_ts = self._event_time_stamps_updated.get(event, "?")
        super().update_event(event, time_stamp)
        self._op("UPDATE", f"{_fmt(event)} {old_ts} → {time_stamp}")

    def remove_event(self, event) -> None:
        before = _snap_eq(self)
        super().remove_event(event=event)
        self._op("REMOVE", f"{_fmt(event)} | was: {before}")


# ──────────────────────────────────────────────────────────────────────────────

# LoggedConveyorBeltsQueue

# ──────────────────────────────────────────────────────────────────────────────


class LoggedConveyorBeltsQueue(ConveyorBeltsQueue):
    """ConveyorBeltsQueue mit vollständigem Change-Logging."""

    def __init__(self, entity):
        super().__init__(entity=entity)
        self._qname = f"CBQ({getattr(entity, 'name', id(entity))})"

    def _op(self, op: str, detail: str) -> None:
        _log.debug(
            "[%-26s] %-22s | %s | STATE: %s",
            self._qname,
            op,
            detail,
            _snap_eq(self),
        )

    def store_process_execution(
        self,
        process_execution,
        time_stamp=None,
        type_: str = "PLAN",
        deviation_tolerance_time_delta=None,
    ) -> None:
        before = _snap_eq(self)
        super().store_process_execution(
            process_execution=process_execution,
            time_stamp=time_stamp,
            type_=type_,
            deviation_tolerance_time_delta=deviation_tolerance_time_delta,
        )
        self._op(
            f"STORE_PE [{type_}]",
            f"{_fmt(process_execution)} ts={time_stamp} | was: {before}",
        )

    def update_event(self, event, time_stamp) -> None:
        old_ts = self._event_time_stamps_updated.get(event, "?")
        super().update_event(event, time_stamp)
        self._op("UPDATE", f"{_fmt(event)} {old_ts} → {time_stamp}")

    def replace_event(self, old_event, new_event, new_updated_time) -> None:
        before = _snap_eq(self)
        super().replace_event(
            old_event=old_event,
            new_event=new_event,
            new_updated_time=new_updated_time,
        )
        self._op(
            "REPLACE",
            f"{_fmt(old_event)} → {_fmt(new_event)} ts={new_updated_time} | was: {before}",
        )

    def remove_event(self, event) -> None:
        before = _snap_eq(self)
        super().remove_event(event=event)
        self._op("REMOVE", f"{_fmt(event)} | was: {before}")
