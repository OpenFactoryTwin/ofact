"""
agent_context/resource.py

Resource-Agent context: scheduling, availability and scheduled process execution lifecycle of a managed resource.

Part of the agent_context package (see also: order.py, shared.py, order_pool.py).
``OrderPoolContext`` lives in ``order_pool.py``.

Changes v2 (behaviours.md §4):
- provisional reservation: a scheduled process execution is RESERVED at offer time (blocks the schedule until
  ``valid_until``), COMMITTED on award (state PENDING) or CANCELLED / expired otherwise
- ``requester_id`` on the scheduled process execution: the negotiation record is dropped after accept, the
  execution result still needs an address

Classes:
- ResourceStatus: Operational status of a managed resource
- ScheduledProcessExecutionState: Lifecycle state of a scheduled process execution
- TimeWindow: Contiguous time slot (tick-based, inclusive bounds)
- ScheduledProcessExecution: A scheduled process execution with planned/actual times and outcome
- LocalSchedule: Service class managing schedule queries and mutations of a Resource-Agent

Usage:
Instantiate one LocalSchedule per Resource-Agent and attach it to the agent for centralized access by all behaviours.

@last update: 23.10.2026
"""
# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from dataclasses import dataclass
from enum import Enum
from typing import Optional
from uuid import uuid4, UUID

# Imports Part 2: PIP Imports
from pydantic import BaseModel, Field

# Imports Part 3: Project Imports
from ofact.twin.utils import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger
# ----------------------------
# LocalSchedule classes
# ----------------------------


class ResourceStatus(Enum):
    """Status of a managed resource."""

    AVAILABLE = "available"  # Healthy, can accept scheduled process executions
    MAINTENANCE = "maintenance"  # Scheduled downtime, unavailable
    MALFUNCTION = "malfunction"  # Unexpected issue, unavailable
    # ACTIVE = "active"                    # Currently working
    # WAITING = "waiting"                  # Healthy but idle (no scheduled process executions, no issues)


class ScheduledProcessExecutionState(Enum):
    """Lifecycle state of a scheduled process execution."""

    RESERVED = (
        "reserved"  # Provisional (offer sent), blocks the schedule until valid_until
    )
    PENDING = "pending"  # Committed (awarded) but not yet due

    EXECUTING = (
        "executing"  # Currently running; actual_start is set, but not actual_end tick
    )
    DONE = "done"  # Execution complete; actual_end set. Note: no information on success here
    CANCELLED = (
        "cancelled"  # Reservation rejected or expired; does not block the schedule
    )


BLOCKING_STATES = (
    ScheduledProcessExecutionState.RESERVED,
    ScheduledProcessExecutionState.PENDING,
    ScheduledProcessExecutionState.EXECUTING,
)


class BranchState(str, Enum):
    """Planning branch of a request that needs entities supplied (Block 3)."""

    AWAITING_SUPPLY = "awaiting_supply"  # entity requests open, the request is parked
    COVERED = "covered"  # every entity request accepted: resume with Block 4
    NOT_COVERED = "not_covered"  # an entity request found no supplier: refuse


@dataclass
class SupplyBranch:
    """A parked request and the entity requests that serve it."""

    needs: tuple
    state: BranchState = BranchState.AWAITING_SUPPLY
    supply_tick: Optional[int] = None  # latest promised delivery once covered
    carrier_id: Optional[int] = None  # carrier the main part arrives on (ADR 0022)


class TimeWindow(BaseModel):
    """
    Half-open tick interval ``[start, end)`` (ADR 0024).

    ``start`` is the first occupied tick, ``end`` the process end (the first free
    tick); ``start == end`` is a zero-duration interval. Example: a 3-tick
    process starting at tick 10 is ``[10, 13)``.
    """

    start: int = Field(..., description="First occupied tick")
    end: int = Field(..., description="Process end (first free tick, exclusive)")

    @property
    def duration(self) -> int:
        """Duration in ticks."""
        return self.end - self.start

    def model_post_init(self, __context) -> None:
        """Validate that start <= end."""
        if self.start > self.end:
            raise ValueError(
                f"Invalid TimeWindow: start ({self.start}) must be <= end ({self.end})"
            )


class ScheduledProcessExecution(BaseModel):
    """Represents a scheduled process execution on this resource."""

    id: UUID = Field(
        ..., description="Unique identifier for this scheduled process execution"
    )
    cfp_id: str = Field(
        ...,
        description="Reference to the CFP (Call for Proposal) that led to this scheduled process execution",
    )
    plan_start: int = Field(..., description="Planned start tick")
    plan_end: int = Field(
        ..., description="Planned process end (first free tick, exclusive; ADR 0024)"
    )
    state: ScheduledProcessExecutionState = Field(
        default=ScheduledProcessExecutionState.PENDING,
        description="Current lifecycle state of the scheduled process execution",
    )
    actual_start: Optional[int] = Field(
        default=None, description="Actual start tick; None if not started"
    )
    actual_end: Optional[int] = Field(
        default=None, description="Actual end tick; None if not done"
    )
    successful: Optional[bool] = Field(
        default=None,
        description="Execution outcome: True=success, False=failure, None=pending/executing",
    )
    requester_id: Optional[str] = Field(
        default=None, description="JID of the agent to report the execution result to"
    )
    valid_until: Optional[int] = Field(
        default=None,
        description="RESERVED only: tick until which the reservation is held",
    )
    actual_process_execution_ids: list[int] = Field(
        default_factory=list,
        description="StateModel ids of the actual executions of its steps (ADR 0030)",
    )

    @property
    def duration_planned(self) -> int:
        """Return planned duration in ticks (half-open, ADR 0024)."""
        return self.plan_end - self.plan_start

    @property
    def duration_actual(self) -> Optional[int]:
        """Return actual duration in ticks, or None if execution not complete."""
        if self.actual_start is None or self.actual_end is None:
            return None
        return self.actual_end - self.actual_start

    def is_overdue(self, current_tick: int) -> bool:
        """Check if planned end time has passed and scheduled process execution is not done."""
        return current_tick >= self.plan_end and self.state in BLOCKING_STATES

    def model_post_init(self, __context) -> None:
        """Validate scheduled process execution constraints."""
        if self.plan_start > self.plan_end:
            raise ValueError(
                f"Invalid ScheduledProcessExecution {self.id}: plan_start ({self.plan_start}) "
                f"must be <= plan_end ({self.plan_end})"
            )


class LocalSchedule:
    """
    Manages the execution schedule and resource availability for a Resource Agent.

    Single point of entry for all schedule-related queries and mutations.
    Maintains a portfolio of scheduled process executions.

    :param connected_agent_id: Unique identifier of the RA (for logging/tracing)
    """

    def __init__(self, connected_agent_id: str) -> None:
        """
        Initialize LocalSchedule.

        :param connected_agent_id: Identifier of the managing Resource Agent
        """
        self.connected_agent_id: str = connected_agent_id
        self._scheduled_pes: dict[UUID, ScheduledProcessExecution] = {}
        self._status: ResourceStatus = ResourceStatus.AVAILABLE

    # ========== Status Management ==========

    @property
    def resource_status(self) -> ResourceStatus:
        """Get the current operational status."""
        return self._status

    @resource_status.setter
    def resource_status(self, status: ResourceStatus) -> None:
        """Set the operational status of this resource."""
        self._status = status

    # ========== Schedule Queries ==========

    def get_possible_time_windows(
        self,
        earliest_start: int,
        latest_end: int,
        duration: int,
        urgency: float = 0.5,
        flexibility: float = 0.8,
    ) -> list[TimeWindow]:
        """
        Find available time slots in the schedule.

        Searches for gaps in the current scheduled process execution schedule large enough to fit a scheduled process execution of the given duration.

        Algorithm:
        1. Collect all booked scheduled process execution intervals (plan_start to plan_end)
        2. Find gaps between scheduled process executions that fit duration requirement
        3. Filter gaps: earliest_start <= start AND end <= latest_end
        4. Score using urgency/flexibility (not implemented in MVP, returns in order)
        5. Return sorted list (best windows first)

        :param earliest_start: Earliest start tick
        :param latest_end: Latest process end (exclusive bound of the window, ADR 0024)
        :param duration: Required duration in ticks
        :param urgency: [0.0..1.0] preference weight for early slots (future use) [0 = early, 1 = flex]
        :param flexibility : [0.0..1.0] tolerance for time-wise planning uncertainty (future use) [0 = strict, 1 = flex]
        :return: List of TimeWindow objects or empty list if window not possible # MAYBE sorted by preference (future)
        :raises ValueError: if parameters invalid or no window possible
        """
        # Validate input parameters
        if earliest_start > latest_end:
            raise ValueError(
                f"Invalid range: earliest_start ({earliest_start}) > latest_end ({latest_end})"
            )

        if duration < 0:
            raise ValueError(f"Duration must be >= 0, got {duration}")

        if self.resource_status != ResourceStatus.AVAILABLE:
            raise ValueError(
                f"Cannot find time windows: resource status is {self.resource_status.value}"
            )

        # blocking bookings (RESERVED, PENDING, EXECUTING) sorted by start
        blocking_pes = sorted(
            (
                scheduled_pe
                for scheduled_pe in self._scheduled_pes.values()
                if scheduled_pe.state in BLOCKING_STATES
            ),
            key=lambda scheduled_pe: scheduled_pe.plan_start,
        )

        # half-open gaps [available, next start) clamped to latest_end (ADR 0024)
        possible_windows = []
        available = earliest_start
        for scheduled_pe in blocking_pes:
            gap_end = min(scheduled_pe.plan_start, latest_end)
            if gap_end - available >= duration:
                possible_windows.append(
                    TimeWindow(start=available, end=available + duration)
                )
            available = max(available, scheduled_pe.plan_end)
        if latest_end - available >= duration:
            possible_windows.append(
                TimeWindow(start=available, end=available + duration)
            )

        return possible_windows

    def get_due_process_executions(
        self, current_tick: int
    ) -> list[ScheduledProcessExecution]:
        """
        Get all scheduled process executions that are currently due for execution.

        A scheduled process execution is due if: state == PENDING and plan_start <= current_tick.

        :param current_tick: Current simulation tick
        :return: List of due ScheduledProcessExecution objects
        """
        return [
            scheduled_pe
            for scheduled_pe in self._scheduled_pes.values()
            if scheduled_pe.state == ScheduledProcessExecutionState.PENDING
            and scheduled_pe.plan_start <= current_tick
        ]

    def get_process_executions_by_state(
        self, state: ScheduledProcessExecutionState
    ) -> list[ScheduledProcessExecution]:
        """
        Get all scheduled process executions in a specific state.

        :param state: Target ScheduledProcessExecutionState
        :return: List of ScheduledProcessExecution objects with matching state
        """
        return [
            scheduled_pe
            for scheduled_pe in self._scheduled_pes.values()
            if scheduled_pe.state == state
        ]

    def get_process_execution(
        self, scheduled_pe_id: UUID
    ) -> Optional[ScheduledProcessExecution]:
        """
        Retrieve a specific scheduled process execution by ID.

        :param scheduled_pe_id: UUID of the scheduled process execution
        :return: ScheduledProcessExecution object, or None if not found
        """
        return self._scheduled_pes.get(scheduled_pe_id)

    # ========== Schedule Mutations ==========

    def book_time_window(
        self,
        cfp_id: str,
        time_window: TimeWindow,
        requester_id: Optional[str] = None,
        state: ScheduledProcessExecutionState = ScheduledProcessExecutionState.PENDING,
        valid_until: Optional[int] = None,
    ) -> ScheduledProcessExecution:
        """
        Reserve a time window and create a scheduled process execution.

        Validates that:
        1. Resource status is AVAILABLE
        2. Time window does not conflict with existing scheduled process executions
        3. Window is valid (start <= end)

        On success, creates a new ScheduledProcessExecution in PENDING state and stores it internally.

        :param cfp_id: Identifier of the Call for Proposal that triggered this booking
        :param time_window: TimeWindow to reserve
        :param requester_id: JID to report the execution result to
        :param state: PENDING (committed, default) or RESERVED (provisional, see reserve_time_window)
        :param valid_until: RESERVED only: tick until which the reservation is held
        :return: Newly created ScheduledProcessExecution object
        :raises ValueError: if resource status not AVAILABLE
        :raises ValueError: if time_window conflicts with existing scheduled process execution
        :raises ValueError: if time_window invalid (start > end)
        """
        # Check resource status
        if self.resource_status != ResourceStatus.AVAILABLE:
            raise ValueError(
                f"Cannot book scheduled process execution: resource status is {self.resource_status.value}, "
                f"expected {ResourceStatus.AVAILABLE.value}"
            )

        # Check for time window conflicts
        conflicts = self._get_conflicting_process_executions(time_window)
        if conflicts:
            conflict_ids = [str(scheduled_pe.id) for scheduled_pe in conflicts]
            raise ValueError(
                f"Cannot book time window [{time_window.start}, {time_window.end}]: "
                f"conflicts with {len(conflicts)} existing scheduled process execution(s): {', '.join(conflict_ids)}"
            )

        # Create and store the scheduled process execution
        scheduled_pe = ScheduledProcessExecution(
            id=uuid4(),
            cfp_id=cfp_id,
            plan_start=time_window.start,
            plan_end=time_window.end,
            state=state,
            requester_id=requester_id,
            valid_until=valid_until,
        )
        self._scheduled_pes[scheduled_pe.id] = scheduled_pe
        return scheduled_pe

    def reserve_time_window(
        self,
        cfp_id: str,
        time_window: TimeWindow,
        valid_until: int,
        requester_id: Optional[str] = None,
    ) -> ScheduledProcessExecution:
        """
        Provisionally reserve a window at offer time (Block 4). The scheduled process execution blocks the schedule until it is
        committed (commit_process_execution), cancelled (cancel_process_execution) or expires (release_expired).

        :raises ValueError: like book_time_window (status, conflict)
        """
        return self.book_time_window(
            cfp_id,
            time_window,
            requester_id=requester_id,
            state=ScheduledProcessExecutionState.RESERVED,
            valid_until=valid_until,
        )

    def find_process_execution_by_cfp(
        self, cfp_id: str
    ) -> Optional[ScheduledProcessExecution]:
        """The (latest) non-cancelled scheduled process execution created for a CFP, or None."""
        matches = [
            scheduled_pe
            for scheduled_pe in self._scheduled_pes.values()
            if scheduled_pe.cfp_id == cfp_id
            and scheduled_pe.state != ScheduledProcessExecutionState.CANCELLED
        ]
        return matches[-1] if matches else None

    def commit_process_execution(
        self, cfp_id: str, requester_id: Optional[str] = None
    ) -> ScheduledProcessExecution:
        """
        RESERVED -> PENDING (committed) on award.

        :param cfp_id: CFP the reservation was made for
        :param requester_id: overrides the stored requester if given
        :raises ValueError: if there is no RESERVED scheduled process execution for the CFP (never reserved or already expired)
        """
        scheduled_pe = self.find_process_execution_by_cfp(cfp_id)
        if (
            scheduled_pe is None
            or scheduled_pe.state != ScheduledProcessExecutionState.RESERVED
        ):
            raise ValueError(
                f"No reserved scheduled process execution for cfp {cfp_id} (expired or never reserved)"
            )
        scheduled_pe.state = ScheduledProcessExecutionState.PENDING
        scheduled_pe.valid_until = None
        if requester_id is not None:
            scheduled_pe.requester_id = requester_id
        return scheduled_pe

    def cancel_process_execution(self, cfp_id: str) -> None:
        """RESERVED / PENDING -> CANCELLED (reject, branch discarded). No-op if nothing is open."""
        scheduled_pe = self.find_process_execution_by_cfp(cfp_id)
        if scheduled_pe is not None and scheduled_pe.state in (
            ScheduledProcessExecutionState.RESERVED,
            ScheduledProcessExecutionState.PENDING,
        ):
            scheduled_pe.state = ScheduledProcessExecutionState.CANCELLED

    def release_expired(self, current_tick: int) -> list[ScheduledProcessExecution]:
        """Cancel RESERVED scheduled process executions whose hold time has passed; returns them."""
        expired = [
            scheduled_pe
            for scheduled_pe in self._scheduled_pes.values()
            if scheduled_pe.state == ScheduledProcessExecutionState.RESERVED
            and scheduled_pe.valid_until is not None
            and scheduled_pe.valid_until < current_tick
        ]
        for scheduled_pe in expired:
            scheduled_pe.state = ScheduledProcessExecutionState.CANCELLED
        return expired

    def set_process_execution_executing(
        self, scheduled_pe_id: UUID, actual_start: int
    ) -> None:
        """
        Mark a scheduled process execution as currently executing.

        Transitions scheduled process execution state from PENDING to EXECUTING and records actual start time.

        :param scheduled_pe_id: UUID of the scheduled process execution
        :param actual_start: Actual start tick from simulation/reality
        :return: None
        :raises ValueError: if scheduled process execution not found
        :raises ValueError: if scheduled process execution not in PENDING state
        """
        scheduled_pe = self.get_process_execution(scheduled_pe_id)
        if scheduled_pe is None:
            raise ValueError(f"ScheduledProcessExecution {scheduled_pe_id} not found")

        if scheduled_pe.state != ScheduledProcessExecutionState.PENDING:
            raise ValueError(
                f"ScheduledProcessExecution {scheduled_pe_id} cannot transition to EXECUTING: "
                f"current state is {scheduled_pe.state.value}, expected {ScheduledProcessExecutionState.PENDING.value}"
            )

        # an earlier start than planned is allowed (pull forward, ADR 0020 section 4)
        scheduled_pe.state = ScheduledProcessExecutionState.EXECUTING
        scheduled_pe.actual_start = actual_start

    def set_execution_result(
        self, scheduled_pe_id: UUID, actual_end: int, success: bool
    ) -> None:
        """
        Mark a scheduled process execution as completed and record actual end time.

        Transitions scheduled process execution state from EXECUTING to DONE. Records actual end time and success status.

        :param scheduled_pe_id: UUID of the scheduled process execution
        :param actual_end: Actual end tick from simulation/reality
        :param success: Whether execution was successful (True) or failed (False)
        :return: None
        :raises ValueError: if scheduled process execution not found
        :raises ValueError: if scheduled process execution not in EXECUTING state
        :raises ValueError: if actual_end <= actual_start (validation)
        """
        scheduled_pe = self.get_process_execution(scheduled_pe_id)
        if scheduled_pe is None:
            raise ValueError(f"ScheduledProcessExecution {scheduled_pe_id} not found")

        if scheduled_pe.state != ScheduledProcessExecutionState.EXECUTING:
            raise ValueError(
                f"ScheduledProcessExecution {scheduled_pe_id} cannot transition to DONE: "
                f"current state is {scheduled_pe.state.value}, expected {ScheduledProcessExecutionState.EXECUTING.value}"
            )

        if scheduled_pe.actual_start is None:
            raise ValueError(
                f"ScheduledProcessExecution {scheduled_pe_id}: actual_start not set, cannot complete execution"
            )

        if actual_end < scheduled_pe.actual_start:  # equal: zero duration (ADR 0020)
            raise ValueError(
                f"ScheduledProcessExecution {scheduled_pe_id}: actual_end ({actual_end}) must be >= actual_start ({scheduled_pe.actual_start})"
            )

        scheduled_pe.state = ScheduledProcessExecutionState.DONE
        scheduled_pe.actual_end = actual_end
        scheduled_pe.successful = success
        return

    # ========== Completion Handling ==========

    def fail_process_execution(self, scheduled_pe_id: UUID, tick: int) -> None:
        """PENDING / EXECUTING -> DONE (not successful), e.g. the start delay expired.

        :raises ValueError: if not found or not PENDING / EXECUTING
        """
        scheduled_pe = self.get_process_execution(scheduled_pe_id)
        if scheduled_pe is None:
            raise ValueError(f"ScheduledProcessExecution {scheduled_pe_id} not found")
        if scheduled_pe.state not in (
            ScheduledProcessExecutionState.PENDING,
            ScheduledProcessExecutionState.EXECUTING,
        ):
            raise ValueError(
                f"ScheduledProcessExecution {scheduled_pe_id} cannot fail in state "
                f"{scheduled_pe.state.value}"
            )
        if scheduled_pe.actual_start is None:
            scheduled_pe.actual_start = tick
        scheduled_pe.actual_end = max(tick, scheduled_pe.actual_start)
        scheduled_pe.state = ScheduledProcessExecutionState.DONE
        scheduled_pe.successful = False

    def pop_done_process_executions(self) -> list[ScheduledProcessExecution]:
        """
        Retrieve and remove all completed scheduled process executions from internal tracking.

        Use this when you want to consume done scheduled process executions (e.g., notify Order Agent).
        After calling this, the scheduled process executions are no longer in LocalSchedule.

        :return: List of ScheduledProcessExecution objects with state == DONE (now removed)
        """
        done_jobs = self.get_process_executions_by_state(
            ScheduledProcessExecutionState.DONE
        )
        for scheduled_pe in done_jobs + self.get_process_executions_by_state(
            ScheduledProcessExecutionState.CANCELLED
        ):
            del self._scheduled_pes[
                scheduled_pe.id
            ]  # cancelled scheduled process executions are dropped silently
        return done_jobs

    # ========== Internal Helpers ==========

    def get_conflicting_process_executions(
        self, window: TimeWindow
    ) -> list[ScheduledProcessExecution]:
        """Return the blocking scheduled process executions that overlap ``window``."""
        return self._get_conflicting_process_executions(window)

    def earliest_planned_end_after(self, tick: int) -> Optional[int]:
        """Return the earliest planned end after ``tick`` of all blocking entries, or None."""
        ends = [
            scheduled_pe.plan_end
            for scheduled_pe in self._scheduled_pes.values()
            if scheduled_pe.state in BLOCKING_STATES and scheduled_pe.plan_end > tick
        ]
        return min(ends, default=None)

    def last_planned_end(self) -> Optional[int]:
        """Return the latest planned end of all blocking entries, or None if empty."""
        ends = [
            scheduled_pe.plan_end
            for scheduled_pe in self._scheduled_pes.values()
            if scheduled_pe.state in BLOCKING_STATES
        ]
        return max(ends, default=None)

    def _get_conflicting_process_executions(
        self, window: TimeWindow
    ) -> list[ScheduledProcessExecution]:
        """
        Get all RESERVED, PENDING or EXECUTING scheduled process executions that conflict with the given time window.

        Two half-open intervals [start1, end1) and [start2, end2) overlap if
        start1 < end2 and start2 < end1 (ADR 0024).

        DONE and CANCELLED scheduled process executions are ignored (they don't block future scheduling).

        :param window: TimeWindow to check
        :return: List of conflicting ScheduledProcessExecution objects (empty if no conflicts)
        """
        conflicting = []
        for scheduled_pe in self._scheduled_pes.values():
            # Ignore completed and cancelled scheduled process executions
            if scheduled_pe.state not in BLOCKING_STATES:
                continue

            # half-open overlap (ADR 0024): back-to-back intervals do not conflict
            if (
                scheduled_pe.plan_start < window.end
                and window.start < scheduled_pe.plan_end
            ):
                conflicting.append(scheduled_pe)

        return conflicting
