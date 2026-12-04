"""
TimeProvider abstraction and implementations for DigitalTwin agents.

This module defines a flexible interface to synchronize agent behaviors
based on ticks – either driven by real-world time or simulation environments.
"""

# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import datetime
from typing import Optional, TYPE_CHECKING

# Imports Part 2: PIP Imports
import aiohttp
import asyncio

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.utils.simulation_clock import SimulationClock
from ofact.twin.agent_control_v2.settings import (
    TIME_PROVIDER_PORT,
    TIME_PROVIDER_TIMEOUT,
    TIME_PROVIDER_URL,
)

# setup
logging = setup_dual_logger()  # get (or setup) logger


if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent


@dataclass
class TickRequest:
    """
    Request for the tick coordination service:
    - Wake this agent at a specific tick (defaults to -1 to stay passive)
    - Optionally trigger other agents immediately during this tick
    """

    client_id: str
    wake_self_at_tick: int = (
        -1
    )  # -1 for stay passive and tick>current tick for planned awakes
    wake_targets_immediately: list[str] = field(default_factory=list)


class TimeProvider(ABC):
    """
    Abstract interface to synchronize agent FSMs based on time/ticks.

    Concrete implementations (e.g., REST or real-time) must implement
    `wait_for_tick_or_trigger`. Coordination logic for aggregating
    tick requests across multiple behaviors can be handled here directly.
    """

    def __init__(self, agent: "DigitalTwinAgent", provider_type: str):
        self.agent = agent
        self.provider_type = provider_type
        self.current_tick: int = 0
        self.simulation_start: datetime.datetime = datetime.datetime.now()
        self.tick_duration: datetime.timedelta = datetime.timedelta(seconds=1)
        self._pending_futures: list[asyncio.Future] = []
        self._expected_requests: list[TickRequest] = []
        self._is_awaiting_tick: bool = False

    def get_datetime(self, tick: Optional[int] = None) -> datetime.datetime:
        """Resolve a tick to the simulation calendar time it corresponds to.

        The mapping is linear (E-011 OQ-1):
        ``simulation_start + tick * tick_duration``. ``tick`` defaults to the
        provider's ``current_tick``; ``simulation_start`` (default: wall clock
        at provider creation) and ``tick_duration`` (default: 1 tick = 1
        second, user decision 2026-10-24) are plain attributes the simulation
        starter can override to match its time model.

        :param tick: tick to resolve; ``None`` resolves ``current_tick``
        :return: the simulation datetime the given tick corresponds to
        """
        effective_tick = self.current_tick if tick is None else tick
        return self.simulation_start + effective_tick * self.tick_duration

    def await_tick(self, request: TickRequest) -> asyncio.Future:
        """
        Register a tick wait request from a behavior and wait until the coordinated tick is reached.
        This method stores the request and creates a Future to resume the behavior later.
        Once all behaviors have registered their request, a combined tick request is sent to the external tick service.
        All waiting FSMs are resumed simultaneously.

        :param request: TickRequest indicating when this FSM wants to be resumed and which agents should be woken up.
        :return: The tick value returned from the tick coordination service.
        """
        logging.info(f"got TickRequest: {request}", extra={"obj_id": self.agent.name})
        fut = asyncio.get_running_loop().create_future()
        # fut.cancel = lambda: False  # TODO >10s Timeout will show that somewhere is a asyncio.run(..., timeout=10)
        self._pending_futures.append(fut)
        self._expected_requests.append(request)

        if self._all_behaviours_waiting() and not self._is_awaiting_tick:
            asyncio.create_task(self._await_response())

        return fut

    async def _await_response(self):
        if self._is_awaiting_tick or not self._pending_futures:
            logging.error(
                "tried to await new tick but no Requests",
                extra={"obj_id": self.agent.name},
            )
            return

        self._is_awaiting_tick = True
        logging.info(
            "sending tick_request to Server", extra={"obj_id": self.agent.name}
        )
        try:
            tick = await self._send_tick_request()
        except Exception as exc:  # the waiting behaviours get the error, no hang
            self._is_awaiting_tick = False
            for f in self._pending_futures:
                if not f.done():
                    f.set_exception(exc)
            self._pending_futures = []
            self._expected_requests = []
            return
        logging.info(
            f"got response from Server: Tick {tick}", extra={"obj_id": self.agent.name}
        )
        self.current_tick = tick
        self._is_awaiting_tick = False
        for f in self._pending_futures:
            f.set_result(tick)
        self._pending_futures = []
        self._expected_requests = []

    def _all_behaviours_waiting(self) -> bool:
        """
        Check if all behaviors of the agent are currently waiting for tick coordination.

        :return: True if all known behaviors have issued a tick request.
        """
        logging.info(
            f"current count fut: {len(self._pending_futures)} / count behav: {len(self.agent.behaviours)}",
            extra={"obj_id": self.agent.name},
        )
        return len(self._pending_futures) >= len(self.agent.behaviours)

    async def _send_tick_request(self) -> int:
        """
        Combine all tick requests and send a unified request to the external tick service.

        Chooses the minimum of all `wake_self_at_tick` values and merges all `wake_targets_immediately`.
        Clears internal state afterwards.

        :return: Tick value returned from the coordination service.
        """
        if not self._expected_requests:
            logging.error(
                "No expected requests available", extra={"obj_id": str(self.agent.jid)}
            )
            raise RuntimeError("No tick requests to send.")

        active_requests = [
            req for req in self._expected_requests if req.wake_self_at_tick >= 0
        ]
        min_tick = min((req.wake_self_at_tick for req in active_requests), default=-1)
        all_targets = set()
        for req in self._expected_requests:
            all_targets.update(req.wake_targets_immediately or [])

        combined = TickRequest(
            client_id=str(self.agent.jid),
            wake_self_at_tick=min_tick,
            wake_targets_immediately=list(all_targets),
        )
        logging.debug(
            f"registered wake_request: targets:{combined.wake_targets_immediately};"
            f" self_wake:{combined.wake_self_at_tick}",
            extra={"obj_id": str(self.agent.jid)},
        )
        return await self.wait_for_tick_or_trigger(combined)

    @abstractmethod
    async def wait_for_tick_or_trigger(self, request: "TickRequest") -> int:
        """
        Await until the tick condition or trigger list is fulfilled.
        Returns the resolved tick number.
        """
        pass

    @abstractmethod
    async def on_end(self):
        """
        Gracefully end whatever needs to be ended
        """
        pass

    def wake_now(self) -> None:
        """Wake the own agent in the current tick (ADR 0019 "wake now").

        Only providers with an in-process time master support it.

        Raises:
            NotImplementedError: if the provider cannot wake its agent directly.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support wake_now (in-process only)"
        )

    @classmethod
    def create_time_provider(
        cls, kind: str, agent: "DigitalTwinAgent"
    ) -> "TimeProvider":
        """
        Factory method to instantiate a concrete TimeProvider implementation.

        :param kind: Type of provider to use. Supported: ["rest-tick", "in-process", "test"]
        :param agent: The agent instance this provider is attached to.

        :return: An instance of a TimeProvider subclass (e.g., RESTTickProvider or RealTimeProvider).
        :raises ValueError: If the specified provider kind is not supported.
        """
        kind = kind.lower()
        provider_map = {
            "rest-tick": RESTTickProvider,
            "in-process": InProcessTimeProvider,
            # "real-time": RealTimeProvider,
            "test": TestTimeProvider,
        }

        if kind not in provider_map:
            logging.error(
                f"Unknown time provider kind '{kind}'", extra={"obj_id": str(agent.jid)}
            )
            raise ValueError(f"Unknown time provider kind '{kind}'")

        return provider_map[kind](agent)


class RESTTickProvider(TimeProvider):
    """
    REST-based implementation of the TimeProvider interface.
    This provider communicates with a central tick coordination service over HTTP
    to synchronize agent progression in a discrete simulation.
    """

    def __init__(self, agent: "DigitalTwinAgent"):
        """
        Initialize the RESTTickProvider.
        :param agent: Reference to the agent using this provider.
        """
        super().__init__(agent=agent, provider_type="rest-tick")
        self.endpoint_ip = TIME_PROVIDER_URL
        self.endpoint_port = TIME_PROVIDER_PORT
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """
        Lazily initializes an aiohttp session. Reuses it across requests
        to avoid unnecessary connection overhead.
        """
        if self._session is None:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=TIME_PROVIDER_TIMEOUT,
                    connect=TIME_PROVIDER_TIMEOUT,  # Wichtig!
                    sock_connect=TIME_PROVIDER_TIMEOUT,  # Auch sinnvoll für Socket-Verbindungsaufbau
                )
            )
        return self._session

    async def wait_for_tick_or_trigger(self, request: TickRequest) -> int:
        """
        Sends a wait request to the tick coordination service.
        Blocks until either:
        - the target tick is reached (wake_self_at_tick)
        - or this agent is explicitly triggered (wake_targets_immediately from others)

        :param request: TickRequest object containing wake condition and optional triggers.
        :return: The tick number that caused the agent to resume.
        """
        url = f"http://{self.endpoint_ip}:{self.endpoint_port}/wait_for_tick_or_trigger"
        payload = {
            "client_id": request.client_id,
            "wake_self_at_tick": request.wake_self_at_tick,
            "wake_targets_immediately": request.wake_targets_immediately,
        }

        session = await asyncio.wait_for(
            self._get_session(), timeout=TIME_PROVIDER_TIMEOUT
        )
        async with session.post(url, json=payload) as response:
            response.raise_for_status()
            result = await asyncio.wait_for(
                response.json(), timeout=TIME_PROVIDER_TIMEOUT
            )
            return result["tick"]

    async def on_end(self):
        """
        Gracefully closes the HTTP session, releasing connections.
        Should be called before agent shutdown to prevent resource leaks.
        """
        if self._session:
            await self._session.close()


class InProcessTimeProvider(TimeProvider):
    """TimeProvider that waits on the active in-process ``SimulationClock`` (ADR 0019).

    Registers the agent as clock client on creation; waiting and waking are
    direct calls to the clock (no HTTP). Tick resolution and start time come from
    the clock.

    Args:
        agent: the agent this provider belongs to.
        clock: the clock to use; defaults to the activated clock.
    """

    def __init__(
        self, agent: "DigitalTwinAgent", clock: Optional[SimulationClock] = None
    ):
        super().__init__(agent=agent, provider_type="in-process")
        self.clock: SimulationClock = (
            clock if clock is not None else SimulationClock.active()
        )
        self.simulation_start = self.clock.simulation_start
        self.tick_duration = self.clock.tick_duration
        self.current_tick = self.clock.current_tick
        self.client_id: str = str(agent.jid)
        self._host: str = (
            self.client_id.split("@", 1)[1] if "@" in self.client_id else ""
        )
        self.clock.register(self.client_id)

    def _to_client_id(self, target: str) -> str:
        return target if "@" in target or not self._host else f"{target}@{self._host}"

    async def wait_for_tick_or_trigger(self, request: TickRequest) -> int:
        """Wait on the clock until the requested tick, a wake-up or the simulation end.

        Args:
            request: combined tick request of the agent.

        Returns:
            The tick the agent resumes at (-1 = simulation end).
        """
        targets = [self._to_client_id(t) for t in request.wake_targets_immediately]
        return await self.clock.wait(
            self.client_id,
            wake_tick=request.wake_self_at_tick,
            wake_targets=targets,
        )

    def wake_now(self) -> None:
        """Wake the own agent in the current tick."""
        self.clock.wake(self.client_id)

    async def on_end(self):
        """Deregister from the clock so time can advance without this agent."""
        self.clock.deregister(self.client_id)


class TestTimeProvider(TimeProvider):
    """
    minimal time provider for testing without connected infrastructure.
    Does not handle waking other agents.
    """

    def __init__(self, agent: "DigitalTwinAgent"):
        """Fix the missing explicit ``__init__``: pin ``provider_type`` to
        ``"test"`` so ``create_time_provider("test", agent)`` cannot crash on
        the inherited mandatory argument."""
        super().__init__(agent=agent, provider_type="test")

    async def wait_for_tick_or_trigger(self, request: "TickRequest") -> int:
        await asyncio.sleep(1)
        return request.wake_self_at_tick

    async def on_end(self):
        """
        Gracefully end whatever needs to be ended
        """
        pass


# class RealTimeProvider(TimeProvider):
#     def __init__(self, agent: "DigitalTwinAgent"):
#         raise NotImplementedError("RealTimeProvider not fully implemented yet")
#         super().__init__(agent=agent, provider_type="real-time")
#         self.simulation_start = datetime.now()  # Tick 0 @ seconds since the Unix epoch
#
#
#     async def wait_for_tick_or_trigger(self, request: TickRequest) -> int:
#         if request.awake_tick == -1:
#             raise ValueError("Passive wait (-1) not supported in real-time mode.")
#
#         target_time = self.simulation_start + timedelta(seconds=request.awake_tick)
#         now = datetime.now()
#         if target_time > now:
#             delta = (target_time - now).total_seconds()
#             await asyncio.sleep(delta)
#
#         return request.awake_tick
#
#     async def start(self):
#         pass  # Real time mode starts immediately
#
#     async def reset(self):
#         self.simulation_start = datetime.now()
