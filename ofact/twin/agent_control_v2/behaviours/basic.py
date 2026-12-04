"""
This file encapsulates the behaviours used for the agents and provides their basic functionalities.
The main_purpose are the log-messages at the beginning of the behaviour, respectively on the end, etc.
see https://spade-mas.readthedocs.io/en/latest/behaviours.html

@last update: 19.06.2025 by Roman Sliwinski (updates on original file from agent_control)
"""

# Imports Part 1: Standard Imports
from abc import ABC


# Imports Part 2: PIP Imports
from spade.behaviour import CyclicBehaviour, FSMBehaviour

# Imports Part 3: Project Imports
from ofact.twin.agent_control_v2.utils.time_provider import TickRequest
from ofact.twin.agent_control_v2.states.basic import FinalState
from ofact.helpers import setup_dual_logger

# setup
logger = setup_dual_logger()  # get (or setup) logger


class DigitalTwinCyclicBehaviour(CyclicBehaviour, ABC):
    """
    Standard behaviour that is called in a cyclic way. Every time, the run method is ended,
    the run method is called another time
    Mainly the behaviour provides the prints (starting, end).
    """

    async def on_start(self):
        await super().on_start()
        logger.debug(
            "Starting behaviour",
            extra={"obj_id": self.agent.name, "behav_id": self.__class__.__name__},
        )

    async def on_end(self):
        await super().on_end()
        logger.debug(
            "Behaviour ended",
            extra={"obj_id": self.agent.name, "behav_id": self.__class__.__name__},
        )


class DigitalTwinFSMBehaviour(FSMBehaviour):
    def __init__(self, **kwargs):
        super().__init__()
        self._next_tick_request: TickRequest = TickRequest("initial")

    def add_tick_request(self, tick_request: TickRequest):
        """
        Register a TickRequest from a single state. This method merges the request with existing ones
        to determine the overall wake-up behavior of this FSMBehaviour.

        - Updates the earliest wake_self_at_tick (ignoring passive requests with -1).
        - Merges all wake_targets_immediately into a unique set.

        This aggregate result will be used during the next idle phase to request time coordination.

        :param tick_request: TickRequest submitted by a state based on its internal logic.
        """
        current_tick = self._next_tick_request.wake_self_at_tick
        new_tick = tick_request.wake_self_at_tick
        if new_tick == -1:  # passive request: keep the current one
            wake_tick = current_tick
        elif current_tick == -1:  # nothing planned yet: take the new one
            wake_tick = new_tick
        else:
            wake_tick = min(current_tick, new_tick)
        current_targets = list(
            set(self._next_tick_request.wake_targets_immediately)
            | set(tick_request.wake_targets_immediately or [])
        )

        self._next_tick_request = TickRequest(
            client_id=self.agent.name,
            wake_self_at_tick=wake_tick,
            wake_targets_immediately=current_targets,
        )

    def restart_tick_request_collection(self) -> TickRequest:
        """
        resets and reruns the aggregated object
        :return: aggregated tick request since last method call
        """
        tr = self._next_tick_request
        self._next_tick_request = TickRequest(client_id=self.agent.name)  # reset
        return tr

    async def on_start(self):
        await super().on_start()
        # make calling behaviour name available for states
        self.set("behavior_id", self.__class__.__name__)
        # used for registering at the time provider when the first idle-state is reached
        self._next_tick_request: TickRequest = TickRequest(
            client_id=self.agent.name, wake_self_at_tick=1
        )
        logger.debug(
            "Starting behaviour",
            extra={"obj_id": self.agent.name, "behav_id": self.__class__.__name__},
        )

    async def on_end(self):
        await super().on_end()
        logger.debug(
            "Behaviour ended",
            extra={"obj_id": self.agent.name, "behav_id": self.__class__.__name__},
        )


class OneShotDigitalTwinFSMBehaviour(DigitalTwinFSMBehaviour):
    """
    FSMBehaviour subclass for single-run, self-terminating finite state machines.

    This behaviour is intended for FSMs that execute once, follow an acyclic path,
    and terminate in a designated final state (default: "FINAL").

    Usage:
    - Define all states and transitions as usual.
    - Ensure that all paths eventually lead to the final state.
    - Cycles are **not** allowed and must be avoided by design.

    Note:
    This class does not enforce acyclicity or path termination checks at runtime.
    It is the developer's responsibility to define a well-structured, terminating FSM.
    """

    FINAL_STATE_NAME = "FINAL"

    def __init__(self, **kwargs):
        super().__init__()
        self._final_state_added = False

    def add_final_state(self):
        if not self._final_state_added:
            self.add_state(self.FINAL_STATE_NAME, FinalState())
            self._final_state_added = True

    def add_transition_to_final(self, from_state_name):
        self.add_final_state()
        self.add_transition(from_state_name, self.FINAL_STATE_NAME)

    async def on_end(self):
        await super().on_end()
        await self.agent.time_provider.await_tick(
            self.restart_tick_request_collection()
        )

    async def on_start(self):
        if not self._final_state_added:
            logger.error(
                f"Setup Issue in {self.__class__.__name__}: No path to FINAL_STATE found. "
                f"A one-shot FSM requires all execution flows to end there.",
                extra={"obj_id": self.agent.name, "behav_id": self.__class__.__name__},
            )
            raise RuntimeError(
                f"Setup Issue in {self.agent.name}/{self.__class__.__name__}: No path to FINAL_STATE found. "
                f"A one-shot FSM requires all execution flows to end there."
            )
        await super().on_start()
