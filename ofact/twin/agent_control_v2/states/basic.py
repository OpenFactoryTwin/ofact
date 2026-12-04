# This file was developed with AI assistance.
"""
Base classes for FSM states used in Digital Twin agents.

This module provides reusable base classes for FSM states that encapsulate logging behavior and transition logic.
States are divided into logical subclasses to express their transition semantics:
- LinearState: a state with a single fixed successor
- BranchingState: a state with two successors (success / failure)

All FSM states should inherit from one of these classes to ensure consistent logging and transition behavior across agents.

@last update: 06.07.2025 by Roman Sliwinski
"""

# Imports Part 1: Standard Imports
import logging
from abc import ABC

# Imports Part 2: PIP Imports
from spade.behaviour import State

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger

# Setup logger
logger = setup_dual_logger()


class DigitalTwinFSMState(State, ABC):
    """
    Abstract base class for all Digital Twin FSM states.
    Adds structured logging on entry and exit. All concrete state classes must inherit from one of its specializations.
    """

    def __init__(self):
        super().__init__()
        # hack using agents internal knowledge-base te retrieve owning behaviour name - was set through basic fsm-behav
        self.behavior_id = "initial_default"

    def set_agent(self, agent) -> None:
        """Link the state with its agent; SPADE's FSM calls this before every step.

        The first call sets the state up (queue, done event, event loop). Later calls
        with the same agent only mark the state as running again: the queue is never
        used (the FSM routes ``receive``) and the event loop stays the same (E-026
        T-0243, 2.4 M setups for 80 Orders).

        Args:
            agent: the agent that owns the FSM of this state.
        """
        if self.agent is agent and self._is_done is not None:
            self._is_done.set()
            return
        super().set_agent(agent)

    async def on_start(self):
        await super().on_start()
        self.behavior_id = self.get("behavior_id")  # see hack above
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "Starting State",
            extra={
                "obj_id": self.agent.name,
                "behav_id": self.behavior_id,
                "state_id": self.__class__.__name__,
            },
        )

    async def on_end(self):
        await super().on_end()
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "State ended",
            extra={
                "obj_id": self.agent.name,
                "behav_id": self.behavior_id,
                "state_id": self.__class__.__name__,
            },
        )


class FinalState(DigitalTwinFSMState):
    """
    Special FSM State used by OneShot-FSMs. Look there for details.
    Basically ensures correct collection of tick_requests.
    """

    async def run(self):
        self.kill()


class LinearState(DigitalTwinFSMState, ABC):
    """
    FSM state with a single fixed successor.
    Transitions by using _goto_next always lead to the specified next state.

    :param next_state: Name of the next state to transition to
    """

    def __init__(self, next_state: str):
        super().__init__()
        # logger.debug(f"LinearState will transition to {next_state}")
        self._next_state = next_state

    def _goto_next(self):
        """
        Transition to the predefined next state.
        """
        self.set_next_state(self._next_state)


class BranchingState(DigitalTwinFSMState, ABC):
    """
    FSM state with two possible successors: primary and secondary.
    Use _goto_primary() or _goto_secondary() to set the transition target.

    :param primary_state: Default or preferred transition target
    :param secondary_state:  Alternative or fallback transition target
    """

    def __init__(self, primary_state: str, secondary_state: str):
        super().__init__()
        # logger.debug(f"BranchingState will transition either to {primary_state} or {secondary_state}")
        self._primary_state = primary_state
        self._secondary_state = secondary_state

    def _goto_primary(self):
        """
        Transition to the success path state.
        """
        self.set_next_state(self._primary_state)

    def _goto_secondary(self):
        """
        Transition to the failure path state.
        """
        self.set_next_state(self._secondary_state)


# you might introduce further base-classes, such as including an _goto_error()
