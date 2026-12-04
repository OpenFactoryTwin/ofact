"""
Provides an abstract interface and REST-based implementation for agent capability discovery in SPADE.
Supports searching for agent services via configurable backends (e.g. REST).
Includes capability registration, dynamic updates, and deletion.
"""

# This file was developed with AI assistance.

# Imports Part 1: Standard Imports
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, List, Dict, Any, Literal, Optional

# Imports Part 2: PIP Imports
from pydantic import BaseModel, Field
import requests

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger
from ofact.twin.agent_control_v2.settings import (
    CONTACT_PROVIDER_PORT,
    CONTACT_PROVIDER_URL,
)

if TYPE_CHECKING:
    from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
# setup
logging = setup_dual_logger()  # get (or setup) logger


class CapabilityType(Enum):
    PROCESS_EXECUTION = "PROCESS_EXECUTION"
    ENTITY_SUPPLY = "ENTITY_SUPPLY"
    NOT_DEFINED = "NOT_DEFINED"


# -----------------------------
# Shared Pydantic Data Models
# -----------------------------


class Capability(BaseModel):
    agent_id: str
    capability_type: Literal["PROCESS_EXECUTION", "ENTITY_SUPPLY"]
    capability_name: str
    capability_details: Dict[str, Any] = Field(default_factory=dict)


class CapabilitySearch(BaseModel):
    capability_name: str
    capability_type: Optional[str] = None
    detail_filter: Optional[Dict[str, Any]] = None
    sort_by_detail: Optional[str] = None
    sort_ascending: Optional[bool] = True
    limit: Optional[int] = None


# -----------------------------
# Feature-Options for Contact Providers
# -----------------------------


class ContactProviderFeature(Enum):
    SEARCH_BASIC = (
        "SEARCH_BASIC"  # only required feature to have a working ContactProvider
    )
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    SEARCH_TYPE = "SEARCH_TYPE"
    SEARCH_SORTING = "SEARCH_SORTING"
    SEARCH_DETAILS = "SEARCH_DETAILS"
    SEARCH_LIMIT = "SEARCH_LIMIT"


# -----------------------------
# Abstract ContactProvider Interface
# -----------------------------
class ContactProvider(ABC):
    """
    Abstract interface for querying capabilities of agents, regardless of local or distributed implementation.
    Each agent instance is expected to own a ContactProvider-Object.
    """

    def __init__(self, agent: "DigitalTwinAgent", provider_type: str):
        self.provider_type = provider_type
        self.agent = agent
        self._is_setup = False
        self._features: set[ContactProviderFeature] = set()

    @abstractmethod
    def setup(self):
        """
        The setup function can be seen as a second stage of initialization, as during the initial an agents
         configuration might not be clear/fully set up (e.g. capabilities are still unclear).
        It can also be used again if there were major changes within the agent to re-setup.
        """
        pass

    @abstractmethod
    def find_candidates(self, search: CapabilitySearch) -> List[Capability]:
        """
        Search for agents that provide a given capability.
        """
        pass

    def _ensure_setup(self):
        """
        tests if the setup function has already been called
        """
        if not self._is_setup:
            raise RuntimeError("ContactProvider not initialized. Call setup() first.")
        return

    def supports(self, feature: ContactProviderFeature) -> bool:
        """
        Optional capability flag system. Can be used by agent logic to test
        if the current provider supports features like dynamic updates, deletion, etc.
        """
        return feature in self._features

    def update_capabilities(self, capabilities: List[Capability]) -> None:
        """
        Optional method to update capabilities (e.g., for REST-based providers).
        """
        raise NotImplementedError("This provider does not support updates.")

    def delete_agent(self, agent_id: str) -> None:
        """
        Optional method to delete all capabilities of a given agent.
        """
        raise NotImplementedError("This provider does not support deletion.")

    @classmethod
    def create_contact_provider(
        cls, kind: str, agent: "DigitalTwinAgent"
    ) -> "ContactProvider":
        """
        Factory method to instantiate a contact provider.
        :param kind: One of: ['rest', 'in-process']. Planned: ['ldap']
        :param agent: Reference to the owning agent
        """
        kind = kind.lower()

        provider_map = {
            "rest": RESTContactProvider,
            "in-process": InProcessContactProvider,
            # "ldap": LDAPContactProvider,    # optional support for LDAP capability lookup
        }

        if kind not in provider_map:
            logging.error(
                f"Unknown contact provider kind '{kind}'",
                extra={"obj_id": str(agent.jid)},
            )
            raise ValueError(f"Unknown contact provider kind '{kind}'")

        return provider_map[kind](agent)


# -----------------------------
# REST Contact Provider
# -----------------------------
class RESTContactProvider(ContactProvider):
    """
    Implements a decentralized way of getting a (list of) Agents, that can solve a certain task.
    It works by connecting to a (possibly external) REST-Service that returns contacts based on a search filter.
    The agent owning the Provider needs to call the setup() after its own full initialisation, or whenever major changes happen.
    """

    def __init__(self, agent: "DigitalTwinAgent"):
        """
        Initializes a RESTContact Provider.
        :param agent: Back-Reference to agent-object. It is used to register skills at the rest service during setup.
        """
        super().__init__(agent=agent, provider_type=self.__class__.__name__)
        self.endpoint_ip = CONTACT_PROVIDER_URL
        self.endpoint_port = CONTACT_PROVIDER_PORT
        self.connected = False
        self._features = {
            ContactProviderFeature.UPDATE,
            ContactProviderFeature.DELETE,
            ContactProviderFeature.SEARCH_TYPE,
            ContactProviderFeature.SEARCH_SORTING,
            ContactProviderFeature.SEARCH_DETAILS,
            ContactProviderFeature.SEARCH_LIMIT,
        }

    def setup(self):
        """
        Registers agent capabilities with the REST service.

        The setup function can be seen as a second stage of initialization, as during the initial an agents
         configuration might not be clear/fully set up (e.g. capabilities are still unclear).
        It should also be used again if there were major changes within the agent
         (e.g. Agent no longer provides any service) to re-setup.
        """
        if not self.agent.capabilities:
            logging.warning(
                "Agent has no capabilities defined at setup time.",
                extra={"obj_id": str(self.agent.jid)},
            )
            return

        # TODO: Implement conversion from self.agent.possible_processes to Capability[]

        try:
            url = f"http://{self.endpoint_ip}:{self.endpoint_port}/capabilities"
            data = [cap.model_dump() for cap in self.agent.capabilities]
            response = requests.post(url, json=data)
            response.raise_for_status()
            self._is_setup = True
            logging.debug(
                f"{len(self.agent.capabilities)} capabilities registered",
                extra={"obj_id": str(self.agent.jid)},
            )
        except Exception as e:
            logging.error(
                f"REST setup failed: {e}", extra={"obj_id": str(self.agent.jid)}
            )
            raise

    def find_candidates(self, search: CapabilitySearch) -> List[Capability]:
        """
        Sends a search request to the REST service and parses the result.
        """
        self._ensure_setup()
        try:
            url = f"http://{self.endpoint_ip}:{self.endpoint_port}/search"
            response = requests.post(url, json=search.model_dump(exclude_none=True))
            response.raise_for_status()
            results = response.json()
            return [Capability(**item) for item in results]
        except Exception as e:
            logging.error(f"Search failed: {e}", extra={"obj_id": str(self.agent.jid)})
            return []

    def update_capabilities(self, capabilities: List[Capability]) -> None:
        """
        Pushes updated capabilities to the REST service.
        """
        try:
            url = f"http://{self.endpoint_ip}:{self.endpoint_port}/capabilities"
            response = requests.post(url, json=[c.model_dump() for c in capabilities])
            response.raise_for_status()
            logging.debug(
                "Capabilities successfully updated.",
                extra={"obj_id": str(self.agent.jid)},
            )
        except Exception as e:
            logging.error(
                f"Failed to update capabilities: {e}",
                extra={"obj_id": str(self.agent.jid)},
            )
            raise

    def withdraw_all_offerings(self) -> None:
        """
        Deletes all capabilities of the given agent from the REST service.
        """
        try:
            url = f"http://{self.endpoint_ip}:{self.endpoint_port}/agent/{str(self.agent.jid)}"
            response = requests.delete(url)
            response.raise_for_status()
            logging.debug(
                "Deleted all capabilities", extra={"obj_id": str(self.agent.jid)}
            )
        except Exception as e:
            logging.error(
                f"Failed to delete capabilities: {e}",
                extra={"obj_id": str(self.agent.jid)},
            )
            raise


# -----------------------------
# In-process Contact Provider (ADR 0019)
# -----------------------------
class InProcessDirectory:
    """In-memory Directory Facilitator registry of one simulation run (ADR 0019).

    Example:
        directory = InProcessDirectory()
        directory.activate()  # contact providers of kind "in-process" use it
    """

    _active: Optional["InProcessDirectory"] = None

    def __init__(self) -> None:
        self._capabilities: Dict[str, List[Capability]] = {}

    def activate(self) -> None:
        """Make this registry the one used by contact providers of kind ``in-process``."""
        InProcessDirectory._active = self

    @classmethod
    def active(cls) -> "InProcessDirectory":
        """Return the active registry, creating one on first use."""
        if cls._active is None:
            cls._active = InProcessDirectory()
        return cls._active

    @classmethod
    def deactivate(cls) -> None:
        """Forget the active registry (end of a simulation run or a test)."""
        cls._active = None

    def register(self, agent_id: str, capabilities: List[Capability]) -> None:
        """Set the capabilities of an agent (replaces earlier ones)."""
        self._capabilities[agent_id] = list(capabilities)

    def withdraw(self, agent_id: str) -> None:
        """Remove all capabilities of an agent."""
        self._capabilities.pop(agent_id, None)

    def search(self, search: CapabilitySearch) -> List[Capability]:
        """Return the capabilities matching name, type and detail filter, sorted and limited."""
        matches = [
            capability
            for capabilities in self._capabilities.values()
            for capability in capabilities
            if capability.capability_name == search.capability_name
            and (
                search.capability_type is None
                or capability.capability_type == search.capability_type
            )
            and all(
                capability.capability_details.get(key) == value
                for key, value in (search.detail_filter or {}).items()
            )
        ]
        if search.sort_by_detail is not None:
            matches.sort(
                key=lambda c: c.capability_details.get(search.sort_by_detail),
                reverse=not search.sort_ascending,
            )
        return matches[: search.limit] if search.limit is not None else matches


class InProcessContactProvider(ContactProvider):
    """ContactProvider on the in-memory ``InProcessDirectory`` (no REST service).

    Args:
        agent: the owning agent.
        directory: the registry to use; defaults to the active registry.
    """

    def __init__(
        self, agent: "DigitalTwinAgent", directory: Optional[InProcessDirectory] = None
    ):
        super().__init__(agent=agent, provider_type=self.__class__.__name__)
        self.directory = (
            directory if directory is not None else InProcessDirectory.active()
        )
        self._is_setup = True  # nothing to connect to
        self._features = {
            ContactProviderFeature.SEARCH_BASIC,
            ContactProviderFeature.UPDATE,
            ContactProviderFeature.DELETE,
            ContactProviderFeature.SEARCH_TYPE,
            ContactProviderFeature.SEARCH_SORTING,
            ContactProviderFeature.SEARCH_DETAILS,
            ContactProviderFeature.SEARCH_LIMIT,
        }

    def setup(self) -> None:
        """Register the agent's capabilities in the directory."""
        self.directory.register(str(self.agent.jid), self.agent.capabilities)

    def find_candidates(self, search: CapabilitySearch) -> List[Capability]:
        """Return the capabilities matching the search."""
        return self.directory.search(search)

    def update_capabilities(self, capabilities: List[Capability]) -> None:
        """Replace the agent's capabilities in the directory."""
        self.directory.register(str(self.agent.jid), capabilities)

    def delete_agent(self, agent_id: str) -> None:
        """Remove all capabilities of the given agent."""
        self.directory.withdraw(agent_id)

    def withdraw_all_offerings(self) -> None:
        """Remove all capabilities of the owning agent."""
        self.directory.withdraw(str(self.agent.jid))
