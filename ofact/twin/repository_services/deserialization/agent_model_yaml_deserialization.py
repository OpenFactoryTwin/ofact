"""
#############################################################
YAML-based agent model deserialization.

Only `preferences.accepted_time_horizont` must be set manually.
All EntityPreference objects are auto-generated from the `resources`
list of each agent entry.

Typical usage
-------------
    from ofact.twin.repository_services.deserialization.agent_mapping import MapperMethods
    from ofact.twin.repository_services.deserialization.agent_model_yaml_deserialization import (
        AgentsModelYamlDeserialization,
    )

    MapperMethods(state_model, empty_agents_model, change_handler)
    deserializer = AgentsModelYamlDeserialization(
        config_path=Path("agents_config.yaml"),
        state_model=state_model,
        empty_agents_model=empty_agents_model,
        change_handler=change_handler,
    )
    agents_model  = deserializer.get_agents_model()
#############################################################
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from ofact.twin.agent_control.behaviours.planning.tree.preference import (
    EntityPreference,
)
from ofact.twin.agent_control.information_desk import InformationServiceAgent
from ofact.twin.agent_control.model import AgentsModel
from ofact.twin.agent_control.order import (
    OrderDigitalTwinAgent,
    OrderPoolDigitalTwinAgent,
)
from ofact.twin.agent_control.resource import (
    WorkStationAgent,
    WarehouseAgent,
    TransportAgent,
    ResourceDigitalTwinAgent,
)
from ofact.twin.agent_control.scheduling_coordinator import SchedulingCoordinatorAgent
from ofact.twin.repository_services.deserialization.agent_mapping import MapperMethods
from ofact.twin.state_model.basic_elements import get_clean_attribute_name
from ofact.twin.state_model.entities import (
    ActiveMovingResource,
    StoragePlaces,
    Warehouse,
    WorkStation,
)

if TYPE_CHECKING:
    from ofact.twin.agent_control.organization import Agents
    from ofact.twin.change_handler.change_handler import ChangeHandler
    from ofact.twin.state_model.model import StateModel


# ── Agent-Typ-Mapping ─────────────────────────────────────────────────────────
_AGENT_TYPE_MAP: dict[str, type] = {
    "OrderPoolAgent": OrderPoolDigitalTwinAgent,
    "OrderAgent": OrderDigitalTwinAgent,
    "WorkStationAgent": WorkStationAgent,
    "WarehouseAgent": WarehouseAgent,
    "TransportAgent": TransportAgent,
    "SchedulingCoordinatorAgent": SchedulingCoordinatorAgent,
    "InformationServiceAgent": InformationServiceAgent,
}


def _objs_by_class(agents: dict, cls: type) -> dict:
    return {k: v for k, v in agents.items() if isinstance(v, cls)}


# ── Main class ────────────────────────────────────────────────────────────────


def combine_all_objects(d1, *dicts) -> dict[str, object]:
    """Combines dicts"""
    if not dicts:
        return d1
    else:
        for d_ in dicts:
            d1.update(d_)
        return d1


class AgentsModelYamlDeserialization:
    """
    Creates the full agents model from a YAML configuration file.

    Preference generation logic
    ---------------------------
    For every resource label listed under an agent's `resources`:
      1.  One primary   EntityPreference([resource_obj])
      2.  One combined  EntityPreference([*buffer_storages])   (WorkStation)
                    or  EntityPreference([*storage_places])    (Warehouse / AGV)
    The `accepted_time_horizont` value comes exclusively from the YAML key
    `preferences.accepted_time_horizont`.
    """

    def __init__(
        self,
        config_path: str | Path,
        state_model: StateModel,
        empty_agents_model: Agents,
        change_handler: ChangeHandler,
    ) -> None:
        self._state_model = state_model
        self._change_handler = change_handler
        self._organization = empty_agents_model

        # ── initialize MapperMethods (class-level state) ──────────────────
        MapperMethods(state_model, empty_agents_model, change_handler)

        # ── load YAML ─────────────────────────────────────────────────────
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        xmpp_cfg = cfg.get("xmpp", {})
        self._password = xmpp_cfg.get("password", "LCtBjPge9y6fCyjb")
        self._ip_address = xmpp_cfg.get("ip_address", "127.0.0.1")

        prefs_cfg = cfg.get("preferences", {})
        self._accepted_time_horizont: float = float(
            prefs_cfg.get("accepted_time_horizont", 600)
            if isinstance(prefs_cfg, dict)
            else 600
        )

        self._explicit_address_book: dict[str, str] = cfg.get("address_book", {})

        # ── build label → state-model-object lookup ───────────────────────
        self._lbl2obj: dict[str, object] = self._build_label_lookup()

        # ── create all agents ─────────────────────────────────────────────
        self._all_agents: dict[str, object] = {}
        self._build_all_agents(cfg.get("agents", []))

        # ── categorize by agent class ─────────────────────────────────────
        self.order_pool_agents = _objs_by_class(
            self._all_agents, OrderPoolDigitalTwinAgent
        )
        self.order_agents = _objs_by_class(self._all_agents, OrderDigitalTwinAgent)
        self.resource_agents = _objs_by_class(
            self._all_agents, ResourceDigitalTwinAgent
        )
        self.work_station_agents = _objs_by_class(self._all_agents, WorkStationAgent)
        self.warehouse_agents = _objs_by_class(self._all_agents, WarehouseAgent)
        self.transport_agents = _objs_by_class(self._all_agents, TransportAgent)
        self.coordinator_agents = _objs_by_class(
            self._all_agents, SchedulingCoordinatorAgent
        )
        self.information_service_agents = _objs_by_class(
            self._all_agents, InformationServiceAgent
        )

        self._agents = combine_all_objects(
            self.order_pool_agents,
            self.order_agents,
            self.resource_agents,
            self.work_station_agents,
            self.warehouse_agents,
            self.transport_agents,
            self.coordinator_agents,
            self.information_service_agents,
        )
        # ── wire up organization ──────────────────────────────────────────
        agents = {}
        for agent_name, agent_object in self._agents.items():
            agents.setdefault(agent_object.__class__, []).append(agent_object)
        self._organization.agents = agents

        # ── build AgentsModel ─────────────────────────────────────────────
        self._agents_model = AgentsModel(
            order_pool_agents=self.order_pool_agents,
            order_agents=self.order_agents,
            resource_agents=self.resource_agents,
            work_station_agents=self.work_station_agents,
            warehouse_agents=self.warehouse_agents,
            transport_agents=self.transport_agents,
            scheduling_coordinator_agents=self.coordinator_agents,
            information_service_agents=self.information_service_agents,
        )
        self._agents_model.update_agent_model_through_state_model(self._state_model)

        print("[YAML Agents] Agents model created successfully.")

    # ── public API ────────────────────────────────────────────────────────────

    def get_agents(self):
        return self._organization

    # ── internal helpers ──────────────────────────────────────────────────────

    def _build_label_lookup(self) -> dict[str, object]:
        """
        Builds {clean_label → dt_object} for all resources, entity types
        and processes that carry a 'static_model' external identification.
        """
        lookup: dict[str, object] = {}
        candidates = (
            self._state_model.get_all_resources()
            + self._state_model.get_entity_types()
            + self._state_model.get_all_processes()
        )
        for obj in candidates:
            ext = getattr(obj, "external_identifications", None) or {}
            for raw in ext.get("static_model", []):
                lookup[get_clean_attribute_name(raw)] = obj
        return lookup

    def _resolve(self, label: str) -> object | None:
        obj = self._lbl2obj.get(label)
        if obj is None:
            print(f"[YAML Agents] WARNING: '{label}' not found in state model.")
        return obj

    def _resolve_list(self, labels: list[str]) -> list:
        return [obj for lbl in labels if (obj := self._resolve(lbl)) is not None]

    # ── address book ─────────────────────────────────────────────────────────

    def _build_global_address_book(self, agent_entries: list[dict]) -> dict:
        book: dict = {}

        for entry in agent_entries:
            agent_name = entry.get("name", entry.get("label", ""))

            for lbl in entry.get("resources", []):
                obj = self._lbl2obj.get(lbl)

                # 1. Resource-object as Key (String-Fallback if not found)
                book[obj if obj is not None else lbl] = agent_name

                if obj is None:
                    continue

                # 2. EntityType of the Resources as Key → Object, no String!
                et = getattr(obj, "entity_type", None)
                if et is not None:
                    book[et] = agent_name

                # 3. StoragePlace-EntityTypes als Keys
                for storage in self._collect_storages(obj):
                    sp_et = getattr(storage, "allowed_entity_type", None)
                    if sp_et is not None:
                        book[sp_et] = agent_name

            # Self-reference: Agent-Name remains String-Key
            book[agent_name] = agent_name

        return book

    # ── process resolution ────────────────────────────────────────────────────

    def _resolve_processes(self, raw: dict) -> dict:
        """
        {'transport_processes': ['label', ...], 'loading_processes': [...]}
          →
        {'transport_processes': [ProcessObj, ...], 'loading_processes': [...]}
        """
        return {key: self._resolve_list(labels) for key, labels in raw.items()}

    # ── preference auto-generation ────────────────────────────────────────────

    def _auto_generate_preferences(
        self, resource_labels: list[str]
    ) -> list[EntityPreference]:
        """
        For each resource label:
          1. Primary preference  → EntityPreference([resource_obj])
          2. Storage preference  → EntityPreference([*buffer_stations / *storage_places])
             (deduplicated, one combined preference per agent)
        """
        preferences: list[EntityPreference] = []
        storage_objects: list = []

        for lbl in resource_labels:
            obj = self._lbl2obj.get(lbl)
            if obj is None:
                continue

            # 1. primary preference
            preferences.append(
                EntityPreference(
                    reference_objects=[obj],
                    accepted_time_horizont=self._accepted_time_horizont,
                )
            )

            # collect storages for the combined storage preference
            storage_objects.extend(self._collect_storages(obj))

        # 2. combined (deduplicated) storage preference
        if storage_objects:
            seen: set[int] = set()
            unique = [
                s for s in storage_objects if id(s) not in seen and not seen.add(id(s))
            ]
            preferences.append(
                EntityPreference(
                    reference_objects=unique,
                    accepted_time_horizont=self._accepted_time_horizont,
                )
            )

        return preferences

    @staticmethod
    def _collect_storages(resource: object) -> list:
        """
        Returns the Storage objects from a resource's internal StoragePlaces:
          - WorkStation         → _buffer_stations
          - Warehouse / AMR     → _storage_places
          - everything else     → []
        """
        if isinstance(resource, WorkStation):
            attr = "_buffer_stations"
        elif isinstance(resource, (Warehouse, ActiveMovingResource)):
            attr = "_storage_places"
        else:
            return []

        sp: StoragePlaces | None = getattr(resource, attr, None)
        if sp is None:
            return []

        storage_dict = getattr(sp, "_storage_places", None)
        if not isinstance(storage_dict, dict):
            return []

        storages: list = []
        for items in storage_dict.values():
            if isinstance(items, list):
                storages.extend(items)
        return storages

    # ── agent instantiation ───────────────────────────────────────────────────

    @staticmethod
    def _filter_kwargs(cls: type, kwargs: dict) -> dict:
        """Keep only kwargs that the class constructor actually accepts."""
        valid = set(inspect.signature(cls).parameters)
        return {k: v for k, v in kwargs.items() if k in valid}

    def _build_all_agents(self, agent_entries: list[dict]) -> None:
        """
        Main loop: creates one (or more, if amount > 1) agent per YAML entry.
        Preferences are fully auto-generated; no manual preference config needed.
        """
        address_book = self._build_global_address_book(agent_entries)
        address_book.update(self._explicit_address_book)

        # Pre-compute global provider values (same for all agents)
        process_provider = MapperMethods.determine_process_provider(True)
        entity_provider = MapperMethods.determine_entity_provider(True)
        transport_provider = MapperMethods.determine_transport_provider(True)
        value_added_procs = MapperMethods.determine_value_added_processes(True)
        order_pool = MapperMethods.get_order_pool(True)

        for entry in agent_entries:
            cls_name = entry.get("type", "")
            cls = _AGENT_TYPE_MAP.get(cls_name)
            if cls is None:
                print(f"[YAML Agents] Unknown agent type '{cls_name}', skipping.")
                continue

            label = entry.get("label", "")
            name = entry.get("name", label)
            amount = int(entry.get("amount", 1))

            # ── base kwargs (shared by all agent types) ───────────────────
            kwargs: dict = {
                "name": name,
                "password_xmpp_server": self._password,
                "ip_address_xmpp_server": self._ip_address,
                "state_model": self._state_model,
                "organization": self._organization,
                "change_handler": self._change_handler,
                "address_book": address_book,
                "process_provider": process_provider,
                "entity_provider": entity_provider,
                "transport_provider": transport_provider,
                "value_added_processes": value_added_procs,
                "order_pool": order_pool,
            }

            # ── processes ────────────────────────────────────────────────
            if "processes" in entry:
                kwargs["processes"] = self._resolve_processes(entry["processes"])

            # ── resources + auto-preferences + possible_processes ─────────
            resource_labels: list[str] = entry.get("resources", [])
            if resource_labels:
                kwargs["resources"] = self._resolve_list(resource_labels)
                kwargs["preferences"] = self._auto_generate_preferences(resource_labels)
                kwargs["possible_processes"] = (
                    MapperMethods.determine_possible_processes(resource_labels)
                )

            # ── entity_type_to_store (WarehouseAgent only) ────────────────
            if "entity_types_to_store" in entry:
                raw = entry["entity_types_to_store"]
                kwargs["entity_types_to_store"] = self._resolve_list(raw) if raw else []

            # ── instantiate ───────────────────────────────────────────────
            filtered = self._filter_kwargs(cls, kwargs)
            try:
                agent = cls(**filtered)
            except Exception as exc:
                print(f"[YAML Agents] ERROR creating '{label}' ({cls_name}): {exc}")
                raise

            self._all_agents[(cls_name, label)] = agent

            # ── duplicate if amount > 1 ───────────────────────────────────────────────────
            for idx in range(1, amount):
                dup = agent.duplicate(external_name=False)
                dup.adapt_duplicate(idx)
                self._all_agents[(cls_name, f"{label}{idx}")] = dup
