# This file was developed with AI assistance.
"""This file is the StateModel adaption for scenario variants (resources, failure models).

Usage example:
    adaption = StateModelAdaption(state_model)
    copy = adaption.duplicate_resource("screen_printer_ws", "screen_printer2_ws")
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from ofact.twin.state_model.entities import PhysicalBody, StationaryResource, Storage
from ofact.twin.state_model.probabilities import NormalDistribution
from ofact.twin.state_model.process_models import ResourceGroup
from ofact.twin.state_model.resource_models import (
    ResourceFailureController,
    ResourceFailureModel,
)

if TYPE_CHECKING:
    from ofact.twin.state_model.probabilities import ProbabilityDistribution
    from ofact.twin.state_model.process_models import TransitionModel


class StateModelAdaption:
    def __init__(self, state_model):
        self._state_model = state_model

    def _get_related_transition_models(self, resource_name: str):
        all_processes = self._state_model.get_all_processes()
        relevant_transition_models_origin = []
        relevant_transition_models_destination = []
        for process in all_processes:
            transition_model: TransitionModel = process.get_transition_model()
            in_origins = bool(
                [
                    possible_origin
                    for possible_origin in transition_model.possible_origins
                    if possible_origin.name == resource_name
                ]
            )
            if in_origins:
                relevant_transition_models_destination.append(transition_model)
            in_destinations = bool(
                [
                    possible_destination
                    for possible_destination in transition_model.possible_destinations
                    if possible_destination.name == resource_name
                ]
            )
            if in_destinations:
                relevant_transition_models_destination.append(transition_model)
        return relevant_transition_models_origin, relevant_transition_models_destination

    def duplicate_resource(
        self,
        source_resource: str,
        new_name: str,
        processes: Optional[list[str]] = None,
    ) -> Any:
        """Duplicate an existing resource and bind the copy into Processes (ADR 0026 rule 4).

        The copy keeps the Entity Type and the attributes of the source
        resource, so the Resource Groups, which list Entity Types, accept it.
        A stationary copy moves with its storages and edges to the nearest free
        area of the plant (E-018 Q13). In the Transition Model of each selected Process it becomes a
        possible origin and / or destination wherever the source resource is one.
        Processes that share such a Transition Model get the copy as well.

        Args:
            source_resource: Static model name of the resource to copy.
            new_name: Static model name of the copy; its display name becomes
                ``"<source name> (<new_name>)"``.
            processes: Static model names of the Processes to bind the copy into;
                ``None`` binds it into every Process that uses the source resource.

        Returns:
            The copy, added to the StateModel.

        Raises:
            ValueError: unknown source resource or Process, a Process that does
                not use the source resource, ``new_name`` already in use, or no
                free area for a stationary copy; the StateModel is unchanged.
        """
        resources = {
            _static_name(r): r
            for r in self._state_model.get_all_resources()
            if _static_name(r)
        }
        source = resources.get(source_resource.lstrip("_"))
        if source is None:
            raise ValueError(f"unknown resource {source_resource!r}")
        if new_name.lstrip("_") in resources:
            raise ValueError(f"resource name {new_name!r} is already in use")
        users = self._transition_models_using(source)
        if processes is None:
            selected = list(users.values())
        else:
            selected = []
            known = {_static_name(p) for p in self._state_model.get_all_processes()}
            for name in processes:
                name = name.lstrip("_")
                if name not in known:
                    raise ValueError(f"unknown process {name!r}")
                if name not in users:
                    raise ValueError(
                        f"process {name!r} does not use resource {source_resource!r}"
                    )
                selected.append(users[name])
        offset = self._free_area_offset(source)

        copy = source.duplicate(external_name=False)
        # display name must differ from any label: the xlsx import resolves a name
        # equal to a label as object reference
        copy.name = f"{source.name} ({new_name.lstrip('_')})"
        copy.external_identifications = {
            **copy.external_identifications,
            "static_model": [f"_{new_name.lstrip('_')}"],
        }
        for transition_model in selected:
            if source in transition_model.possible_origins:
                transition_model.possible_origins.append(copy)
            if source in transition_model.possible_destinations:
                transition_model.possible_destinations.append(copy)
        if isinstance(copy, StationaryResource):
            # like the deserializer: only under its own Entity Type, else exported twice
            self._state_model.add_stationary_resource(copy)
        else:
            self._state_model.add_resource(copy)
        self._register_storages(copy, new_name.lstrip("_"))
        # the copy inherits the working times, not the bookings (E-025 F25)
        for resource in (copy, *_storages_of(copy)):
            plan = getattr(resource, "availability_plan", None)
            if plan is not None:
                plan.remove_bookings()
        if offset is not None:
            _move(copy, offset)
            for storage in _storages_of(copy):
                _move(storage, offset)
        return copy

    def _free_area_offset(self, source) -> Optional[tuple]:
        """Offset to the nearest plant area no other station covers (None: no move).

        Candidates lie on a grid of the source's width / length around the
        source; the first one by distance that stays inside the plant corners and
        does not intersect a stationary resource (storages excluded) wins.
        """
        if not isinstance(source, StationaryResource) or source.position is None:
            return None
        width, length = source.width, source.length
        x, y = source.position
        stations = [
            r.physical_body
            for r in self._state_model.get_all_resources()
            if isinstance(r, StationaryResource)
            and not isinstance(r, Storage)
            and r.position is not None
        ]
        corners = getattr(getattr(self._state_model, "plant", None), "corners", None)
        if corners:
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            rings = int(max(max(xs) - min(xs), max(ys) - min(ys)) // min(width, length))
        else:
            rings = 10
        steps = [
            (i, j)
            for i in range(-rings, rings + 1)
            for j in range(-rings, rings + 1)
            if (i, j) != (0, 0)
        ]
        steps.sort(
            key=lambda s: ((s[0] * width) ** 2 + (s[1] * length) ** 2, -s[0], -s[1])
        )
        for i, j in steps:
            position = (x + i * width, y + j * length)
            if corners and not (
                min(xs) <= position[0] - width / 2
                and position[0] + width / 2 <= max(xs)
                and min(ys) <= position[1] - length / 2
                and position[1] + length / 2 <= max(ys)
            ):
                continue
            body = PhysicalBody(position=position, length=length, width=width)
            if not any(body.check_intersection_base_areas(s) for s in stations):
                return position[0] - x, position[1] - y
        raise ValueError(f"no free area in the plant for a copy of {source.name!r}")

    def _register_storages(self, copy, new_name: str) -> None:
        """Own buffers / storages of the copy with the same initial stock (user, 2026-11-04).

        ``duplicate`` creates new storages and new stored parts that keep the
        static model ids of the source's ones; they get unique ids, point to the
        copy and are added to the StateModel. A duplicated Storage registers its
        own stored parts.
        """
        if isinstance(copy, Storage):
            self._register_parts(copy, new_name)
        for storage in _storages_of(copy):
            label = _static_name(storage) or "storage"
            storage.external_identifications = {
                **storage.external_identifications,
                "static_model": [f"_{new_name}_{label}"],
            }
            storage.name = f"{storage.name} ({new_name})"
            storage.situated_in = copy
            self._register_parts(storage, new_name)
            self._state_model.add_resource(storage)

    def _register_parts(self, storage, new_name: str) -> None:
        """Stored parts of a copied storage: unique ids, situated in it, known."""
        for part in storage.stored_entities:
            part_label = _static_name(part) or "part"
            part.external_identifications = {
                **part.external_identifications,
                "static_model": [f"_{part_label}_{new_name}"],
            }
            if hasattr(part, "situated_in"):
                part.situated_in = storage
            if part.__class__.__name__ == "Part":
                self._state_model.add_part(part)

    def resources_of_entity_type(self, entity_type: Any) -> list:
        """Resources of the StateModel with the given Entity Type."""
        return [
            r
            for r in self._state_model.get_all_resources()
            if r.entity_type is entity_type
        ]

    def move_resource(self, resource_name: str, position: tuple) -> None:
        """Move a stationary resource with its storages and edges to ``position``.

        Raises:
            ValueError: unknown resource.
        """
        resource = self._resource(resource_name)
        offset = (
            position[0] - resource.position[0],
            position[1] - resource.position[1],
        )
        _move(resource, offset)
        for storage in _storages_of(resource):
            _move(storage, offset)

    def processes_of_entity_type(self, entity_type: Any) -> dict:
        """Processes whose Resource Groups contain the Entity Type (ADR 0043).

        Args:
            entity_type: The Entity Type, as main or further resource.

        Returns:
            Process static name -> Process.
        """
        return {
            _static_name(process): process
            for process in self._state_model.get_all_processes()
            if any(
                entity_type in group.resources
                for group in process.get_resource_groups()
            )
        }

    def alternative_resource_findings(
        self, process_name: str, resource_name: str, alternative_name: str
    ) -> list[str]:
        """Findings against an alternative resource for a Process (T-0279).

        Args:
            process_name: Static model name of the Process.
            resource_name: Static model name of a main resource of the Process.
            alternative_name: Static model name of the alternative resource.

        Returns:
            Findings in domain terms; empty if the alternative can be added.
        """
        process = self._process_or_none(process_name)
        if process is None:
            return [f"unknown process {process_name!r}"]
        resource = self._resource_or_none(resource_name)
        alternative = self._resource_or_none(alternative_name)
        findings = []
        if resource is None:
            findings.append(f"unknown resource {resource_name!r}")
        if alternative is None:
            findings.append(f"unknown alternative resource {alternative_name!r}")
        if findings:
            return findings
        group = _main_group(process, resource.entity_type)
        if group is None:
            return [f"{resource.name} is no main resource of {process.name}"]
        if alternative.entity_type is resource.entity_type:
            return [f"{alternative.name} has the same entity type as {resource.name}"]
        if _main_group(process, alternative.entity_type) is not None:
            return [f"{alternative.name} is already a main resource of {process.name}"]
        if _names_entity_type(process, resource.entity_type):
            return [
                f"the transformation or quality model of {process.name} names "
                f"{resource.entity_type.name}; an alternative is not supported"
            ]
        return []

    def add_alternative_resource(
        self, process_name: str, resource_name: str, alternative_name: str
    ) -> ResourceGroup:
        """Let a Process run on an alternative resource too (T-0279).

        The Resource Group whose main resource has the Entity Type of
        ``resource_name`` is copied with that Entity Type swapped for the one of
        ``alternative_name`` and added to the Resource Model; the alternative
        becomes an origin / destination of the Transition Model wherever the
        resource is one. Process time, transformation and quality stay the
        Process's.

        Args:
            process_name: Static model name of the Process.
            resource_name: Static model name of a main resource of the Process.
            alternative_name: Static model name of the alternative resource.

        Returns:
            The new Resource Group.

        Raises:
            ValueError: a finding of ``alternative_resource_findings``; the
                StateModel is unchanged.
        """
        findings = self.alternative_resource_findings(
            process_name, resource_name, alternative_name
        )
        if findings:
            raise ValueError("; ".join(findings))
        process = self._process_or_none(process_name)
        resource = self._resource(resource_name)
        alternative = self._resource(alternative_name)
        source, target = resource.entity_type, alternative.entity_type
        group = _main_group(process, source)

        def swap(entity_types):
            return [target if et is source else et for et in entity_types]

        label = (
            f"_{(_static_name(group) or 'resource').removesuffix('_rg')}"
            f"_{_static_name(alternative)}_rg"
        )
        new_group = ResourceGroup(
            resources=swap(group.resources),
            main_resources=swap(group.main_resources),
            external_identifications={"static_model": [label]},
        )
        resource_model = process.get_resource_model()
        resource_model.resource_groups = resource_model.resource_groups + [new_group]
        transition_model = process.get_transition_model()
        if transition_model is not None:
            for stations in (
                transition_model.possible_origins,
                transition_model.possible_destinations,
            ):
                if resource in stations and alternative not in stations:
                    stations.append(alternative)
        return new_group

    def remove_alternative_resource(
        self, process_name: str, resource_name: str, alternative_name: str
    ) -> None:
        """Take back ``add_alternative_resource`` (T-0279).

        Args:
            process_name: Static model name of the Process.
            resource_name: Static model name of the replaced main resource.
            alternative_name: Static model name of the alternative resource.

        Raises:
            ValueError: unknown Process or resource, or the alternative is no
                main resource of the Process.
        """
        process = self._process_or_none(process_name)
        if process is None:
            raise ValueError(f"unknown process {process_name!r}")
        resource = self._resource(resource_name)
        alternative = self._resource(alternative_name)
        pair = (_static_name(resource), _static_name(alternative))
        if pair not in self.alternative_resources(process_name):
            # groups of the base model stay (T-0279 decision 4)
            raise ValueError(
                f"{alternative.name} is no added alternative for {resource.name} "
                f"in {process.name}"
            )
        group = _main_group(process, alternative.entity_type)
        resource_model = process.get_resource_model()
        resource_model.resource_groups = [
            g for g in resource_model.resource_groups if g is not group
        ]
        transition_model = process.get_transition_model()
        if transition_model is not None:
            for stations in (
                transition_model.possible_origins,
                transition_model.possible_destinations,
            ):
                if resource in stations and alternative in stations:
                    stations.remove(alternative)

    def main_resources(self, process_name: str) -> list:
        """Resources whose Entity Type is a main resource of the Process.

        Args:
            process_name: Static model name or name of the Process.

        Returns:
            The resources, sorted by name; empty for an unknown Process.
        """
        process = self._process_or_none(process_name)
        if process is None:
            return []
        main_types = {
            id(et)
            for group in process.get_resource_model().resource_groups
            for et in group.main_resources
        }
        return sorted(
            (
                r
                for r in self._state_model.get_all_resources()
                if id(r.entity_type) in main_types
            ),
            key=lambda r: str(r.name),
        )

    def alternative_resources(self, process_name: str) -> list[tuple[str, str]]:
        """Alternatives added by ``add_alternative_resource`` (static names).

        Recognised by the label of the added Resource Group
        (``<group>_<alternative>_rg``), so they survive copies and saving.

        Args:
            process_name: Static model name or name of the Process.

        Returns:
            ``(resource, alternative)`` pairs; empty for an unknown Process.
        """
        process = self._process_or_none(process_name)
        if process is None:
            return []
        groups = process.get_resource_model().resource_groups
        transition_model = process.get_transition_model()
        stations = list(getattr(transition_model, "possible_origins", None) or [])
        pairs = []
        for group in groups:
            label = _static_name(group) or ""
            for base in groups:
                prefix = f"{(_static_name(base) or '').removesuffix('_rg')}_"
                if base is group or not label.startswith(prefix):
                    continue
                alternative = self._resource_or_none(
                    label[len(prefix) :].removesuffix("_rg")
                )
                if (
                    alternative is None
                    or not label.endswith("_rg")
                    or alternative.entity_type not in group.main_resources
                ):
                    continue
                for resource in stations:
                    if resource.entity_type in base.main_resources:
                        pairs.append(
                            (_static_name(resource), _static_name(alternative))
                        )
        return pairs

    def _process_or_none(self, process_name: str) -> Any:
        """The Process with the static model name or name, else None."""
        name = (process_name or "").lstrip("_")
        for process in self._state_model.get_all_processes():
            if name in (_static_name(process), process.name):
                return process
        return None

    def _resource_or_none(self, resource_name: str) -> Any:
        try:
            return self._resource(resource_name or "")
        except ValueError:
            return None

    def add_resource(
        self,
        name: str,
        entity_type: str,
        availability_plan: str,
        position: tuple,
        length: float,
        width: float,
        processes: Optional[list[str]] = None,
    ) -> StationaryResource:
        """Add a new stationary resource without template (ADR 0043, kind new_resource).

        The resource is placed in the plant of the StateModel and gets its own copy
        of the given Availability Plan. In the Transition Model of each selected
        Process it becomes a possible origin and / or destination wherever a
        resource of its Entity Type is one.

        Args:
            name: Static model name of the new resource.
            entity_type: Static model name of an existing Entity Type.
            availability_plan: Static model name of the Availability Plan to copy.
            position: Position in the plant.
            length: Length of the resource.
            width: Width of the resource.
            processes: Static model names of the Processes to bind into; ``None``
                binds into every Process whose Resource Groups contain the Entity
                Type (main or further resource).

        Returns:
            The new resource, added to the StateModel.

        Raises:
            ValueError: name in use, unknown Entity Type, Availability Plan or
                Process, a Process without the Entity Type, or an Entity Type whose
                resources are no plain stationary resources (they need a
                template); the StateModel is unchanged.
        """
        name = name.lstrip("_")
        if name in {_static_name(r) for r in self._state_model.get_all_resources()}:
            raise ValueError(f"resource name {name!r} is already in use")
        entity_types = {
            _static_name(e): e for e in self._state_model.get_entity_types()
        }
        resource_entity_type = entity_types.get(entity_type.lstrip("_"))
        if resource_entity_type is None:
            raise ValueError(f"unknown Entity Type {entity_type!r}")
        peers = [
            r
            for r in self._state_model.get_all_resources()
            if r.entity_type is resource_entity_type
        ]
        if any(type(peer) is not StationaryResource for peer in peers):
            raise ValueError(
                f"resources of Entity Type {entity_type!r} need a template "
                "(not plain stationary resources)"
            )
        plans = {
            _static_name(plan): plan
            for plan in self._state_model.get_availability_plans()
            if plan is not None
        }
        plan = plans.get(availability_plan.lstrip("_"))
        if plan is None:
            raise ValueError(f"unknown Availability Plan {availability_plan!r}")
        candidates = self.processes_of_entity_type(resource_entity_type)
        if processes is None:
            selected = list(candidates.values())
        else:
            unknown = [p for p in processes if p.lstrip("_") not in candidates]
            if unknown:
                raise ValueError(
                    f"processes {unknown} do not use Entity Type {entity_type!r}"
                )
            selected = [candidates[p.lstrip("_")] for p in processes]

        own_plan = plan.duplicate()
        own_plan.external_identifications = {"static_model": [f"_{name}_ap"]}
        resource = StationaryResource(
            name=name,
            entity_type=resource_entity_type,
            plant=self._state_model.get_plant(),
            position=tuple(position),
            length=length,
            width=width,
            availability_plan=own_plan,
            external_identifications={"static_model": [f"_{name}"]},
        )
        for process in selected:
            transition_model = process.get_transition_model()
            if transition_model is None:
                continue
            if any(
                r.entity_type is resource_entity_type
                for r in transition_model.possible_origins
            ):
                transition_model.possible_origins.append(resource)
            if any(
                r.entity_type is resource_entity_type
                for r in transition_model.possible_destinations
            ):
                transition_model.possible_destinations.append(resource)
        self._state_model.add_stationary_resource(resource)
        return resource

    def _transition_models_using(self, resource) -> dict:
        """Process static name -> Transition Model that lists ``resource``."""
        users = {}
        for process in self._state_model.get_all_processes():
            transition_model = process.get_transition_model()
            if transition_model is None:
                continue
            if (
                resource in transition_model.possible_origins
                or resource in transition_model.possible_destinations
            ):
                users[_static_name(process)] = transition_model
        return users

    def set_failure_model(
        self,
        resource_name: str,
        mean_time_to_failure: ProbabilityDistribution,
        mean_time_to_repair: ProbabilityDistribution,
    ) -> ResourceFailureController:
        """Give a resource a failure behaviour or replace it (ADR 0036).

        Args:
            resource_name: Static model name of the resource.
            mean_time_to_failure: operating time to the next failure in seconds
                (MTTF); its expected value must be positive.
            mean_time_to_repair: repair duration in seconds (MTTR); its expected
                value must not be negative.

        Returns:
            The new ResourceFailureController of the resource.

        Raises:
            ValueError: unknown resource or invalid distribution; the StateModel is
                unchanged.
        """
        resource = self._resource(resource_name)
        _check_duration(mean_time_to_failure, "mean_time_to_failure", positive=True)
        _check_duration(mean_time_to_repair, "mean_time_to_repair", positive=False)
        label = _static_name(resource)
        model = ResourceFailureModel(
            mean_time_to_failure,
            mean_time_to_repair,
            external_identifications={"static_model": [f"_{label}_rfm"]},
        )
        controller = ResourceFailureController(
            model, external_identifications={"static_model": [f"_{label}_rfc"]}
        )
        resource._resource_failure_controller = controller
        return controller

    def remove_failure_model(self, resource_name: str) -> None:
        """Remove the failure behaviour of a resource; it never fails afterwards.

        Args:
            resource_name: Static model name of the resource.

        Raises:
            ValueError: unknown resource.
        """
        self._resource(resource_name)._resource_failure_controller = None

    def _resource(self, resource_name: str) -> Any:
        """Return the resource with the static model name or raise ValueError."""
        name = resource_name.lstrip("_")
        for resource in self._state_model.get_all_resources():
            if _static_name(resource) == name:
                return resource
        raise ValueError(f"unknown resource {resource_name!r}")

    def duplicate_stationary_resources(self, names: list[str]):
        duplicated_resources = []
        for name in names:
            duplicated_resource = self.duplicate_stationary_resource(name)
            if duplicated_resource is not None:
                duplicated_resources.append(duplicated_resource)

        return duplicated_resources

    def duplicate_stationary_resource(self, name: str):
        resources = (
            self._state_model.get_stationary_resources()
        )  # Get all resources in the state model
        resource = next(
            (r for r in resources if r.name == name), None
        )  # Search for the resource by name

        if resource:
            duplicated_resource = resource.duplicate(
                external_name=True
            )  # Duplicate the resource
            # ToDo: Ensure that additional resources have different positions
            (
                relevant_transition_models_origin,
                relevant_transition_models_destination,
            ) = self._get_related_transition_models(name)
            for transition_model in relevant_transition_models_origin:
                transition_model.possible_origins.append(duplicated_resource)
            for transition_model in relevant_transition_models_destination:
                transition_model.possible_destinations.append(duplicated_resource)
            self._state_model.add_resource(
                duplicated_resource
            )  # Add the resource to the state model
            print(f"Stationary resource {name} added successfully.")
        else:
            duplicated_resource = None
            print(f"Resource {name} not found in the model.")

        return duplicated_resource

    def duplicate_non_stationary_resource(self, names: str):
        duplicated_resources = []
        for name in names:
            resources = self._state_model.get_non_stationary_resources(
                external_name=True
            )  # Get all resources in the state model
            resource = next(
                (r for r in resources if r.name == name), None
            )  # Search for the resource by name

            if resource:
                duplicated_resource = resource.duplicate()  # Duplicate the resource
                (
                    relevant_transition_models_origin,
                    relevant_transition_models_destination,
                ) = self._get_related_transition_models(name)
                for transition_model in relevant_transition_models_origin:
                    transition_model.possible_origins.append(duplicated_resource)
                for transition_model in relevant_transition_models_destination:
                    transition_model.possible_destinations.append(duplicated_resource)
                self._state_model.add_resource(
                    duplicated_resource
                )  # Add the resource to the state model
                print(
                    f"Non-stationary resource {name} added successfully."
                )  # Confirm resource was added

                duplicated_resources.append(duplicated_resource)
            else:
                print(
                    f"Resource {name} not found in the model."
                )  # If resource is not found

        return duplicated_resources

    def remove_stationary_resources(self, names: str):
        for name in names:
            resources = (
                self._state_model.get_all_resources()
            )  # Get all resources in the state model
            resource = next(
                (r for r in resources if r.name == name), None
            )  # Search for the resource by name

            if resource:
                self._state_model.delete_stationary_resource(
                    resource
                )  # Replace with the actual method if necessary
                (
                    relevant_transition_models_origin,
                    relevant_transition_models_destination,
                ) = self._get_related_transition_models(name)
                for transition_model in relevant_transition_models_origin:
                    transition_model.possible_origins.remove(resource)
                for transition_model in relevant_transition_models_destination:
                    transition_model.possible_destinations.remove(resource)
                print(
                    f"Stationary resource {name} removed successfully."
                )  # Confirm removal
            else:
                print(
                    f"Resource {name} not found in the model."
                )  # If resource is not found

    def remove_non_stationary_resources(self, names: str):
        for name in names:
            resources = self._state_model.get_all_resources()
            resource = next((r for r in resources if r.name == name), None)

            if resource:
                (
                    relevant_transition_models_origin,
                    relevant_transition_models_destination,
                ) = self._get_related_transition_models(name)
                for transition_model in relevant_transition_models_origin:
                    transition_model.possible_origins.remove(resource)
                for transition_model in relevant_transition_models_destination:
                    transition_model.possible_destinations.remove(resource)
                self._state_model.delete_non_stationary_resource(resource)
                print(f"Non-stationary resource {name} removed successfully.")
            else:
                print(f"Resource {name} not found.")


def _storages_of(resource) -> list:
    """Storages of a WorkStation (buffers), Warehouse or moving resource; else none."""
    holder = getattr(resource, "_buffer_stations", None) or getattr(
        resource, "_storage_places", None
    )
    if not hasattr(holder, "get_all_storages"):
        return []
    return list(dict.fromkeys(holder.get_all_storages()))


def _move(resource, offset: tuple) -> None:
    """Shift position and entry / exit edges of a stationary resource."""
    dx, dy = offset
    resource.physical_body = resource.physical_body.duplicate(external_name=False)
    resource.position = (resource.position[0] + dx, resource.position[1] + dy)
    resource.entry_edge = [(px + dx, py + dy) for px, py in resource.entry_edge]
    resource.exit_edge = [(px + dx, py + dy) for px, py in resource.exit_edge]


def _check_duration(
    distribution: ProbabilityDistribution, name: str, positive: bool
) -> None:
    """Raise ValueError if the duration distribution cannot describe seconds."""
    if isinstance(distribution, NormalDistribution) and distribution.sigma < 0:
        raise ValueError(f"{name}: sigma must not be negative")
    expected = distribution.get_expected_value()
    if expected is None:
        raise ValueError(f"{name}: distribution without expected value")
    if expected < 0 or (positive and expected == 0):
        limit = "positive" if positive else "not negative"
        raise ValueError(f"{name}: expected value must be {limit}, got {expected}")


def _static_name(obj) -> Optional[str]:
    names = (getattr(obj, "external_identifications", None) or {}).get("static_model")
    return str(names[0]).lstrip("_") if names else None


def _main_group(process, entity_type) -> Optional[ResourceGroup]:
    """The Resource Group of the Process whose main resource has the Entity Type."""
    for group in process.get_resource_model().resource_groups:
        if entity_type in group.main_resources:
            return group
    return None


def _names_entity_type(process, entity_type) -> bool:
    """True if the transformation or quality model of the Process names the type."""
    transformation_model = process.get_transformation_model()
    nodes = list(getattr(transformation_model, "root_nodes", None) or [])
    seen = set()
    while nodes:
        node = nodes.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if getattr(node, "entity_type", None) is entity_type:
            return True
        nodes.extend(getattr(node, "children", None) or [])
    quality_model = process.get_quality_model()
    return any(value is entity_type for value in vars(quality_model).values())


if __name__ == "__main__":
    from pathlib import Path

    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.twin.repository_services.deserialization.order_types import OrderType

    from projects.bicycle_world.settings import PROJECT_PATH1

    print(PROJECT_PATH1)

    # Example usage
    path_to_model = "scenarios/current/models/twin/"
    state_model_file_name = "base_wo_material_supply.pkl"

    state_model_file_path = Path(
        str(PROJECT_PATH1), path_to_model + state_model_file_name
    )
    state_model_generation_settings = {
        "order_generation_from_excel": False,
        "customer_generation_from_excel": True,
        "customer_amount": 5,
        "order_amount": 20,
        "order_type": OrderType.PRODUCT_CONFIGURATOR,
    }
    state_model = deserialize_state_model(
        state_model_file_path,
        persistence_format="pkl",
        deserialization_required=False,
        state_model_generation_settings=state_model_generation_settings,
    )
    state_model_adaption = StateModelAdaption(state_model)

    state_model_adaption.duplicate_stationary_resources(
        ["wheel"]
    )  # Replace "painting" with the resource name you want to add
    state_model_adaption.duplicate_non_stationary_resource(["Main Part AGV 1"])

    state_model_adaption.remove_stationary_resources(
        ["wheel"]
    )  # Replace "painting" with the resource name you want to add
    state_model_adaption.remove_non_stationary_resources(["Main Part AGV 1"])
