# basic_elements.py


import ast
import inspect
import textwrap
from typing import get_type_hints, get_origin, get_args, Union, Optional, Any
from datetime import datetime
from enum import Enum


def _get_own_assigned_params(cls: type) -> set[str]:
    try:
        source = inspect.getsource(cls.__init__)
        source = textwrap.dedent(source)
        tree = ast.parse(source)
    except (OSError, TypeError, IndentationError):
        return set()

    init_params = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}
    own_params: set[str] = set()

    for node in ast.walk(tree):
        # ── normale Zuweisung: self.x = param ──────────────────────────
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    if (
                        isinstance(node.value, ast.Name)
                        and node.value.id in init_params
                    ):
                        own_params.add(node.value.id)

        # ── annotierte Zuweisung: self.x: Type = param  ← NEU ──────────
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and node.value is not None
            ):
                if isinstance(node.value, ast.Name) and node.value.id in init_params:
                    own_params.add(node.value.id)

    return own_params


def _unwrap_optional(hint):
    if get_origin(hint) is Union:
        non_none = [a for a in get_args(hint) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return hint


def _infer_category(hint) -> Optional[str]:
    hint = _unwrap_optional(hint)
    if hint is Any:
        return None
    origin = get_origin(hint)

    if hint is datetime:
        return "datetime"
    if origin is list:
        inner_args = get_args(hint)
        if inner_args:
            inner = _unwrap_optional(inner_args[0])
            if isinstance(inner, type) and issubclass(inner, DigitalTwinObject):
                return "list"
    if origin is dict:
        return "dict"
    if isinstance(hint, type):
        if issubclass(hint, DigitalTwinObject):
            return "object"
        if issubclass(hint, Enum):
            return "enum"
    return None


def derive_for_class(cls: type) -> dict[str, list[str]]:
    """
    Leitet further_serialization nur aus Attributen ab, die im eigenen __init__
    explizit als self.x = param gesetzt werden.
    Schließt Durchreich-Parameter an super().__init__() aus.
    """
    try:
        hints = get_type_hints(cls.__init__)
    except Exception:
        hints = {k: v for k, v in cls.__init__.__annotations__.items() if k != "return"}

    # Nur Parameter, die im eigenen __init__ wirklich gesetzt werden
    own_params = _get_own_assigned_params(cls)

    result: dict[str, list[str]] = {}
    for param_name, hint in hints.items():
        if param_name in ("self", "return"):
            continue
        # ← Nur eigene Attribute berücksichtigen
        if param_name not in own_params:
            continue

        category = _infer_category(hint)
        if category is None:
            continue

        attr_name = f"_{param_name}" if hasattr(cls, f"_{param_name}") else param_name
        result.setdefault(category, []).append(attr_name)

    return result


def derive_further_serialization(cls: type) -> dict[str, list[str]]:
    """
    Automatically derive the further_serialization entry for a single class
    by inspecting its __init__ type hints.

    Limitations
    -----------
    - list_of_tuples: not detectable from type hints alone → must be added manually
    - storage_places: custom logic → must be added manually
    - Private attributes (_name) are mapped from the init param name (name)
      using the existing get_clean_attribute_name convention

    Parameters
    ----------
    cls: a DigitalTwinObject subclass to inspect

    Returns
    -------
    dict mapping serialization category → list of attribute names
    """
    try:
        # get_type_hints resolves string annotations (ForwardRef) at runtime
        hints = get_type_hints(cls.__init__)
    except Exception:
        # fallback: use raw annotations if resolution fails (TYPE_CHECKING guards)
        hints = {k: v for k, v in cls.__init__.__annotations__.items() if k != "return"}

    result: dict[str, list[str]] = {}

    for param_name, hint in hints.items():
        if param_name in ("self", "return"):
            continue

        category = _infer_category(hint)
        if category is None:
            continue

        # respect private attribute naming convention: param → _param if attribute is private
        attr_name = param_name
        if hasattr(cls, f"_{param_name}"):
            attr_name = f"_{param_name}"

        result.setdefault(category, []).append(attr_name)

    return result


def build_further_serialization_auto(
    classes: list[type],
    manual_overrides: dict[str, dict] = None,
) -> dict[str, dict]:

    result = {}

    for cls in classes:
        derived = derive_for_class(cls)  # ← war: derive_further_serialization(cls)
        if derived:
            result[cls.__name__] = derived

    # apply manual overrides / additions
    if manual_overrides:
        for class_name, override in manual_overrides.items():
            if class_name not in result:
                result[class_name] = {}
            for category, attrs in override.items():
                existing = result[class_name].setdefault(category, [])
                for attr in attrs:
                    if attr not in existing:
                        existing.append(attr)

    return result


# compare_serialization.py
"""
Vergleicht das statische further_serialization-Dict mit dem auto-abgeleiteten Dict.
Führe dieses Skript direkt aus: python compare_serialization.py
"""
from __future__ import annotations

from typing import Optional


# ── statisches Dict aus serialization.py ──────────────────────────────────────
STATIC = {
    "DigitalTwinObject": {"object": ["_domain_specific_attributes"]},
    "DomainSpecificAttributes": {
        "dict": ["type_", "cross_domain_attributes_definition", "attributes"]
    },
    "Plant": {"datetime": ["current_time"]},
    "EntityType": {"object": ["entity_type", "super_entity_type"]},
    "Entity": {
        "object": [
            "_situated_in",
            "_entity_type",
            "_process_execution",
            "dynamic_attributes",
        ]
    },
    "Part": {"object": ["part_of"], "list": ["parts"]},
    "Resource": {
        "object": ["plant", "_availability_plan", "_physical_body", "equipment_of"],
        "list": ["equipments"],
    },
    "StationaryResource": {"object": ["_efficiency"]},
    "Storage": {"list": ["stored_entities"], "object": ["allowed_entity_type"]},
    "WorkStation": {"storage_places": ["_buffer_stations"]},
    "Warehouse": {"storage_places": ["_storage_places"]},
    "ConveyorBelt": {
        "object": ["origin", "destination"],
        "list": ["entities_on_transport", "allowed_entity_types"],
    },
    "NonStationaryResource": {"storage_places": ["_storage_places"]},
    "ActiveMovingResource": {"object": ["speed"]},
    "ResourceController": {"object": ["_resource_model"]},
    "ProcessTimeController": {"object": ["_process_time_model"]},
    "TransitionController": {"object": ["_transition_model"]},
    "QualityController": {"object": ["_quality_model"]},
    "TransformationController": {"object": ["_transformation_model"]},
    "Process": {
        "object": [
            "group",
            "_lead_time_controller",
            "_quality_controller",
            "_resource_controller",
            "_transition_controller",
            "_transformation_controller",
        ]
    },
    "ValueAddedProcess": {
        "object": ["feature"],
        "list": ["successors"],
        "list_of_tuples": ["predecessors"],
    },
    "ResourceGroup": {"list": ["resources", "main_resources"]},
    "ResourceModel": {"list": ["_resource_groups"]},
    "TransitionModel": {"list": ["_possible_origins", "_possible_destinations"]},
    "EntityTransformationNode": {
        "object": ["entity_type"],
        "list": ["parents", "children"],
        "enum": ["transformation_type", "io_behaviour"],
    },
    "TransformationModel": {"list": ["_root_nodes"]},
    "FeatureCluster": {"object": ["product_class"]},
    "Feature": {"object": ["feature_cluster", "selection_probability_distribution"]},
    "Order": {
        "object": ["feature", "customer", "dynamic_attributes"],
        "dict": ["feature_process_execution_match"],
        "list": [
            "products",
            "product_classes",
            "features_completed",
            "features_requested",
            "_process_executions",
        ],
        "datetime": [
            "order_date",
            "release_date_planned",
            "release_date_actual",
            "start_time_planned",
            "start_time_actual",
            "end_time_planned",
            "end_time_actual",
            "delivery_date_requested",
            "delivery_date_planned",
            "delivery_date_actual",
        ],
    },
    "StateModel": {},
    "ProcessExecution": {
        "object": [
            "process",
            "_main_resource",
            "_origin",
            "_destination",
            "_order",
            "_connected_process_execution",
        ],
        "list_of_tuples": ["_parts_involved", "_resources_used"],
        "datetime": ["_executed_start_time", "_executed_end_time"],
        "enum": ["_event_type"],
    },
}


# ── Comparing-Logic ──────────────────────────────────────────────────────────


def compare(static: dict, auto: dict) -> None:
    all_classes = sorted(set(static) | set(auto))

    only_in_static = []
    only_in_auto = []
    differ = []
    match_ = []

    for cls_name in all_classes:
        s = static.get(cls_name, {})
        a = auto.get(cls_name, {})

        if not s and not a:
            continue
        if s and not a:
            only_in_static.append(cls_name)
            continue
        if a and not s:
            only_in_auto.append(cls_name)
            continue

        # beide vorhanden – Attribute vergleichen
        all_cats = sorted(set(s) | set(a))
        diffs = {}
        for cat in all_cats:
            s_attrs = set(s.get(cat, []))
            a_attrs = set(a.get(cat, []))
            only_s = s_attrs - a_attrs
            only_a = a_attrs - s_attrs
            if only_s or only_a:
                diffs[cat] = {"nur_static": sorted(only_s), "nur_auto": sorted(only_a)}

        if diffs:
            differ.append((cls_name, diffs))
        else:
            match_.append(cls_name)

    # ── Ausgabe ───────────────────────────────────────────────────────────────
    SEP = "─" * 70

    print(f"\n{SEP}")
    print(f"  ✅  ÜBEREINSTIMMEND  ({len(match_)} Klassen)")
    print(SEP)
    for cls_name in match_:
        print(f"  {cls_name}")

    print(f"\n{SEP}")
    print(f"  ⚠️   NUR IM STATISCHEN DICT  ({len(only_in_static)} Klassen)")
    print(SEP)
    for cls_name in only_in_static:
        print(f"  {cls_name:30s}  →  {static[cls_name]}")

    print(f"\n{SEP}")
    print(f"  🤖  NUR AUTO-ABGELEITET  ({len(only_in_auto)} Klassen)")
    print(SEP)
    for cls_name in only_in_auto:
        print(f"  {cls_name:30s}  →  {auto[cls_name]}")

    print(f"\n{SEP}")
    print(f"  🔀  UNTERSCHIEDE  ({len(differ)} Klassen)")
    print(SEP)
    for cls_name, diffs in differ:
        print(f"\n  📦 {cls_name}")
        for cat, diff in diffs.items():
            if diff["nur_static"]:
                print(f"     [{cat}]  nur static : {diff['nur_static']}")
            if diff["nur_auto"]:
                print(f"     [{cat}]  nur auto   : {diff['nur_auto']}")

    print(f"\n{SEP}")
    print(
        f"  ZUSAMMENFASSUNG: {len(match_)} match | {len(differ)} differ | "
        f"{len(only_in_static)} only-static | {len(only_in_auto)} only-auto"
    )
    print(SEP)


# ── Entry-Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from ofact.twin.state_model.model import state_model_classes
    from ofact.twin.state_model.basic_elements import build_further_serialization_auto

    _manual_overrides = {
        "WorkStation": {"storage_places": ["_buffer_stations"]},
        "Warehouse": {"storage_places": ["_storage_places"]},
        "NonStationaryResource": {"storage_places": ["_storage_places"]},
        "ValueAddedProcess": {"list_of_tuples": ["predecessors"]},
        "ProcessExecution": {"list_of_tuples": ["_parts_involved", "_resources_used"]},
        "DomainSpecificAttributes": {
            "dict": ["type_", "cross_domain_attributes_definition", "attributes"]
        },
        "Order": {"dict": ["feature_process_execution_match"]},
    }

    # replaces the static `further_serialization` dict
    AUTO = build_further_serialization_auto(
        classes=state_model_classes,
        manual_overrides=_manual_overrides,
    )

    compare(STATIC, AUTO)
