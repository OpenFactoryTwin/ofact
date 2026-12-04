"""
agent_model_adaption.py  –  YAML-based version
#############################################################
Replaces the Excel-based AgentModelAdaption.

Key simplification: address_book, preferences and possible_processes
are all auto-generated at runtime by AgentsModelYamlDeserialization.
→ Only the `resources` list per agent entry needs to be touched.
#############################################################
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from ofact.twin.state_model.basic_elements import get_clean_attribute_name

if TYPE_CHECKING:
    from ofact.twin.state_model.model import StateModel


class AgentModelAdaption:
    """
    Modifies agents_config.yaml to add or remove resource labels.

    Because address_book, preferences and possible_processes are all
    auto-generated at deserialisation time, only the `resources` list
    inside each relevant agent entry needs to be updated here.
    """

    def __init__(self, state_model: StateModel, config_path: str | Path) -> None:
        self._state_model = state_model
        self._config_path = Path(config_path)

        with open(self._config_path, "r", encoding="utf-8") as fh:
            self._cfg: dict = yaml.safe_load(fh)

    # ── public API ────────────────────────────────────────────────────────────

    def add_duplicated_resources(
        self,
        reference_name: str,
        new_resource_object,
        _new_process_st=None,  # kept for API compatibility; unused in YAML path
    ) -> Path:
        """
        Add a duplicate of *reference_name* to the YAML config.

        Parameters
        ----------
        reference_name : str
            Human-readable **name** (not label) of the original resource,
            e.g. ``"wheel"``.
        new_resource_object :
            Already-duplicated resource returned by StateModelAdaption.
            Its ``external_identifications["static_model"]`` is used to
            derive the new YAML label; falls back to an auto-generated name.
        _new_process_st : ignored
            Kept for backward-compatibility with the old Excel signature.

        Returns
        -------
        Path
            Path of the newly written (timestamped) YAML file.
        """
        # ── resolve original label ────────────────────────────────────────────
        resources = self._state_model.get_all_resources()
        original = next((r for r in resources if r.name == reference_name), None)
        if original is None:
            raise ValueError(f"Resource '{reference_name}' not found in state model.")

        original_label = original.get_static_model_id()[1:]  # e.g. "wheel_as"
        new_label = self._derive_label(original_label, new_resource_object)

        print(f"[Adaption] Adding '{new_label}'  (copy of '{original_label}')")

        # ── patch every agent that owns the original resource ─────────────────
        cfg = deepcopy(self._cfg)
        for entry in cfg.get("agents", []):
            res: list[str] = entry.get("resources", [])
            if original_label in res and new_label not in res:
                res.append(new_label)
                entry["resources"] = res
                print(f"  ✓  agent '{entry.get('label')}': appended '{new_label}'")

        self._cfg = cfg
        return self._save(suffix="added")

    def delete_resource(self, resource_label: str) -> Path:
        """
        Remove *resource_label* from every agent's resources list.

        Parameters
        ----------
        resource_label : str
            The YAML label (static_model id **without** leading ``_``) of
            the resource to remove, e.g. ``"wheel_as0"``.

        Returns
        -------
        Path
            Path of the newly written (timestamped) YAML file.
        """
        cfg = deepcopy(self._cfg)
        found = False

        for entry in cfg.get("agents", []):
            res: list[str] = entry.get("resources", [])
            if resource_label in res:
                res.remove(resource_label)
                entry["resources"] = res
                found = True
                print(f"  ✓  agent '{entry.get('label')}': removed '{resource_label}'")

        if not found:
            print(
                f"[Adaption] WARNING: '{resource_label}' not found in any "
                f"agent's resources list – YAML unchanged."
            )
        else:
            self._cfg = cfg

        return self._save(suffix="deleted")

    def get_config(self) -> dict:
        """Return a deep-copy of the current (in-memory) YAML config dict."""
        return deepcopy(self._cfg)

    # ── internal helpers ──────────────────────────────────────────────────────

    def _derive_label(self, original_label: str, new_resource_object) -> str:
        """
        Derive the YAML label for the new (duplicate) resource.

        Priority
        --------
        1. ``external_identifications["static_model"]`` on the new object
           (set by StaticStateModelDeserialization / StateModelAdaption).
        2. Auto-generated: ``<original_label>_copy_N`` where N is the
           first integer not already present in any agent's resources list.
        """
        ext = getattr(new_resource_object, "external_identifications", None) or {}
        for raw in ext.get("static_model", []):
            candidate = get_clean_attribute_name(raw)
            if candidate and candidate != original_label:
                return candidate

        # Collect all labels already in the YAML
        existing: set[str] = set()
        for entry in self._cfg.get("agents", []):
            existing.update(entry.get("resources", []))

        base = f"{original_label}_copy"
        i = 1
        while f"{base}_{i}" in existing:
            i += 1
        return f"{base}_{i}"

    def _save(self, suffix: str = "modified") -> Path:
        """Write the current config to a timestamped YAML file next to the original."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._config_path.with_name(
            f"{self._config_path.stem}_{suffix}_{ts}.yaml"
        )
        with open(out_path, "w", encoding="utf-8") as fh:
            yaml.dump(
                self._cfg,
                fh,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )
        print(f"[Adaption] Saved → {out_path}")
        return out_path


# ── standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )
    from ofact.planning_services.scenario_generation.state_model_adaption import (
        StateModelAdaption,
    )
    from ofact.paths import PROJECTS_DIR
    PROJECT_PATH = Path(f"{str(PROJECTS_DIR)}/bicycle_world")
    config_path = PROJECT_PATH / "scenarios/current/models/agents/agents_config.yaml"

    state_model = deserialize_state_model(
        PROJECT_PATH / "scenarios/current/models/twin/base_wo_material_supply.pkl",
        persistence_format="pkl",
        deserialization_required=False,
    )

    state_model_adaption = StateModelAdaption(state_model)
    duplicated_workstation = state_model_adaption.duplicate_stationary_resources(
        ["wheel"]
    )

    adaption = AgentModelAdaption(state_model, config_path)
    new_path = adaption.add_duplicated_resources("wheel", duplicated_workstation)
    print("New YAML config →", new_path)
