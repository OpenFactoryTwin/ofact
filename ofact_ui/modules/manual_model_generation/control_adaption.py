# SPDX-License-Identifier: Apache-2.0
# This file was developed with AI assistance.
"""MAD pipeline control — ``ControlAdaption`` (ADR 0006, per-pipeline).

This file is the manual_model_generation control variant. MAD is a synchronous,
single-operation editing pipeline (load → edit → apply → save) — no
multi-step orchestration, no polling, no threaded execution. The
``ControlAdaption`` singleton owns the loaded state model and the
form parameters submitted by the Dash ParameterForm.

Per ADR 0006, ``get_state_model`` returns the MAD-owned state model if
one was loaded via ``init`` or ``load_state_model``; otherwise it
delegates to ``control_generation`` so MAD callbacks can read the
active MG state model when MAD runs embedded in the ``From Data`` view.

Persistence supports both ``models/state`` formats: ``.pkl`` files are read
with ``StateModel.from_pickle`` and written back with ``StateModel.to_pickle``;
``.xlsx`` files are read with the repository-level ``deserialize_state_model``
(``deserialization_required=True`` — imports exactly what the sheets contain,
customers and orders included, without the planning-service generation
semantics and without writing a pickle sidecar) and written back with
``serialize_state_model``. The Excel export is destructive
(``StaticModelStateModelSerialization`` calls ``set_implicit_objects_explicit``
followed by ``delete_explicit_objects``), so it runs on a fresh copy loaded
from a temporary pickle — the live in-memory model stays untouched and
remains editable after every save.

Usage example:
    from ofact_ui.modules.manual_model_generation.control_adaption import control_adaption

    control_adaption.load_state_model("project/models/state/model.pkl")
    state_model = control_adaption.get_state_model()
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from ofact_ui.modules.shared.control.base import PipelineControl


class ControlAdaption(PipelineControl):
    """MAD pipeline control — synchronous load/edit/save (ADR 0006).

    Attributes:
        _state_model: Loaded state model, or ``None`` before ``init``.
        _params: Last submitted form parameters (``{"class", "parameters"}``).
        _project_path: Resolved project directory, or ``None``.
        _config_path: Resolved config path, or ``None``.
        _source_file_path: State model file (``.pkl``/``.xlsx``) the model
            was loaded from, or ``None``; ``store_results`` writes back to
            it in the file's own format.
        _status: ``"idle"`` or ``"applied"``.
    """

    def __init__(self) -> None:
        self._state_model: Any | None = None
        self._params: dict[str, Any] = {}
        self._project_path: str | None = None
        self._config_path: str | None = None
        self._source_file_path: str | None = None
        self._status: str = "idle"

    def init(self, config_path: str, project_path: str) -> str:
        """Load the project's ``generated_model`` state model.

        Prefers ``generated_model.pkl`` and falls back to
        ``generated_model.xlsx`` if no pickle exists — mirroring the
        historic planning-service init behaviour.

        Args:
            config_path: Path to the pipeline configuration file (unused by
                MAD; kept for interface compliance).
            project_path: Path to the project directory containing
                ``models/state/``.

        Returns:
            ``"ok"`` on success, ``"error:<message>"`` on failure.
        """
        from ofact.planning_services.model_generation.persistence import (
            get_state_model_file_path,
        )

        self._config_path = config_path
        self._project_path = project_path
        try:
            for file_name in ("generated_model.pkl", "generated_model.xlsx"):
                source_file_path = get_state_model_file_path(
                    project_path=project_path,
                    state_model_file_name=file_name,
                )
                if Path(str(source_file_path)).is_file():
                    return self.load_state_model(str(source_file_path))
            raise FileNotFoundError(
                "Neither generated_model.pkl nor generated_model.xlsx found in "
                f"{project_path}/models/state"
            )
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[control_adaption] init FAILED:\n{tb}")
            return f"error:{exc}"

    def get_status(self) -> dict[str, str]:
        return {"adaption": self._status}

    def reset(self) -> None:
        self._state_model = None
        self._params = {}
        self._project_path = None
        self._config_path = None
        self._source_file_path = None
        self._status = "idle"

    def load_state_model(self, file_path: str) -> str:
        """Load a state model from a ``.pkl`` or ``.xlsx`` file.

        ``.pkl`` files are read with ``StateModel.from_pickle``. ``.xlsx``
        files use the repository-level ``deserialize_state_model``
        (``deserialization_required=True``): it imports exactly what the
        sheets contain — customers and orders included — without the
        planning-service generation semantics and without writing a
        pickle sidecar.

        Args:
            file_path: Path to the ``models/state/*.pkl`` or ``*.xlsx``
                file.

        Returns:
            ``"ok"`` on success, ``"error:<message>"`` on failure.

        Raises:
            FileNotFoundError: If *file_path* does not exist — checked
                up front so the loader never guesses a fallback format.
        """
        if not Path(file_path).is_file():
            raise FileNotFoundError(f"State model file not found: {file_path}")

        if Path(file_path).suffix == ".xlsx":
            from ofact.twin.repository_services.persistence import (
                deserialize_state_model,
            )

            self._state_model = deserialize_state_model(
                source_file_path=file_path, deserialization_required=True
            )
        else:
            from ofact.twin.state_model.model import StateModel

            self._state_model = StateModel.from_pickle(file_path)

        self._source_file_path = str(file_path)
        self._project_path = self._project_from_source_file(file_path)
        return "ok"

    @staticmethod
    def _project_from_source_file(file_path: str) -> str | None:
        """Return the project directory of a ``models/state`` file.

        ``<project>/models/state/<name>.<ext>`` → ``<project>``; returns
        ``None`` for paths outside that structure.
        """
        path = Path(file_path).resolve()
        if path.parent.name == "state" and path.parent.parent.name == "models":
            return str(path.parent.parent.parent)
        return None

    def new_state_model(self, name: str, project_path: str) -> str:
        """Create a new empty static state model and load it.

        Serializes an empty ``StateModel`` to
        ``<project_path>/models/state/<name>.pkl`` (mirroring the MG
        "new config" pattern) and loads it as the active MAD state model.

        Args:
            name: Name for the new state model file (``".pkl"`` suffix is
                added if missing).
            project_path: Project directory to create the file in.

        Returns:
            ``"ok"`` on success, ``"error:<message>"`` on failure.
        """
        from ofact.twin.state_model.model import StateModel

        file_name = name if name.endswith(".pkl") else f"{name}.pkl"
        target = Path(project_path) / "models" / "state" / file_name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            StateModel(
                entity_types=[],
                plant=None,
                parts={},
                obstacles=[],
                stationary_resources={},
                passive_moving_resources={},
                active_moving_resources={},
                entity_transformation_nodes=[],
                processes={},
                process_executions=[],
                order_pool=[],
                customer_base=[],
                features=[],
                feature_clusters={},
                name=name,
            ).to_pickle(target)
            return self.load_state_model(str(target))
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[control_adaption] new_state_model FAILED:\n{tb}")
            return f"error:{exc}"

    def store_results(self, file_name: str = "generated_model") -> dict:
        """Persist the MAD state model to disk.

        Writes back to the file the model was loaded from
        (``_source_file_path``) if one is set; otherwise to
        ``<project>/models/state/<file_name>.pkl``. ``.pkl`` targets use
        ``StateModel.to_pickle``; ``.xlsx`` targets are exported on a
        fresh copy (see ``_store_results_xlsx``) so the destructive
        ``StaticModelStateModelSerialization`` cannot cripple the
        in-memory model.

        Args:
            file_name: Base name for the fallback output file (no extension).

        Returns:
            A dict with ``status`` (``"done"`` or ``"error"``) and ``msg``.
        """
        if self._state_model is None:
            return {"status": "error", "msg": "No state model loaded."}

        if self._source_file_path is not None:
            target = Path(self._source_file_path)
        else:
            if self._project_path is None:
                return {"status": "error", "msg": "Project path unknown."}
            try:
                from ofact.planning_services.model_generation.persistence import (
                    get_state_model_file_path,
                )

                target = Path(
                    str(
                        get_state_model_file_path(
                            project_path=self._project_path,
                            state_model_file_name=f"{file_name}.pkl",
                        )
                    )
                )
            except Exception as exc:
                tb = traceback.format_exc()
                return {"status": "error", "msg": f"{type(exc).__name__}: {exc}\n{tb}"}

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == ".xlsx":
                self._store_results_xlsx(target)
            else:
                self._state_model.to_pickle(target)
            return {
                "status": "done",
                "msg": f"Saved → {target}",
                "target": str(target),
                "project_path": self._project_path,
            }
        except Exception as exc:
            tb = traceback.format_exc()
            return {"status": "error", "msg": f"{type(exc).__name__}: {exc}\n{tb}"}

    def _store_results_xlsx(self, target: Path) -> None:
        """Export the state model to ``.xlsx`` via a fresh copy.

        ``StaticModelStateModelSerialization`` mutates the model it
        exports (``set_implicit_objects_explicit`` followed by
        ``delete_explicit_objects``), which would strip the live model's
        derived objects after the first save. The export therefore runs
        on a copy loaded from a temporary pickle, keeping the in-memory
        original intact for further editing and further saves.
        """
        import tempfile

        from ofact.twin.repository_services.persistence import (
            serialize_state_model,
        )
        from ofact.twin.state_model.model import StateModel

        with tempfile.TemporaryDirectory() as tmp_dir:
            backup = Path(tmp_dir) / "export_source.pkl"
            self._state_model.to_pickle(backup)
            export_copy = StateModel.from_pickle(backup)
            serialize_state_model(
                state_model=export_copy,
                target_file_path=target,
                serialization_required=True,
                dynamics=False,
            )

    def get_params(self) -> dict[str, Any]:
        return dict(self._params)

    def set_params(self, params: dict[str, Any]) -> None:
        merged = dict(self._params)
        merged.update(params)
        self._params = merged
        if params:
            self._status = "applied"

    def get_state_model(self) -> Any:
        """Return the MAD state model, or fall back to the MG state model.

        MAD runs in two modes (ADR 0006, OQ-3 Option B):
        * ``standalone=True`` (Manually view): ``init`` loaded its own state
          model → return ``self._state_model``.
        * ``standalone=False`` (embedded in From Data): no ``init`` was
          called → delegate to ``control_generation.get_state_model`` so
          MAD callbacks read the active MG state model through the shared
          interface.
        """
        if self._state_model is not None:
            return self._state_model
        from ofact_ui.modules.data_driven_model_generation.control_generation import (
            control_generation,
        )

        return control_generation.get_state_model()


control_adaption = ControlAdaption()
