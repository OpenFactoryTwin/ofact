# This file was developed with AI assistance.
"""Thin wrapper that the Dash callbacks call."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Optional

from ofact.env.data_integration.pipeline import StepExecutor, create_step_executor
from ofact.env.data_integration.config import PipelineType
from ofact.env.data_integration.preprocessing.classification.subtype_review import (
    family_overrides,
    load_subtype_overrides,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.availability.characteristics import (
    load_availability_overrides,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.process_time_model_review import (
    load_process_time_model_overrides,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model import (
    entity_types_by_name,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.resource_model_review import (
    load_resource_model_overrides,
)
from ofact.env.data_integration.refinement_and_update.static_model_update.transition_model_review import (
    load_transition_model_overrides,
)
from ofact.planning_services.model_generation.persistence import serialize_state_model
from ofact_ui.modules.shared import current_state_model

_executor: Optional[StepExecutor] = None
_project_path: Optional[Path] = None
_config_path: Optional[Path] = None
# Model Update (T-0309): the selected Static State Model the update overwrites
_update_target: Optional[Path] = None

# Fallback step list in case StepExecutor.STEPS is unavailable
_FALLBACK_STEPS = [
    "Preprocessing",
    "ObjectsCollection",
    "StateModelCreation",
    "ProcessModelUpdate",
    "StateModelRefinement",
    "ControlModelCreation",
    "ValidationAndVerification",
]


def get_project_path() -> str | None:
    """Return the resolved project path, or None if not initialized."""
    return str(_project_path) if _project_path else None


def init(
    config_path: str,
    project_path: str,
    pipeline_type: str = "MODEL_GENERATION",
    state_model_path: Optional[str] = None,
) -> str:
    """Create the pipeline run for Model Generation or Model Update.

    Args:
        config_path: Path of the pipeline spec.
        project_path: Path of the project.
        pipeline_type: ``MODEL_GENERATION`` or ``DATA_INTEGRATION`` (Model Update).
        state_model_path: Static State Model the Model Update integrates into
            (required for ``DATA_INTEGRATION``).

    Returns:
        ``ok`` or ``error:<message>``.
    """
    global _executor, _project_path, _config_path, _update_target
    try:
        if pipeline_type == "MODEL_GENERATION":
            _executor = create_step_executor(
                Path(config_path),
                Path(project_path),
                pipeline_type=PipelineType.MODEL_GENERATION,
            )
            _update_target = None
        else:
            if not state_model_path:
                return "error:Model Update needs a State Model."
            _executor = _create_update_run(
                Path(config_path), Path(project_path), Path(state_model_path)
            )
            _update_target = Path(state_model_path)
        _project_path = Path(project_path)
        _config_path = Path(config_path)
        print(f"[pipeline_runner] init OK  →  {config_path}")
        return "ok"
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[pipeline_runner] init FAILED:\n{tb}")
        return f"error:{exc}"


def _create_update_run(
    config_path: Path, project_path: Path, state_model_path: Path
) -> StepExecutor:
    """Load the Static State Model and wire the update run with its change handler."""
    from ofact.env.data_integration.pipeline.environment import (
        DataIntegrationPipeline,
    )
    from ofact.twin.change_handler.change_handler import ChangeHandlerPhysicalWorld
    from ofact.twin.repository_services.persistence import deserialize_state_model

    state_model = deserialize_state_model(
        source_file_path=state_model_path, deserialization_required=True
    )
    pipeline = DataIntegrationPipeline(
        config_path, project_path, state_model=state_model
    )
    pipeline.add_change_handler(
        ChangeHandlerPhysicalWorld(
            digital_twin=state_model, environment=pipeline, agents=None
        )
    )
    return pipeline.run


def get_status() -> dict[str, str]:
    """Always returns a dict — never raises."""
    if _executor is None:
        try:
            steps = list(StepExecutor.STEPS)
        except Exception:
            steps = _FALLBACK_STEPS
        return {s: "idle" for s in steps}
    try:
        return _status_of_the_mode(dict(_executor.status))  # copy, not reference
    except Exception as exc:
        print(f"[pipeline_runner] get_status failed: {exc}")
        return {s: "idle" for s in _FALLBACK_STEPS}


def pipeline_mode() -> str:
    """Return ``DATA_INTEGRATION`` during a Model Update, else ``MODEL_GENERATION``."""
    return "DATA_INTEGRATION" if _update_target is not None else "MODEL_GENERATION"


def _status_of_the_mode(status: dict[str, str]) -> dict[str, str]:
    """Show the creation or the update step as active, the other one as skipped.

    The run reports both under ``StateModelCreation`` (T-0309).
    """
    if pipeline_mode() == "DATA_INTEGRATION":
        status["StateModelUpdate"] = status.get("StateModelCreation", "idle")
        status["StateModelCreation"] = "skipped"
    else:
        status["StateModelUpdate"] = "skipped"
    return status


def static_state_models(project_path: Optional[str]) -> list[str]:
    """Return the Static State Models (``models/state/*.xlsx``) of a project.

    Args:
        project_path: Path of the project.

    Returns:
        The file paths, sorted by name; empty without a project.
    """
    if not project_path:
        return []
    folder = Path(project_path) / "models" / "state"
    return [str(path) for path in sorted(folder.glob("*.xlsx"))]


def run_step(step: str) -> dict:
    if _executor is None:
        return {"step": step, "status": "error", "msg": "Pipeline not initialized."}

    step_map = {
        "Adapter": _executor.run_adapter,
        "RawPreprocessing": _executor.run_raw_preprocessing,
        "Standardization": _executor.run_standardization,
        "Preprocessing": _executor.run_preprocessing_step,
        "Aggregation": _executor.run_aggregation,
        "SubtypeReview": _executor.run_subtype_review,
        "ObjectsCollection": _executor.run_generation_or_integration,
        "StateModelCreation": _executor.run_generation_or_integration,
        "StateModelUpdate": _executor.run_generation_or_integration,
        "ProcessModelUpdate": _executor.run_refinement_and_update,
        "StateModelRefinement": _executor.run_refinement_and_update,
        "AvailabilityReview": _executor.run_availability_review,
        "ProcessTimeModelReview": _executor.run_process_time_model_review,
        "TransitionModelReview": _executor.run_transition_model_review,
        "ResourceModelReview": _executor.run_resource_model_review,
        "ControlModelCreation": _executor.run_control_model,
        "ControlModelUpdate": _executor.run_control_model,
        "ValidationAndVerification": _executor.run_validation,
    }
    fn = step_map.get(step)
    if fn is None:
        return {"step": step, "status": "error", "msg": f"Unknown step: {step}"}
    return fn()


def get_subtype_review() -> dict:
    """The subtype review state for the review modal (ADR 0041).

    Reads the artifact beside the pipeline spec; the view consumes the
    reviewed data, it does not recompute the classification.

    Returns:
        ``status`` (``pending`` / ``reviewed`` / ``none`` / ``error``),
        ``reviewed_at``, ``proposal`` and ``overrides`` (both families).
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        artifact = load_subtype_overrides(
            getattr(_executor, "subtype_overrides_path", None)
        )
    except Exception as exc:
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}"}
    if artifact is None:
        return {
            "status": "none",
            "msg": "No subtype review artifact — run the pipeline first.",
            "reviewed_at": None,
            "proposal": {"process": {}, "resource": {}},
            "overrides": {"process": {}, "resource": {}},
        }
    pending = get_status().get("SubtypeReview") == "review-pending"
    return {
        "status": "pending" if pending else "reviewed",
        "reviewed_at": artifact.get("reviewed_at"),
        "proposal": artifact.get("proposal") or {},
        "overrides": family_overrides(artifact),
    }


def approve_subtype_review(
    process_overrides: dict | None = None,
    resource_overrides: dict | None = None,
) -> dict:
    """Approve the pending subtype review (ADR 0041).

    Args:
        process_overrides: Complete reviewed overrides of the process family
            (``{name: class string}``); ``None`` keeps the stored section.
        resource_overrides: The same for the resource family.

    Returns:
        The step result dict of ``PipelineRun.approve_subtype_review``.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        return _executor.approve_subtype_review(
            process=process_overrides, resource=resource_overrides
        )
    except Exception as exc:
        return {
            "status": "error",
            "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }


def get_availability_review() -> dict:
    """The availability review state for the review modal (ADR 0045).

    Reads the artifact beside the pipeline spec and hands over only
    serialized data (characteristics, proposals, reviewed overrides, blocks).
    The view consumes it, it never recomputes blocks or modes.

    Returns:
        ``status`` (``pending`` / ``reviewed`` / ``none`` / ``error``),
        ``reviewed_at``, ``proposal``, ``overrides``, ``characteristics``
        and ``blocks`` (per resource, ISO start/end — Gantt evidence).
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        artifact = load_availability_overrides(
            getattr(_executor, "availability_overrides_path", None)
        )
    except Exception as exc:
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}"}
    if not artifact:
        return {
            "status": "none",
            "msg": "No availability artifact — run the pipeline first.",
            "reviewed_at": None,
            "proposal": {},
            "overrides": {},
            "characteristics": {},
            "blocks": {},
        }
    pending = get_status().get("AvailabilityReview") == "review-pending"
    return {
        "status": "pending" if pending else "reviewed",
        "reviewed_at": artifact.get("reviewed_at"),
        "proposal": artifact.get("proposal") or {},
        "overrides": artifact.get("overrides") or {},
        "characteristics": artifact.get("characteristics") or {},
        "blocks": artifact.get("blocks") or {},
    }


def approve_availability_review(resources: dict | None = None) -> dict:
    """Approve the pending availability review (ADR 0045).

    Args:
        resources: Complete reviewed mode overrides (``{resource: mode}``);
            ``None`` accepts the proposal as-is.

    Returns:
        The step result dict of ``PipelineRun.approve_availability_review``.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        return _executor.approve_availability_review(resources=resources)
    except Exception as exc:
        return {
            "status": "error",
            "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }


def get_created_state_model():
    """The State Model of the run once it is created, otherwise None.

    Model Generation and Model Update both report the step under
    ``StateModelCreation`` in the run (T-0309).

    Returns:
        The StateModel after ``StateModelCreation`` is done or loaded, else None.
    """
    if _executor is None:
        return None
    try:
        if _executor.status.get("StateModelCreation") not in ("done", "loaded"):
            return None
        return _executor.state_model
    except Exception as exc:
        print(f"[pipeline_runner] get_created_state_model failed: {exc}")
        return None


def get_process_time_model_review() -> dict:
    """The process time model review state for the review modal (ADR 0048).

    Reads the artifact beside the pipeline spec and hands over only
    serialized data (proposals with model type, parameters and evidence,
    reviewed overrides). The view consumes it, it never recomputes a model.

    Returns:
        ``status`` (``pending`` / ``reviewed`` / ``none`` / ``error``),
        ``reviewed_at``, ``proposal`` and ``overrides`` (both per Process).
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        artifact = load_process_time_model_overrides(
            getattr(_executor, "process_time_model_review_path", None)
        )
    except Exception as exc:
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}"}
    if not artifact:
        return {
            "status": "none",
            "msg": "No process time model artifact — run the pipeline first.",
            "reviewed_at": None,
            "proposal": {},
            "overrides": {},
        }
    pending = get_status().get("ProcessTimeModelReview") == "review-pending"
    return {
        "status": "pending" if pending else "reviewed",
        "reviewed_at": artifact.get("reviewed_at"),
        "proposal": artifact.get("proposal") or {},
        "overrides": artifact.get("overrides") or {},
    }


def get_transition_model_review() -> dict:
    """The transition model review state for the review modal (ADR 0058).

    Reads the artifact beside the pipeline spec and hands over only serialized
    data: the proposed and reviewed origins / destinations per Process and the
    names of the Resources of the State Model as choices.

    Returns:
        ``status`` (``off`` / ``pending`` / ``reviewed`` / ``none`` /
        ``error``), ``reviewed_at``, ``proposal``, ``overrides`` and
        ``resources``. ``off`` means the spec has no 'Transition Model
        Review' key.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    if not getattr(_executor, "transition_model_review_mode", None):
        return {"status": "off", "proposal": {}, "overrides": {}, "resources": []}
    try:
        artifact = load_transition_model_overrides(
            getattr(_executor, "transition_model_review_path", None)
        )
        state_model = getattr(_executor, "state_model", None)
        resources = (
            sorted({resource.name for resource in state_model.get_all_resources()})
            if state_model is not None
            else []
        )
    except Exception as exc:
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}"}
    if not artifact:
        return {
            "status": "none",
            "reviewed_at": None,
            "proposal": {},
            "overrides": {},
            "resources": resources,
        }
    pending = get_status().get("TransitionModelReview") == "review-pending"
    return {
        "status": "pending" if pending else "reviewed",
        "reviewed_at": artifact.get("reviewed_at"),
        "proposal": artifact.get("proposal") or {},
        "overrides": artifact.get("overrides") or {},
        "resources": resources,
    }


def approve_transition_model_review(processes: dict | None = None) -> dict:
    """Approve the pending transition model review (ADR 0058).

    Args:
        processes: Complete reviewed overrides
            (``{process: {"origins": [...], "destinations": [...]}}``);
            ``None`` accepts the proposal as-is.

    Returns:
        The step result dict of ``PipelineRun.approve_transition_model_review``.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        return _executor.approve_transition_model_review(processes=processes)
    except Exception as exc:
        return {
            "status": "error",
            "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }


def get_resource_model_review() -> dict:
    """The resource model review state for the review modal (ADR 0058).

    Reads the artifact beside the pipeline spec and hands over only serialized
    data: the proposed and reviewed Resource Groups per Process (Entity Type
    names) and the Entity Type names of the State Model as choices.

    Returns:
        ``status`` (``off`` / ``pending`` / ``reviewed`` / ``none`` /
        ``error``), ``reviewed_at``, ``proposal``, ``overrides`` and
        ``entity_types``. ``off`` means the spec has no 'Resource Model
        Review' key.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    if not getattr(_executor, "resource_model_review_mode", None):
        return {"status": "off", "proposal": {}, "overrides": {}, "entity_types": []}
    try:
        artifact = load_resource_model_overrides(
            getattr(_executor, "resource_model_review_path", None)
        )
        state_model = getattr(_executor, "state_model", None)
        entity_types = (
            sorted(entity_types_by_name(state_model)) if state_model is not None else []
        )
    except Exception as exc:
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}"}
    if not artifact:
        return {
            "status": "none",
            "reviewed_at": None,
            "proposal": {},
            "overrides": {},
            "entity_types": entity_types,
        }
    pending = get_status().get("ResourceModelReview") == "review-pending"
    return {
        "status": "pending" if pending else "reviewed",
        "reviewed_at": artifact.get("reviewed_at"),
        "proposal": artifact.get("proposal") or {},
        "overrides": artifact.get("overrides") or {},
        "entity_types": entity_types,
    }


def approve_resource_model_review(processes: dict | None = None) -> dict:
    """Approve the pending resource model review (ADR 0058).

    Args:
        processes: Complete reviewed overrides
            (``{process: [{"resources": [...], "main_resources": [...]}]}``);
            ``None`` accepts the proposal as-is.

    Returns:
        The step result dict of ``PipelineRun.approve_resource_model_review``.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        return _executor.approve_resource_model_review(processes=processes)
    except Exception as exc:
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}"}


def approve_process_time_model_review(processes: dict | None = None) -> dict:
    """Approve the pending process time model review (ADR 0048).

    Args:
        processes: Complete reviewed model overrides
            (``{process: {"model_type": ..., "parameters": {...}}}``);
            ``None`` accepts the proposal as-is.

    Returns:
        The step result dict of ``PipelineRun.approve_process_time_model_review``.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    try:
        return _executor.approve_process_time_model_review(processes=processes)
    except Exception as exc:
        return {
            "status": "error",
            "msg": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }


def can_store() -> bool:
    return _executor is not None and getattr(_executor, "state_model", None) is not None


def store_results(
    file_name: str = "generated_model", static: bool = True, dynamic: bool = False
) -> dict:
    """Save the pipeline result as Static and/or Dynamic State Model (ADR 0026 rule 1).

    Args:
        file_name: ``<name>`` of the saved models.
        static: Write the Static State Model to ``models/state/<name>.xlsx``.
        dynamic: Write the Dynamic State Model (incl. executed ProcessExecutions)
            to ``data/<name>.pkl``.

    Returns:
        ``status``, ``msg``, ``targets`` (written files), ``target`` (first
        written file) and ``project_path``.
    """
    if _executor is None:
        return {"status": "error", "msg": "Pipeline not initialized."}
    state_model = getattr(_executor, "state_model", None)
    if state_model is None:
        return {"status": "error", "msg": "No state model — run the pipeline first."}
    if _project_path is None:
        return {"status": "error", "msg": "Project path unknown."}
    if not (static or dynamic):
        return {"status": "error", "msg": "Select at least one model to save."}
    try:
        targets = []
        if static:
            target = (
                _project_path / "models" / "state" / f"{file_name}.xlsx"
            )  # ToDo: should be in a config file
            target.parent.mkdir(parents=True, exist_ok=True)
            serialize_state_model(
                state_model=state_model,
                target_file_path=target,
                serialization_required=True,
                dynamics=False,
            )
            targets.append(target)
        if dynamic:
            target = _project_path / "data" / f"{file_name}.pkl"
            target.parent.mkdir(parents=True, exist_ok=True)
            serialize_state_model(
                state_model=state_model, target_file_path=target, dynamics=True
            )
            targets.append(target)
        return {
            "status": "done",
            "msg": "Saved → " + ", ".join(str(target) for target in targets),
            "target": str(targets[0]),
            "targets": [str(target) for target in targets],
            "project_path": str(_project_path),
        }
    except Exception as exc:
        tb = traceback.format_exc()
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}\n{tb}"}


def store_update_results() -> dict:
    """Save the Model Update result over the selected Static State Model (T-0309).

    The Static State Model is overwritten (``models/state/<name>.xlsx``); the
    Dynamic State Model with the integrated Process Executions is written to
    ``data/<name>.pkl`` (ADR 0026 rule 1).

    Returns:
        ``status``, ``msg``, ``targets`` (written files) and ``target``.
    """
    if _update_target is None:
        return {"status": "error", "msg": "No Model Update initialized."}
    result = store_results(_update_target.stem, static=False, dynamic=True)
    if result.get("status") != "done":
        return result
    try:
        serialize_state_model(
            state_model=_executor.state_model,
            target_file_path=_update_target,
            serialization_required=True,
            dynamics=False,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        return {"status": "error", "msg": f"{type(exc).__name__}: {exc}\n{tb}"}
    targets = [str(_update_target)] + result["targets"]
    return {
        "status": "done",
        "msg": "Saved → " + ", ".join(targets),
        "target": targets[0],
        "targets": targets,
        "project_path": str(_project_path),
    }


def publish_current(current_ref: Optional[str]) -> Optional[str]:
    """Make the pipeline result the current StateModel (ADR 0026 rule 7).

    Args:
        current_ref: Reference held in the ``shared-state-model-ref`` store.

    Returns:
        The new reference, or ``None`` if there is no pipeline result or it
        already is the current StateModel.
    """
    state_model = getattr(_executor, "state_model", None)
    if state_model is None:
        return None
    if current_state_model.get_current(current_ref) is state_model:
        return None
    return current_state_model.set_current(
        state_model, label=f"{spec_label(_config_path)} (pipeline)"
    )


def spec_label(config_path: Optional[Path]) -> str:
    """Name of a pipeline spec; a spec of its own data set folder takes the folder name."""
    if config_path is None:
        return "pipeline"
    if config_path.stem == "pipeline_spec" and config_path.parent.name != "generation":
        return config_path.parent.name  # e.g. models/generation/changed_features/
    return config_path.stem


def data_gap_warnings(state_model) -> list[str]:
    """List data the later workflow steps need but the StateModel lacks.

    Args:
        state_model: The StateModel of the pipeline result.

    Returns:
        One message per gap kind; empty if nothing is missing.
    """
    warnings = []
    without_time = [
        process.name
        for process in state_model.get_all_processes()
        if process.lead_time_controller is None
        or process.lead_time_controller.process_time_model is None
    ]
    if without_time:
        warnings.append(
            f"{len(without_time)} Process(es) without Process Time Model, "
            f"e.g. {without_time[0]}"
        )
    without_position = [
        resource.name
        for resource in state_model.get_stationary_resources()
        if resource.position is None
    ]
    if without_position:
        warnings.append(
            f"{len(without_position)} stationary resource(s) without position, "
            f"e.g. {without_position[0]}"
        )
    # the handling check (T-0310) is not shown for now (user, 2026-12-04); the
    # pipeline still reports it via warnings.warn
    return warnings
