import sys
import json
from pathlib import Path

import torch
import joblib

CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = CURRENT_FILE.parents[5]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import numpy as np

import importlib
import ofact.twin.model_learning.learning.control_rule.config as config_module
from ofact.twin.model_learning.learning.control_model import ControlModel
from ofact.twin.model_learning.learning.control_rule.pipeline.data_validation import (
    load_and_validate_pipeline_inputs,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.replay import (
    run_event_replay,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.switch_pipeline import (
    run_switch_pipeline,
    _predict_with_threshold,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.routing_pipeline import (
    run_routing_pipeline,
    enrich_routing_features,
    _feature_list,
    _score_gbm,
    _score_mlp,
    RoutingRanker,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.dispatch_pipeline import (
    run_full_dispatch_pipeline,
    rebuild,
    score_scope,
    enrich,
    features,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.reporting import (
    build_performance_report,
)


importlib.reload(config_module)
SETTINGS = config_module.SETTINGS
# get_project_config = ControlModel.get_project_config


import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Dict

# To help track progress and provide feedback during the pipeline execution, we define a type for a progress callback function.
ProgressCallback = Callable[[dict[str, Any]], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value):
    """Convert pandas/numpy values into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NaT or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _addon_stage_failure(stage: str, error: Exception, **passthrough_df: Any) -> dict:
    """Build a result for an add-on stage (switch/routing) that failed
    unexpectedly, in the same shape a graceful 'nothing trainable' result
    would have -- so dispatch training downstream (which only needs the
    plain *_df passed through untouched, not any trained model) can proceed
    exactly as if this stage had gracefully found nothing to train, just
    with the real error recorded for visibility instead of a generic reason."""
    key = f"{stage}_df"
    df = passthrough_df.get(key)

    result = {
        key: df,
        "status": "failed",
        "compatibility_note": f"{stage} stage raised an unexpected error and was skipped: {type(error).__name__}: {error}",
        "skipped_workers": {},
    }

    if stage == "switch":
        result.update(
            {
                "metrics": None,
                "training_metrics": None,
                "feature_importance": None,
                "hyperparameters": None,
                "coverage": None,
                "bundle": None,
                "retrained": False,
                "retrain_reason": None,
            }
        )
    else:
        result.update(
            {
                "teacher_forcing_metrics": None,
                "end_to_end_metrics": None,
                "propagation_metrics": None,
                "selected_metrics": None,
                "holdout_metrics": None,
            }
        )

    return result


class LearnedControlModel(ControlModel):
    """
    Control rule pipeline implementation.
    """

    def __init__(
        self,
        project_name: str,
        run_id: str,
        simulation_id: str | None = None,
        mode: str = "auto",
        teacher_forcing: bool = True,
        include_challengers: bool = False,
        progress_callback: ProgressCallback | None = None,
    ):

        self.manifest = {
            "run_id": run_id,
            "simulation_id": simulation_id,
            "train_mode": mode,
            "teacher_forcing": teacher_forcing,
            "include_challengers": include_challengers,
            "created_at": _utc_now(),
            "artifacts": {},
        }

        super().__init__(name=project_name, config=self.manifest)
        self.switch_model = None
        self.routing_model = None
        self.dispatch_model = None
        self.station_model = None
        self.global_model = None
        self.station_bundle = None
        self.global_bundle = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.progress_callback = progress_callback

        config = self.get_project_config(project_name=project_name)

        self.PROJECT_DIRECTORY = config["project_dir"]
        self.ACTUAL_LOG = config["process_execution_log"]
        self.PLANNED_LOG = config["planned_order_log"]
        self.OUTPUT_DIRECTORY = config["output_model_path"]
        self.LOG_DIRECTORY = Path(self.OUTPUT_DIRECTORY)
        self.LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
        self.PIPELINE_LOG = self.LOG_DIRECTORY / "control_pipeline.log"
        self.INFERENCE_LOG = self.LOG_DIRECTORY / "inference_log.txt"
        self.INFERENCE_RESULT = self.LOG_DIRECTORY / "inference_result.json"
        self.SWITCH_MODEL_PATH = config["switch_model_path"]
        self.ROUTING_MODEL_PATH = config["routing_model_path"]
        self.STATION_DISPATCH_MODEL_PATH = config["station_dispatch_model_path"]
        self.GLOBAL_DISPATCH_MODEL_PATH = config["global_dispatch_model_path"]

        self.started = time.perf_counter()
        self.stage_started = self.started
        self.stage_durations: dict[str, float] = {}
        self.current_stage: str | None = None

        # An inner function to emit progress updates.
        # It constructs a payload with the current state of the pipeline and either calls the provided progress callback or prints to the console.

    def _log(self, message: str, *, inference: bool = False) -> None:
        """Write pipeline messages to a text log. No console logging is used."""
        path = self.INFERENCE_LOG if inference else self.PIPELINE_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{_utc_now()}] {message}\n")

    def emit(
        self,
        stage: str,
        progress: float,
        message: str,
        *,
        substage: str | None = None,
        current: int | None = None,
        total: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Record progress in the pipeline log and optionally notify a caller."""
        now = time.perf_counter()

        if self.current_stage is not None and stage != self.current_stage:
            self.stage_durations[self.current_stage] = now - self.stage_started
            self.stage_started = now
        self.current_stage = stage

        payload = {
            "status": "running",
            "stage": stage,
            "substage": substage,
            "progress": max(0.0, min(float(progress), 1.0)),
            "message": message,
            "current": current,
            "total": total,
            "elapsed_seconds": now - self.started,
            "updated_at": _utc_now(),
            "config": self.manifest or {},
        }

        self._log(
            f"stage={stage} progress={payload['progress']:.3f} message={message}",
            inference=False,
        )

        if self.progress_callback is not None:
            self.progress_callback(payload)

    def prepare_training_data(self) -> list[dict[str, Any]]:
        """Loads and validates pipeline inputs."""
        try:
            self.emit(
                f"loading_inputs_{self.manifest.get('run_id', 'unknown')}",
                0.01,
                "Loading and validating pipeline workbook",
            )
            inputs = load_and_validate_pipeline_inputs(
                self.ACTUAL_LOG, self.PLANNED_LOG
            )
            self.emit(
                f"loading_inputs_{self.manifest.get('run_id', 'unknown')}",
                0.03,
                f"Loaded {len(inputs['execution_df'])} execution records and {len(inputs['order_df'])} order records",
            )

        except Exception as e:
            self.emit(
                f"error_{self.manifest.get('run_id', 'unknown')}",
                0.0,
                f"Pipeline failed during input loading: {e}",
            )
            raise

        """Compute the event replay to reconstruct decision events and candidate queues."""
        try:
            self.emit(
                f"event_replay_{self.manifest.get('run_id', 'unknown')}",
                0.05,
                message="Reconstructing decision events and candidate queues",
            )
            manual_transport = pd.DataFrame({})

            self.replay = run_event_replay(
                execution_df=inputs["execution_df"],
                order_df=inputs["order_df"],
                transport_df=manual_transport,
                teacher_forcing=self.manifest.get("teacher_forcing", True),
            )
            self.emit(
                f"event_replay_{self.manifest.get('run_id', 'unknown')}",
                0.4,
                f"Decision events construction done with  {self.replay.keys()} tables are returned",
            )

        except Exception as e:
            self.emit(
                f"error_{self.manifest.get('run_id', 'unknown')}",
                0.0,
                f"Pipeline failed during replay construction: {e}",
            )
            raise
        self._log(
            f"Replay construction completed. Replay keys: {list(self.replay.keys())}"
        )
        return [inputs, self.replay]

    def train(
        self,
        switch_training_examples: pd.DataFrame | None = None,
        routing_training_examples: pd.DataFrame | None = None,
        station_dispatch_training_examples: pd.DataFrame | None = None,
        global_dispatch_training_examples: pd.DataFrame | None = None,
    ) -> dict:
        """Runs the learning stages (Switch -> Routing -> Dispatch)."""
        # Fallback to instance attribute self.replay if arguments aren't explicitly passed
        if switch_training_examples is None:
            switch_training_examples = self.replay["switch_df"]
        if routing_training_examples is None:
            routing_training_examples = self.replay["routing_df"]
        if station_dispatch_training_examples is None:
            station_dispatch_training_examples = self.replay["station_queue_df"]
        if global_dispatch_training_examples is None:
            global_dispatch_training_examples = self.replay["global_queue_df"]

        # Switch and routing are ADD-ONS: useful when this shop floor has a
        # mobile worker that switches between stations, but not required for
        # the primary objective (station-level and global dispatch). Neither
        # stage's outcome -- trained, gracefully skipped (e.g. a
        # fixed-station topology with no switching at all), or even an
        # unexpected failure -- may prevent dispatch training from running.

        try:
            self.emit(
                f"switch_training_{self.manifest.get('run_id', 'unknown')}",
                0.45,
                "Training switch champions",
            )
            self.switch = run_switch_pipeline(
                switch_training_examples,
                self.manifest["train_mode"],
                switch_model_path=self.SWITCH_MODEL_PATH,
            )
            self.emit(
                f"switch_training_{self.manifest.get('run_id', 'unknown')}",
                0.5,
                "Training switch champions completed",
            )
            self._log(
                f"Switch training completed. Switch keys: {list(self.switch.keys())}"
            )
        except Exception as switch_error:
            self.switch = _addon_stage_failure(
                "switch",
                switch_error,
                switch_df=self.replay["switch_df"],
            )
            self._log(f"Switch stage failed: {switch_error}")

        try:
            self.emit(
                f"routing_training_{self.manifest.get('run_id', 'unknown')}",
                0.6,
                "Training routing models",
            )
            self.routing = run_routing_pipeline(
                routing_training_examples,
                self.switch["switch_df"],
                self.manifest["train_mode"],
                self.manifest["teacher_forcing"],
                include_challengers=self.manifest["include_challengers"],
                routing_model_path=self.ROUTING_MODEL_PATH,
            )
            self.emit(
                f"routing_training_{self.manifest.get('run_id', 'unknown')}",
                0.65,
                "Training routing model completed",
            )
            self._log(
                f"Routing training completed. Routing keys: {list(self.routing.keys())}"
            )

        except Exception as routing_error:
            self.routing = _addon_stage_failure(
                "routing",
                routing_error,
                routing_df=routing_training_examples,
            )
            self._log(f"Routing stage failed: {routing_error}")

        try:
            self.emit(
                f"dispatch_training_{self.manifest.get('run_id', 'unknown')}",
                0.7,
                "Training  dispatch models",
            )

            self.dispatch = run_full_dispatch_pipeline(
                station_dispatch_training_examples,
                global_dispatch_training_examples,
                self.switch.get("switch_df"),
                self.routing.get("routing_df"),
                self.manifest["train_mode"],
                self.manifest["teacher_forcing"],
                include_challengers=self.manifest["include_challengers"],
                station_dispatch_model_path=self.STATION_DISPATCH_MODEL_PATH,
                global_dispatch_model_path=self.GLOBAL_DISPATCH_MODEL_PATH,
            )
            self.emit(
                f"dispatch_training_{self.manifest.get('run_id', 'unknown')}",
                0.8,
                "Training dispatch models completed",
            )
            self._log(
                f"Dispatch training completed. Dispatch keys: {list(self.dispatch.keys())}"
            )

        except Exception as dispatch_error:
            self.emit(
                f"error_{self.manifest.get('run_id', 'unknown')}",
                0.0,
                f"Pipeline failed during dispatch training: {dispatch_error}",
            )
            return {
                "status": "Error",
                "message": f"Pipeline training error occurred at dispatch training: error: {dispatch_error} .",
            }

        return {"status": "success", "message": "Pipeline trained successfully."}

    def save(self, path: str | Path | None = None) -> None:
        """
        Saves model weights/artifacts to the specified output folder.
        Reporting is a downstream convenience over results that already exist.
        """
        if path is None:
            path = self.OUTPUT_DIRECTORY
        try:
            self.emit(
                f"report_generation_{self.manifest.get('run_id', 'unknown')}",
                0.90,
                "Generating performance workbook",
            )

            report = build_performance_report(
                output_directory=path,
                manifest=self.manifest,
                replay_result=self.replay,
                switch_result=self.switch,
                routing_result=self.routing,
                dispatch_result=self.dispatch,
            )
            self.emit(
                f"report_generation_{self.manifest.get('run_id', 'unknown')}",
                1.0,
                "Generating performance workbook completed",
            )
            report_error = None
        except Exception as error:
            report = None
            report_error = f"{type(error).__name__}: {error}"
        self._log(
            f"Artifacts saved to {path}. Report generation status: {report_error or 'success'}"
        )

    def load(self, model_dir: str | Path | None = None, **kwargs) -> None:
        """Loads trained switch, routing, and dispatch bundles from disk and reconstructs active models."""
        if model_dir is None:
            model_dir = self.OUTPUT_DIRECTORY

        switch_path = Path(kwargs.get("switch_model_path", self.SWITCH_MODEL_PATH))
        routing_path = Path(kwargs.get("routing_model_path", self.ROUTING_MODEL_PATH))
        station_path = Path(
            kwargs.get("station_model_path", self.STATION_DISPATCH_MODEL_PATH)
        )
        global_path = Path(
            kwargs.get("global_model_path", self.GLOBAL_DISPATCH_MODEL_PATH)
        )

        # 1. Load Optional Switch Bundle
        if switch_path.exists():
            try:
                self.switch_bundle = joblib.load(switch_path)
                self._log(f"Switch bundle loaded from {switch_path}")
            except Exception as e:
                self._log(f"Warning: failed to load switch bundle: {e}")

        # 2. Load Optional Routing Bundle
        if routing_path.exists():
            try:
                self.routing_bundle = joblib.load(routing_path)
                self._log(f"Routing bundle loaded from {routing_path}")
            except Exception as e:
                self._log(f"Warning: failed to load routing bundle: {e}")

        # 3. Load Mandatory Station & Global Dispatch Bundles
        if not station_path.exists() or not global_path.exists():
            raise FileNotFoundError(
                f"Missing required dispatch model checkpoints: {station_path} or {global_path}"
            )

        self.station_bundle = torch.load(
            station_path, map_location=self.device, weights_only=False
        )
        self.global_bundle = torch.load(
            global_path, map_location=self.device, weights_only=False
        )

        # 4. Reconstruct Station Models
        self.station_models = {}
        sb = self.station_bundle
        if sb.get("status") == "trained" and "worker_scopes" in sb:
            for worker_id, scope in sb["worker_scopes"].items():
                self.station_models[worker_id] = {}
                champion_dict = scope.get("champion", {})
                for station, result in champion_dict.items():
                    if result.get("architecture") == "lightgbm":
                        self.station_models[worker_id][station] = result["model"]
                    else:
                        model = rebuild(result)
                        model.to(self.device)
                        model.eval()
                        self.station_models[worker_id][station] = model

        # 5. Reconstruct Global Models
        self.global_models = {}
        gb = self.global_bundle
        if gb.get("status") == "trained" and "global_scope" in gb:
            global_scope = gb["global_scope"]
            champion_dict = global_scope.get("champion", {})
            for station, result in champion_dict.items():
                if result.get("architecture") == "lightgbm":
                    self.global_models[station] = result["model"]
                else:
                    model = rebuild(result)
                    model.to(self.device)
                    model.eval()
                    self.global_models[station] = model

        self.is_loaded = True
        self._log(
            f"Successfully loaded and reconstructed pipeline models from {model_dir}"
        )

    @staticmethod
    def _ranked_candidate_rows(
        df: pd.DataFrame,
        score_columns: list[str],
        id_column: str,
    ) -> list[dict[str, Any]]:
        """Return all candidates with their model scores, highest score first."""
        available = [c for c in score_columns if c in df.columns]
        if not available:
            return []
        ordered = df.sort_values(available[0], ascending=False, kind="stable")
        rows = []
        for _, row in ordered.iterrows():
            item = {id_column: str(row[id_column]) if id_column in row else None}
            for col in available:
                value = row[col]
                item[col] = None if pd.isna(value) else float(value)
            rows.append(item)
        return rows

    @staticmethod
    def _feature_importance_rows(
        features: list[str],
        importances: Any,
        values: pd.Series | None = None,
        local_contributions: Any = None,
        used_in_tree_path: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Combine saved global importance with this inference row's values."""
        imp = np.asarray(importances, dtype=float).reshape(-1)
        local = (
            np.asarray(local_contributions, dtype=float).reshape(-1)
            if local_contributions is not None
            else None
        )
        rows = []
        for i, feature in enumerate(features):
            row = {
                "feature": feature,
                "global_importance": float(imp[i]) if i < len(imp) else 0.0,
            }
            if values is not None and feature in values.index:
                value = values[feature]
                row["inference_value"] = None if pd.isna(value) else float(value)
            if local is not None and i < len(local):
                row["local_contribution"] = float(local[i])
            if used_in_tree_path is not None:
                row["used_in_decision_path"] = feature in used_in_tree_path
            rows.append(row)

        rows.sort(
            key=lambda r: (
                abs(r.get("local_contribution", 0.0))
                if "local_contribution" in r
                else abs(r.get("global_importance", 0.0))
            ),
            reverse=True,
        )
        return rows

    @staticmethod
    def _lightgbm_local_contribution(
        model: Any,
        frame: pd.DataFrame,
        features: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-feature local contributions and the LightGBM bias term."""
        best_iteration = getattr(model, "best_iteration_", None)
        contrib = model.predict(
            frame[features],
            num_iteration=best_iteration if best_iteration else None,
            pred_contrib=True,
        )
        contrib = np.asarray(contrib, dtype=float)
        if contrib.ndim == 1:
            contrib = contrib.reshape(1, -1)
        return contrib[:, :-1], contrib[:, -1]

    @staticmethod
    def _neural_global_importance(
        model: torch.nn.Module, feature_count: int
    ) -> np.ndarray:
        """
        Model-level proxy for neural feature importance.

        Neural bundles do not store a native feature_importances_ field. We
        therefore use the absolute input-layer weight magnitude as a stable
        model-level indicator and label it as a proxy, not as a tree-style
        importance.
        """
        try:
            weight = None
            for module in model.modules():
                if isinstance(module, torch.nn.Linear):
                    weight = module.weight.detach().cpu().numpy()
                    break
            if weight is None:
                return np.zeros(feature_count, dtype=float)
            return np.mean(np.abs(weight), axis=0)
        except Exception:
            return np.zeros(feature_count, dtype=float)

    @staticmethod
    def _neural_local_contribution(
        model: torch.nn.Module,
        scaled_values: np.ndarray,
    ) -> np.ndarray:
        """Gradient × input attribution for row-wise neural rankers."""
        x = torch.tensor(
            scaled_values,
            dtype=torch.float32,
            device=next(model.parameters()).device,
            requires_grad=True,
        )
        model.zero_grad(set_to_none=True)
        outputs = model(x).reshape(-1)
        # Sum keeps this valid for one or many candidates; caller selects row.
        outputs.sum().backward()
        return (x.grad * x).detach().cpu().numpy()

    def _single_dispatch_model_explanation(
        self,
        scored_df: pd.DataFrame,
        station: str,
        result: dict[str, Any],
        score_column: str,
        selected_index: Any,
    ) -> dict[str, Any]:
        """Explain one dispatch model (champion or challenger)."""
        features = list(result.get("features", []))
        if not result or not features:
            return {}

        selected = scored_df.loc[selected_index]
        architecture = result.get("architecture")
        global_importances = np.zeros(len(features), dtype=float)
        local = None
        bias = None
        importance_kind = "unavailable"

        if architecture == "lightgbm":
            model = result["model"]
            global_importances = np.asarray(model.feature_importances_, dtype=float)
            local_all, bias_all = self._lightgbm_local_contribution(
                model, scored_df.loc[[selected_index]], features
            )
            local = local_all[0]
            bias = float(bias_all[0])
            importance_kind = "lightgbm_global_feature_importance"
        else:
            scaler = None
            if "scalers" in getattr(self, "station_bundle", {}):
                # This branch is only used for direct bundle dictionaries.
                scaler = (
                    self.station_bundle.get("worker_scopes", {})
                    .get(str(selected.get("worker", "")), {})
                    .get("scalers", {})
                    .get(station)
                )
            if scaler is None:
                scaler = self._current_dispatch_scope.get("scalers", {}).get(station)

            if scaler is not None:
                scaled = scaler.transform(scored_df[features])
                model = rebuild(result).to(self.device)
                model.eval()
                global_importances = self._neural_global_importance(
                    model, len(features)
                )
                importance_kind = "neural_input_weight_magnitude_proxy"
                if architecture != "transformer":
                    local_all = self._neural_local_contribution(model, scaled)
                    row_pos = scored_df.index.get_loc(selected_index)
                    local = local_all[row_pos]
                else:
                    importance_kind = "transformer_input_weight_proxy"

        return {
            "model_architecture": architecture,
            "selected_candidate": str(selected.get("order_id", "")),
            "score": (
                None
                if pd.isna(selected.get(score_column))
                else float(selected[score_column])
            ),
            "bias": bias,
            "importance_kind": importance_kind,
            "features": self._feature_importance_rows(
                features,
                global_importances,
                selected[features],
                local_contributions=local,
            ),
        }

    def _dispatch_explanation(
        self,
        scored_df: pd.DataFrame,
        target_scope: dict[str, Any],
        selected_index: Any,
    ) -> dict[str, Any]:
        """Explain the selected dispatch candidate for champion and challenger."""
        station = str(scored_df.loc[selected_index, "decision_station"])
        self._current_dispatch_scope = target_scope

        champion = target_scope.get("champion", {}).get(station, {})
        challenger = target_scope.get("challenger", {}).get(station, {})

        champion_explanation = self._single_dispatch_model_explanation(
            scored_df, station, champion, "champion_score", selected_index
        )
        challenger_explanation = self._single_dispatch_model_explanation(
            scored_df, station, challenger, "challenger_score", selected_index
        )

        return {
            "selected_candidate": str(
                scored_df.loc[selected_index].get("order_id", "")
            ),
            "champion": champion_explanation,
            "challenger": challenger_explanation,
            # Keep this convenient field for callers that only need the
            # production/selected model explanation.
            "features": champion_explanation.get("features", []),
        }

    def _routing_explanation(
        self,
        scored_df: pd.DataFrame,
        worker_id: str,
        selected_index: Any,
    ) -> dict[str, Any]:
        """Explain the selected routing candidate using the worker bundle."""
        model_info = self.routing_bundle["worker_models"][worker_id]
        features = self.get_bundle_expected_features(
            stage="routing", scope_key=worker_id
        )
        selected_model = model_info.get("selected_model", "gbm_lambdarank")
        selected = scored_df.loc[selected_index]
        local = None
        bias = None

        if selected_model == "gbm_lambdarank":
            model = model_info["gbm_model"]
            local_all, bias_all = self._lightgbm_local_contribution(
                model, scored_df.loc[[selected_index]], features
            )
            local = local_all[0]
            bias = float(bias_all[0])
            bundle_rows = [
                r
                for r in self.routing_bundle.get("feature_importance", [])
                if str(r.get("worker")) == worker_id
            ]
            if bundle_rows:
                importance_map = {
                    r["feature"]: float(r["importance"]) for r in bundle_rows
                }
                global_importances = np.asarray(
                    [importance_map.get(f, 0.0) for f in features],
                    dtype=float,
                )
            else:
                global_importances = np.asarray(model.feature_importances_, dtype=float)
        else:
            scaler = self.routing_bundle["worker_scalers"][worker_id]
            scaled = scaler.transform(scored_df[features])
            model = RoutingRanker(len(features)).to(self.device)
            model.load_state_dict(model_info["mlp_state_dict"])
            model.eval()
            local_all = self._neural_local_contribution(model, scaled)
            local = local_all[scored_df.index.get_loc(selected_index)]
            global_importances = np.zeros(len(features), dtype=float)

        return {
            "model_architecture": selected_model,
            "selected_station": str(selected["candidate_station"]),
            "score": float(selected["routing_score"]),
            "bias": bias,
            "features": self._feature_importance_rows(
                features,
                global_importances,
                selected[features],
                local_contributions=local,
            ),
        }

    def validate_feature_conformity(
        self,
        actual_features: list[str],
        expected_features: list[str],
        stage: str,
        scope_key: str | None = None,
    ) -> None:
        """
        Validate that the inference feature representation exactly matches
        the feature schema stored with the loaded model bundle.

        Validation checks:
        1. missing features
        2. unexpected features
        3. feature ordering
        """

        actual = list(actual_features)
        expected = list(expected_features)

        missing = [feature for feature in expected if feature not in actual]
        unexpected = [feature for feature in actual if feature not in expected]
        order_match = actual == expected

        if missing or unexpected or not order_match:
            scope_text = f", scope={scope_key}" if scope_key is not None else ""

            details = [
                f"Inference feature conformity failed for stage={stage!r}{scope_text}."
            ]

            if missing:
                details.append(f"Missing features: {missing}")

            if unexpected:
                details.append(f"Unexpected features: {unexpected}")

            if not order_match:
                details.append(f"Expected feature order: {expected}")
                details.append(f"Actual feature order:   {actual}")
            raise ValueError("\n".join(details))

    def get_bundle_expected_features(
        self,
        stage: str,
        scope_key: str | None = None,
    ) -> list[str]:
        """
        Return the feature schema stored in the loaded model bundle.
        """

        if stage == "switch":
            if not self.switch_bundle:
                raise RuntimeError("Switch model bundle is not loaded.")

            features = self.switch_bundle.get("features", [])

        elif stage == "routing":
            if not self.routing_bundle:
                raise RuntimeError("Routing model bundle is not loaded.")

            worker_models = self.routing_bundle.get("worker_models", {})

            if scope_key is None:
                raise ValueError(
                    "scope_key is required to resolve routing bundle features."
                )

            if scope_key not in worker_models:
                raise ValueError(
                    f"No routing model bundle exists for worker {scope_key!r}."
                )

            features = self.routing_bundle.get("features", [])

            if not features:
                features = worker_models[scope_key].get("features", [])

        elif stage == "dispatch":
            if scope_key is not None and self.station_bundle:
                worker_scopes = self.station_bundle.get("worker_scopes", {})

                if scope_key in worker_scopes:
                    scope = worker_scopes[scope_key]

                    champion = scope.get("champion", {})

                    if champion:
                        first_result = next(iter(champion.values()))
                        features = first_result.get("features", [])

                    else:
                        features = scope.get("features", [])

                else:
                    features = []

            else:
                bundle = self.global_bundle or {}
                scope = bundle.get("global_scope", bundle)

                champion = scope.get("champion", {})

                if champion:
                    first_result = next(iter(champion.values()))
                    features = first_result.get("features", [])

                else:
                    features = scope.get("features", [])

        else:
            raise ValueError(f"Unknown stage: {stage}")

        features = list(features or [])

        if not features:
            raise ValueError(f"No trained features found in {stage!r} model bundle.")

        return features

    def validate_stage_features(
        self,
        stage: str,
        actual_features: list[str],
        scope_key: str | None = None,
    ) -> list[str]:
        """
        Validate the feature representation generated by the inference
        pipeline against the feature schema stored in the loaded model bundle.
        """

        expected_features = self.get_bundle_expected_features(
            stage=stage,
            scope_key=scope_key,
        )

        self.validate_feature_conformity(
            actual_features=actual_features,
            expected_features=expected_features,
            stage=stage,
            scope_key=scope_key,
        )

        return expected_features

    def prepare_inference_data(
        self,
        execution_path: str | Path | None = None,
        order_path: str | Path | None = None,
        transport_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Build inference state from the raw execution and planned-order logs."""
        execution_path = Path(execution_path or self.ACTUAL_LOG)
        order_path = Path(order_path or self.PLANNED_LOG)

        if transport_df is None:
            transport_df = pd.DataFrame()

        self._log(f"Inference input execution file: {execution_path}", inference=True)
        self._log(f"Inference input order file: {order_path}", inference=True)

        inputs = load_and_validate_pipeline_inputs(
            str(execution_path),
            str(order_path),
        )

        self._log(
            f"Validated raw input: execution_rows={len(inputs['execution_df'])}, "
            f"order_rows={len(inputs['order_df'])}",
            inference=True,
        )

        replay = run_event_replay(
            execution_df=inputs["execution_df"],
            order_df=inputs["order_df"],
            transport_df=transport_df,
            teacher_forcing=self.manifest.get("teacher_forcing", True),
        )

        required = [
            "switch_df",
            "routing_df",
            "station_queue_df",
            "global_queue_df",
        ]
        missing = [key for key in required if key not in replay]
        if missing:
            raise KeyError(
                f"Inference replay is missing required tables: {missing}. "
                f"Available keys: {list(replay.keys())}"
            )

        for key in required:
            self._log(
                f"Replay table {key}: rows={len(replay[key])}, columns={list(replay[key].columns)}",
                inference=True,
            )

        return {"inputs": inputs, "replay": replay}

    def prepare_switch_inference(
        self,
        switch_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Validate replayed switch state against the loaded switch bundle."""
        expected = self.get_bundle_expected_features(stage="switch")
        actual = [feature for feature in expected if feature in switch_df.columns]
        self.validate_feature_conformity(
            actual_features=actual,
            expected_features=expected,
            stage="switch",
        )
        return switch_df.copy(), expected

    def prepare_routing_inference(
        self,
        routing_df: pd.DataFrame,
        worker_id: str,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Apply routing enrichment/feature selection and validate the bundle schema."""
        enriched = enrich_routing_features(routing_df.copy())
        generated = _feature_list(enriched)
        expected = self.validate_stage_features(
            stage="routing",
            actual_features=generated,
            scope_key=worker_id,
        )
        return enriched, expected

    def prepare_dispatch_inference(
        self,
        dispatch_df: pd.DataFrame,
        scope_key: str | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Apply dispatch enrichment/feature selection and validate the bundle schema."""
        enriched = enrich(dispatch_df.copy())
        generated = features(enriched)
        expected = self.validate_stage_features(
            stage="dispatch",
            actual_features=generated,
            scope_key=scope_key,
        )
        return enriched, expected

    def decide_switch(self, state_df: pd.DataFrame) -> Dict[str, Any]:
        """Decide whether a worker should switch and explain the tree decision."""
        if not self.switch_bundle or not self.switch_bundle.get("worker_models"):
            return {
                "will_switch": 0,
                "switch_probability": 0.0,
                "reason": "no_switch_model",
            }

        worker_id = str(state_df["worker"].iloc[0])
        models = self.switch_bundle["worker_models"]
        hyperparams = self.switch_bundle["worker_hyperparameters"]
        if worker_id not in models:
            return {
                "will_switch": 0,
                "switch_probability": 0.0,
                "reason": "unmodeled_worker",
            }

        features = self.get_bundle_expected_features(stage="switch")
        actual_features = [
            feature for feature in features if feature in state_df.columns
        ]
        self.validate_feature_conformity(
            actual_features=actual_features,
            expected_features=features,
            stage="switch",
        )

        model = models[worker_id]
        threshold = hyperparams.get(worker_id, {}).get("decision_threshold", 0.5)
        pred, proba = _predict_with_threshold(model, state_df[features], threshold)

        importance_row = next(
            (
                r
                for r in self.switch_bundle.get("feature_importance", [])
                if str(r.get("worker")) == worker_id
            ),
            {},
        )
        importances = np.asarray(
            [float(importance_row.get(f, 0.0)) for f in features],
            dtype=float,
        )

        used_path = set()
        try:
            node_indicator = model.decision_path(state_df[features])
            node_ids = node_indicator.indices[
                node_indicator.indptr[0] : node_indicator.indptr[1]
            ]
            for node_id in node_ids:
                feature_index = int(model.tree_.feature[node_id])
                if feature_index >= 0:
                    used_path.add(features[feature_index])
        except Exception:
            pass

        return {
            "worker": worker_id,
            "will_switch": int(pred[0]),
            "switch_probability": float(proba[0]),
            "threshold_used": float(threshold),
            "feature_influence": self._feature_importance_rows(
                features,
                importances,
                state_df.iloc[0][features],
                used_in_tree_path=used_path,
            ),
        }

    def decide_routing(self, candidates_df: pd.DataFrame) -> Dict[str, Any]:
        """Score every routing candidate and explain the selected destination."""
        if candidates_df.empty:
            return {}

        if not self.routing_bundle or not self.routing_bundle.get("worker_models"):
            scored = candidates_df.copy()
            scored["routing_score"] = -scored["travel_time_sec"].astype(float)
            best_index = scored["routing_score"].idxmax()
            result = scored.loc[best_index].to_dict()
            result["candidate_scores"] = self._ranked_candidate_rows(
                scored, ["routing_score"], "candidate_station"
            )
            result["feature_influence"] = []
            result["model_architecture"] = "nearest_travel_fallback"
            return result

        worker_id = str(candidates_df["worker"].iloc[0])
        worker_models = self.routing_bundle["worker_models"]
        if worker_id not in worker_models:
            scored = candidates_df.copy()
            scored["routing_score"] = -scored["travel_time_sec"].astype(float)
            best_index = scored["routing_score"].idxmax()
            result = scored.loc[best_index].to_dict()
            result["candidate_scores"] = self._ranked_candidate_rows(
                scored, ["routing_score"], "candidate_station"
            )
            result["feature_influence"] = []
            result["model_architecture"] = "nearest_travel_fallback"
            return result

        df, features = self.prepare_routing_inference(
            candidates_df,
            worker_id,
        )

        model_info = worker_models[worker_id]
        scaler = self.routing_bundle["worker_scalers"][worker_id]
        selected_model = model_info.get("selected_model", "gbm_lambdarank")

        if selected_model == "gbm_lambdarank":
            scores = _score_gbm(model_info["gbm_model"], df, features)
        else:
            scaled_df = df.copy()
            scaled_df[features] = scaler.transform(df[features])
            scores = _score_mlp(model_info["mlp_state_dict"], scaled_df, features)

        df["routing_score"] = scores
        best_index = df["routing_score"].idxmax()
        result = df.loc[best_index].to_dict()
        result["candidate_scores"] = self._ranked_candidate_rows(
            df, ["routing_score"], "candidate_station"
        )
        result["candidate_count"] = int(len(df))
        if len(df) < 2:
            result["routing_warning"] = (
                "Only one routing candidate was supplied. The model cannot "
                "compare alternative stations."
            )
        elif int(result.get("is_current_station", 0)) == 1:
            result["routing_warning"] = (
                "The selected routing candidate is marked as the current station. "
                "If this inference follows will_switch=1, check that the routing "
                "candidate pool excludes the current station when a move is required."
            )
        explanation = self._routing_explanation(df, worker_id, best_index)
        result["feature_influence"] = explanation["features"]
        result["explanation"] = explanation
        result["model_architecture"] = selected_model
        return result

    def decide_dispatch(self, candidates_df: pd.DataFrame) -> Dict[str, Any]:
        """Score every dispatch candidate and explain the selected order."""
        has_worker = (
            "worker" in candidates_df.columns and candidates_df["worker"].notna().any()
        )
        scope_key = (
            str(candidates_df["worker"].dropna().iloc[0]) if has_worker else None
        )

        if has_worker and self.station_bundle:
            worker_scopes = self.station_bundle.get("worker_scopes", {})
            if scope_key in worker_scopes:
                target_scope = worker_scopes[scope_key]
            else:
                sort_col = (
                    "waiting_time"
                    if "waiting_time" in candidates_df.columns
                    else candidates_df.columns[0]
                )
                result = (
                    candidates_df.sort_values(sort_col, ascending=False)
                    .iloc[0]
                    .to_dict()
                )
                result.update(
                    {
                        "candidate_scores": [],
                        "feature_influence": [],
                        "reason": "unmodeled_worker",
                    }
                )
                return result
        else:
            bundle = self.global_bundle or {}
            target_scope = bundle.get("global_scope", bundle)

        prepared_df, expected_features = self.prepare_dispatch_inference(
            candidates_df,
            scope_key=scope_key,
        )

        scored_df = score_scope(prepared_df, target_scope)
        self.validate_feature_conformity(
            actual_features=[
                feature for feature in expected_features if feature in scored_df.columns
            ],
            expected_features=expected_features,
            stage="dispatch",
            scope_key=scope_key,
        )

        best_index = scored_df["champion_score"].idxmax()
        result = scored_df.loc[best_index].to_dict()

        result["candidate_scores"] = self._ranked_candidate_rows(
            scored_df,
            ["champion_score", "challenger_score"],
            "order_id",
        )
        explanation = self._dispatch_explanation(scored_df, target_scope, best_index)
        result["feature_influence"] = explanation.get("features", [])
        result["explanation"] = explanation
        return result

    def decide(self, state: Any, stage: str = "dispatch") -> Any:
        """Centralized interface for real-time decision routing."""
        if not getattr(self, "is_loaded", False):
            self._log("Models not loaded. Invoking model.load() ...")
            self.load()

        if isinstance(state, pd.DataFrame):
            df = state.copy()
        elif isinstance(state, dict) and "candidates" in state:
            df = pd.DataFrame(state["candidates"])
        elif isinstance(state, dict):
            df = pd.DataFrame([state])
        else:
            raise ValueError(
                "Unsupported state format. Pass a DataFrame or a dictionary."
            )

        if df.empty:
            return None

        if stage == "switch":
            return self.decide_switch(df)
        elif stage == "routing":
            return self.decide_routing(df)
        elif stage == "dispatch":
            return self.decide_dispatch(df)
        else:
            raise ValueError(f"Unknown decision stage: {stage}")


if __name__ == "__main__":
    model = LearnedControlModel(
        project_name="sim_combi",
        run_id="sim_01",
        simulation_id="test_simulation",
        mode=SETTINGS.mode,
        teacher_forcing=SETTINGS.teacher_forcing,
        include_challengers=True,
    )

    mode = "eval"

    if mode == "train":
        try:
            model.prepare_training_data()
            training_result = model.train()
            model.save()
            model._log(f"Training result: {training_result}")
        except Exception as exc:
            model._log(f"Training failed: {type(exc).__name__}: {exc}")
            raise

    else:
        # ------------------------------------------------------------
        # Inference starts from the raw execution/order files configured
        # for the project. inference.json is no longer an input.
        # ------------------------------------------------------------
        model.load()

        # Start a fresh inference log for this run.
        model.INFERENCE_LOG.write_text(
            f"Inference started: {_utc_now()}\n"
            f"Execution input: {model.ACTUAL_LOG}\n"
            f"Order input: {model.PLANNED_LOG}\n\n",
            encoding="utf-8",
        )

        try:
            inference = model.prepare_inference_data(
                execution_path=model.ACTUAL_LOG,
                order_path=model.PLANNED_LOG,
            )

            inputs = inference["inputs"]
            replay = inference["replay"]

            execution_df = inputs["execution_df"]
            order_df = inputs["order_df"]
            switch_df = replay["switch_df"]
            routing_df = replay["routing_df"]
            station_queue_df = replay["station_queue_df"]
            global_queue_df = replay["global_queue_df"]

            # --------------------------------------------------------
            # Record the exact raw inference input and reconstructed
            # decision tables in the text log.
            # --------------------------------------------------------
            with model.INFERENCE_LOG.open("a", encoding="utf-8") as log:
                log.write("RAW EXECUTION INPUT\n")
                log.write("==================\n")
                log.write(execution_df.to_csv(index=False, sep="\t"))
                log.write("\nRAW PLANNED ORDER INPUT\n")
                log.write("=======================\n")
                log.write(order_df.to_csv(index=False, sep="\t"))
                log.write("\nREPLAY: SWITCH\n")
                log.write("================\n")
                log.write(switch_df.to_csv(index=False, sep="\t"))
                log.write("\nREPLAY: ROUTING\n")
                log.write("=================\n")
                log.write(routing_df.to_csv(index=False, sep="\t"))
                log.write("\nREPLAY: STATION DISPATCH\n")
                log.write("=========================\n")
                log.write(station_queue_df.to_csv(index=False, sep="\t"))
                log.write("\nREPLAY: GLOBAL DISPATCH\n")
                log.write("========================\n")
                log.write(global_queue_df.to_csv(index=False, sep="\t"))

            # --------------------------------------------------------
            # Stage 1: Switch
            # --------------------------------------------------------
            if (
                not switch_df.empty
                and model.switch_bundle
                and model.switch_bundle.get("worker_models")
            ):
                switch_state, switch_features = model.prepare_switch_inference(
                    switch_df
                )
                switch_decision = model.decide_switch(switch_state)
            else:
                switch_features = []
                switch_decision = {
                    "will_switch": 0,
                    "switch_probability": 0.0,
                    "reason": "no_switch_model_or_state",
                }

            # --------------------------------------------------------
            # Stage 2: Routing
            # --------------------------------------------------------
            if (
                not routing_df.empty
                and "worker" in routing_df.columns
                and model.routing_bundle
                and model.routing_bundle.get("worker_models")
            ):
                routing_worker = str(routing_df["worker"].iloc[0])
                routing_state, routing_features = model.prepare_routing_inference(
                    routing_df,
                    routing_worker,
                )
                routing_decision = model.decide_routing(routing_state)
            elif not routing_df.empty:
                routing_features = []
                routing_decision = model.decide_routing(routing_df)
            else:
                routing_features = []
                routing_decision = {
                    "reason": "no_routing_state",
                    "candidate_scores": [],
                }

            # --------------------------------------------------------
            # Stage 3: Dispatch
            # --------------------------------------------------------
            if not station_queue_df.empty:
                dispatch_input = station_queue_df
            else:
                dispatch_input = global_queue_df

            if dispatch_input.empty:
                dispatch_features = []
                dispatch_decision = {
                    "reason": "no_dispatch_state",
                    "candidate_scores": [],
                }
            else:
                dispatch_scope_key = None
                if (
                    "worker" in dispatch_input.columns
                    and dispatch_input["worker"].notna().any()
                ):
                    dispatch_scope_key = str(dispatch_input["worker"].dropna().iloc[0])

                _, dispatch_features = model.prepare_dispatch_inference(
                    dispatch_input,
                    scope_key=dispatch_scope_key,
                )
                dispatch_decision = model.decide_dispatch(dispatch_input)

            # --------------------------------------------------------
            # Final result
            # --------------------------------------------------------
            final_decision = {
                "worker": switch_decision.get("worker")
                or dispatch_decision.get("worker"),
                "will_switch": switch_decision.get("will_switch"),
                "switch_probability": switch_decision.get("switch_probability"),
                "switch_threshold": switch_decision.get("threshold_used"),
                "station": dispatch_decision.get("decision_station"),
                "order_id": dispatch_decision.get("order_id"),
                "champion_score": dispatch_decision.get("champion_score"),
                "challenger_score": dispatch_decision.get("challenger_score"),
            }

            result = {
                "metadata": {
                    "generated_at_utc": _utc_now(),
                    "project_directory": str(model.PROJECT_DIRECTORY),
                    "model_output_directory": str(model.OUTPUT_DIRECTORY),
                    "execution_input": str(model.ACTUAL_LOG),
                    "order_input": str(model.PLANNED_LOG),
                    "feature_mode": getattr(SETTINGS, "feature_mode", None),
                    "teacher_forcing": model.manifest.get("teacher_forcing", True),
                },
                "input_summary": {
                    "execution_rows": int(len(execution_df)),
                    "order_rows": int(len(order_df)),
                    "switch_rows": int(len(switch_df)),
                    "routing_rows": int(len(routing_df)),
                    "station_dispatch_rows": int(len(station_queue_df)),
                    "global_dispatch_rows": int(len(global_queue_df)),
                },
                "schema": {
                    "switch_features": switch_features,
                    "routing_features": routing_features,
                    "dispatch_features": dispatch_features,
                },
                "stages": {
                    "switch": switch_decision,
                    "routing": routing_decision,
                    "dispatch": dispatch_decision,
                },
                "final_decision": final_decision,
            }

            with model.INFERENCE_RESULT.open("w", encoding="utf-8") as handle:
                json.dump(_json_safe(result), handle, indent=2, ensure_ascii=False)

            with model.INFERENCE_LOG.open("a", encoding="utf-8") as log:
                log.write("\nINFERENCE OUTPUT\n")
                log.write("================\n")
                log.write(json.dumps(_json_safe(result), indent=2, ensure_ascii=False))
                log.write("\n")
                log.write(f"\nInference result JSON: {model.INFERENCE_RESULT}\n")
                log.write(f"Inference completed: {_utc_now()}\n")

        except Exception as exc:
            model._log(
                f"Inference failed: {type(exc).__name__}: {exc}",
                inference=True,
            )
            raise
