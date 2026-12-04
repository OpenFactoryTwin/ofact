from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, List, Set
import pandas as pd


def find_repo_root(start_path: Path = Path(__file__)) -> Path:
    """Traverse upward from start_path to find the directory containing pyproject.toml."""
    start_path = start_path.resolve()
    for parent in [start_path] + list(start_path.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


REPO_ROOT = find_repo_root()


class ControlModel(ABC):
    """Abstract Base Class contract for OFacT Control Models."""

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        self.name = name
        self.config = config or {}
        self._is_trained = False
        self.is_loaded = False
        self.switch_bundle: Optional[Dict[str, Any]] = None
        self.routing_bundle: Optional[Dict[str, Any]] = None
        self.global_bundle: Optional[Dict[str, Any]] = None
        self.station_bundle: Optional[Dict[str, Any]] = None
        self.station_models: Optional[Dict[str, Dict[str, Any]]] = None
        self.global_models: Optional[Dict[str, Any]] = None

    def get_project_config(self, project_name: str | None = None) -> Dict[str, Any]:
        """Generates default paths for a given project within the projects/ directory."""
        target_project = project_name or self.name or "flowshop_sim"
        project_dir = REPO_ROOT / "projects" / target_project

        return {
            "project_name": target_project,
            "project_dir": str(project_dir),
            "data_dir": str(project_dir / "data"),
            "process_execution_log": str(
                project_dir / "scenarios" / "current" / "data" / "executions.xlsx"
            ),
            "planned_order_log": str(
                project_dir / "scenarios" / "current" / "data" / "orders.xlsx"
            ),
            "output_model_path": str(project_dir / "models" / "twin"),
            "switch_model_path": str(
                project_dir / "models" / "twin" / "switch" / "switch_model_bundle.pkl"
            ),
            "routing_model_path": str(
                project_dir / "models" / "twin" / "routing" / "routing_model_bundle.pt"
            ),
            "station_dispatch_model_path": str(
                project_dir
                / "models"
                / "twin"
                / "dispatch"
                / "station_dispatch_bundle.pt"
            ),
            "global_dispatch_model_path": str(
                project_dir
                / "models"
                / "twin"
                / "dispatch"
                / "global_dispatch_bundle.pt"
            ),
        }

    def get_modeled_workers(self) -> List[str]:
        """Returns a list of worker IDs trained in the switch bundle or station dispatch bundle."""
        workers: Set[str] = set()

        if self.switch_bundle and "worker_models" in self.switch_bundle:
            workers.update(self.switch_bundle["worker_models"].keys())

        if self.station_bundle and "worker_scopes" in self.station_bundle:
            workers.update(self.station_bundle["worker_scopes"].keys())

        return sorted(list(workers))

    def get_modeled_stations(self) -> List[str]:
        """Returns a list of station IDs trained in station and global dispatch bundles."""
        stations: Set[str] = set()

        # 1. From live reconstructed models
        if getattr(self, "station_models", None):
            for worker_stations in self.station_models.values():
                stations.update(worker_stations.keys())
        if getattr(self, "global_models", None):
            stations.update(self.global_models.keys())

        # 2. Fallback to raw loaded bundles if models aren't reconstructed yet
        if (
            not stations
            and self.station_bundle
            and "worker_scopes" in self.station_bundle
        ):
            for scope in self.station_bundle["worker_scopes"].values():
                champions = scope.get("champion", {})
                stations.update(champions.keys())

        if not stations and self.global_bundle and "global_scope" in self.global_bundle:
            global_champions = self.global_bundle["global_scope"].get("champion", {})
            stations.update(global_champions.keys())

        return sorted(list(stations))

    def get_trained_features(
        self, stage: str = "dispatch", scope_key: Optional[str] = None
    ) -> List[str]:
        """
        Returns the EXACT ordered list of feature names saved in the trained model bundle for the stage.
        stage options: 'switch', 'routing', 'dispatch'
        """
        if not self.is_loaded:
            raise RuntimeError(
                "Model parameters are not loaded. Call model.load() first."
            )

        if stage == "switch" and self.switch_bundle:
            return list(self.switch_bundle.get("features", []))

        if stage == "routing" and self.routing_bundle:
            return list(self.routing_bundle.get("features", []))

        if stage == "dispatch":
            if scope_key and self.station_bundle:
                worker_scopes = self.station_bundle.get("worker_scopes", {})
                if scope_key in worker_scopes:
                    # Traverses worker_scope -> champion -> first station -> features
                    champions = worker_scopes[scope_key].get("champion", {})
                    for station_meta in champions.values():
                        if "features" in station_meta:
                            return list(station_meta["features"])

            if self.global_bundle and "global_scope" in self.global_bundle:
                champions = self.global_bundle["global_scope"].get("champion", {})
                for station_meta in champions.values():
                    if "features" in station_meta:
                        return list(station_meta["features"])

        return []

    def validate_inference_schema(
        self, candidates_df: pd.DataFrame, expected_features: List[str]
    ) -> bool:
        """Validates that incoming raw inference payload contains required base features."""
        if candidates_df.empty:
            raise ValueError("[Schema Validation Error] Candidate DataFrame is empty.")

        base_features = [
            f
            for f in expected_features
            if not f.endswith("_rank")
            and f not in ("champion_score", "urgency_flag", "past_due")
        ]

        missing_features = [f for f in base_features if f not in candidates_df.columns]
        if missing_features:
            raise ValueError(
                f"\n[Schema Drift Error]: Incoming payload is missing required base features: {missing_features}\n"
                f"Expected base features: {base_features}\n"
                f"Provided payload columns: {list(candidates_df.columns)}"
            )

        non_numeric = [
            f
            for f in base_features
            if not pd.api.types.is_numeric_dtype(candidates_df[f])
        ]
        if non_numeric:
            raise TypeError(
                f"[Type Drift Error] Features expected to be numeric are non-numeric: {non_numeric}"
            )

        return True

    @abstractmethod
    def prepare_training_data(self, *args, **kwargs) -> Any:
        pass

    @abstractmethod
    def train(
        self,
        switch_training_examples: Any,
        routing_training_examples: Any,
        station_dispatch_training_examples: Any,
        global_dispatch_training_examples: Any,
    ) -> Any:
        pass

    @abstractmethod
    def save(self, path: str | Path) -> None:
        pass

    @abstractmethod
    def load(self, model_dir: str | Path | None = None, **kwargs) -> None:
        pass

    @abstractmethod
    def decide(self, state: Any, stage: str = "dispatch") -> Any:
        """Runtime interface for live simulation decisions.
        Responsible for Payload extraction, input schema validation,
        scope targeting (Worker vs. Global), and picking the top row.

        Makes use of the helper methods: validate_inference_schema and score_scope.
        Validate inference checks for schema drift and type drift, raising exceptions if the incoming state is invalid.
        Scope scoring is responsible for determining which model to use based on the incoming state,
        and then returning the top decision from that model's output. it does Candidate feature enrichment (enrich()),
        feature scaling via pre-fitted scalers, model inference (predict / forward), and attaching the resulting champion_score.

        """
        pass
