from __future__ import annotations

from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from ofact.twin.model_learning.learning.control_rule.config import SETTINGS

SWITCH_BUNDLE_VERSION = 3
VALID_MODES = {"auto", "train", "eval"}


def _setting(name: str, default: Any) -> Any:
    """Read a setting while retaining safe defaults for older config files."""
    return getattr(SETTINGS, name, default)


def _as_python_scalar(value: Any) -> Any:
    """Convert NumPy scalars into values that serialize cleanly."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _validate_switch_schema(
    switch_df: pd.DataFrame,
    features: list[str],
) -> set[str]:
    """Validates required columns and returns the set of required features/metadata."""
    required = {
        "worker",
        "decision_id",
        "decision_time",
        "will_switch",
        *features,
    }
    missing = required - set(switch_df.columns)
    if missing:
        raise KeyError(
            f"Switch dataframe is missing required columns: {sorted(missing)}"
        )
    return required


def _prepare_switch_training_data(
    switch_df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove observations that must not enter switch-model training."""
    data = switch_df.copy()
    counts = {
        "input_rows": int(len(data)),
        "censored_rows_removed": 0,
        "feasibility_conflicts_removed": 0,
        "invalid_feature_rows_removed": 0,
    }

    if "next_station_observed" in data.columns:
        censored = data["next_station_observed"].fillna(0).astype(int) != 1
    else:
        censored = data["will_switch"].isna()

    counts["censored_rows_removed"] = int(censored.sum())
    data = data.loc[~censored].copy()

    if "switch_feasibility_conflict" in data.columns:
        conflict = data["switch_feasibility_conflict"].fillna(0).astype(int) == 1
        counts["feasibility_conflicts_removed"] = int(conflict.sum())
        data = data.loc[~conflict].copy()

    before_validity = len(data)
    data = data.dropna(subset=features + ["will_switch"]).copy()

    feature_array = data[features].to_numpy(dtype=float)
    finite_mask = np.isfinite(feature_array).all(axis=1)
    data = data.loc[finite_mask].copy()
    counts["invalid_feature_rows_removed"] = int(before_validity - len(data))

    data["will_switch"] = data["will_switch"].astype(int)
    invalid_targets = set(data["will_switch"].unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(
            f"Switch target contains unsupported values: {sorted(invalid_targets)}"
        )

    data["worker"] = data["worker"].astype(str)
    data["decision_time"] = pd.to_datetime(data["decision_time"], errors="coerce")
    if data["decision_time"].isna().any():
        raise ValueError("Switch data contains invalid decision_time values.")

    data = data.sort_values(
        ["worker", "decision_time", "decision_id"], kind="stable"
    ).reset_index(drop=True)
    counts["usable_rows"] = int(len(data))
    return data, counts


def calculate_switch_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Calculate imbalance-aware binary metrics for class 1 = switch."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if y_true.size == 0:
        return {
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "switch_precision": np.nan,
            "switch_recall": np.nan,
            "switch_f1": np.nan,
            "true_negative": 0,
            "false_positive": 0,
            "false_negative": 0,
            "true_positive": 0,
            "actual_stay_count": 0,
            "actual_switch_count": 0,
            "predicted_stay_count": 0,
            "predicted_switch_count": 0,
            "evaluated_decisions": 0,
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        acc = float(accuracy_score(y_true, y_pred))
        bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        prec = float(
            precision_score(y_true, y_pred, pos_label=1, labels=[0, 1], zero_division=0)
        )
        rec = float(
            recall_score(y_true, y_pred, pos_label=1, labels=[0, 1], zero_division=0)
        )
        f1 = float(
            f1_score(y_true, y_pred, pos_label=1, labels=[0, 1], zero_division=0)
        )

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "switch_precision": prec,
        "switch_recall": rec,
        "switch_f1": f1,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "actual_stay_count": int((y_true == 0).sum()),
        "actual_switch_count": int((y_true == 1).sum()),
        "predicted_stay_count": int((y_pred == 0).sum()),
        "predicted_switch_count": int((y_pred == 1).sum()),
        "evaluated_decisions": int(y_true.size),
    }


def calculate_switch_benchmarks(
    y_true: Any,
    seed: int,
) -> dict[str, Any]:
    """Calculate naive switch benchmarks on the same evaluation observations."""
    y_true = np.asarray(y_true, dtype=int)
    if y_true.size == 0:
        return {}

    total = int(y_true.size)
    stay_count = int((y_true == 0).sum())
    switch_count = int((y_true == 1).sum())
    stay_prevalence = stay_count / total
    switch_prevalence = switch_count / total

    always_stay = calculate_switch_metrics(y_true, np.zeros(total, dtype=int))
    always_switch = calculate_switch_metrics(y_true, np.ones(total, dtype=int))

    repetitions = max(
        20,
        int(_setting("switch_random_benchmark_repetitions", 200)),
    )
    rng = np.random.default_rng(seed)
    random_rows: list[dict[str, Any]] = []
    for _ in range(repetitions):
        random_prediction = rng.choice(
            [0, 1],
            size=total,
            p=[stay_prevalence, switch_prevalence],
        )
        random_rows.append(calculate_switch_metrics(y_true, random_prediction))

    random_metrics: dict[str, float] = {}
    for metric_name in (
        "accuracy",
        "balanced_accuracy",
        "switch_precision",
        "switch_recall",
        "switch_f1",
    ):
        values = np.asarray([row[metric_name] for row in random_rows], dtype=float)
        random_metrics[metric_name] = float(values.mean())
        random_metrics[f"{metric_name}_std"] = float(values.std())

    def extract(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            f"{prefix}_accuracy": metrics["accuracy"],
            f"{prefix}_balanced_accuracy": metrics["balanced_accuracy"],
            f"{prefix}_switch_precision": metrics["switch_precision"],
            f"{prefix}_switch_recall": metrics["switch_recall"],
            f"{prefix}_switch_f1": metrics["switch_f1"],
        }

    return {
        "stay_prevalence": float(stay_prevalence),
        "switch_prevalence": float(switch_prevalence),
        **extract("always_stay", always_stay),
        **extract("always_switch", always_switch),
        **extract("random", random_metrics),
        "random_accuracy_std": random_metrics["accuracy_std"],
        "random_balanced_accuracy_std": random_metrics["balanced_accuracy_std"],
        "random_switch_precision_std": random_metrics["switch_precision_std"],
        "random_switch_recall_std": random_metrics["switch_recall_std"],
        "random_switch_f1_std": random_metrics["switch_f1_std"],
        "random_benchmark_repetitions": repetitions,
    }


def _add_benchmarks_and_lifts(
    metric: dict[str, Any],
    y_true: Any,
) -> dict[str, Any]:
    """Attach naive benchmarks and model lift values to a metric row."""
    benchmarks = calculate_switch_benchmarks(
        y_true=y_true,
        seed=int(SETTINGS.seed),
    )
    metric.update(benchmarks)
    metric.update(
        {
            "accuracy_lift_vs_always_stay": (
                metric["accuracy"] - benchmarks["always_stay_accuracy"]
            ),
            "balanced_accuracy_lift_vs_always_stay": (
                metric["balanced_accuracy"]
                - benchmarks["always_stay_balanced_accuracy"]
            ),
            "switch_f1_lift_vs_always_stay": (
                metric["switch_f1"] - benchmarks["always_stay_switch_f1"]
            ),
            "accuracy_lift_vs_random": (
                metric["accuracy"] - benchmarks["random_accuracy"]
            ),
            "balanced_accuracy_lift_vs_random": (
                metric["balanced_accuracy"] - benchmarks["random_balanced_accuracy"]
            ),
            "switch_f1_lift_vs_random": (
                metric["switch_f1"] - benchmarks["random_switch_f1"]
            ),
        }
    )
    return metric


def _positive_class_probability(
    model: DecisionTreeClassifier,
    feature_frame: pd.DataFrame,
) -> np.ndarray:
    probability = model.predict_proba(feature_frame)
    if 1 not in model.classes_:
        return np.zeros(len(feature_frame), dtype=float)
    index = int(np.where(model.classes_ == 1)[0][0])
    return probability[:, index]


def _predict_with_threshold(
    model: DecisionTreeClassifier,
    feature_frame: pd.DataFrame,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary switch predictions and positive-class probabilities."""
    probability = _positive_class_probability(model, feature_frame)
    prediction = (probability >= float(threshold)).astype(int)
    return prediction, probability


def select_switch_hyperparameters(
    training_df: pd.DataFrame,
    features: list[str],
) -> dict[str, Any]:
    """Select tree hyperparameters and switch threshold using temporal CV only."""
    data = training_df.sort_values(
        ["decision_time", "decision_id"], kind="stable"
    ).reset_index(drop=True)

    balanced_accuracy_floor = float(_setting("switch_min_cv_balanced_accuracy", 0.60))
    default_threshold = float(_setting("switch_default_threshold", 0.50))
    default_result = {
        "max_depth": 3,
        "min_samples_leaf": 1,
        "ccp_alpha": 0.0,
        "class_weight": None,
        "decision_threshold": default_threshold,
        "mean_balanced_accuracy": np.nan,
        "mean_switch_precision": np.nan,
        "mean_switch_recall": np.nan,
        "mean_switch_f1": np.nan,
        "balanced_accuracy_std": np.nan,
        "switch_f1_std": np.nan,
        "valid_cv_folds": 0,
        "balanced_accuracy_floor": balanced_accuracy_floor,
        "selection_status": "default_used_no_valid_temporal_cv",
    }

    requested_splits = int(_setting("switch_temporal_cv_splits", 3))
    n_splits = min(requested_splits, len(data) - 1)
    if n_splits < 2:
        default_result["selection_status"] = (
            "default_used_insufficient_temporal_cv_data"
        )
        return default_result

    tree_candidates = product(
        _setting("switch_max_depth_candidates", (2, 3, 4, 5, 6, 8)),
        _setting(
            "switch_min_samples_leaf_candidates",
            (1, 2, 3, 5, 0.05, 0.10),
        ),
        _setting("switch_ccp_alpha_candidates", (0.0,)),
        _setting("switch_class_weight_candidates", (None, "balanced")),
    )
    thresholds = tuple(
        float(value)
        for value in _setting(
            "switch_threshold_candidates",
            (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
        )
    )
    if not thresholds:
        thresholds = (default_threshold,)

    splitter = TimeSeriesSplit(n_splits=n_splits)
    results: list[dict[str, Any]] = []

    temporal_splits = list(splitter.split(data))

    for max_depth, min_samples_leaf, ccp_alpha, class_weight in tree_candidates:
        fold_outputs: list[tuple[np.ndarray, np.ndarray]] = []

        for train_index, validation_index in temporal_splits:
            fold_train = data.iloc[train_index]
            fold_validation = data.iloc[validation_index]
            y_train = fold_train["will_switch"].astype(int)
            y_validation = fold_validation["will_switch"].astype(int)

            if y_train.nunique() < 2 or y_validation.nunique() < 2:
                continue

            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                ccp_alpha=float(ccp_alpha),
                class_weight=class_weight,
                random_state=SETTINGS.seed,
            )
            model.fit(fold_train[features], y_train)
            probability = _positive_class_probability(model, fold_validation[features])
            fold_outputs.append((y_validation.to_numpy(dtype=int), probability))

        if not fold_outputs:
            continue

        for threshold in thresholds:
            balanced_scores: list[float] = []
            precision_scores: list[float] = []
            recall_scores: list[float] = []
            f1_scores: list[float] = []

            for y_validation, probability in fold_outputs:
                prediction = (probability >= threshold).astype(int)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=UserWarning)
                    balanced_scores.append(
                        float(balanced_accuracy_score(y_validation, prediction))
                    )
                    precision_scores.append(
                        float(
                            precision_score(
                                y_validation,
                                prediction,
                                pos_label=1,
                                labels=[0, 1],
                                zero_division=0,
                            )
                        )
                    )
                    recall_scores.append(
                        float(
                            recall_score(
                                y_validation,
                                prediction,
                                pos_label=1,
                                labels=[0, 1],
                                zero_division=0,
                            )
                        )
                    )
                    f1_scores.append(
                        float(
                            f1_score(
                                y_validation,
                                prediction,
                                pos_label=1,
                                labels=[0, 1],
                                zero_division=0,
                            )
                        )
                    )

            results.append(
                {
                    "max_depth": _as_python_scalar(max_depth),
                    "min_samples_leaf": _as_python_scalar(min_samples_leaf),
                    "ccp_alpha": float(ccp_alpha),
                    "class_weight": class_weight,
                    "decision_threshold": float(threshold),
                    "mean_balanced_accuracy": float(np.mean(balanced_scores)),
                    "mean_switch_precision": float(np.mean(precision_scores)),
                    "mean_switch_recall": float(np.mean(recall_scores)),
                    "mean_switch_f1": float(np.mean(f1_scores)),
                    "balanced_accuracy_std": float(np.std(balanced_scores)),
                    "switch_f1_std": float(np.std(f1_scores)),
                    "valid_cv_folds": int(len(f1_scores)),
                    "balanced_accuracy_floor": balanced_accuracy_floor,
                    "selection_status": "selected_by_temporal_cv",
                }
            )

    if not results:
        return default_result

    eligible = [
        result
        for result in results
        if result["mean_balanced_accuracy"] >= balanced_accuracy_floor
    ]
    selection_pool = eligible or results
    floor_status = (
        "selected_by_temporal_cv_f1_with_balanced_accuracy_floor"
        if eligible
        else "selected_by_temporal_cv_f1_floor_not_met"
    )

    def ranking_key(result: dict[str, Any]) -> tuple[Any, ...]:
        depth = result["max_depth"]
        depth_complexity = 10**9 if depth is None else int(depth)
        return (
            result["mean_switch_f1"],
            result["mean_switch_precision"],
            result["mean_balanced_accuracy"],
            result["mean_switch_recall"],
            -result["switch_f1_std"],
            -result["balanced_accuracy_std"],
            int(result["class_weight"] is None),
            -depth_complexity,
        )

    best = max(selection_pool, key=ranking_key).copy()
    best["selection_status"] = floor_status
    best["evaluated_candidate_count"] = int(len(results))
    best["eligible_candidate_count"] = int(len(eligible))
    return best


def _atomic_joblib_dump(bundle: dict[str, Any], path: Path) -> None:
    """Persist a complete bundle without leaving a partial final file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        prefix=path.stem + "_",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        joblib.dump(bundle, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _bundle_compatibility_reason(
    bundle: dict[str, Any],
    features: list[str],
) -> str | None:
    if bundle.get("bundle_version") != SWITCH_BUNDLE_VERSION:
        return "bundle_version_changed"
    if list(bundle.get("features", [])) != list(features):
        return "feature_schema_changed"
    if not bundle.get("worker_models"):
        return "bundle_contains_no_worker_models"
    if not bundle.get("worker_hyperparameters"):
        return "bundle_contains_no_worker_hyperparameters"
    return None


def _evaluate_scored_switch_data(
    scored_df: pd.DataFrame,
    evaluation_scope: str,
) -> pd.DataFrame:
    """Evaluate available predictions on labeled, non-censored rows."""
    evaluation = scored_df[
        scored_df["switch_model_available"].eq(1)
        & scored_df["switch_pred"].notna()
        & scored_df["will_switch"].notna()
    ].copy()

    if "next_station_observed" in evaluation.columns:
        evaluation = evaluation[
            evaluation["next_station_observed"].fillna(0).astype(int).eq(1)
        ]
    if "switch_feasibility_conflict" in evaluation.columns:
        evaluation = evaluation[
            evaluation["switch_feasibility_conflict"].fillna(0).astype(int).eq(0)
        ]

    rows: list[dict[str, Any]] = []
    for worker, group in evaluation.groupby("worker", sort=False):
        metric = calculate_switch_metrics(group["will_switch"], group["switch_pred"])
        metric.update(
            {
                "worker": str(worker),
                "evaluation_scope": evaluation_scope,
            }
        )
        _add_benchmarks_and_lifts(metric, group["will_switch"])
        rows.append(metric)
    return pd.DataFrame(rows)


def run_switch_pipeline(
    switch_df: pd.DataFrame,
    mode: str = "auto",
    force_retrain: bool = False,
    switch_model_path: str | Path = SETTINGS.switch_model_path,
) -> dict[str, Any]:
    """Train/load, score, and evaluate per-worker switch classifiers."""
    mode = str(mode).lower().strip()
    if mode not in VALID_MODES:
        raise ValueError(
            f"Unsupported switch mode {mode!r}. Expected one of {sorted(VALID_MODES)}."
        )
    if switch_df is None or switch_df.empty:
        raise ValueError("Switch pipeline received an empty dataframe.")

    df = switch_df.copy()
    df["worker"] = df["worker"].astype(str)
    df["decision_time"] = pd.to_datetime(df["decision_time"], errors="coerce")
    df = df.sort_values(
        ["worker", "decision_time", "decision_id"], kind="stable"
    ).reset_index(drop=True)

    features = list(SETTINGS.switch_features)
    _validate_switch_schema(df, features)

    path = Path(switch_model_path)

    path.parent.mkdir(parents=True, exist_ok=True)

    bundle: dict[str, Any] | None = None
    retrain = bool(force_retrain or mode == "train")
    retrain_reason = (
        "force_retrain" if force_retrain else "train_mode" if mode == "train" else None
    )

    if not retrain:
        if not path.exists():
            if mode == "eval":
                raise FileNotFoundError(
                    f"Switch bundle does not exist for eval mode: {path}"
                )
            retrain = True
            retrain_reason = "bundle_missing"
        else:
            try:
                bundle = joblib.load(path)
            except Exception as error:
                if mode == "eval":
                    raise RuntimeError(
                        f"Switch bundle could not be loaded in eval mode: {error}"
                    ) from error
                retrain = True
                retrain_reason = "bundle_load_failed"

    if bundle is not None and not retrain:
        incompatibility = _bundle_compatibility_reason(bundle, features)
        if incompatibility:
            if mode == "eval":
                raise RuntimeError(
                    f"Switch bundle is incompatible with eval data: {incompatibility}"
                )
            retrain = True
            retrain_reason = incompatibility

    preparation_counts: dict[str, int] = {}

    if retrain:
        training_data, preparation_counts = _prepare_switch_training_data(df, features)
        if training_data.empty:
            raise RuntimeError("No usable switch observations remain for training.")

        models: dict[str, DecisionTreeClassifier] = {}
        training_metrics: list[dict[str, Any]] = []
        importance_rows: list[dict[str, Any]] = []
        test_decisions: dict[str, list[Any]] = {}
        skipped_workers: dict[str, dict[str, Any]] = {}
        worker_hyperparameters: dict[str, dict[str, Any]] = {}

        minimum_decisions = int(_setting("min_switch_decisions", 20))
        minimum_per_class = int(_setting("min_switch_examples_per_class", 3))

        for worker, group in training_data.groupby("worker", sort=False):
            group = group.sort_values(
                ["decision_time", "decision_id"], kind="stable"
            ).reset_index(drop=True)

            duplicate_ids = group["decision_id"].duplicated(keep=False)
            if duplicate_ids.any():
                skipped_workers[str(worker)] = {
                    "reason": "duplicate_decision_ids",
                    "decision_count": int(group["decision_id"].nunique()),
                }
                continue

            decision_count = int(group["decision_id"].nunique())
            class_counts = group["will_switch"].value_counts().to_dict()

            if decision_count < minimum_decisions:
                skipped_workers[str(worker)] = {
                    "reason": "insufficient_switch_decisions",
                    "decision_count": decision_count,
                    "required_count": minimum_decisions,
                    "class_counts": class_counts,
                }
                continue

            if group["will_switch"].nunique() < 2:
                skipped_workers[str(worker)] = {
                    "reason": "single_target_class",
                    "decision_count": decision_count,
                    "class_counts": class_counts,
                }
                continue

            if min(class_counts.get(0, 0), class_counts.get(1, 0)) < minimum_per_class:
                skipped_workers[str(worker)] = {
                    "reason": "insufficient_examples_in_minority_class",
                    "decision_count": decision_count,
                    "required_per_class": minimum_per_class,
                    "class_counts": class_counts,
                }
                continue

            split_index = max(
                1,
                min(
                    int(decision_count * float(SETTINGS.train_test_split_ratio)),
                    decision_count - 1,
                ),
            )
            train_df = group.iloc[:split_index].copy()
            test_df = group.iloc[split_index:].copy()

            if train_df["will_switch"].nunique() < 2:
                skipped_workers[str(worker)] = {
                    "reason": "training_partition_single_class",
                    "train_rows": int(len(train_df)),
                    "test_rows": int(len(test_df)),
                }
                continue

            selected = select_switch_hyperparameters(train_df, features)
            model = DecisionTreeClassifier(
                max_depth=selected["max_depth"],
                min_samples_leaf=selected["min_samples_leaf"],
                ccp_alpha=float(selected["ccp_alpha"]),
                class_weight=selected["class_weight"],
                random_state=SETTINGS.seed,
            )
            model.fit(train_df[features], train_df["will_switch"])
            prediction, probability = _predict_with_threshold(
                model,
                test_df[features],
                threshold=float(selected["decision_threshold"]),
            )

            metric = calculate_switch_metrics(test_df["will_switch"], prediction)
            metric.update(
                {
                    "worker": str(worker),
                    "evaluation_scope": "training_holdout",
                    "train_rows": int(len(train_df)),
                    "test_rows": int(len(test_df)),
                    "train_stay_count": int((train_df["will_switch"] == 0).sum()),
                    "train_switch_count": int((train_df["will_switch"] == 1).sum()),
                    "mean_holdout_switch_probability": float(np.mean(probability)),
                    **selected,
                }
            )
            _add_benchmarks_and_lifts(metric, test_df["will_switch"])

            models[str(worker)] = model
            training_metrics.append(metric)
            test_decisions[str(worker)] = test_df["decision_id"].tolist()
            worker_hyperparameters[str(worker)] = selected
            importance_rows.append(
                {
                    "worker": str(worker),
                    **dict(zip(features, model.feature_importances_)),
                }
            )

        no_trainable_workers = not models

        bundle = {
            "bundle_type": "switch_per_worker",
            "bundle_version": SWITCH_BUNDLE_VERSION,
            "worker_models": models,
            "worker_hyperparameters": worker_hyperparameters,
            "features": features,
            "workers": sorted(models),
            "training_metrics": training_metrics,
            "feature_importance": importance_rows,
            "test_decisions": test_decisions,
            "skipped_workers": skipped_workers,
            "preparation_counts": preparation_counts,
            "no_trainable_workers": no_trainable_workers,
            "training_config": {
                "train_test_split_ratio": float(SETTINGS.train_test_split_ratio),
                "min_switch_decisions": minimum_decisions,
                "min_switch_examples_per_class": minimum_per_class,
                "switch_observation_time": "processing_end",
                "selection_objective": (
                    "maximize_switch_f1_subject_to_balanced_accuracy_floor"
                ),
                "min_cv_balanced_accuracy": float(
                    _setting("switch_min_cv_balanced_accuracy", 0.60)
                ),
                "threshold_candidates": list(
                    _setting(
                        "switch_threshold_candidates",
                        (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
                    )
                ),
                "seed": int(SETTINGS.seed),
            },
        }
        _atomic_joblib_dump(bundle, path)

    if bundle is None:
        raise RuntimeError("Switch bundle was neither loaded nor trained.")

    df["switch_pred"] = np.nan
    df["switch_probability"] = np.nan
    df["switch_model_available"] = 0
    df["switch_decision_threshold"] = np.nan

    for worker, model in bundle["worker_models"].items():
        worker_mask = df["worker"].astype(str).eq(str(worker))
        finite_features = pd.Series(False, index=df.index)
        if worker_mask.any():
            candidate_features = df.loc[worker_mask, bundle["features"]]
            local_valid = candidate_features.notna().all(axis=1) & np.isfinite(
                candidate_features.to_numpy(dtype=float)
            ).all(axis=1)
            finite_features.loc[candidate_features.index] = local_valid

        valid_mask = worker_mask & finite_features
        if not valid_mask.any():
            continue

        selected = bundle["worker_hyperparameters"].get(str(worker), {})
        threshold = float(
            selected.get(
                "decision_threshold",
                _setting("switch_default_threshold", 0.50),
            )
        )
        feature_frame = df.loc[valid_mask, bundle["features"]]
        prediction, probability = _predict_with_threshold(
            model, feature_frame, threshold
        )
        df.loc[valid_mask, "switch_pred"] = prediction
        df.loc[valid_mask, "switch_probability"] = probability
        df.loc[valid_mask, "switch_decision_threshold"] = threshold
        df.loc[valid_mask, "switch_model_available"] = 1

    df["switch_correct"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    correctness_mask = df["switch_pred"].notna() & df["will_switch"].notna()
    df.loc[correctness_mask, "switch_correct"] = (
        df.loc[correctness_mask, "switch_pred"].astype(int).to_numpy()
        == df.loc[correctness_mask, "will_switch"].astype(int).to_numpy()
    ).astype(int)

    current_metrics = _evaluate_scored_switch_data(
        df,
        evaluation_scope=(
            "current_evaluation_data" if mode == "eval" else "current_run_data"
        ),
    )
    training_metrics_df = pd.DataFrame(bundle.get("training_metrics", []))

    total_rows = int(len(df))
    modeled_rows = int(df["switch_model_available"].eq(1).sum())
    coverage = pd.DataFrame(
        [
            {
                "total_switch_rows": total_rows,
                "modeled_switch_rows": modeled_rows,
                "unmodeled_switch_rows": total_rows - modeled_rows,
                "switch_model_coverage": (
                    modeled_rows / total_rows if total_rows else 0.0
                ),
                "modeled_workers": int(len(bundle["worker_models"])),
                "skipped_workers": int(len(bundle.get("skipped_workers", {}))),
            }
        ]
    )

    return {
        "switch_df": df,
        "metrics": current_metrics,
        "training_metrics": training_metrics_df,
        "feature_importance": pd.DataFrame(bundle.get("feature_importance", [])),
        "hyperparameters": pd.DataFrame.from_dict(
            bundle.get("worker_hyperparameters", {}), orient="index"
        )
        .rename_axis("worker")
        .reset_index(),
        "coverage": coverage,
        "skipped_workers": bundle.get("skipped_workers", {}),
        "bundle": bundle,
        "retrained": bool(retrain),
        "retrain_reason": retrain_reason,
        "status": "no_trainable_workers"
        if not bundle.get("worker_models")
        else "trained",
        "compatibility_note": (
            None
            if bundle.get("worker_models")
            else "No switch models could be trained: every candidate resource was "
            "skipped (see skipped_workers for per-resource reasons)."
        ),
    }
