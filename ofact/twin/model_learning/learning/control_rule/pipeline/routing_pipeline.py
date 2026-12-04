from __future__ import annotations

import copy
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler

try:
    import lightgbm as lgb
    from lightgbm import LGBMRanker
except ImportError as error:
    raise ImportError(
        "The upgraded routing pipeline requires LightGBM. "
        "Install it with: pip install lightgbm"
    ) from error

from ofact.twin.model_learning.learning.control_rule.config import (
    DISPATCH_TOP_KS,
    SETTINGS,
)

ROUTING_BUNDLE_VERSION = 3
VALID_MODES = {"auto", "train", "eval"}


def _setting(name: str, default: Any) -> Any:
    return getattr(SETTINGS, name, default)


def _seed_all() -> None:
    seed = int(SETTINGS.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RoutingRanker(nn.Module):
    def __init__(self, n_feature: int, dropout: float | None = None):
        super().__init__()
        d = SETTINGS.dropout_rate if dropout is None else dropout
        h = max(8, n_feature * 2)
        self.net = nn.Sequential(
            nn.Linear(n_feature, h),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def enrich_routing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a small set of explicit, operationally interpretable interactions."""
    out = df.copy()
    epsilon = 1.0

    if {"travel_time_sec", "queue_depth"}.issubset(out.columns):
        out["travel_x_queue_depth"] = out["travel_time_sec"].astype(float) * out[
            "queue_depth"
        ].astype(float)
        out["queue_depth_per_travel"] = out["queue_depth"].astype(float) / (
            out["travel_time_sec"].astype(float) + epsilon
        )

    if {"travel_time_sec", "queue_max_wait"}.issubset(out.columns):
        out["queue_max_wait_per_travel"] = out["queue_max_wait"].astype(float) / (
            out["travel_time_sec"].astype(float) + epsilon
        )

    if {"travel_time_sec", "queue_mean_wait"}.issubset(out.columns):
        out["queue_mean_wait_per_travel"] = out["queue_mean_wait"].astype(float) / (
            out["travel_time_sec"].astype(float) + epsilon
        )

    # Create missing within-decision ranks only when replay did not already do so.
    group = ["worker", "decision_id"]
    rank_specs = {
        "queue_depth_rank": ("queue_depth", False),
        "queue_wait_rank": ("queue_max_wait", False),
        "queue_mean_wait_rank": ("queue_mean_wait", False),
        "travel_rank": ("travel_time_sec", True),
    }
    for output, (source, ascending) in rank_specs.items():
        if output not in out.columns and source in out.columns:
            out[output] = out.groupby(group, dropna=False)[source].rank(
                pct=True,
                method="average",
                ascending=ascending,
            )

    return out


def _feature_list(df: pd.DataFrame) -> list[str]:
    configured = list(SETTINGS.routing_features)
    interactions = [
        "travel_x_queue_depth",
        "queue_depth_per_travel",
        "queue_max_wait_per_travel",
        "queue_mean_wait_per_travel",
        "queue_mean_wait_rank",
    ]
    wanted = configured + [f for f in interactions if f not in configured]
    return [
        feature
        for feature in wanted
        if feature in df.columns and pd.api.types.is_numeric_dtype(df[feature])
    ]


def _decision_reliability(decision_count: int) -> str:
    if decision_count < 20:
        return "insufficient_sample"
    if decision_count < 50:
        return "low_sample_warning"
    return "reportable"


def _heuristic_true_rank(q: pd.DataFrame, feature: str, ascending: bool) -> int | None:
    if feature not in q.columns or q[feature].isna().any():
        return None
    ordered = q.sort_values(
        [feature, "candidate_station"],
        ascending=[ascending, True],
        kind="stable",
    )
    pos = np.flatnonzero(ordered["picked"].to_numpy(dtype=int) == 1)
    return int(pos[0] + 1) if len(pos) == 1 else None


def _ranking_summary(
    df: pd.DataFrame,
    score_column: str,
    ks: tuple[int, ...] | list[int] = DISPATCH_TOP_KS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate one score column on complete, valid, rankable decisions."""
    hits = {k: 0 for k in ks}
    random_hits = {k: 0.0 for k in ks}
    heuristic_hits = {
        "nearest_travel": {k: 0 for k in ks},
        "highest_queue_depth": {k: 0 for k in ks},
        "highest_max_wait": {k: 0 for k in ks},
        "highest_mean_wait": {k: 0 for k in ks},
    }
    heuristic_available = {name: 0 for name in heuristic_hits}
    candidate_counts: list[int] = []
    reciprocal_ranks: list[float] = []
    ndcg_values: list[float] = []
    details: list[dict[str, Any]] = []

    for did, q in df.groupby("decision_id", sort=False):
        if len(q) <= 1 or int(q["picked"].sum()) != 1:
            continue
        if q[score_column].isna().any():
            continue

        candidate_count = int(len(q))
        candidate_counts.append(candidate_count)
        ordered = q.sort_values(
            [score_column, "candidate_station"],
            ascending=[False, True],
            kind="stable",
        )
        pos = np.flatnonzero(ordered["picked"].to_numpy(dtype=int) == 1)
        if len(pos) != 1:
            continue
        true_rank = int(pos[0] + 1)
        reciprocal_ranks.append(1.0 / true_rank)
        ndcg_values.append(1.0 / np.log2(true_rank + 1.0))

        row = {
            "decision_id": did,
            "candidate_count": candidate_count,
            "true_rank": true_rank,
        }
        for k in ks:
            hit = int(true_rank <= k)
            hits[k] += hit
            random_hits[k] += min(k, candidate_count) / candidate_count
            row[f"top{k}_hit"] = hit

        heuristic_specs = {
            "nearest_travel": ("travel_time_sec", True),
            "highest_queue_depth": ("queue_depth", False),
            "highest_max_wait": ("queue_max_wait", False),
            "highest_mean_wait": ("queue_mean_wait", False),
        }
        for name, (feature, ascending) in heuristic_specs.items():
            rank = _heuristic_true_rank(q, feature, ascending)
            if rank is None:
                continue
            heuristic_available[name] += 1
            row[f"{name}_rank"] = rank
            for k in ks:
                heuristic_hits[name][k] += int(rank <= k)
        details.append(row)

    n = len(candidate_counts)
    if not n:
        empty = {
            "decisions": 0,
            "mrr": 0.0,
            "ndcg": 0.0,
            "reliability_status": "insufficient_sample",
        }
        for k in ks:
            empty[f"top{k}"] = 0.0
            empty[f"random_top{k}"] = 0.0
            empty[f"top{k}_lift_vs_random"] = 0.0
        return empty, pd.DataFrame(details)

    result: dict[str, Any] = {
        "decisions": n,
        "mean_candidate_count": float(np.mean(candidate_counts)),
        "median_candidate_count": float(np.median(candidate_counts)),
        "minimum_candidate_count": int(np.min(candidate_counts)),
        "maximum_candidate_count": int(np.max(candidate_counts)),
        "p25_candidate_count": float(np.percentile(candidate_counts, 25)),
        "p75_candidate_count": float(np.percentile(candidate_counts, 75)),
        "p90_candidate_count": float(np.percentile(candidate_counts, 90)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "ndcg": float(np.mean(ndcg_values)),
        "reliability_status": _decision_reliability(n),
    }
    for k in ks:
        model_value = hits[k] / n
        random_value = random_hits[k] / n
        result[f"top{k}"] = model_value
        result[f"random_top{k}"] = random_value
        result[f"top{k}_lift_vs_random"] = model_value - random_value

    for name in heuristic_hits:
        available = heuristic_available[name]
        result[f"{name}_decisions"] = available
        for k in ks:
            result[f"{name}_top{k}"] = (
                heuristic_hits[name][k] / available if available else np.nan
            )

    return result, pd.DataFrame(details)


def _evaluate(
    df: pd.DataFrame,
    trigger: str,
    score_column: str = "routing_pred_score",
    ks: tuple[int, ...] | list[int] = DISPATCH_TOP_KS,
) -> pd.DataFrame:
    """Evaluate teacher-forcing or end-to-end routing per worker."""
    rows: list[dict[str, Any]] = []

    for worker, g in df.groupby("worker", sort=False):
        actual = set(g.loc[g["will_switch"].eq(1), "decision_id"])
        triggered = set(g.loc[g[trigger].eq(1), "decision_id"])
        hits = {k: 0 for k in ks}
        random_hits = {k: 0.0 for k in ks}
        forced = 0
        ranked = 0
        valid_targets = 0
        scored_decisions = 0
        candidate_counts: list[int] = []
        heuristic_hits = {
            "nearest_travel": {k: 0 for k in ks},
            "highest_queue_depth": {k: 0 for k in ks},
            "highest_max_wait": {k: 0 for k in ks},
            "highest_mean_wait": {k: 0 for k in ks},
        }
        heuristic_available = {name: 0 for name in heuristic_hits}

        for did in actual:
            q = g[g["decision_id"].eq(did)]
            if len(q) == 1:
                forced += 1
                continue
            if len(q) <= 1:
                continue
            ranked += 1
            candidate_count = int(len(q))
            candidate_counts.append(candidate_count)

            # A missed switch remains in the denominator and receives zero
            # model and baseline hits in end-to-end evaluation.
            if did not in triggered:
                continue
            if q[score_column].isna().any():
                continue

            q = q.sort_values(
                [score_column, "candidate_station"],
                ascending=[False, True],
                kind="stable",
            )
            pos = np.flatnonzero(q["picked"].to_numpy(dtype=int) == 1)
            if len(pos) != 1:
                continue
            valid_targets += 1
            scored_decisions += 1
            true_rank = int(pos[0] + 1)
            for k in ks:
                hits[k] += int(true_rank <= k)
                random_hits[k] += min(k, candidate_count) / candidate_count

            heuristic_specs = {
                "nearest_travel": ("travel_time_sec", True),
                "highest_queue_depth": ("queue_depth", False),
                "highest_max_wait": ("queue_max_wait", False),
                "highest_mean_wait": ("queue_mean_wait", False),
            }
            original_q = g[g["decision_id"].eq(did)]
            for name, (feature, ascending) in heuristic_specs.items():
                rank = _heuristic_true_rank(original_q, feature, ascending)
                if rank is None:
                    continue
                heuristic_available[name] += 1
                for k in ks:
                    heuristic_hits[name][k] += int(rank <= k)

        row: dict[str, Any] = {
            "worker": str(worker),
            "actual_switches": len(actual),
            "routing_triggers": len(triggered),
            "missed_switches": len(actual - triggered),
            "false_switches": len(triggered - actual),
            "ranked_decisions": ranked,
            "forced_single_candidate": forced,
            "valid_target_decisions": valid_targets,
            "scored_decisions": scored_decisions,
            "mean_candidate_count": (
                float(np.mean(candidate_counts)) if candidate_counts else np.nan
            ),
            "median_candidate_count": (
                float(np.median(candidate_counts)) if candidate_counts else np.nan
            ),
            "minimum_candidate_count": (
                int(np.min(candidate_counts)) if candidate_counts else 0
            ),
            "maximum_candidate_count": (
                int(np.max(candidate_counts)) if candidate_counts else 0
            ),
            "p25_candidate_count": (
                float(np.percentile(candidate_counts, 25))
                if candidate_counts
                else np.nan
            ),
            "p75_candidate_count": (
                float(np.percentile(candidate_counts, 75))
                if candidate_counts
                else np.nan
            ),
            "p90_candidate_count": (
                float(np.percentile(candidate_counts, 90))
                if candidate_counts
                else np.nan
            ),
            "reliability_status": _decision_reliability(ranked),
        }
        for k in ks:
            model_value = hits[k] / ranked if ranked else 0.0
            random_value = random_hits[k] / ranked if ranked else 0.0
            row[f"top{k}"] = model_value
            row[f"random_top{k}"] = random_value
            row[f"top{k}_lift_vs_random"] = model_value - random_value

        for name in heuristic_hits:
            available = heuristic_available[name]
            row[f"{name}_decisions"] = available
            for k in ks:
                row[f"{name}_top{k}"] = (
                    heuristic_hits[name][k] / ranked if ranked else 0.0
                )
        rows.append(row)

    return pd.DataFrame(rows)


def _group_sizes(df: pd.DataFrame) -> list[int]:
    return df.groupby("decision_id", sort=False).size().astype(int).tolist()


def _train_mlp(
    train_df: pd.DataFrame,
    features: list[str],
    train_ids: list[Any],
) -> tuple[dict[str, Any], float]:
    _seed_all()
    model = RoutingRanker(len(features))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=SETTINGS.learning_rate,
        weight_decay=1e-4,
    )
    best = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    stall = 0

    for _ in range(int(SETTINGS.epochs)):
        model.train()
        decisions = list(train_ids)
        random.shuffle(decisions)
        losses: list[float] = []

        for did in decisions:
            q = train_df[train_df["decision_id"].eq(did)]
            if len(q) <= 1 or int(q["picked"].sum()) != 1:
                continue
            x = torch.tensor(q[features].to_numpy(dtype=np.float32))
            target = int(np.flatnonzero(q["picked"].to_numpy(dtype=int) == 1)[0])
            permutation = torch.randperm(len(q))
            x = x[permutation]
            target = int(torch.where(permutation == target)[0].item())
            logits = model(x).reshape(1, -1)
            loss = F.cross_entropy(logits, torch.tensor([target]))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        if not losses:
            break
        mean_loss = float(np.mean(losses))
        if mean_loss < best - 1e-4:
            best = mean_loss
            best_weights = copy.deepcopy(model.state_dict())
            stall = 0
        else:
            stall += 1
        if stall >= int(SETTINGS.early_stopping_patience):
            break

    model.load_state_dict(best_weights)
    model.eval()
    return best_weights, best


def _score_mlp(
    state: dict[str, Any],
    frame: pd.DataFrame,
    features: list[str],
) -> np.ndarray:
    model = RoutingRanker(len(features))
    model.load_state_dict(state)
    model.eval()
    x = torch.tensor(frame[features].to_numpy(dtype=np.float32))
    with torch.no_grad():
        return model(x).reshape(-1).numpy()


def _train_gbm(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    features: list[str],
    n_estimators: int | None = None,
) -> LGBMRanker:
    parameters = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "learning_rate": float(_setting("routing_gbm_learning_rate", 0.05)),
        "n_estimators": int(
            n_estimators
            if n_estimators is not None
            else _setting("routing_gbm_n_estimators", 500)
        ),
        "num_leaves": int(_setting("routing_gbm_num_leaves", 15)),
        "max_depth": int(_setting("routing_gbm_max_depth", -1)),
        "min_child_samples": int(_setting("routing_gbm_min_child_samples", 20)),
        "subsample": float(_setting("routing_gbm_subsample", 0.9)),
        "colsample_bytree": float(_setting("routing_gbm_colsample_bytree", 0.9)),
        "reg_alpha": float(_setting("routing_gbm_reg_alpha", 0.0)),
        "reg_lambda": float(_setting("routing_gbm_reg_lambda", 1.0)),
        "random_state": int(SETTINGS.seed),
        "n_jobs": int(_setting("routing_gbm_n_jobs", -1)),
        "verbosity": -1,
    }
    model = LGBMRanker(**parameters)
    callbacks = [lgb.log_evaluation(period=0)]
    fit_kwargs: dict[str, Any] = {
        "X": train_df[features],
        "y": train_df["picked"].astype(int),
        "group": _group_sizes(train_df),
        "eval_at": list(DISPATCH_TOP_KS),
        "callbacks": callbacks,
    }
    if not validation_df.empty:
        callbacks.append(
            lgb.early_stopping(
                int(_setting("routing_gbm_early_stopping_rounds", 40)),
                verbose=False,
            )
        )
        fit_kwargs["eval_set"] = [
            (validation_df[features], validation_df["picked"].astype(int))
        ]
        fit_kwargs["eval_group"] = [_group_sizes(validation_df)]
    model.fit(**fit_kwargs)
    return model


def _score_gbm(
    model: LGBMRanker,
    frame: pd.DataFrame,
    features: list[str],
) -> np.ndarray:
    best_iteration = getattr(model, "best_iteration_", None)
    return model.predict(
        frame[features],
        num_iteration=best_iteration if best_iteration else None,
    )


def _select_model(
    mlp_metrics: dict[str, Any],
    gbm_metrics: dict[str, Any],
) -> str:
    """Select on untouched chronological holdout: Top-1, then MRR and NDCG."""
    mlp_key = (
        mlp_metrics.get("top1", 0.0),
        mlp_metrics.get("mrr", 0.0),
        mlp_metrics.get("ndcg", 0.0),
    )
    gbm_key = (
        gbm_metrics.get("top1", 0.0),
        gbm_metrics.get("mrr", 0.0),
        gbm_metrics.get("ndcg", 0.0),
    )
    return "gbm_lambdarank" if gbm_key > mlp_key else "mlp_list_ranker"


def _atomic_joblib_dump(bundle: dict[str, Any], path: Path) -> None:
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


def _compatibility_reason(
    bundle: dict[str, Any],
    features: list[str],
) -> str | None:
    if bundle.get("bundle_version") != ROUTING_BUNDLE_VERSION:
        return "bundle_version_changed"
    if list(bundle.get("features", [])) != list(features):
        return "feature_schema_changed"
    if not bundle.get("worker_models"):
        return "bundle_contains_no_models"
    return None


def _emit_progress(
    callback, fraction, substage, message, current=None, total=None, details=None
):
    if callback is not None:
        callback(
            {
                "fraction": max(0.0, min(float(fraction), 1.0)),
                "substage": substage,
                "message": message,
                "current": current,
                "total": total,
                "details": details or {},
            }
        )


def run_routing_pipeline(
    routing_df: pd.DataFrame,
    switch_df: pd.DataFrame,
    mode: str = "auto",
    teacher_forcing: bool = True,
    force_retrain: bool = False,
    include_challengers: bool = False,
    progress_callback=None,
    routing_model_path: str | None = None,
) -> dict[str, Any]:

    mode = str(mode).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported routing mode: {mode!r}")
    if routing_df is None or routing_df.empty:
        raise ValueError("Routing pipeline received an empty routing dataframe.")

    gate_columns = [
        column
        for column in [
            "worker",
            "decision_id",
            "will_switch",
            "switch_pred",
            "switch_model_available",
        ]
        if column in switch_df.columns
    ]
    gate = switch_df[gate_columns].drop_duplicates(["worker", "decision_id"])
    df = routing_df.drop(
        columns=[
            "will_switch",
            "switch_pred",
            "switch_model_available",
        ],
        errors="ignore",
    ).merge(
        gate,
        on=["worker", "decision_id"],
        how="left",
        validate="many_to_one",
    )
    df["worker"] = df["worker"].astype(str)
    df = enrich_routing_features(df)
    features = _feature_list(df)
    if not features:
        raise RuntimeError("No numeric routing features are available.")

    # Training requires labels, but scoring may still be possible on unlabeled rows.
    training_source = df.dropna(subset=features + ["picked", "will_switch"]).copy()
    finite = np.isfinite(training_source[features].to_numpy(dtype=float)).all(axis=1)
    training_source = training_source.loc[finite].copy()
    training_source[["will_switch", "picked"]] = training_source[
        ["will_switch", "picked"]
    ].astype(int)

    summary = (
        training_source.groupby(["worker", "decision_id"])["picked"]
        .agg(picked_count="sum", candidate_count="size")
        .reset_index()
    )

    valid = summary[summary["picked_count"].eq(1) & summary["candidate_count"].gt(1)][
        ["worker", "decision_id"]
    ]

    training = training_source.merge(
        valid,
        on=["worker", "decision_id"],
        how="inner",
        validate="many_to_one",
    )

    path = (
        Path(routing_model_path)
        if routing_model_path
        else Path(SETTINGS.routing_model_path)
    )
    retrain = bool(force_retrain or mode == "train")
    retrain_reason = (
        "force_retrain" if force_retrain else "train_mode" if mode == "train" else None
    )
    bundle: dict[str, Any] | None = None

    if not retrain:
        if not path.exists():
            if mode == "eval":
                raise FileNotFoundError(f"Routing bundle not found: {path}")
            retrain = True
            retrain_reason = "bundle_missing"
        else:
            try:
                bundle = joblib.load(path)
            except Exception as error:
                if mode == "eval":
                    raise RuntimeError(
                        f"Routing bundle could not be loaded: {error}"
                    ) from error
                retrain = True
                retrain_reason = "bundle_load_failed"

    if bundle is not None and not retrain:
        reason = _compatibility_reason(bundle, features)
        if reason:
            if mode == "eval":
                raise RuntimeError(
                    f"Routing bundle is incompatible with eval data: {reason}"
                )
            retrain = True
            retrain_reason = reason

    if retrain:
        worker_models: dict[str, dict[str, Any]] = {}
        scalers: dict[str, MinMaxScaler] = {}
        test_decisions: dict[str, list[Any]] = {}
        holdout_rows: list[dict[str, Any]] = []
        importance_rows: list[dict[str, Any]] = []
        skipped_workers: dict[str, dict[str, Any]] = {}

        worker_groups = list(
            training[training["will_switch"].eq(1)].groupby("worker", sort=False)
        )
        total_workers = len(worker_groups)
        for worker_index, (worker, g) in enumerate(worker_groups, start=1):
            worker = str(worker)

            _emit_progress(
                progress_callback,
                (worker_index - 1) / max(total_workers, 1),
                "worker_champion_and_challenger"
                if include_challengers
                else "worker_champion",
                f"Routing worker {worker_index}/{total_workers}: {worker}",
                worker_index,
                total_workers,
                {"worker": worker, "include_challengers": include_challengers},
            )

            g = g.sort_values(
                ["decision_time", "decision_id", "candidate_station"],
                kind="stable",
            ).copy()
            decisions = (
                g[["decision_id", "decision_time"]]
                .drop_duplicates()
                .sort_values(["decision_time", "decision_id"], kind="stable")[
                    "decision_id"
                ]
                .tolist()
            )
            if len(decisions) < int(SETTINGS.min_routing_rankable_decisions):
                skipped_workers[worker] = {
                    "reason": "insufficient_rankable_decisions",
                    "rankable_decisions": int(len(decisions)),
                    "required": int(SETTINGS.min_routing_rankable_decisions),
                }
                continue

            cut = max(
                1,
                min(
                    int(len(decisions) * SETTINGS.train_test_split_ratio),
                    len(decisions) - 1,
                ),
            )
            train_ids = decisions[:cut]
            test_ids = decisions[cut:]
            raw_train = g[g["decision_id"].isin(train_ids)].copy()
            raw_test = g[g["decision_id"].isin(test_ids)].copy()

            # Use an inner chronological split for MLP-versus-GBM selection.
            # The outer test decisions remain untouched until final evaluation.
            inner_cut = max(
                1,
                min(
                    int(
                        len(train_ids)
                        * float(_setting("routing_model_selection_ratio", 0.80))
                    ),
                    len(train_ids) - 1,
                ),
            )
            inner_fit_ids = train_ids[:inner_cut]
            inner_validation_ids = train_ids[inner_cut:]
            inner_fit = raw_train[raw_train["decision_id"].isin(inner_fit_ids)].copy()
            inner_validation = raw_train[
                raw_train["decision_id"].isin(inner_validation_ids)
            ].copy()

            inner_scaler = MinMaxScaler().fit(inner_fit[features])
            inner_fit_scaled = inner_fit.copy()
            inner_validation_scaled = inner_validation.copy()
            inner_fit_scaled[features] = inner_scaler.transform(inner_fit[features])
            inner_validation_scaled[features] = inner_scaler.transform(
                inner_validation[features]
            )

            selection_gbm = _train_gbm(inner_fit, inner_validation, features)
            gbm_validation = inner_validation.copy()
            gbm_validation["gbm_score"] = _score_gbm(
                selection_gbm, inner_validation, features
            )
            gbm_validation_metrics, _ = _ranking_summary(gbm_validation, "gbm_score")

            selection_mlp_state = None
            mlp_validation_metrics = {}
            selected_model = "gbm_lambdarank"
            if include_challengers:
                selection_mlp_state, _ = _train_mlp(
                    inner_fit_scaled, features, inner_fit_ids
                )
                mlp_validation = inner_validation.copy()
                mlp_validation["mlp_score"] = _score_mlp(
                    selection_mlp_state, inner_validation_scaled, features
                )
                mlp_validation_metrics, _ = _ranking_summary(
                    mlp_validation, "mlp_score"
                )
                selected_model = _select_model(
                    mlp_validation_metrics, gbm_validation_metrics
                )

            # Refit both candidates on the complete outer training partition.
            # Selection remains based only on the inner validation period.
            scaler = MinMaxScaler().fit(raw_train[features])
            scaled_train = raw_train.copy()
            scaled_test = raw_test.copy()
            scaled_train[features] = scaler.transform(raw_train[features])
            scaled_test[features] = scaler.transform(raw_test[features])

            if include_challengers:
                mlp_state, best_train_loss = _train_mlp(
                    scaled_train, features, train_ids
                )
            else:
                mlp_state, best_train_loss = None, None
            selected_gbm_iterations = getattr(selection_gbm, "best_iteration_", None)
            gbm_model = _train_gbm(
                raw_train,
                raw_train.iloc[0:0].copy(),
                features,
                n_estimators=(
                    int(selected_gbm_iterations) if selected_gbm_iterations else None
                ),
            )

            # Final untouched chronological holdout evaluation for both models.
            if include_challengers:
                mlp_test = raw_test.copy()
                mlp_test["mlp_score"] = _score_mlp(mlp_state, scaled_test, features)
                mlp_metrics, mlp_details = _ranking_summary(mlp_test, "mlp_score")
            else:
                mlp_metrics, mlp_details = {}, pd.DataFrame()
            gbm_test = raw_test.copy()
            gbm_test["gbm_score"] = _score_gbm(gbm_model, raw_test, features)
            gbm_metrics, gbm_details = _ranking_summary(gbm_test, "gbm_score")

            worker_models[worker] = {
                "mlp_state_dict": mlp_state,
                "include_challengers": include_challengers,
                "gbm_model": gbm_model,
                "selected_model": selected_model,
                "mlp_best_train_loss": best_train_loss,
                "mlp_validation_metrics": mlp_validation_metrics,
                "gbm_validation_metrics": gbm_validation_metrics,
                "mlp_holdout_metrics": mlp_metrics,
                "gbm_holdout_metrics": gbm_metrics,
                "mlp_holdout_details": mlp_details,
                "gbm_holdout_details": gbm_details,
            }
            scalers[worker] = scaler
            test_decisions[worker] = test_ids

            holdout_rows.append(
                {
                    "worker": worker,
                    "selected_model": selected_model,
                    **{
                        f"mlp_validation_{k}": v
                        for k, v in mlp_validation_metrics.items()
                    },
                    **{
                        f"gbm_validation_{k}": v
                        for k, v in gbm_validation_metrics.items()
                    },
                    **{f"mlp_{k}": v for k, v in mlp_metrics.items()},
                    **{f"gbm_{k}": v for k, v in gbm_metrics.items()},
                }
            )
            for index, feature in enumerate(features):
                importance_rows.append(
                    {
                        "worker": worker,
                        "model_role": "gbm_challenger",
                        "feature": feature,
                        "importance": float(gbm_model.feature_importances_[index]),
                    }
                )

        no_trainable_workers = not worker_models
        if no_trainable_workers:
            # Every worker was skipped -- most commonly because there are no
            # will_switch==1 rows to train on at all (no mobile worker ever
            # switches stations in this data; see skipped_workers plus the
            # switch stage's own diagnostics for why). This is valid,
            # informative output, not a failure. Fall through to build an
            # empty bundle and let scoring below run as normal -- it already
            # tolerates an empty worker_models dict, leaving routing_*_score
            # as NaN for every row.
            pass

        bundle = {
            "bundle_type": "routing_per_worker_mlp_gbm",
            "bundle_version": ROUTING_BUNDLE_VERSION,
            "features": features,
            "worker_models": worker_models,
            "worker_scalers": scalers,
            "worker_test_decisions": test_decisions,
            "holdout_metrics": holdout_rows,
            "feature_importance": importance_rows,
            "skipped_workers": skipped_workers,
            "no_trainable_workers": no_trainable_workers,
            "include_challengers": include_challengers,
            "training_config": {
                "train_test_split_ratio": float(SETTINGS.train_test_split_ratio),
                "seed": int(SETTINGS.seed),
                "interaction_features": [
                    feature
                    for feature in features
                    if feature
                    in {
                        "travel_x_queue_depth",
                        "queue_depth_per_travel",
                        "queue_max_wait_per_travel",
                        "queue_mean_wait_per_travel",
                        "queue_mean_wait_rank",
                    }
                ],
            },
        }
        _atomic_joblib_dump(bundle, path)

    if bundle is None:
        raise RuntimeError("Routing bundle was neither loaded nor trained.")

    df["routing_mlp_score"] = np.nan
    df["routing_gbm_score"] = np.nan
    df["routing_pred_score"] = np.nan
    df["routing_model_available"] = 0
    df["routing_selected_model"] = pd.NA

    for worker, model_info in bundle["worker_models"].items():
        mask = df["worker"].astype(str).eq(str(worker))
        if not mask.any():
            continue
        candidate = df.loc[mask, bundle["features"]]
        valid_local = candidate.notna().all(axis=1) & np.isfinite(
            candidate.to_numpy(dtype=float)
        ).all(axis=1)
        valid_index = candidate.index[valid_local]
        if len(valid_index) == 0:
            continue

        raw_frame = df.loc[valid_index].copy()
        scaled_frame = raw_frame.copy()
        scaled_frame[bundle["features"]] = bundle["worker_scalers"][worker].transform(
            raw_frame[bundle["features"]]
        )

        mlp_state = model_info.get("mlp_state_dict")
        mlp_scores = None
        if mlp_state is not None:
            mlp_scores = _score_mlp(
                mlp_state,
                scaled_frame,
                bundle["features"],
            )
        gbm_scores = _score_gbm(
            model_info["gbm_model"],
            raw_frame,
            bundle["features"],
        )
        selected_model = model_info.get("selected_model", "gbm_lambdarank")
        if selected_model != "gbm_lambdarank" and mlp_scores is None:
            selected_model = "gbm_lambdarank"
        selected_scores = (
            gbm_scores if selected_model == "gbm_lambdarank" else mlp_scores
        )

        if mlp_scores is not None:
            df.loc[valid_index, "routing_mlp_score"] = mlp_scores
        df.loc[valid_index, "routing_gbm_score"] = gbm_scores
        df.loc[valid_index, "routing_pred_score"] = selected_scores
        df.loc[valid_index, "routing_model_available"] = 1
        df.loc[valid_index, "routing_selected_model"] = selected_model

    winners = (
        df.dropna(subset=["routing_pred_score"])
        .sort_values(
            [
                "worker",
                "decision_id",
                "routing_pred_score",
                "candidate_station",
            ],
            ascending=[True, True, False, True],
            kind="stable",
        )
        .drop_duplicates(["worker", "decision_id"])[
            ["worker", "decision_id", "candidate_station"]
        ]
        .rename(columns={"candidate_station": "routing_pred_station"})
    )
    df = df.merge(
        winners,
        on=["worker", "decision_id"],
        how="left",
        validate="many_to_one",
    )

    if teacher_forcing:
        df["routing_trigger"] = df["will_switch"].astype("Int64")
    else:
        if "switch_model_available" in df.columns:
            df["routing_trigger"] = pd.Series(
                np.where(
                    df["switch_model_available"].eq(1),
                    df["switch_pred"],
                    pd.NA,
                ),
                index=df.index,
                dtype="Int64",
            )
        else:
            df["routing_trigger"] = df["switch_pred"].astype("Int64")

    df["routing_executed"] = (
        df["routing_trigger"].eq(1)
        & df["routing_model_available"].eq(1)
        & df["routing_pred_station"].notna()
    ).astype(int)
    df["routing_station_used"] = np.where(
        df["routing_executed"].eq(1),
        df["routing_pred_station"],
        np.where(
            df["routing_trigger"].eq(0),
            df["current_station"],
            pd.NA,
        ),
    )

    teacher = _evaluate(df, "will_switch")
    end = _evaluate(df, "switch_pred")
    propagation = teacher.merge(
        end,
        on="worker",
        suffixes=("_teacher", "_end"),
        how="inner",
    )
    for k in DISPATCH_TOP_KS:
        propagation[f"propagation_error_top{k}"] = (
            propagation[f"top{k}_teacher"] - propagation[f"top{k}_end"]
        )

    return {
        "routing_df": df,
        "teacher_forcing_metrics": teacher,
        "end_to_end_metrics": end,
        "propagation_metrics": propagation,
        "selected_metrics": teacher if teacher_forcing else end,
        "holdout_metrics": pd.DataFrame(bundle.get("holdout_metrics", [])),
        "skipped_workers": bundle.get("skipped_workers", {}),
        "status": "no_trainable_workers"
        if not bundle.get("worker_models")
        else "trained",
        "compatibility_note": (
            None
            if bundle.get("worker_models")
            else "No routing models could be trained: there are no will_switch==1 "
            "decisions to learn a 'which station did the worker choose' label "
            "from (see skipped_workers and the switch stage's own diagnostics). "
            "This commonly follows directly from the switch stage finding no "
            "mobile worker -- e.g. a fixed-station topology. Station-level and "
            "global dispatch training are unaffected and can still proceed."
        ),
        "model_selection": pd.DataFrame(
            [
                {
                    "worker": worker,
                    "selected_model": info["selected_model"],
                    "mlp_validation_top1": info["mlp_validation_metrics"].get(
                        "top1", np.nan
                    ),
                    "gbm_validation_top1": info["gbm_validation_metrics"].get(
                        "top1", np.nan
                    ),
                    "mlp_validation_mrr": info["mlp_validation_metrics"].get(
                        "mrr", np.nan
                    ),
                    "gbm_validation_mrr": info["gbm_validation_metrics"].get(
                        "mrr", np.nan
                    ),
                    "mlp_holdout_top1": info["mlp_holdout_metrics"].get("top1", np.nan),
                    "gbm_holdout_top1": info["gbm_holdout_metrics"].get("top1", np.nan),
                    "mlp_holdout_mrr": info["mlp_holdout_metrics"].get("mrr", np.nan),
                    "gbm_holdout_mrr": info["gbm_holdout_metrics"].get("mrr", np.nan),
                    "mlp_holdout_ndcg": info["mlp_holdout_metrics"].get("ndcg", np.nan),
                    "gbm_holdout_ndcg": info["gbm_holdout_metrics"].get("ndcg", np.nan),
                }
                for worker, info in bundle["worker_models"].items()
            ]
        ),
        "feature_importance": pd.DataFrame(bundle.get("feature_importance", [])),
        "skipped_workers": bundle.get("skipped_workers", {}),
        "bundle": bundle,
        "retrained": bool(retrain),
        "retrain_reason": retrain_reason,
    }
