from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ofact.twin.model_learning.learning.control_rule.config import SETTINGS
from ofact.twin.model_learning.learning.control_rule.pipeline.dispatch_models import (
    rebuild,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.routing_pipeline import (
    RoutingRanker,
)


def status_frame(status, **context):
    return pd.DataFrame([{**context, "calculation_status": status}])


def _top1_from_scores(frame, score_column):
    correct = 0
    total = 0
    for _, decision in frame.groupby("decision_id", sort=False):
        if len(decision) <= 1 or int(decision["picked"].sum()) != 1:
            continue
        if decision[score_column].isna().any():
            continue
        predicted = decision[score_column].to_numpy(float).argmax()
        actual = int(np.flatnonzero(decision["picked"].to_numpy(int) == 1)[0])
        correct += int(predicted == actual)
        total += 1
    return (correct / total if total else 0.0), total


def routing_importance(routing_result):
    frame = routing_result.get("routing_df", pd.DataFrame())
    bundle = routing_result.get("bundle", {})
    if frame.empty or not bundle:
        return status_frame("routing data or model bundle unavailable")

    rows = []
    features = list(bundle.get("features", []))
    repeats = int(getattr(SETTINGS, "num_repeats", 20))
    for worker, state_dict in bundle.get("worker_models", {}).items():
        worker_frame = frame[frame["worker"].astype(str) == str(worker)].copy()
        test_ids = bundle.get("worker_test_decisions", {}).get(worker, [])
        if test_ids:
            worker_frame = worker_frame[
                worker_frame["decision_id"].isin(test_ids)
            ].copy()
        if worker_frame.empty:
            rows.append(
                {
                    "worker": worker,
                    "calculation_status": "no held-out routing decisions",
                }
            )
            continue
        scaler = bundle["worker_scalers"][worker]
        model = RoutingRanker(len(features))
        model.load_state_dict(state_dict)
        model.eval()

        def score(source):
            scored = source.copy()
            x = scaler.transform(scored[features])
            with torch.no_grad():
                scored["_score"] = (
                    model(torch.tensor(x.astype(np.float32))).reshape(-1).numpy()
                )
            return _top1_from_scores(scored, "_score")

        baseline, decisions = score(worker_frame)
        if decisions == 0:
            rows.append(
                {
                    "worker": worker,
                    "calculation_status": "no held-out rankable decisions",
                }
            )
            continue
        for feature in features:
            permuted_scores = []
            drops = []
            for _ in range(repeats):
                permuted = worker_frame.copy()
                for decision_id in permuted["decision_id"].unique():
                    indices = permuted.index[permuted["decision_id"] == decision_id]
                    if len(indices) > 1:
                        permuted.loc[indices, feature] = np.random.permutation(
                            permuted.loc[indices, feature].to_numpy()
                        )
                value, _ = score(permuted)
                permuted_scores.append(value)
                drops.append(baseline - value)
            rows.append(
                {
                    "scope": "routing",
                    "worker": worker,
                    "model_role": "routing",
                    "architecture": "mlp_list_ranker",
                    "feature": feature,
                    "baseline_top1": baseline,
                    "mean_permuted_top1": float(np.mean(permuted_scores)),
                    "mean_accuracy_drop": float(np.mean(drops)),
                    "drop_std": float(np.std(drops)),
                    "evaluated_decisions": decisions,
                    "calculation_status": "ok",
                }
            )
    result = pd.DataFrame(rows)
    if "mean_accuracy_drop" in result.columns:
        result["feature_rank"] = result.groupby("worker")["mean_accuracy_drop"].rank(
            method="dense", ascending=False
        )
    return result


def dispatch_importance(dispatch_result, scope_kind, model_role):
    bundle_key = "station_bundle" if scope_kind == "station" else "global_bundle"
    scored_key = "station_scored_df" if scope_kind == "station" else "global_scored_df"
    bundle = dispatch_result.get(bundle_key, {})
    scored = dispatch_result.get(scored_key, pd.DataFrame())
    if not bundle or scored.empty:
        return status_frame(
            "dispatch data or model bundle unavailable",
            scope=scope_kind,
            model_role=model_role,
        )

    scopes = (
        bundle.get("worker_scopes", {})
        if scope_kind == "station"
        else {"GLOBAL": bundle.get("global_scope", {})}
    )
    rows = []
    repeats = int(getattr(SETTINGS, "num_repeats", 20))
    for worker, scope in scopes.items():
        if not scope:
            continue
        source = (
            scored[scored["worker"].astype(str) == str(worker)].copy()
            if scope_kind == "station" and "worker" in scored
            else scored.copy()
        )
        for station, model_result in scope.get(model_role, {}).items():
            station_frame = source[
                source["decision_station"].astype(str) == str(station)
            ].copy()
            detail_ids = model_result.get("details", pd.DataFrame())
            test_ids = (
                detail_ids["decision_id"].tolist()
                if isinstance(detail_ids, pd.DataFrame) and "decision_id" in detail_ids
                else []
            )
            if test_ids:
                station_frame = station_frame[
                    station_frame["decision_id"].isin(test_ids)
                ].copy()
            features = list(model_result.get("features", []))
            missing = [
                feature for feature in features if feature not in station_frame.columns
            ]
            if station_frame.empty or missing:
                rows.append(
                    {
                        "scope": scope_kind,
                        "worker": worker,
                        "station": station,
                        "model_role": model_role,
                        "calculation_status": "no held-out rows or features unavailable",
                    }
                )
                continue
            scaler = scope["scalers"][str(station)]
            model = rebuild(model_result)

            def score(source_frame):
                output = source_frame.copy()
                scores = pd.Series(index=output.index, dtype=float)
                with torch.no_grad():
                    for _, decision in output.groupby("decision_id", sort=False):
                        x = scaler.transform(decision[features])
                        tensor = torch.tensor(x.astype(np.float32))
                        if model_result["architecture"] == "transformer":
                            values = model(
                                tensor.unsqueeze(0),
                                torch.ones((1, len(decision)), dtype=torch.bool),
                            )[0].numpy()
                        else:
                            values = model(tensor).reshape(-1).numpy()
                        scores.loc[decision.index] = values
                output["_score"] = scores
                return _top1_from_scores(output, "_score")

            baseline, decisions = score(station_frame)
            if decisions == 0:
                rows.append(
                    {
                        "scope": scope_kind,
                        "worker": worker,
                        "station": station,
                        "model_role": model_role,
                        "calculation_status": "no held-out rankable decisions",
                    }
                )
                continue
            for feature in features:
                permuted_scores = []
                drops = []
                for _ in range(repeats):
                    permuted = station_frame.copy()
                    for decision_id in permuted["decision_id"].unique():
                        indices = permuted.index[permuted["decision_id"] == decision_id]
                        if len(indices) > 1:
                            permuted.loc[indices, feature] = np.random.permutation(
                                permuted.loc[indices, feature].to_numpy()
                            )
                    value, _ = score(permuted)
                    permuted_scores.append(value)
                    drops.append(baseline - value)
                rows.append(
                    {
                        "scope": scope_kind,
                        "worker": None if scope_kind == "global" else worker,
                        "station": station,
                        "model_role": model_role,
                        "architecture": model_result.get("architecture"),
                        "feature": feature,
                        "baseline_top1": baseline,
                        "mean_permuted_top1": float(np.mean(permuted_scores)),
                        "mean_accuracy_drop": float(np.mean(drops)),
                        "drop_std": float(np.std(drops)),
                        "evaluated_decisions": decisions,
                        "calculation_status": "ok",
                    }
                )
    result = pd.DataFrame(rows)
    grouping = [
        column
        for column in ["scope", "worker", "station", "model_role"]
        if column in result
    ]
    if "mean_accuracy_drop" in result.columns and grouping:
        result["feature_rank"] = result.groupby(grouping, dropna=False)[
            "mean_accuracy_drop"
        ].rank(method="dense", ascending=False)
    return result


def physics_tables(dispatch_result):
    equation_rows = []
    coefficient_rows = []
    stage_rows = []

    def consume(scope_name, worker, scope):
        physics = scope.get("physics", {})
        equations = physics.get("equations", [])
        if not equations:
            equation_rows.append(
                {
                    "scope": scope_name,
                    "worker": worker,
                    "physics_enabled": physics.get("enabled", False),
                    "disabled_reason": physics.get("reason"),
                    "transition_count": physics.get("transition_count", 0),
                    "sindy_threshold": physics.get("threshold"),
                    "calculation_status": "no discovered equation",
                }
            )
        for equation in equations:
            equation_rows.append(
                {
                    "scope": scope_name,
                    "worker": worker,
                    "state": equation.get("state")
                    if isinstance(equation, dict)
                    else None,
                    "equation": equation.get("equation")
                    if isinstance(equation, dict)
                    else str(equation),
                    "sindy_threshold": physics.get("threshold"),
                    "transition_count": physics.get("transition_count"),
                    "physics_enabled": physics.get("enabled"),
                    "disabled_reason": physics.get("reason"),
                    "calculation_status": "ok",
                }
            )
        for coefficient in physics.get("coefficient_rows", []):
            coefficient_rows.append(
                {"scope": scope_name, "worker": worker, **coefficient}
            )
        for station, model in scope.get("challenger", {}).items():
            stage_rows.append(
                {
                    "scope": scope_name,
                    "worker": worker,
                    "station": station,
                    "physics_enabled": physics.get("enabled", False),
                    "stage1_best_loss": model.get("stage_losses", {}).get("stage1"),
                    "stage2_best_loss": model.get("stage_losses", {}).get("stage2"),
                    "stage3_best_loss": model.get("stage_losses", {}).get("stage3"),
                    "selected_stage": model.get("selected_stage"),
                    "disabled_reason": physics.get("reason"),
                }
            )

    for worker, scope in (
        dispatch_result.get("station_bundle", {}).get("worker_scopes", {}).items()
    ):
        consume("station", worker, scope)
    global_scope = dispatch_result.get("global_bundle", {}).get("global_scope")
    if global_scope:
        consume("global", None, global_scope)

    return (
        pd.DataFrame(equation_rows),
        pd.DataFrame(coefficient_rows),
        pd.DataFrame(stage_rows),
    )
