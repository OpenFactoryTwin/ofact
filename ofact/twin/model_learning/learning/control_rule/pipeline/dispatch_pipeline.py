from __future__ import annotations
import hashlib, json, os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from ofact.twin.model_learning.learning.control_rule.config import (
    SETTINGS,
    GLOBAL_STATION_LABEL,
    DISPATCH_TOP_KS,
)

from ofact.twin.model_learning.learning.control_rule.pipeline.dispatch_models import (
    AttentionRanker,
    train_ranker,
    rebuild,
    train_lightgbm_ranker,
    lightgbm_rank_metrics,
    score_lightgbm,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.dispatch_physics import (
    derive_physics_laws,
)
from ofact.twin.model_learning.learning.control_rule.pipeline.candidate_reduction import (
    build_station_selection_table,
)


def prepare_dispatch_tables(station_queue_df, global_queue_df, switch_df, routing_df):
    # Selecting switch and routing columns with a filter to prevent missing column errors.
    # switch_df/routing_df may legitimately be empty (no columns at all) when
    # those stages found nothing trainable upstream (e.g. no mobile worker
    # ever switches stations) -- dispatch training does not depend on either,
    # so this must degrade gracefully rather than raise.
    has_switch_keys = switch_df is not None and {"worker", "decision_id"}.issubset(
        switch_df.columns
    )
    has_routing_keys = routing_df is not None and {"worker", "decision_id"}.issubset(
        routing_df.columns
    )
    sw = [
        c
        for c in [
            "worker",
            "decision_id",
            "will_switch",
            "switch_pred",
            "next_station_true",
        ]
        if has_switch_keys and c in switch_df
    ]
    rt = [
        c
        for c in [
            "worker",
            "decision_id",
            "routing_pred_station",
            "routing_trigger",
            "routing_executed",
            "routing_station_used",
        ]
        if has_routing_keys and c in routing_df
    ]

    # Removing columns from station_queue_df that are already in the sw and rt before the merger to prevent
    # duplication, except 'worker','decision_id' that are usd as merger keys.
    # Frist is to merge with the switch, which has one row per decision.
    station = station_queue_df.drop(
        columns=[c for c in sw + rt if c not in {"worker", "decision_id"}],
        errors="ignore",
    )
    if len(sw) > 2:  # 'worker'/'decision_id' plus at least one real switch column
        station = station.merge(
            switch_df[sw].drop_duplicates(["worker", "decision_id"]),
            on=["worker", "decision_id"],
            how="left",
        )

    # Then we merge with routing's unique decision level data, rt
    if len(rt) > 2:  # other columns available together with 'worker','decision_id'
        cols = [
            c
            for c in [
                "routing_pred_station",
                "routing_trigger",
                "routing_executed",
                "routing_station_used",
            ]
            if c in routing_df.columns
        ]

        ro = (
            routing_df[rt]
            .drop_duplicates(["worker", "decision_id"])
            .sort_values(["worker", "decision_id"], kind="stable")
            .copy()
        )
        ro[[f"previous_{c}" for c in cols]] = ro.groupby("worker", sort=False)[
            cols
        ].shift(1)

        station = station.merge(
            ro[["worker", "decision_id"] + [f"previous_{c}" for c in cols]],
            on=["worker", "decision_id"],
            how="left",
            validate="many_to_one",
        )
    global_df = global_queue_df.copy()
    global_df["decision_station"] = GLOBAL_STATION_LABEL

    return station, global_df


# Enrich with relative ranking features
def enrich(df):
    out = df.copy()
    # Candidates are ranked only against other candidates belonging to the same dispatch decision and station.
    # the grouping by 'decision_id' also helps avoid leakage, because ranking is being done winthin the decision
    group = ["decision_station", "decision_id"]

    for c in [
        "waiting_time",
        "estimated_processing_time_s",
        "priority",
    ]:  #'urgency_flag','time_due',
        if c in out:  # Using only available features
            out[f"{c}_rank"] = out.groupby(group)[c].rank(pct=True, method="average")

    if "arrived" in out:
        out["arrival_rank"] = out.groupby(group)["arrived"].rank(
            pct=True, method="average"
        )

    if "time_due" in out:
        out["time_due_rank"] = out.groupby(group)["time_due"].rank(
            pct=True, method="average", ascending=False
        )

    return out


# This helper is used to filter our bad ranking set.
# a valid ranking problem must have 1 pick per decision,
# and more than 1 waiting candidates
def valid(df, keys):  # keys are the columns that define the scope or context
    # Station dispatch has "worker" and  "decision_station"
    # Gobal is just  "decision_station"
    valid_summary = (
        df.groupby(keys + ["decision_id"])
        .picked.agg(picked_count="sum", candidate_count="size")
        .reset_index()
    )

    rank_valid_mask = (valid_summary.picked_count == 1) & (
        valid_summary.candidate_count > 1
    )
    return df.merge(
        valid_summary[rank_valid_mask][keys + ["decision_id"]],
        on=keys + ["decision_id"],
        how="inner",
    )


# Construct the desired feature list
def features(df):
    wanted = list(SETTINGS.base_features) + list(
        SETTINGS.additional_enrichment_features
    )

    return [f for f in wanted if f in df and pd.api.types.is_numeric_dtype(df[f])]


# scope_type: "station" or "global"
# In station mode, this is called per worker.
def _validation_key(metrics):
    return (
        float(metrics.get("top1", 0.0)),
        float(metrics.get("mrr", 0.0)),
        float(metrics.get("ndcg", 0.0)),
    )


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


def train_scope(
    df,
    scope_type,
    epochs,
    include_challengers=False,
    progress_callback=None,
    scope_label=None,
):
    keys = (
        ["worker", "decision_station"]
        if scope_type == "station"
        else ["decision_station"]
    )
    data = enrich(valid(df, keys)).sort_values(
        ["decision_time", "decision_id"], kind="stable"
    )
    feats = features(data)
    if not feats:
        return {
            "status": "not_trained",
            "reason": "no_numeric_dispatch_features",
            "detail": "None of the configured base/enrichment features are present and numeric in this data.",
            "champion": {},
            "challenger": {},
            "scalers": {},
            "stations": [],
        }

    champion, challenger = {}, {}
    scalers, trids, teids = {}, {}, {}
    station_selection = {}
    physics_frames = []

    station_groups = list(data.groupby("decision_station", sort=False))
    total_stations = len(station_groups)
    for station_index, (station_value, group) in enumerate(station_groups, start=1):
        station = str(station_value)
        _emit_progress(
            progress_callback,
            0.55 * ((station_index - 1) / max(total_stations, 1)),
            "champion_training",
            f"{scope_label or scope_type}: champion {station_index}/{total_stations}, station {station}",
            station_index,
            total_stations,
            {"scope": scope_type, "station": station},
        )
        # Keep only columns required by model fitting. The global candidate table
        # can contain millions of rows and several datetime/object columns. Copying
        # the complete frame for every split can exhaust RAM.
        model_columns = list(
            dict.fromkeys(
                ["decision_id", "decision_time", "decision_station", "picked", *feats]
            )
        )
        group = (
            group.loc[:, model_columns]
            .sort_values(["decision_time", "decision_id"], kind="stable")
            .reset_index(drop=True)
        )
        ids = (
            group[["decision_id", "decision_time"]]
            .drop_duplicates()
            .sort_values(["decision_time", "decision_id"], kind="stable")["decision_id"]
            .tolist()
        )
        if len(ids) < 2:
            continue

        outer_cut = max(
            1,
            min(
                int(len(ids) * SETTINGS.train_test_split_ratio),
                len(ids) - 1,
            ),
        )
        train_ids = ids[:outer_cut]
        test_ids = ids[outer_cut:]
        # Inner model selection requires at least two chronological training decisions.
        if len(train_ids) < 2 or not test_ids:
            continue
        train_mask = group.decision_id.isin(train_ids).to_numpy()
        raw_train = group.loc[train_mask].reset_index(drop=True)
        raw_test = group.loc[~train_mask].reset_index(drop=True)

        # Champion-only LightGBM does not need scaled duplicate frames or physics
        # copies. Build them only when neural challengers are requested.
        scaler = None
        scaled_train = None
        scaled_test = None
        if include_challengers:
            physics_frames.append(raw_train)
            scaler = MinMaxScaler().fit(raw_train[feats])
            scaled_train = raw_train.copy()
            scaled_test = raw_test.copy()
            scaled_train[feats] = scaler.transform(raw_train[feats])
            scaled_test[feats] = scaler.transform(raw_test[feats])

        # Transformer eligibility is a transparent minimum-data policy.
        minimum_train = int(getattr(SETTINGS, "min_transformer_decisions", 1000))
        minimum_validation = int(
            getattr(SETTINGS, "min_transformer_validation_decisions", 200)
        )
        selection_ratio = float(
            getattr(SETTINGS, "dispatch_model_selection_ratio", 0.80)
        )
        inner_cut = max(
            1,
            min(int(len(train_ids) * selection_ratio), len(train_ids) - 1),
        )
        inner_fit_ids = train_ids[:inner_cut]
        inner_validation_ids = train_ids[inner_cut:]
        transformer_eligible = (
            include_challengers
            and len(train_ids) >= minimum_train
            and len(inner_validation_ids) >= minimum_validation
        )

        # LambdaRank is always the tabular champion candidate.
        inner_fit_mask = raw_train.decision_id.isin(inner_fit_ids).to_numpy()
        raw_inner_fit = raw_train.loc[inner_fit_mask].reset_index(drop=True)
        raw_inner_validation = raw_train.loc[~inner_fit_mask].reset_index(drop=True)
        gbm_selection = train_lightgbm_ranker(
            raw_inner_fit, raw_inner_validation, feats
        )
        gbm_validation_metrics, _ = lightgbm_rank_metrics(
            gbm_selection, raw_inner_validation, inner_validation_ids
        )

        transformer_validation_metrics = {}
        selected_architecture = "lightgbm"
        selected_gbm_iterations = getattr(
            gbm_selection["model"], "best_iteration_", None
        )

        if transformer_eligible:
            inner_scaler = MinMaxScaler().fit(raw_inner_fit[feats])
            scaled_inner_fit = raw_inner_fit.copy()
            scaled_inner_validation = raw_inner_validation.copy()
            scaled_inner_fit[feats] = inner_scaler.transform(raw_inner_fit[feats])
            scaled_inner_validation[feats] = inner_scaler.transform(
                raw_inner_validation[feats]
            )
            transformer_selection = train_ranker(
                scaled_inner_fit,
                scaled_inner_validation,
                feats,
                inner_fit_ids,
                inner_validation_ids,
                "transformer",
                epochs,
            )
            transformer_validation_metrics = transformer_selection["metrics"]
            if _validation_key(transformer_validation_metrics) > _validation_key(
                gbm_validation_metrics
            ):
                selected_architecture = "transformer"

        if selected_architecture == "transformer":
            if scaled_train is None or scaled_test is None:
                raise RuntimeError("Transformer selected without scaled training data")
            champion_result = train_ranker(
                scaled_train,
                scaled_test,
                feats,
                train_ids,
                test_ids,
                "transformer",
                epochs,
            )
        else:
            champion_result = train_lightgbm_ranker(
                raw_train,
                raw_train.iloc[0:0].copy(),
                feats,
                n_estimators=(
                    int(selected_gbm_iterations) if selected_gbm_iterations else None
                ),
            )
            metrics, details = lightgbm_rank_metrics(
                champion_result, raw_test, test_ids
            )
            champion_result.update(
                {
                    "metrics": metrics,
                    "details": details,
                    "best_loss": np.nan,
                    "selected_stage": "predictive",
                    "stage_losses": {},
                }
            )

        # The PINN Stage 1 retains the complete predictive feature set.
        # SINDy only controls the Stage 2/3 physics penalty.
        trids[station] = train_ids
        teids[station] = test_ids
        if scaler is not None:
            scalers[station] = scaler
        champion[station] = champion_result
        station_selection[station] = {
            "selected_architecture": selected_architecture,
            "transformer_eligible": transformer_eligible,
            "training_decisions": len(train_ids),
            "inner_validation_decisions": len(inner_validation_ids),
            "minimum_transformer_decisions": minimum_train,
            "minimum_transformer_validation_decisions": minimum_validation,
            "gbm_validation_metrics": gbm_validation_metrics,
            "transformer_validation_metrics": transformer_validation_metrics,
        }

    if not champion:
        return {
            "status": "not_trained",
            "reason": "no_learnable_multi_candidate_decisions",
            "detail": (
                f"After filtering to genuine multi-candidate decisions (exactly one picked "
                f"candidate among >1 waiting), {len(data)} candidate rows across "
                f"{data['decision_station'].nunique() if 'decision_station' in data else 0} station(s) remained, "
                "but none had enough distinct decisions to form a train/test split. "
                "This usually means most decisions in this log have only a single "
                "candidate (nothing was actually being chosen between)."
            ),
            "candidate_rows_after_filtering": int(len(data)),
            "champion": {},
            "challenger": {},
            "scalers": {},
            "stations": [],
        }

    physics = {"enabled": False, "reason": "challengers_disabled"}
    if include_challengers:
        physics_training = pd.concat(physics_frames, ignore_index=True)
        physics = derive_physics_laws(physics_training, feats)

    # Train the MLP-based PINN challenger only when requested.
    for challenger_index, station in enumerate(
        champion if include_challengers else {}, start=1
    ):
        _emit_progress(
            progress_callback,
            0.55 + 0.45 * (challenger_index / max(len(champion), 1)),
            "pinn_challenger",
            f"{scope_label or scope_type}: PINN {challenger_index}/{len(champion)}, station {station}",
            challenger_index,
            len(champion),
            {"scope": scope_type, "station": station},
        )
        station_data = data[data.decision_station.astype(str).eq(station)].copy()
        raw_train = station_data[station_data.decision_id.isin(trids[station])].copy()
        raw_test = station_data[station_data.decision_id.isin(teids[station])].copy()
        scaled_train = raw_train.copy()
        scaled_test = raw_test.copy()
        scaled_train[feats] = scalers[station].transform(raw_train[feats])
        scaled_test[feats] = scalers[station].transform(raw_test[feats])
        challenger[station] = train_ranker(
            scaled_train,
            scaled_test,
            feats,
            trids[station],
            teids[station],
            "pinn",
            epochs,
            physics,
        )

    architectures = sorted({result["architecture"] for result in champion.values()})
    return {
        "status": "trained",
        "features": feats,
        "include_challengers": include_challengers,
        "scalers": scalers,
        "champion_type": architectures[0] if len(architectures) == 1 else "mixed",
        "champion": champion,
        "challenger": challenger,
        "champion_selection": station_selection,
        "physics": physics,
        "stations": sorted(champion),
    }


def score_scope(df, scope):
    # Adding relative rank features
    out = enrich(df.copy())
    # Creating empty output columns
    out["champion_score"] = np.nan
    out["challenger_score"] = np.nan
    out["champion_architecture"] = None

    # Scoring candidates using the chosen MLP or Transformer for champion.
    for label in ["champion", "challenger"]:
        col = f"{label}_score"
        for station, result in scope[label].items():
            # Selecting all candidate orders belonging to a station
            mask = out.decision_station.astype(str) == station

            # Rebuild the trained model with the model config which is saved in the results
            # config include [architecture,input dimension, hidden dimension, state dictionary]
            """ The rebuild function in the dispatch model does these 3 things: 
                creates the correct empty neural-network architecture
                loads the trained weights
                returns the restored model
            This rebuild by the use of the 'result' matches exactly what was used in the training
            """
            # Skipping stations that are absent from the current data.
            if not mask.any():
                continue

            if result["architecture"] == "lightgbm":
                out.loc[mask, col] = score_lightgbm(result, out.loc[mask])
                if label == "champion":
                    out.loc[mask, "champion_architecture"] = "lightgbm"
                continue

            model = rebuild(result)

            if result["architecture"] == "transformer":
                # Scoring a decision at a time
                for did, q in out.loc[mask].groupby("decision_id", sort=False):
                    # selects the exact features used during training : result['features'] order of features kept Perm Inv
                    # retrieves the station-specific fitted scaler : scope['scalers']
                    # transforms the raw candidate values using the training minimums and maximums: transform(q)
                    x = scope["scalers"][station].transform(q[result["features"]])

                    xt = torch.tensor(x.astype(np.float32))
                    # adding a batch dim : xt.unsqueeze(0): batch × candidates × features
                    # masking : torch.ones((1,len(q)),dtype=torch.bool)
                    with torch.no_grad():
                        # adding a batch dimension
                        input_tensor = xt.unsqueeze(0)

                        # creating attention mask
                        attention_mask = torch.ones((1, len(q)), dtype=torch.bool)

                        # executing model forward pass
                        model_output = model(input_tensor, attention_mask)

                        # extracting primary prediction tensor and converting to numpy
                        predictions = model_output[0]
                        numpy_values = predictions.numpy()

                        # assigning predictions back to the exact original candidate rows: q.index
                        out.loc[q.index, col] = numpy_values

            else:  # MLP and PINN scoring
                """
                Unlike the Transformer, the MLP or PINN does not need separate processing for each decision.
                The model scores per candidate, independently. Evaluation will group them by station and decision id with the highest 
                score being the picked order.
                """
                x = scope["scalers"][station].transform(
                    out.loc[mask, result["features"]]
                )

                with torch.no_grad():
                    # casting input data to float32 and torch
                    input_data = x.astype(np.float32)
                    input_tensor = torch.tensor(input_data)

                    # executing model forward pass
                    model_output = model(input_tensor)
                    # flattening model output to 1D and converting to numpy
                    numpy_values = model_output.reshape(-1).numpy()
                    # assigning predictions back to DataFrame
                    out.loc[mask, col] = numpy_values

            # takig record of the model used for the champion arch.
            if label == "champion":
                out.loc[mask, "champion_architecture"] = result["architecture"]
    return out


def evaluate(df, scope_cols, score):
    rows = []
    for key, group in df.groupby(scope_cols + ["decision_id"], dropna=False):
        if len(group) <= 1 or int(group.picked.sum()) != 1 or group[score].isna().any():
            continue
        ordered = group.sort_values(score, ascending=False, kind="stable")
        positions = np.flatnonzero(ordered.picked.to_numpy(dtype=int) == 1)
        if len(positions) != 1:
            continue
        rank = int(positions[0] + 1)
        candidate_count = int(len(group))
        values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(scope_cols + ["decision_id"], values))
        row.update(
            {
                "true_rank": rank,
                "candidate_count": candidate_count,
                "reciprocal_rank": 1.0 / rank,
                "ndcg": 1.0 / np.log2(rank + 1.0),
            }
        )
        for k in DISPATCH_TOP_KS:
            row[f"top{k}_hit"] = int(rank <= k)
            row[f"random_top{k}"] = min(k, candidate_count) / candidate_count
        rows.append(row)

    details = pd.DataFrame(rows)
    if details.empty:
        return pd.DataFrame(), details

    aggregations = {
        "decisions": ("decision_id", "nunique"),
        "mean_candidate_count": ("candidate_count", "mean"),
        "median_candidate_count": ("candidate_count", "median"),
        "minimum_candidate_count": ("candidate_count", "min"),
        "maximum_candidate_count": ("candidate_count", "max"),
        "mrr": ("reciprocal_rank", "mean"),
        "ndcg": ("ndcg", "mean"),
    }
    for k in DISPATCH_TOP_KS:
        aggregations[f"top{k}"] = (f"top{k}_hit", "mean")
        aggregations[f"random_top{k}"] = (f"random_top{k}", "mean")

    metrics = details.groupby(scope_cols).agg(**aggregations).reset_index()
    for k in DISPATCH_TOP_KS:
        metrics[f"top{k}_lift_vs_random"] = (
            metrics[f"top{k}"] - metrics[f"random_top{k}"]
        )
    metrics["reliability_status"] = np.select(
        [metrics.decisions < 20, metrics.decisions < 50],
        ["insufficient_sample", "low_sample_warning"],
        default="reportable",
    )
    return metrics, details


# Propagation chain decision evaluator
def station_eval(scored, score):
    teacher, details = evaluate(scored, ["worker", "decision_station"], score)

    if details.empty:
        return teacher, pd.DataFrame(), pd.DataFrame()

    # The propagation chain (does the worker's dispatch pick still look good
    # once you account for whether upstream routing actually got it to this
    # station) fundamentally needs routing output. When routing wasn't
    # trainable (e.g. no mobile worker ever switches stations -- see the
    # switch/routing stage diagnostics), 'previous_routing_station_used'
    # won't exist. Dispatch quality itself (the `teacher` metrics above) is
    # unaffected and is returned regardless; only this end-to-end/propagation
    # view is skipped.
    if "previous_routing_station_used" not in scored.columns:
        return teacher, pd.DataFrame(), pd.DataFrame()

    # Creatng one routing outcome per decision and sorting each worker decision in time order
    decisions = (
        scored[
            [
                "worker",
                "decision_id",
                "decision_time",
                "decision_station",
                #'routing_station_used',
                "previous_routing_station_used",
            ]
        ]
        .drop_duplicates(["worker", "decision_id"])
        .sort_values(["worker", "decision_time", "decision_id"], kind="stable")
    )

    # Shifting the routing station forward
    # Where 'arrival' is the station produced by the previous decision’s switch-routing
    # decisions['arrival']=decisions.groupby('worker').routing_station_used.shift(1)

    # Checking whether the worker reached the current station
    decisions["reached"] = (
        (
            decisions.previous_routing_station_used.astype("string").eq(
                decisions.decision_station.astype("string")
            )
        )
        .fillna(False)
        .astype(int)
    )

    first_decision_indices = decisions.groupby("worker", sort=False).head(1).index

    # Handling the first observed decision for each worker, where there is no previous routing result
    decisions.loc[first_decision_indices, "reached"] = 1

    # Merging reach information with dispatch details
    details = details.merge(
        decisions[["worker", "decision_id", "reached"]], on=["worker", "decision_id"]
    )

    # Computing the end to end ie no ground truth topk
    # multiplying dispatch accuracy by upstream station reach.
    for k in DISPATCH_TOP_KS:
        details[f"end_top{k}_hit"] = details[f"top{k}_hit"] * details.reached

    # Aggregate end-to-end results
    end = (
        details.groupby(["worker", "decision_station"])
        .agg(
            decisions=("decision_id", "nunique"),
            reached=("reached", "sum"),
            **{f"top{k}": (f"end_top{k}_hit", "mean") for k in DISPATCH_TOP_KS},
        )
        .reset_index()
    )

    # Merging and making descriptive columns such as : top1_teacher    top1_end
    prop = teacher.merge(
        end, on=["worker", "decision_station"], suffixes=("_teacher", "_end")
    )

    # Computing the propagation error
    for k in DISPATCH_TOP_KS:
        prop[f"propagation_error_top{k}"] = (
            prop[f"top{k}_teacher"] - prop[f"top{k}_end"]
        )

    return teacher, end, prop


# Using temp file to ensure old bundle is not corrupted on failure
# Replaces only when the temp file is save successfully
def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)

    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def fingerprint(df: pd.DataFrame, selected_features: list[str]) -> str:
    """
    Hashing all columns available in the dispatch dataframe.
        the exact ordered feature list entering the models
        the split_ratio
        the scaling_threshold, because a different threshold could produce a different champion architecture
    """

    # Collect all tracking configurations into a payload dictionary
    payload = {
        "columns": sorted(df.columns.tolist()),
        "selected_features": list(selected_features),
        "split_ratio": SETTINGS.train_test_split_ratio,
        "champion_policy": "transformer_if_eligible_and_validation_winner_else_lightgbm",
        "min_transformer_decisions": getattr(
            SETTINGS, "min_transformer_decisions", 1000
        ),
        "min_transformer_validation_decisions": getattr(
            SETTINGS, "min_transformer_validation_decisions", 200
        ),
    }

    # Serialize the dictionary to a deterministic JSON string
    serialized_payload = json.dumps(payload, sort_keys=True, default=str)

    # Convert the string into UTF-8 encoded bytes for hashing
    encoded_payload = serialized_payload.encode("utf-8")

    # Generate the SHA-256 hash and return the hexadecimal string
    hasher = hashlib.sha256(encoded_payload)
    return hasher.hexdigest()


# Landing point of service ochestrator
def run_full_dispatch_pipeline(
    station_queue_df,
    global_queue_df,
    switch_df,
    routing_df,
    mode="auto",
    force_retrain=False,
    teacher_forcing=True,
    include_challengers=False,
    progress_callback=None,
    station_dispatch_model_path=SETTINGS.station_dispatch_model_path,
    global_dispatch_model_path=SETTINGS.global_dispatch_model_path,
):
    # Calls the prepare method to get station and global examples
    station, global_df = prepare_dispatch_tables(
        station_queue_df, global_queue_df, switch_df, routing_df
    )

    # Establish the bundle saving path for the models

    sp, gp = station_dispatch_model_path, global_dispatch_model_path
    # Global dispatch mode: 'flat' (default, original behavior) ranks every
    # individual waiting order across the whole shop floor in one pass --
    # the candidate set this model has to rank can be an order of magnitude
    # larger than any single station's own queue (see candidate_reduction.py
    # for measurements). 'hierarchical' factors that into two exact stages:
    # this global model ranks STATIONS (P(pick station)) using a per-station
    # aggregate summary of their own queues, and the already-trained
    # per-worker/per-station dispatch models below handle
    # P(pick order | station) exactly as they already do. No information is
    # discarded, just restructured -- see build_station_selection_table's
    # docstring and the validation harness in candidate_reduction.py before
    # trusting this on a new dataset (run validate_hierarchical_decomposition
    # against your own replay output to confirm 0 ground-truth candidates
    # are ever unreachable in stage 1, which is a structural guarantee here
    # but still worth checking against your actual column names/data).
    global_dispatch_mode = getattr(SETTINGS, "global_dispatch_mode", "flat")
    if global_dispatch_mode == "hierarchical":
        global_df = build_station_selection_table(
            global_df, station_col="destination_resource"
        )
        global_df["decision_station"] = GLOBAL_STATION_LABEL

    # Process station data
    station_validated = valid(station, ["worker", "decision_station"])
    station_enrich_ranking = enrich(station_validated)
    station_selected_features = features(station_enrich_ranking)

    # Process global data
    global_validated = valid(global_df, ["decision_station"])
    global_enrich_ranking = enrich(global_validated)
    global_selected_features = features(global_enrich_ranking)

    # Generate fingerprints for tracking/caching
    sfp = fingerprint(station_enrich_ranking, station_selected_features)
    gfp = fingerprint(global_enrich_ranking, global_selected_features)

    # Retrain triggering conditions
    retrain_s = force_retrain or mode == "train" or not sp.exists()
    retrain_g = force_retrain or mode == "train" or not gp.exists()

    # Initialing the station and global bundles
    sb = gb = None

    # Loading  bundles
    if not retrain_s:
        sb = torch.load(sp, weights_only=False, map_location="cpu")

        # Verify fingerprint match as a retrain condition
        retrain_s = sb.get("fingerprint") != sfp or bool(
            sb.get("include_challengers", True)
        ) != bool(include_challengers)

    # in train mode, train station works scopes and skip workers without enough examples
    if retrain_s:
        scopes, skipped = {}, {}

        worker_groups = list(station.groupby("worker"))
        total_workers = len(worker_groups)
        for worker_index, (worker, wdf) in enumerate(worker_groups, start=1):
            _emit_progress(
                progress_callback,
                0.70 * ((worker_index - 1) / max(total_workers, 1)),
                "station_dispatch",
                f"Station dispatch worker {worker_index}/{total_workers}: {worker}",
                worker_index,
                total_workers,
                {"worker": str(worker), "include_challengers": include_challengers},
            )
            # Counting valid rankable decisions
            # ie  candidate count > 1 and picked count = 1
            count = valid(wdf, ["worker", "decision_station"]).decision_id.nunique()

            if count < SETTINGS.min_dispatch_decisions:
                skipped[str(worker)] = {
                    "reason": "insufficient_dispatch_decisions",
                    "decisions": int(count),
                    "required": int(SETTINGS.min_dispatch_decisions),
                }
                continue

            """
            Inside train_scope():
            valid decisions are retained
            rank features are created
            station-specific chronological splits are created
            scalers are fitted
            MLP or Transformer champion is selected
            PINN challenger is trained
            physics laws are derived from training data
            """
            result = train_scope(
                wdf,
                "station",
                SETTINGS.epochs,
                include_challengers,
                progress_callback,
                f"worker={worker}",
            )
            if result.get("status") == "not_trained":
                skipped[str(worker)] = {
                    "reason": result.get("reason"),
                    "detail": result.get("detail"),
                    "decisions": int(count),
                }
                continue
            scopes[str(worker)] = result

        # An empty scopes dict is valid, informative output -- not a crash.
        # Most commonly this means every candidate "worker" (which, after the
        # switch-stage fix, may just be the station itself for a fixed-station
        # shop floor) never had enough genuine multi-candidate decisions to
        # learn from. Report it clearly instead of raising.
        sb = {
            "bundle_type": "station_dispatch_per_worker",
            "bundle_version": 3,
            "fingerprint": sfp,
            "worker_scopes": scopes,
            "features": station_selected_features,
            "workers": sorted(scopes),
            "include_challengers": include_challengers,
            "skipped_workers": skipped,
            "status": "trained" if scopes else "not_trained",
            "compatibility_note": None
            if scopes
            else (
                "No worker/station had enough genuine multi-candidate dispatch "
                "decisions to learn from (see skipped_workers for the reason "
                f"and decision count per worker; SETTINGS.min_dispatch_decisions={SETTINGS.min_dispatch_decisions}). "
                "This means the underlying queue rarely or never presented a "
                "real choice between waiting orders in this log."
            ),
        }

        atomic_save(sb, sp)

    if not retrain_g:
        gb = torch.load(gp, weights_only=False, map_location="cpu")
        retrain_g = gb.get("fingerprint") != gfp or bool(
            gb.get("include_challengers", True)
        ) != bool(include_challengers)

    if retrain_g:
        global_scope = train_scope(
            global_df,
            "global",
            SETTINGS.global_epochs,
            include_challengers,
            progress_callback,
            "global",
        )
        gb = {
            "bundle_type": "global_dispatch",
            "bundle_version": 3,
            "fingerprint": gfp,
            "features": global_selected_features,
            "include_challengers": include_challengers,
            "global_scope": global_scope,
            "global_dispatch_mode": global_dispatch_mode,
            "status": global_scope.get("status", "trained"),
            "compatibility_note": (
                (
                    f"Global dispatch could not be trained: {global_scope.get('reason')}. "
                    f"{global_scope.get('detail', '')}"
                )
                if global_scope.get("status") == "not_trained"
                else (
                    "global_dispatch_mode='hierarchical': this model ranks STATIONS "
                    "(one row per station-with-waiting-candidates, 'picked' means "
                    "'this station is where the actual order ended up'), not "
                    "individual orders. Within-station ranking is handled by the "
                    "existing per-worker/per-station dispatch models -- combine "
                    "both stages' predictions, don't compare this model's top1 "
                    "directly against the old flat global model's top1 (they "
                    "answer different questions over different-sized candidate "
                    "sets)."
                    if global_dispatch_mode == "hierarchical"
                    else None
                )
            ),
        }
        atomic_save(gb, gp)

    # To hold the score of orders, candidates
    parts = []
    # Iterate through each worker and their associated scope
    for worker_id, scope in sb["worker_scopes"].items():
        # Create a boolean mask to check if the worker exists in the station data
        worker_mask = station.worker.astype(str) == worker_id

        if not worker_mask.any():
            continue

        # Filter the station dataframe for the current worker
        filtered_station = station[worker_mask]

        # Calculate the champion and challenger score and append it to the parts list
        score_result = score_scope(filtered_station, scope)
        parts.append(score_result)

    if parts:
        ss = pd.concat(parts, ignore_index=True)
    else:
        # No worker/station had a trained scope (see sb['compatibility_note']).
        # Keep the same columns score_scope would have added so downstream
        # evaluate()/station_eval() calls hit their existing empty-input
        # handling instead of KeyError-ing on missing columns.
        ss = station.iloc[0:0].copy()
        ss["champion_score"] = pd.Series(dtype="float64")
        ss["challenger_score"] = pd.Series(dtype="float64")
        ss["champion_architecture"] = pd.Series(dtype="object")
    gs = score_scope(global_df, gb["global_scope"])

    # Evaluating champion on teacher forcing , end to end and prop error
    ct, ce, cp = station_eval(ss, "champion_score")
    pt, pe, pp = (
        station_eval(ss, "challenger_score")
        if include_challengers
        else (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    )

    gc, gcd = evaluate(gs, ["decision_station"], "champion_score")
    gpinn, gpd = (
        evaluate(gs, ["decision_station"], "challenger_score")
        if include_challengers
        else (pd.DataFrame(), pd.DataFrame())
    )

    comparison = (
        gc.merge(gpinn, on="decision_station", suffixes=("_champion", "_challenger"))
        if not gc.empty and not gpinn.empty
        else pd.DataFrame()
    )

    selection_rows = []
    importance_rows = []
    for worker, worker_scope in sb["worker_scopes"].items():
        for station_name, selection in worker_scope.get(
            "champion_selection", {}
        ).items():
            selection_rows.append(
                {
                    "scope": "station",
                    "worker": worker,
                    "station": station_name,
                    **{k: v for k, v in selection.items() if not isinstance(v, dict)},
                    **{
                        f"gbm_validation_{k}": v
                        for k, v in selection.get("gbm_validation_metrics", {}).items()
                    },
                    **{
                        f"transformer_validation_{k}": v
                        for k, v in selection.get(
                            "transformer_validation_metrics", {}
                        ).items()
                    },
                }
            )
        for station_name, result in worker_scope.get("champion", {}).items():
            if result.get("architecture") == "lightgbm":
                model = result["model"]
                for feature_name, value in zip(
                    result["features"], model.feature_importances_
                ):
                    importance_rows.append(
                        {
                            "scope": "station",
                            "worker": worker,
                            "station": station_name,
                            "feature": feature_name,
                            "importance": float(value),
                        }
                    )

    global_scope = gb["global_scope"]
    for station_name, selection in global_scope.get("champion_selection", {}).items():
        selection_rows.append(
            {
                "scope": "global",
                "worker": None,
                "station": station_name,
                **{k: v for k, v in selection.items() if not isinstance(v, dict)},
                **{
                    f"gbm_validation_{k}": v
                    for k, v in selection.get("gbm_validation_metrics", {}).items()
                },
                **{
                    f"transformer_validation_{k}": v
                    for k, v in selection.get(
                        "transformer_validation_metrics", {}
                    ).items()
                },
            }
        )
    for station_name, result in global_scope.get("champion", {}).items():
        if result.get("architecture") == "lightgbm":
            for feature_name, value in zip(
                result["features"], result["model"].feature_importances_
            ):
                importance_rows.append(
                    {
                        "scope": "global",
                        "worker": None,
                        "station": station_name,
                        "feature": feature_name,
                        "importance": float(value),
                    }
                )

    return {
        "summary": {
            "mode": mode,
            "teacher_forcing": teacher_forcing,
            "include_challengers": include_challengers,
            "station_retrained": retrain_s,
            "global_retrained": retrain_g,
        },
        "compatibility_report": {
            "station_dispatch_status": sb.get("status", "trained"),
            "station_dispatch_note": sb.get("compatibility_note"),
            "trained_workers": sb.get("workers", []),
            "skipped_workers": sb.get("skipped_workers", {}),
            "global_dispatch_status": gb.get("status", "trained"),
            "global_dispatch_mode": gb.get("global_dispatch_mode", "flat"),
            "global_dispatch_note": gb.get("compatibility_note"),
        },
        "station_bundle": sb,
        "global_bundle": gb,
        "station_scored_df": ss,
        "global_scored_df": gs,
        "dispatch_model_selection": pd.DataFrame(selection_rows),
        "dispatch_gbm_importance": pd.DataFrame(importance_rows),
        "station_evaluation": {
            "champion": {
                "teacher_forcing_metrics": ct,
                "end_to_end_metrics": ce,
                "propagation_metrics": cp,
            },
            "challenger": {
                "teacher_forcing_metrics": pt,
                "end_to_end_metrics": pe,
                "propagation_metrics": pp,
            },
        },
        "global_evaluation": {
            "champion": {"metrics": gc, "details": gcd},
            "challenger": {"metrics": gpinn, "details": gpd},
            "comparison": comparison,
        },
    }
