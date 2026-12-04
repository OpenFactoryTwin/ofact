from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill

from ofact.twin.model_learning.learning.control_rule.pipeline.explainability import (
    dispatch_importance,
    physics_tables,
    routing_importance,
    status_frame,
)


def _frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, list):
        return pd.DataFrame(value)
    if isinstance(value, dict):
        return pd.DataFrame([value])
    return pd.DataFrame()


def _nonempty(frame: pd.DataFrame, status: str) -> pd.DataFrame:
    return (
        frame
        if isinstance(frame, pd.DataFrame) and not frame.empty
        else status_frame(status)
    )


def _safe_frame_call(
    function: Callable[..., Any],
    status: str,
    *args: Any,
    **kwargs: Any,
) -> pd.DataFrame:
    """Prevent optional explainability failures from blocking the report."""
    try:
        return _nonempty(_frame(function(*args, **kwargs)), status)
    except Exception as error:
        return status_frame(f"{status}: {type(error).__name__}: {error}")


def _safe_physics_tables(
    dispatch_result: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        equations, coefficients, stages = physics_tables(dispatch_result)
        return (
            _nonempty(_frame(equations), "no discovered physics equations"),
            _nonempty(_frame(coefficients), "no stable physics coefficients"),
            _nonempty(_frame(stages), "PINN stage information unavailable"),
        )
    except Exception as error:
        message = f"physics reporting failed: {type(error).__name__}: {error}"
        status = status_frame(message)
        return status.copy(), status.copy(), status.copy()


def _legacy_dispatch_selection(dispatch_result: dict[str, Any]) -> pd.DataFrame:
    """Fallback for bundles created before dispatch_model_selection existed."""
    rows: list[dict[str, Any]] = []

    station_scopes = dispatch_result.get("station_bundle", {}).get("worker_scopes", {})
    for worker, scope in station_scopes.items():
        physics = scope.get("physics", {})
        rows.append(
            {
                "scope": "station",
                "worker": worker,
                "champion": scope.get("champion_type"),
                "physics_enabled": physics.get("enabled"),
                "physics_action_feature": physics.get("action_feature"),
                "physics_raw_coefficient": physics.get("coefficient"),
                "physics_positive_loss_weight": physics.get("positive_loss_weight"),
                "physics_disabled_reason": physics.get("reason"),
            }
        )

    global_scope = dispatch_result.get("global_bundle", {}).get("global_scope")
    if global_scope:
        physics = global_scope.get("physics", {})
        rows.append(
            {
                "scope": "global",
                "worker": None,
                "champion": global_scope.get("champion_type"),
                "physics_enabled": physics.get("enabled"),
                "physics_action_feature": physics.get("action_feature"),
                "physics_raw_coefficient": physics.get("coefficient"),
                "physics_positive_loss_weight": physics.get("positive_loss_weight"),
                "physics_disabled_reason": physics.get("reason"),
            }
        )

    return pd.DataFrame(rows)


def _dispatch_model_selection(dispatch_result: dict[str, Any]) -> pd.DataFrame:
    upgraded = _frame(dispatch_result.get("dispatch_model_selection"))
    return (
        upgraded if not upgraded.empty else _legacy_dispatch_selection(dispatch_result)
    )


def _style_worksheet(worksheet) -> None:
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    worksheet.sheet_view.showGridLines = False

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)

    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = header_font

    for column in worksheet.columns:
        letter = column[0].column_letter
        worksheet.column_dimensions[letter].width = min(
            max(len(str(cell.value or "")) for cell in column) + 2,
            55,
        )


# Maximum rows used for expensive per-dataset operations (duplicate-row
# detection, string-based uniqueness, and sample-value extraction). Exact
# row/missing/non-null counts are always computed on the full table; only
# these specific operations fall back to a deterministic sample above this
# size so profiling stays fast on very large tables.
_MAX_ANALYSIS_ROWS = 100_000

# Case-insensitive alternative column names the data-profile builder will
# accept in place of the canonical name, since upstream tables don't all use
# the same schema.
_TIMESTAMP_COLUMNS = [
    "Start Time",
    "End Time",
    "start_time",
    "end_time",
    "decision_time",
    "dispatch_time",
    "arrived",
    "departure",
    "release_date",
    "order_date",
]
_ORDER_COLUMNS = ["order_id", "Order Identifier", "order_identifier", "task_token"]
_WORKER_COLUMNS = ["worker", "Worker", "main_worker", "Resource 1"]
_STATION_COLUMNS = [
    "decision_station",
    "candidate_station",
    "current_station",
    "processing_station",
    "destination_resource",
    "station",
]
_DECISION_COLUMNS = ["decision_id"]


def _match_columns(frame: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Return the frame's own column labels that case-insensitively match
    any of the candidate names, preserving the frame's original casing."""
    if frame is None or frame.empty:
        return []
    lookup: dict[str, Any] = {}
    for column in frame.columns:
        lookup.setdefault(str(column).strip().lower(), column)
    matched = []
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lookup and lookup[key] not in matched:
            matched.append(lookup[key])
    return matched


def _nonblank_strings(series: pd.Series) -> pd.Series:
    text = series.dropna().astype(str).str.strip()
    return text[text != ""]


def _nunique_matched(frame: pd.DataFrame, candidates: list[str]) -> int | None:
    """Unique non-null, non-blank values across every matching column in a
    single frame. Returns None when no candidate column is present so the
    distinction between 'zero unique values' and 'not applicable' survives
    into the report."""
    matched = _match_columns(frame, candidates)
    if not matched:
        return None
    values: set[str] = set()
    for column in matched:
        values.update(_nonblank_strings(frame[column]).tolist())
    return len(values)


def _collect_unique_values(
    frames: list[pd.DataFrame], candidates: list[str]
) -> set[str]:
    values: set[str] = set()
    for frame in frames:
        matched = _match_columns(frame, candidates)
        for column in matched:
            values.update(_nonblank_strings(frame[column]).tolist())
    return values


def _collect_timestamps(frames: list[pd.DataFrame]) -> pd.Series:
    collected: list[pd.Series] = []
    for frame in frames:
        for column in _match_columns(frame, _TIMESTAMP_COLUMNS):
            parsed = pd.to_datetime(frame[column], errors="coerce")
            valid = parsed.dropna()
            if not valid.empty:
                collected.append(valid)
    if not collected:
        return pd.Series(dtype="datetime64[ns]")
    return pd.concat(collected, ignore_index=True)


def _sample_for_analysis(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Cap expensive per-table operations at _MAX_ANALYSIS_ROWS rows. Uses a
    fixed random_state so repeated report runs over the same data are
    reproducible."""
    if len(frame) > _MAX_ANALYSIS_ROWS:
        return frame.sample(n=_MAX_ANALYSIS_ROWS, random_state=0), "sample"
    return frame, "full"


def _data_profile_row(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the one-row run-level Data Profile: date coverage plus row
    counts for every stage of the pipeline. This is distinct from Data
    Quality / Column Quality, which report per-dataset and per-column
    data-quality statistics rather than what the run actually covers."""
    frames = list(datasets.values())
    timestamps = _collect_timestamps(frames)
    if not timestamps.empty:
        start_date = timestamps.min()
        end_date = timestamps.max()
        inclusive_days = (end_date.normalize() - start_date.normalize()).days + 1
        date_range = f"{start_date.date()} -> {end_date.date()}"
    else:
        start_date = None
        end_date = None
        inclusive_days = None
        date_range = "unavailable"

    orders = _collect_unique_values(frames, _ORDER_COLUMNS)
    workers = _collect_unique_values(frames, _WORKER_COLUMNS)
    stations = _collect_unique_values(frames, _STATION_COLUMNS)
    decisions = _collect_unique_values(
        [datasets.get("decision_events", pd.DataFrame())], _DECISION_COLUMNS
    )

    row = {
        "date_range": date_range,
        "start_date": start_date,
        "end_date": end_date,
        "inclusive_days": inclusive_days,
        "total_rows": int(len(datasets.get("process_executions", pd.DataFrame()))),
        "orders": len(orders),
        "workers": len(workers),
        "stations": len(stations),
        "reconstructed_decisions": len(decisions),
        "order_flow_rows": int(len(datasets.get("order_flow", pd.DataFrame()))),
        "switch_candidate_rows": int(
            len(datasets.get("switch_candidates", pd.DataFrame()))
        ),
        "routing_candidate_rows": int(
            len(datasets.get("routing_candidates", pd.DataFrame()))
        ),
        "station_dispatch_candidate_rows": int(
            len(datasets.get("station_dispatch_candidates", pd.DataFrame()))
        ),
        "global_dispatch_candidate_rows": int(
            len(datasets.get("global_dispatch_candidates", pd.DataFrame()))
        ),
        "transport_matrix_rows": int(
            len(datasets.get("transport_matrix", pd.DataFrame()))
        ),
    }
    return pd.DataFrame([row])


def _quality_frames(
    datasets: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create dataset-level (Data Quality) and column-level (Column
    Quality) data-quality profiles from replay outputs. Row, missing, and
    non-null counts are always exact; duplicate-row detection and
    string-based uniqueness fall back to a capped sample on very large
    tables (see _MAX_ANALYSIS_ROWS), with the basis recorded per row."""
    summaries, columns = [], []
    for dataset, frame in datasets.items():
        rows, count = frame.shape
        cells = rows * count
        missing = int(frame.isna().sum().sum()) if cells else 0
        sample, basis = _sample_for_analysis(frame)
        sample_rows = len(sample)
        duplicate_rows = int(sample.duplicated().sum()) if sample_rows else 0
        summaries.append(
            {
                "dataset": dataset,
                "rows": int(rows),
                "columns": int(count),
                "missing_cells": missing,
                "missing_percent": missing / cells if cells else 0.0,
                "duplicate_rows": duplicate_rows,
                "duplicate_percent": duplicate_rows / sample_rows
                if sample_rows
                else 0.0,
                "unique_decisions": _nunique_matched(frame, _DECISION_COLUMNS),
                "unique_orders": _nunique_matched(frame, _ORDER_COLUMNS),
                "unique_workers": _nunique_matched(frame, _WORKER_COLUMNS),
                "unique_stations": _nunique_matched(frame, _STATION_COLUMNS),
                "analysis_basis": basis,
            }
        )
        for column in frame.columns:
            series = frame[column]
            sample_series = sample[column] if column in sample.columns else series
            columns.append(
                {
                    "dataset": dataset,
                    "column": str(column),
                    "dtype": str(series.dtype),
                    "rows": int(rows),
                    "non_null": int(series.notna().sum()),
                    "missing": int(series.isna().sum()),
                    "missing_percent": float(series.isna().mean()) if rows else 0.0,
                    "unique_values": int(
                        sample_series.astype(str).nunique(dropna=True)
                    ),
                    "sample_values": " | ".join(
                        sample_series.dropna().astype(str).drop_duplicates().head(5)
                    ),
                    "analysis_basis": basis,
                }
            )
    return pd.DataFrame(summaries), pd.DataFrame(columns)


def _dispatch_heuristic_metrics(
    frame: pd.DataFrame, scope_cols: list[str]
) -> pd.DataFrame:
    """Evaluate deterministic dispatch rules against the historical picked order."""
    if frame is None or frame.empty:
        return status_frame("dispatch candidate data unavailable")
    required = {"decision_id", "picked"}
    if not required.issubset(frame.columns):
        return status_frame(
            "dispatch heuristic evaluation requires decision_id and picked"
        )

    # Direction is explicit so the report can validate the simulator policy.
    # waiting_time: larger means the order has waited longer.
    # time_due and processing time: smaller means earlier/shorter.
    # Both priority directions are reported because simulations commonly use
    # either 1=highest or a larger number=highest.
    rules = {
        "FIFO (longest waiting)": (["waiting_time"], [False]),
        "LIFO (shortest waiting)": (["waiting_time"], [True]),
        "EDD (earliest due)": (["time_due"], [True]),
        "SPT (shortest processing)": (["estimated_processing_time_s"], [True]),
        "LPT (longest processing)": (["estimated_processing_time_s"], [False]),
        "Priority (high value first)": (["priority"], [False]),
        "Priority (low value first)": (["priority"], [True]),
        "Urgent first": (["urgency_flag", "waiting_time"], [False, False]),
    }
    work = frame.copy()

    rows = []
    group_cols = scope_cols + ["decision_id"]
    for heuristic, (columns, ascending) in rules.items():
        missing = [c for c in columns if c not in work.columns]
        if missing:
            rows.append(
                {
                    **{c: "ALL" for c in scope_cols},
                    "heuristic": heuristic,
                    "feature_status": "unavailable: " + ", ".join(missing),
                }
            )
            continue
        decisions = []
        for key, q in work.groupby(group_cols, dropna=False, sort=False):
            if (
                len(q) <= 1
                or int(pd.to_numeric(q["picked"], errors="coerce").fillna(0).sum()) != 1
            ):
                continue
            if q[columns].isna().any().any():
                continue
            sort_columns = list(columns)
            sort_ascending = list(ascending)
            if "order_id" in q.columns and "order_id" not in sort_columns:
                sort_columns.append("order_id")
                sort_ascending.append(True)
            ordered = q.sort_values(
                sort_columns, ascending=sort_ascending, kind="stable"
            )
            pos = np.flatnonzero(
                pd.to_numeric(ordered["picked"], errors="coerce")
                .fillna(0)
                .to_numpy(dtype=int)
                == 1
            )
            if len(pos) != 1:
                continue
            rank = int(pos[0] + 1)
            n = len(q)
            values = key if isinstance(key, tuple) else (key,)
            record = dict(zip(group_cols, values))
            record.update(
                {
                    "rank": rank,
                    "candidate_count": n,
                    "mrr": 1 / rank,
                    "ndcg": 1 / np.log2(rank + 1),
                    "top1": int(rank <= 1),
                    "top2": int(rank <= 2),
                    "top3": int(rank <= 3),
                }
            )
            decisions.append(record)
        detail = pd.DataFrame(decisions)
        if detail.empty:
            rows.append(
                {
                    **{c: "ALL" for c in scope_cols},
                    "heuristic": heuristic,
                    "feature_status": "no valid decisions",
                }
            )
            continue
        aggregations = {
            "decisions": ("decision_id", "nunique"),
            "mean_candidate_count": ("candidate_count", "mean"),
            "median_candidate_count": ("candidate_count", "median"),
            "minimum_candidate_count": ("candidate_count", "min"),
            "maximum_candidate_count": ("candidate_count", "max"),
            "top1": ("top1", "mean"),
            "top2": ("top2", "mean"),
            "top3": ("top3", "mean"),
            "mrr": ("mrr", "mean"),
            "ndcg": ("ndcg", "mean"),
        }
        if scope_cols:
            agg = (
                detail.groupby(scope_cols, dropna=False)
                .agg(**aggregations)
                .reset_index()
            )
        else:
            agg = pd.DataFrame(
                [
                    {
                        name: getattr(detail[column], function)()
                        for name, (column, function) in aggregations.items()
                    }
                ]
            )
        agg["heuristic"] = heuristic
        agg["rule_columns"] = ", ".join(columns)
        agg["rule_direction"] = ", ".join(
            "ascending" if value else "descending" for value in ascending
        )
        agg["feature_status"] = "available"
        agg["reliability_status"] = np.select(
            [agg.decisions < 20, agg.decisions < 50],
            ["insufficient_sample", "low_sample_warning"],
            default="reportable",
        )
        rows.extend(agg.to_dict("records"))
    result = pd.DataFrame(rows)
    order = scope_cols + [
        "heuristic",
        "rule_columns",
        "rule_direction",
        "feature_status",
        "decisions",
        "mean_candidate_count",
        "median_candidate_count",
        "minimum_candidate_count",
        "maximum_candidate_count",
        "top1",
        "top2",
        "top3",
        "mrr",
        "ndcg",
        "reliability_status",
    ]
    return result.reindex(columns=[c for c in order if c in result.columns])


def build_performance_report(
    output_directory,
    manifest,
    replay_result,
    switch_result,
    routing_result,
    dispatch_result,
):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    run_id = manifest.get("run_id", "unknown")
    simulation_id = manifest.get("simulation_id", "unknown")
    report_path = output_directory / f"digital_twin_learning_{run_id}.xlsx"

    station_evaluation = dispatch_result.get("station_evaluation", {})
    global_evaluation = dispatch_result.get("global_evaluation", {})

    profile_datasets = {
        "process_executions": _frame(replay_result.get("total_log")),
        "order_flow": _frame(replay_result.get("order_flow")),
        "decision_events": _frame(replay_result.get("decision_events")),
        "switch_candidates": _frame(replay_result.get("switch_df")),
        "routing_candidates": _frame(replay_result.get("routing_df")),
        "station_dispatch_candidates": _frame(replay_result.get("station_queue_df")),
        "global_dispatch_candidates": _frame(replay_result.get("global_queue_df")),
        "transport_matrix": _frame(replay_result.get("transport_df")),
    }
    data_profile = _data_profile_row(profile_datasets)
    data_quality, column_quality = _quality_frames(profile_datasets)
    station_dispatch_heuristics = _dispatch_heuristic_metrics(
        _frame(replay_result.get("station_queue_df")), ["worker", "decision_station"]
    )
    global_dispatch_heuristics = _dispatch_heuristic_metrics(
        _frame(replay_result.get("global_queue_df")), []
    )

    routing_importance_df = _safe_frame_call(
        routing_importance,
        "routing permutation importance unavailable",
        routing_result,
    )
    station_champion_importance = _safe_frame_call(
        dispatch_importance,
        "station champion permutation importance unavailable",
        dispatch_result,
        "station",
        "champion",
    )
    station_pinn_importance = _safe_frame_call(
        dispatch_importance,
        "station PINN permutation importance unavailable",
        dispatch_result,
        "station",
        "challenger",
    )
    global_champion_importance = _safe_frame_call(
        dispatch_importance,
        "global champion permutation importance unavailable",
        dispatch_result,
        "global",
        "champion",
    )
    global_pinn_importance = _safe_frame_call(
        dispatch_importance,
        "global PINN permutation importance unavailable",
        dispatch_result,
        "global",
        "challenger",
    )
    (
        physics_equations,
        physics_coefficients,
        pinn_stage_summary,
    ) = _safe_physics_tables(dispatch_result)

    sheets = {
        "Run Summary": _frame(
            {
                "run_id": run_id,
                "simulation_id": simulation_id,
                **dispatch_result.get("summary", {}),
                "switch_retrained": switch_result.get("retrained"),
                "switch_retrain_reason": switch_result.get("retrain_reason"),
                "routing_retrained": routing_result.get("retrained"),
                "routing_retrain_reason": routing_result.get("retrain_reason"),
            }
        ),
        # Switch: headline holdout is separated from current-run scoring.
        "Switch Holdout": _nonempty(
            _frame(switch_result.get("training_metrics")),
            "switch chronological holdout metrics unavailable",
        ),
        "Switch Current Run": _nonempty(
            _frame(switch_result.get("metrics")),
            "switch current-run metrics unavailable",
        ),
        "Switch Hyperparameters": _nonempty(
            _frame(switch_result.get("hyperparameters")),
            "switch hyperparameters unavailable",
        ),
        "Switch Coverage": _nonempty(
            _frame(switch_result.get("coverage")),
            "switch coverage unavailable",
        ),
        "Switch Importance": _nonempty(
            _frame(switch_result.get("feature_importance")),
            "switch importance unavailable",
        ),
        # Routing: holdout model comparison plus operational evaluations.
        "Routing Holdout Models": _nonempty(
            _frame(routing_result.get("holdout_metrics")),
            "routing chronological holdout metrics unavailable",
        ),
        "Routing Model Selection": _nonempty(
            _frame(routing_result.get("model_selection")),
            "routing model-selection information unavailable",
        ),
        "Routing Teacher": _nonempty(
            _frame(routing_result.get("teacher_forcing_metrics")),
            "routing teacher-forcing metrics unavailable",
        ),
        "Routing End To End": _nonempty(
            _frame(routing_result.get("end_to_end_metrics")),
            "routing end-to-end metrics unavailable",
        ),
        "Routing Propagation": _nonempty(
            _frame(routing_result.get("propagation_metrics")),
            "routing propagation metrics unavailable",
        ),
        "Routing GBM Importance": _nonempty(
            _frame(routing_result.get("feature_importance")),
            "routing GBM importance unavailable",
        ),
        "Routing Perm Importance": routing_importance_df,
        # Dispatch model selection and direct LightGBM importance.
        "Dispatch Model Selection": _nonempty(
            _dispatch_model_selection(dispatch_result),
            "dispatch model-selection information unavailable",
        ),
        "Dispatch GBM Importance": _nonempty(
            _frame(dispatch_result.get("dispatch_gbm_importance")),
            "dispatch GBM importance unavailable",
        ),
        # Station dispatch. Candidate sizes and random baselines are already
        # included in these dataframes by the upgraded dispatch evaluator.
        "Station Champ Teacher": _nonempty(
            _frame(
                station_evaluation.get("champion", {}).get("teacher_forcing_metrics")
            ),
            "station champion teacher-forcing metrics unavailable",
        ),
        "Station Champ End": _nonempty(
            _frame(station_evaluation.get("champion", {}).get("end_to_end_metrics")),
            "station champion end-to-end metrics unavailable",
        ),
        "Station Champ Prop": _nonempty(
            _frame(station_evaluation.get("champion", {}).get("propagation_metrics")),
            "station champion propagation metrics unavailable",
        ),
        "Station PINN Teacher": _nonempty(
            _frame(
                station_evaluation.get("challenger", {}).get("teacher_forcing_metrics")
            ),
            "station PINN teacher-forcing metrics unavailable",
        ),
        "Station PINN End": _nonempty(
            _frame(station_evaluation.get("challenger", {}).get("end_to_end_metrics")),
            "station PINN end-to-end metrics unavailable",
        ),
        "Station PINN Prop": _nonempty(
            _frame(station_evaluation.get("challenger", {}).get("propagation_metrics")),
            "station PINN propagation metrics unavailable",
        ),
        "Station Champ Perm Imp": station_champion_importance,
        "Station PINN Perm Imp": station_pinn_importance,
        # Consolidated dispatch heuristic benchmarks.
        "Station Dispatch Heuristics": _nonempty(
            station_dispatch_heuristics, "station dispatch heuristics unavailable"
        ),
        "Global Dispatch Heuristics": _nonempty(
            global_dispatch_heuristics, "global dispatch heuristics unavailable"
        ),
        # Global dispatch.
        "Global Champion": _nonempty(
            _frame(global_evaluation.get("champion", {}).get("metrics")),
            "global champion metrics unavailable",
        ),
        "Global PINN": _nonempty(
            _frame(global_evaluation.get("challenger", {}).get("metrics")),
            "global PINN metrics unavailable",
        ),
        "Global Min Wait": _nonempty(
            _frame(
                global_evaluation.get("baselines", {})
                .get("min_wait", {})
                .get("metrics")
            ),
            "global minimum-wait baseline unavailable",
        ),
        "Global FIFO": _nonempty(
            _frame(
                global_evaluation.get("baselines", {})
                .get("fifo_max_wait", {})
                .get("metrics")
            ),
            "global FIFO baseline unavailable",
        ),
        "Global Urgency": _nonempty(
            _frame(
                global_evaluation.get("baselines", {}).get("urgency", {}).get("metrics")
            ),
            "global urgency baseline unavailable",
        ),
        "Global Comparison": _nonempty(
            _frame(global_evaluation.get("comparison")),
            "global comparison unavailable",
        ),
        "Global Champ Perm Imp": global_champion_importance,
        "Global PINN Perm Imp": global_pinn_importance,
        # Data profiling: run-level coverage, then dataset- and
        # column-level quality statistics.
        "Data Profile": data_profile,
        "Data Quality": data_quality,
        "Column Quality": column_quality,
        # Physics.
        "Physics Equations": physics_equations,
        "Physics Coefficients": physics_coefficients,
        "PINN Stage Summary": pinn_stage_summary,
        # One-row summary of how much of the candidate pool each stage
        # actually trained/modeled/scored against.
        "Pipeline Coverage": _frame(
            {
                "switch_rows": len(replay_result.get("switch_df", [])),
                "routing_rows": len(replay_result.get("routing_df", [])),
                "station_rows": len(replay_result.get("station_queue_df", [])),
                "global_rows": len(replay_result.get("global_queue_df", [])),
                "switch_modeled_rows": int(
                    switch_result.get("switch_df", pd.DataFrame())
                    .get("switch_model_available", pd.Series(dtype=int))
                    .eq(1)
                    .sum()
                ),
                "routing_modeled_rows": int(
                    routing_result.get("routing_df", pd.DataFrame())
                    .get("routing_model_available", pd.Series(dtype=int))
                    .eq(1)
                    .sum()
                ),
                "station_scored_rows": len(
                    dispatch_result.get("station_scored_df", [])
                ),
                "global_scored_rows": len(dispatch_result.get("global_scored_df", [])),
            }
        ),
    }

    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            safe_name = sheet_name[:31]
            _frame(frame).to_excel(
                writer,
                sheet_name=safe_name,
                index=False,
            )
            _style_worksheet(writer.book[safe_name])

    summary = {
        "run_id": run_id,
        "simulation_id": simulation_id,
        "report_path": str(report_path),
        "station_scored_rows": len(dispatch_result.get("station_scored_df", [])),
        "global_scored_rows": len(dispatch_result.get("global_scored_df", [])),
        "model_quality_sheets": [
            "Switch Holdout",
            "Routing Holdout Models",
            "Routing Model Selection",
            "Dispatch Model Selection",
            "Station Champ Teacher",
            "Station PINN Teacher",
            "Global Champion",
            "Global PINN",
        ],
        "benchmark_sheets": [
            "Switch Holdout",
            "Switch Current Run",
            "Routing Holdout Models",
            "Routing Teacher",
            "Routing End To End",
            "Station Champ Teacher",
            "Station PINN Teacher",
            "Global Champion",
            "Global PINN",
        ],
        "explainability_sheets": [
            "Switch Importance",
            "Routing GBM Importance",
            "Routing Perm Importance",
            "Dispatch GBM Importance",
            "Station Champ Perm Imp",
            "Station PINN Perm Imp",
            "Global Champ Perm Imp",
            "Global PINN Perm Imp",
            "Physics Equations",
            "Physics Coefficients",
            "PINN Stage Summary",
        ],
    }
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )
    return {"report_path": report_path, "summary": summary}
