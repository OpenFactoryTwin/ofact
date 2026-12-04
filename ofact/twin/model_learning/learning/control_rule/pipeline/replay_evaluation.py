from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


VALID_PARADIGMS = {"decision_first", "queue_first"}


@dataclass(frozen=True)
class EvaluationSummary:
    evaluated_stations: int
    labeled_stations: int
    correct_stations: int
    station_accuracy: float
    coverage: float
    mean_confidence: float
    confidence_when_correct: float
    confidence_when_incorrect: float
    arrival_rows: int
    valid_arrival_share: float
    negative_wait_share: float
    clipped_arrival_share: float
    estimator_switch_share: float
    picked_decisions: int
    selected_order_coverage: float
    fifo_top1_accuracy: float


class ReplayEvaluationFramework:
    """Benchmark replay inference against simulator-only ground truth.

    Ground truth is used only here, after replay inference. It must not be passed
    into the detector when measuring detection accuracy.
    """

    def evaluate(
        self,
        paradigm_info: dict[str, Any],
        order_flow: pd.DataFrame,
        decision_audit: pd.DataFrame | None = None,
        station_queue_df: pd.DataFrame | None = None,
    ) -> dict[str, pd.DataFrame | dict[str, Any]]:
        station_eval = self.evaluate_station_paradigms(paradigm_info, decision_audit)
        arrival_eval = self.evaluate_arrivals(order_flow)
        dispatch_eval = self.evaluate_dispatch_recovery(station_queue_df)
        summary = self._summarize(station_eval, arrival_eval, dispatch_eval)
        return {
            "summary": asdict(summary),
            "station_detection": station_eval,
            "arrival_quality": arrival_eval,
            "dispatch_recovery": dispatch_eval,
        }

    def evaluate_station_paradigms(
        self,
        paradigm_info: dict[str, Any],
        decision_audit: pd.DataFrame | None,
    ) -> pd.DataFrame:
        detected = paradigm_info.get("station_paradigms", {}) or {}
        truth = self._station_truth(decision_audit)
        stations = sorted(set(detected) | set(truth))
        rows = []
        for station in stations:
            info = detected.get(station, {}) or {}
            prediction = str(info.get("dispatch_paradigm_detected", "unknown"))
            actual = truth.get(station, "unavailable")
            labeled = int(actual in VALID_PARADIGMS)
            covered = int(prediction in VALID_PARADIGMS)
            correct = int(labeled and covered and prediction == actual)
            rows.append(
                {
                    "station": station,
                    "ground_truth": actual,
                    "detected": prediction,
                    "confidence": float(
                        info.get("dispatch_paradigm_confidence", 0.0) or 0.0
                    ),
                    "evidence": info.get("dispatch_paradigm_evidence", "unavailable"),
                    "labeled": labeled,
                    "covered": covered,
                    "correct": correct,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _station_truth(decision_audit: pd.DataFrame | None) -> dict[str, str]:
        if decision_audit is None or decision_audit.empty:
            return {}
        frame = decision_audit.copy()
        station_col = next(
            (
                c
                for c in [
                    "dispatch_paradigm_station",
                    "selected_station",
                    "station",
                ]
                if c in frame.columns
            ),
            None,
        )
        truth_col = next(
            (
                c
                for c in [
                    "dispatch_paradigm_effective",
                    "dispatch_paradigm",
                ]
                if c in frame.columns
            ),
            None,
        )
        if station_col is None or truth_col is None:
            return {}
        frame = frame.dropna(subset=[station_col, truth_col]).copy()
        frame[station_col] = frame[station_col].astype(str)
        frame[truth_col] = frame[truth_col].astype(str).str.lower()
        truth = {}
        for station, group in frame.groupby(station_col):
            values = group[truth_col][group[truth_col].isin(VALID_PARADIGMS)]
            if values.empty:
                continue
            counts = values.value_counts()
            truth[str(station)] = (
                str(counts.index[0])
                if len(counts) == 1
                else (
                    str(counts.index[0]) if counts.iloc[0] > counts.iloc[1] else "mixed"
                )
            )
        return truth

    @staticmethod
    def evaluate_arrivals(order_flow: pd.DataFrame) -> pd.DataFrame:
        if order_flow is None or order_flow.empty:
            return pd.DataFrame()
        frame = order_flow.copy()
        arrived = pd.to_datetime(frame.get("arrived"), errors="coerce")
        departure = pd.to_datetime(frame.get("departure"), errors="coerce")
        waiting = pd.to_numeric(frame.get("waiting_time"), errors="coerce")
        result = pd.DataFrame(
            {
                "destination_resource": frame.get(
                    "destination_resource", pd.Series(index=frame.index, dtype=object)
                ),
                "arrival_missing": arrived.isna().astype(int),
                "departure_missing": departure.isna().astype(int),
                "arrival_after_departure": (arrived > departure)
                .fillna(False)
                .astype(int),
                "negative_wait": waiting.lt(0).fillna(False).astype(int),
                "arrival_clipped": pd.to_numeric(
                    frame.get("arrival_time_clipped", 0), errors="coerce"
                )
                .fillna(0)
                .astype(int),
                "estimator_switched": pd.to_numeric(
                    frame.get("arrival_estimator_switched", 0), errors="coerce"
                )
                .fillna(0)
                .astype(int),
                "validation_score": pd.to_numeric(
                    frame.get("arrival_validation_score", np.nan), errors="coerce"
                ),
                "arrival_confidence": pd.to_numeric(
                    frame.get("arrival_confidence", np.nan), errors="coerce"
                ),
            }
        )
        result["valid"] = (
            result[
                [
                    "arrival_missing",
                    "departure_missing",
                    "arrival_after_departure",
                    "negative_wait",
                ]
            ]
            .sum(axis=1)
            .eq(0)
        ).astype(int)
        return result

    @staticmethod
    def evaluate_dispatch_recovery(
        station_queue_df: pd.DataFrame | None,
    ) -> pd.DataFrame:
        if station_queue_df is None or station_queue_df.empty:
            return pd.DataFrame()
        frame = station_queue_df.copy()
        required = {"decision_id", "picked", "arrived"}
        if not required.issubset(frame.columns):
            return pd.DataFrame()
        frame["arrived"] = pd.to_datetime(frame["arrived"], errors="coerce")
        rows = []
        for decision_id, group in frame.groupby("decision_id", sort=False):
            usable = group[group["arrived"].notna()].copy()
            picked = usable[usable["picked"].eq(1)]
            if usable.empty or picked.empty:
                rows.append(
                    {
                        "decision_id": decision_id,
                        "selected_present": int(not picked.empty),
                        "fifo_top1": np.nan,
                        "candidate_count": len(usable),
                    }
                )
                continue
            earliest = usable["arrived"].min()
            picked_arrival = picked["arrived"].min()
            rows.append(
                {
                    "decision_id": decision_id,
                    "selected_present": 1,
                    "fifo_top1": int(picked_arrival == earliest),
                    "candidate_count": len(usable),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _safe_mean(series: pd.Series) -> float:
        value = pd.to_numeric(series, errors="coerce").mean()
        return 0.0 if pd.isna(value) else float(value)

    def _summarize(
        self, stations: pd.DataFrame, arrivals: pd.DataFrame, dispatch: pd.DataFrame
    ) -> EvaluationSummary:
        labeled = (
            stations[stations.get("labeled", pd.Series(dtype=int)).eq(1)]
            if not stations.empty
            else stations
        )
        covered_labeled = (
            labeled[labeled.get("covered", pd.Series(dtype=int)).eq(1)]
            if not labeled.empty
            else labeled
        )
        correct = (
            covered_labeled[covered_labeled.get("correct", pd.Series(dtype=int)).eq(1)]
            if not covered_labeled.empty
            else covered_labeled
        )
        incorrect = (
            covered_labeled[covered_labeled.get("correct", pd.Series(dtype=int)).eq(0)]
            if not covered_labeled.empty
            else covered_labeled
        )
        dispatch_present = (
            dispatch[dispatch.get("selected_present", pd.Series(dtype=int)).eq(1)]
            if not dispatch.empty
            else dispatch
        )
        return EvaluationSummary(
            evaluated_stations=len(stations),
            labeled_stations=len(labeled),
            correct_stations=int(labeled.get("correct", pd.Series(dtype=int)).sum())
            if not labeled.empty
            else 0,
            station_accuracy=self._safe_mean(
                covered_labeled.get("correct", pd.Series(dtype=float))
            ),
            coverage=self._safe_mean(labeled.get("covered", pd.Series(dtype=float))),
            mean_confidence=self._safe_mean(
                stations.get("confidence", pd.Series(dtype=float))
            ),
            confidence_when_correct=self._safe_mean(
                correct.get("confidence", pd.Series(dtype=float))
            ),
            confidence_when_incorrect=self._safe_mean(
                incorrect.get("confidence", pd.Series(dtype=float))
            ),
            arrival_rows=len(arrivals),
            valid_arrival_share=self._safe_mean(
                arrivals.get("valid", pd.Series(dtype=float))
            ),
            negative_wait_share=self._safe_mean(
                arrivals.get("negative_wait", pd.Series(dtype=float))
            ),
            clipped_arrival_share=self._safe_mean(
                arrivals.get("arrival_clipped", pd.Series(dtype=float))
            ),
            estimator_switch_share=self._safe_mean(
                arrivals.get("estimator_switched", pd.Series(dtype=float))
            ),
            picked_decisions=len(dispatch_present),
            selected_order_coverage=self._safe_mean(
                dispatch.get("selected_present", pd.Series(dtype=float))
            ),
            fifo_top1_accuracy=self._safe_mean(
                dispatch_present.get("fifo_top1", pd.Series(dtype=float))
            ),
        )


def evaluation_sheets(evaluation: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Convert evaluation output into workbook-ready sheets."""
    return {
        "Replay Eval Summary": pd.DataFrame([evaluation["summary"]]),
        "Replay Eval Stations": evaluation["station_detection"],
        "Replay Eval Arrivals": evaluation["arrival_quality"],
        "Replay Eval Dispatch": evaluation["dispatch_recovery"],
    }
