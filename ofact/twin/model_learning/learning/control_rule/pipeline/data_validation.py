from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd

EXECUTION_REQUIRED = {
    "start_time",
    "end_time",
    "order_id",
    "main_resource",
    "origin_resource",
    "destination_resource",
}
ORDER_REQUIRED = {"order_id", "product_class", "release_date", "due_date"}

ALIASES = {
    "Urgent": "urgency_flag",
    "Delivery Date Planned": "due_date",
    "Identifier": "order_id",
    "Order Identifier": "order_id",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns=ALIASES).copy()
    out.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in out.columns
    ]
    return out


def _read_excel(path: Path, required: bool) -> pd.DataFrame:
    try:
        return normalize_columns(pd.read_excel(path, engine="openpyxl"))
    except ValueError:
        if required:
            raise ValueError(f"Workbook is not valid")
        return pd.DataFrame()


def _require(df: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(df.columns)
    if missing:
        raise KeyError(f"{name} is missing required columns: {sorted(missing)}")


def load_and_validate_pipeline_inputs(
    actual_log_path: str | Path, planned_log_path: str | Path
) -> dict[str, Any]:
    actual_path = Path(actual_log_path)
    plan_path = Path(planned_log_path)

    if not actual_path.exists():
        raise FileNotFoundError(actual_path)
    if not plan_path.exists():
        raise FileNotFoundError(plan_path)

    execution = _read_excel(actual_path, True)
    orders = _read_excel(plan_path, True)
    # transport = _read_excel(path, "transport", False)

    _require(execution, EXECUTION_REQUIRED, "execution")
    _require(orders, ORDER_REQUIRED, "order")

    for frame in (execution, orders):
        for col in frame.columns:
            if (
                col.endswith("_time")
                or col.endswith("_date")
                or col in {"arrived", "departure"}
            ):
                frame[col] = pd.to_datetime(frame[col], errors="coerce")

    return {
        "execution_df": execution,
        "order_df": orders,
        "source_path": [str(actual_path), str(plan_path)],
    }  # "transport_df": transport,}
