import pandas as pd
from datetime import timedelta
from typing import Tuple, List


class KPIFactory:
    """Class for calculating KPIs for an IoT factory.
    The data structure is based on an Object-Centric Event Log (OCEL).
    """

    @staticmethod
    def validate_columns(df: pd.DataFrame, required_cols: List[str]) -> None:
        """Ensure that the DataFrame contains the required columns."""
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in DataFrame: {missing}")

    @staticmethod
    def calc_overall_time_window(df: pd.DataFrame) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """Calculate the overall time window of the data."""
        KPIFactory.validate_columns(df, ["start_time", "end_time"])
        t_start: pd.Timestamp = df["start_time"].min()
        t_end: pd.Timestamp = df["end_time"].max()
        return t_start, t_end

    @staticmethod
    def calc_throughput(df: pd.DataFrame, time_unit: str = "H") -> float:
        """
        Calculate throughput (parts per time unit).
        Only counts unique (order_id, part_id) pairs with part_id >= 0.
        time_unit : "H" for hours, "T" for minutes, otherwise seconds.
        """
        KPIFactory.validate_columns(
            df, ["order_id", "part_id", "start_time", "end_time"]
        )
        # Count only good parts (part_id >= 0)
        good_parts_df = df[df["part_id"] >= 0]
        unique_parts = good_parts_df.drop_duplicates(subset=["order_id", "part_id"])
        count_parts: int = len(unique_parts)

        t_start, t_end = KPIFactory.calc_overall_time_window(df)
        total_seconds: float = (t_end - t_start).total_seconds()

        if time_unit == "H":
            time_duration = total_seconds / 3600.0
        elif time_unit == "T":
            time_duration = total_seconds / 60.0
        else:
            time_duration = total_seconds

        throughput: float = count_parts / time_duration if time_duration > 0 else 0.0
        return throughput

    @staticmethod
    def calc_lead_time(df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the lead time per part as difference between earliest start and latest end.
        Returns a DataFrame with columns: order_id, part_id, lead_time.
        """
        KPIFactory.validate_columns(
            df, ["order_id", "part_id", "start_time", "end_time"]
        )
        good_parts_df = df[df["part_id"] >= 0].copy()
        lead_times: pd.DataFrame = (
            good_parts_df.groupby(["order_id", "part_id"])
            .agg(start_min=("start_time", "min"), end_max=("end_time", "max"))
            .reset_index()
        )
        lead_times["lead_time"] = lead_times["end_max"] - lead_times["start_min"]
        return lead_times[["order_id", "part_id", "lead_time"]]

    @staticmethod
    def calc_cycle_time(df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate cycle time per part as the sum of active production times (process_type == 0).
        Returns a DataFrame with columns: order_id, part_id, cycle_time.
        """
        KPIFactory.validate_columns(
            df, ["order_id", "part_id", "process_type", "duration"]
        )
        prod_df = df[df["process_type"] == 0].copy()
        cycle_times: pd.DataFrame = (
            prod_df.groupby(["order_id", "part_id"])
            .agg(cycle_time=("duration", "sum"))
            .reset_index()
        )
        return cycle_times

    @staticmethod
    def calc_setup_time(df: pd.DataFrame) -> timedelta:
        """
        Calculate the total setup time as the sum of durations of all processes with process_type == 1.
        """
        KPIFactory.validate_columns(df, ["process_type", "duration"])
        setup_series = df[df["process_type"] == 1]["duration"]
        if setup_series.empty:
            return timedelta(0)
        if not isinstance(setup_series.iloc[0], timedelta):
            total_setup = timedelta(seconds=setup_series.sum())
        else:
            total_setup = setup_series.sum()
        return total_setup


def add_kpi_features(final_data: pd.DataFrame) -> pd.DataFrame:
    """
    Enriches final_data with KPI features computed per order.
    For KPIs that do not naturally roll over the process, the overall KPI for the order
    is inserted into every row corresponding to that order.

    New features added:
      - throughput: parts per hour in the order.
      - setup_time_sec: total setup time (in seconds) for the order.
      - lead_time_sec: lead time per (order_id, part_id) as seconds.
      - cycle_time_sec: cycle time per (order_id, part_id) as seconds.

    Assumes final_data has columns including:
      - order_id, part_id, start_time, end_time, process_type, duration

    Returns:
        DataFrame enriched with new KPI columns.
    """
    df = final_data.copy()

    # --- LEAD TIME ---
    # Calculate lead time per (order_id, part_id) from earliest start to latest end.
    lead_df = KPIFactory.calc_lead_time(df)
    # Convert lead_time to seconds safely
    lead_df["lead_time_sec"] = lead_df["lead_time"].apply(
        lambda x: x.total_seconds() if hasattr(x, "total_seconds") else x
    )
    lead_df = lead_df[["order_id", "part_id", "lead_time_sec"]]

    # --- CYCLE TIME ---
    cycle_df = KPIFactory.calc_cycle_time(df)
    # If cycle_time is a timedelta, convert to seconds.
    if pd.api.types.is_timedelta64_dtype(cycle_df["cycle_time"]):
        cycle_df["cycle_time_sec"] = cycle_df["cycle_time"].dt.total_seconds()
    else:
        cycle_df["cycle_time_sec"] = cycle_df["cycle_time"]
    cycle_df = cycle_df[["order_id", "part_id", "cycle_time_sec"]]

    # Merge lead time and cycle time back into the data on order_id and part_id.
    df = df.merge(lead_df, on=["order_id", "part_id"], how="left")
    df = df.merge(cycle_df, on=["order_id", "part_id"], how="left")

    # --- OVERALL ORDER KPIs: throughput and setup time ---
    # For each order, calculate throughput and setup_time, then broadcast these values to all rows.
    def compute_order_kpis(group: pd.DataFrame) -> pd.DataFrame:
        # Throughput: parts per hour in this order.
        throughput = KPIFactory.calc_throughput(group, time_unit="H")
        # Setup time: sum of durations for processes with process_type == 1.
        setup_td = KPIFactory.calc_setup_time(group)
        setup_sec = (
            setup_td.total_seconds() if hasattr(setup_td, "total_seconds") else setup_td
        )
        group = group.copy()
        group["throughput"] = throughput
        group["setup_time_sec"] = setup_sec
        return group

    df = df.groupby("order_id", group_keys=False).apply(compute_order_kpis)

    return df
