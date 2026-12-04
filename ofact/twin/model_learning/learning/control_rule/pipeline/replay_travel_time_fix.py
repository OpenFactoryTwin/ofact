"""
Corrected build_travel_aware_order_flow.

The original approach (missing from this upload, but inferable from its
symptoms) apparently derives each candidate's 'arrived' timestamp from that
candidate's OWN transport/processing execution row. That is structurally
broken: a candidate that is still sitting in queue, not yet dispatched, has
NO execution row at all yet -- its own transport/processing only appears in
the log at the moment it eventually wins some future decision. So for every
non-winning candidate at any given decision (the majority of rows), the
'arrived' timestamp being reconstructed doesn't exist yet -- whatever value
falls out of that lookup is not the true queue-arrival time.

The correct, always-available signal for "when did this operation instance
become ready to be dispatched" is:
  - the order's release_date, for that order's FIRST operation
  - the END TIME of that SAME order's PREVIOUS operation, otherwise
Both of these are always present in the log by the time any operation is a
dispatch candidate (an operation can't be waiting for a worker until its
prior step has actually finished, and that prior step's row already exists).
"""

import pandas as pd


def build_travel_aware_order_flow_fixed(
    total_log: pd.DataFrame, process_mask: pd.Series, transport_df: pd.DataFrame
) -> pd.DataFrame:
    proc = total_log.loc[process_mask].copy()
    if proc.empty:
        return pd.DataFrame(
            columns=[
                "order_id",
                "task_token",
                "operation_sequence",
                "arrived",
                "departure",
                "destination_resource",
                "waiting_time",
            ]
        )

    proc["order_id"] = proc["order_id"].astype(str)
    proc = proc.sort_values(
        ["order_id", "operation_sequence", "start_time"], kind="stable"
    )
    proc["prev_end"] = proc.groupby("order_id")["end_time"].shift(1)

    release_col = (
        "release_date"
        if "release_date" in proc.columns
        else ("order_date" if "order_date" in proc.columns else None)
    )
    if release_col is not None:
        first_release = proc.groupby("order_id")[release_col].transform("first")
        proc["arrived"] = proc["prev_end"].fillna(first_release)
    else:
        proc["arrived"] = proc["prev_end"]

    proc["departure"] = proc["end_time"]
    proc["destination_resource"] = proc["main_resource"]
    proc["waiting_time"] = (
        (proc["departure"] - proc["arrived"]).dt.total_seconds().clip(lower=0.0)
    )

    keep = [
        "order_id",
        "task_token",
        "operation_sequence",
        "arrived",
        "departure",
        "destination_resource",
        "waiting_time",
    ]
    keep = [c for c in keep if c in proc.columns]
    return proc[keep].dropna(subset=["arrived", "departure"]).reset_index(drop=True)
