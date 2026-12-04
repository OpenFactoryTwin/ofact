from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_transport_matrix(transport_df: pd.DataFrame) -> pd.DataFrame:
    """Return one mean travel-time row per station pair."""
    if transport_df is None or transport_df.empty:
        return pd.DataFrame(columns=["from_station", "to_station", "mean_travel_sec"])

    frame = transport_df.copy()
    aliases = {
        "origin_resource": "from_station",
        "destination_resource": "to_station",
        "travel_time_sec": "mean_travel_sec",
    }
    frame = frame.rename(
        columns={
            source: target
            for source, target in aliases.items()
            if source in frame.columns
        }
    )

    required = {"from_station", "to_station", "mean_travel_sec"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(
            f"Transport matrix is missing required columns: {sorted(missing)}"
        )

    frame["from_station"] = frame["from_station"].astype(str)
    frame["to_station"] = frame["to_station"].astype(str)
    frame["mean_travel_sec"] = pd.to_numeric(frame["mean_travel_sec"], errors="coerce")
    frame = frame.dropna(subset=["mean_travel_sec"])
    frame = frame[frame["mean_travel_sec"] >= 0].copy()

    return frame.groupby(["from_station", "to_station"], as_index=False).agg(
        mean_travel_sec=("mean_travel_sec", "mean")
    )


def build_transport_matrix_from_execution(
    total_log: pd.DataFrame,
    process_stations: list[str] | tuple[str, ...] | set[str],
) -> pd.DataFrame:
    """Derive mean station-pair travel time from explicit movement events."""
    required = {"origin_resource", "destination_resource", "start_time", "end_time"}
    missing = required - set(total_log.columns)
    if missing:
        raise KeyError(
            "Execution log cannot derive transport matrix. Missing columns: "
            f"{sorted(missing)}"
        )

    stations = {str(station) for station in process_stations}
    movement = total_log[
        (
            total_log["origin_resource"].astype(str)
            != total_log["destination_resource"].astype(str)
        )
        & total_log["origin_resource"].astype(str).isin(stations)
        & total_log["destination_resource"].astype(str).isin(stations)
    ].copy()

    if movement.empty:
        return pd.DataFrame(columns=["from_station", "to_station", "mean_travel_sec"])

    movement["start_time"] = pd.to_datetime(movement["start_time"], errors="coerce")
    movement["end_time"] = pd.to_datetime(movement["end_time"], errors="coerce")
    movement["travel_time_sec"] = (
        movement["end_time"] - movement["start_time"]
    ).dt.total_seconds()
    movement = movement[
        movement["travel_time_sec"].notna() & (movement["travel_time_sec"] >= 0)
    ]

    return (
        movement.groupby(["origin_resource", "destination_resource"], as_index=False)
        .agg(
            n_moves=("travel_time_sec", "size"),
            mean_travel_sec=("travel_time_sec", "mean"),
        )
        .rename(
            columns={
                "origin_resource": "from_station",
                "destination_resource": "to_station",
            }
        )
    )


def _build_order_flow_queue_first(
    total_log: pd.DataFrame,
    process_mask: pd.Series,
    transport_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build order-flow arrivals for a "queue_first" shop floor (items are
    transported to a station automatically -- conveyor/AGV/OHT -- as soon as
    they're ready, independent of any worker decision, and physically wait
    in a real local queue there). Hierarchy:

    1. observed transport completion;
    2. previous processing departure plus estimated station-pair travel time;
    3. previous processing departure when no estimate exists;
    4. release date for the first operation.
    """
    required = {
        "task_token",
        "origin_resource",
        "destination_resource",
        "start_time",
        "end_time",
        "release_date",
    }
    missing = required - set(total_log.columns)
    if missing:
        raise KeyError(
            "Total log is missing columns required for travel-aware arrivals: "
            f"{sorted(missing)}"
        )

    log = total_log.copy()
    for column in ["start_time", "end_time", "release_date"]:
        log[column] = pd.to_datetime(log[column], errors="coerce")

    # One processing operation per task-token/station visit.
    processing = log.loc[process_mask].copy()
    processing["processing_station"] = processing["main_resource"].astype(str)
    processing = processing.sort_values(
        ["task_token", "start_time", "end_time"], kind="stable"
    )

    visit_group = ["task_token", "processing_station"]
    operation = (
        processing.groupby(visit_group, as_index=False, dropna=False)
        .agg(
            order_id=("order_id", "first"),
            departure=("start_time", "min"),
            processing_end=("end_time", "max"),
            release_date=("release_date", "first"),
            process_name=("process_name", "first")
            if "process_name" in processing.columns
            else ("task_token", "first"),
        )
        .sort_values(["order_id", "departure"], kind="stable")
        .reset_index(drop=True)
    )

    # Chain each operation to the one immediately before it IN THE SAME
    # ORDER's sequence (by when it actually happened) -- NOT by task_token.
    # task_token is unique per operation instance (order_id + operation
    # sequence), specifically so transport and processing legs of different
    # hops can't collide (see sim_engine); grouping the *previous-operation*
    # lookup by that same unique key would put every operation in a
    # single-row group, making shift(1) always NaN and silently falling
    # every operation back to release_date instead of its true predecessor.
    operation["previous_station"] = operation.groupby("order_id", sort=False)[
        "processing_station"
    ].shift(1)
    operation["previous_departure"] = operation.groupby("order_id", sort=False)[
        "processing_end"
    ].shift(1)

    transport_matrix = normalize_transport_matrix(transport_df)
    operation = operation.merge(
        transport_matrix,
        left_on=["previous_station", "processing_station"],
        right_on=["from_station", "to_station"],
        how="left",
        validate="many_to_one",
    )
    operation = operation.rename(
        columns={"mean_travel_sec": "estimated_travel_time_sec"}
    )

    # Any row that isn't a processing row is a transport/delivery event --
    # including zero-distance ones (same origin and destination), which
    # happen whenever an item is placed at a station it's already physically
    # at (e.g. after sitting in an unlimited source buffer waiting for queue
    # space to open up). Those still mark a real, meaningful arrival event
    # and must not be excluded just because no physical movement occurred.
    movement_mask = ~process_mask.reindex(log.index, fill_value=False)
    actual_transport = (
        log.loc[
            movement_mask,
            ["task_token", "end_time"],
        ]
        # task_token already uniquely identifies a single (order, operation)
        # instance, so it alone is the right join key. Joining additionally
        # on previous_station/processing_station would fail for a route's
        # FIRST operation, whose previous_station is necessarily NaN (there
        # is no previous operation) even though a real delivery row exists
        # with a concrete origin.
        .groupby("task_token", as_index=False)
        .agg(actual_transport_arrival=("end_time", "max"))
    )
    operation = operation.merge(
        actual_transport,
        on="task_token",
        how="left",
        validate="many_to_one",
    )

    estimated_arrival = operation["previous_departure"] + pd.to_timedelta(
        operation["estimated_travel_time_sec"].fillna(0.0), unit="s"
    )

    operation["arrived"] = operation["actual_transport_arrival"]
    operation["arrival_source"] = np.where(
        operation["actual_transport_arrival"].notna(),
        "actual_transport_end",
        pd.NA,
    )

    use_estimated = (
        operation["arrived"].isna()
        & operation["previous_departure"].notna()
        & operation["estimated_travel_time_sec"].notna()
    )
    operation.loc[use_estimated, "arrived"] = estimated_arrival[use_estimated]
    operation.loc[use_estimated, "arrival_source"] = (
        "previous_processing_end_plus_estimated_travel"
    )

    use_previous = operation["arrived"].isna() & operation["previous_departure"].notna()
    operation.loc[use_previous, "arrived"] = operation.loc[
        use_previous, "previous_departure"
    ]
    operation.loc[use_previous, "arrival_source"] = (
        "previous_processing_end_no_travel_estimate"
    )

    use_release = operation["arrived"].isna()
    operation.loc[use_release, "arrived"] = operation.loc[use_release, "release_date"]
    operation.loc[use_release, "arrival_source"] = "release_date"

    # An estimated arrival must not occur after processing starts. If it does,
    # the observed timestamps or station-pair estimate are inconsistent.
    inconsistent = operation["arrived"] > operation["departure"]
    operation["arrival_time_clipped"] = inconsistent.astype(int)
    operation.loc[inconsistent, "arrived"] = operation.loc[inconsistent, "departure"]
    operation.loc[inconsistent, "arrival_source"] = (
        operation.loc[inconsistent, "arrival_source"].astype(str)
        + "_clipped_to_processing_start"
    )

    operation["waiting_time"] = (
        operation["departure"] - operation["arrived"]
    ).dt.total_seconds()
    operation["destination_resource"] = operation["processing_station"]

    return (
        operation[
            [
                "order_id",
                "task_token",
                "destination_resource",
                "previous_station",
                "previous_departure",
                "estimated_travel_time_sec",
                "actual_transport_arrival",
                "arrived",
                "arrival_source",
                "arrival_time_clipped",
                "departure",
                "waiting_time",
                "process_name",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )


def _build_order_flow_decision_first(
    total_log: pd.DataFrame, process_mask: pd.Series
) -> pd.DataFrame:
    """
    Build order-flow arrivals for a "decision_first" shop floor (a worker/
    agent evaluates candidates globally and picks one BEFORE any transport
    happens -- transport only starts to fetch/serve the item already chosen).

    Here transport timing cannot be used as an arrival signal at all: a
    candidate that hasn't yet won a decision has no transport or processing
    row yet (those only appear once IT is eventually dispatched), so its own
    transport can never be observed at the time it would need to be. The
    only signal that is always available, for any candidate, at any point in
    time, is when it became ready for this operation: the order's
    release_date for its first operation, or the END TIME of that same
    order's PREVIOUS operation otherwise.
    """
    required = {
        "task_token",
        "order_id",
        "main_resource",
        "start_time",
        "end_time",
        "release_date",
    }
    missing = required - set(total_log.columns)
    if missing:
        raise KeyError(
            f"Total log is missing columns required for decision-first arrivals: {sorted(missing)}"
        )

    proc = total_log.loc[process_mask].copy()
    if proc.empty:
        return pd.DataFrame(
            columns=[
                "order_id",
                "task_token",
                "destination_resource",
                "previous_station",
                "previous_departure",
                "estimated_travel_time_sec",
                "actual_transport_arrival",
                "arrived",
                "arrival_source",
                "arrival_time_clipped",
                "departure",
                "waiting_time",
                "process_name",
            ]
        )

    for column in ["start_time", "end_time", "release_date"]:
        proc[column] = pd.to_datetime(proc[column], errors="coerce")

    sort_cols = (
        ["order_id"]
        + (["operation_sequence"] if "operation_sequence" in proc.columns else [])
        + ["start_time"]
    )
    proc = proc.sort_values(sort_cols, kind="stable")
    proc["previous_departure"] = proc.groupby("order_id")["end_time"].shift(1)
    first_release = proc.groupby("order_id")["release_date"].transform("first")

    proc["arrived"] = proc["previous_departure"].fillna(first_release)
    proc["arrival_source"] = np.where(
        proc["previous_departure"].notna(), "previous_processing_end", "release_date"
    )
    # departure = when this operation instance actually left the queue and
    # began being served (processing START time) -- the queueing-theory
    # meaning of "departure from the queue", NOT when it finished. This must
    # match _build_order_flow_queue_first's definition exactly, since both
    # feed the same dispatch_active filter downstream.
    proc["departure"] = proc["start_time"]
    proc["destination_resource"] = proc["main_resource"].astype(str)
    proc["previous_station"] = proc.groupby("order_id")["main_resource"].shift(1)
    proc["estimated_travel_time_sec"] = pd.NA
    proc["actual_transport_arrival"] = pd.NA
    proc["arrival_time_clipped"] = 0
    proc["waiting_time"] = (
        (proc["departure"] - proc["arrived"]).dt.total_seconds().clip(lower=0.0)
    )
    if "process_name" not in proc.columns:
        proc["process_name"] = proc["task_token"]

    return (
        proc[
            [
                "order_id",
                "task_token",
                "destination_resource",
                "previous_station",
                "previous_departure",
                "estimated_travel_time_sec",
                "actual_transport_arrival",
                "arrived",
                "arrival_source",
                "arrival_time_clipped",
                "departure",
                "waiting_time",
                "process_name",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )


def detect_dispatch_paradigm(
    total_log: pd.DataFrame, process_mask: pd.Series
) -> tuple[str, dict]:
    """
    Determine, from the log alone, whether this shop floor is:
      - "decision_first": a worker picks a candidate, THEN travels to it.
        Signature: transport (when present) ends essentially exactly when
        the processing it precedes starts (zero gap), because the transport
        IS the act of fulfilling an already-made decision. Every transport
        row is attributed to the specific worker who made that decision.
      - "queue_first": items are transported to a station automatically,
        independent of any worker decision, and wait in a real local queue.
        Signature: a genuine, often large and variable gap between a
        transport's end and the processing that eventually follows it (the
        queueing wait), and/or transport rows with no specific worker
        attributed (an automatic mover, not a dispatch decision).

    Two independent signals are combined so the detector still works if a
    real system's log only carries one of them (e.g. no resource attribution
    on automatic movements, or timestamps too coarse to show a clean gap):
      1. timing gap between each transport leg's end and the very next
         processing leg for the same task_token (primary signal -- always
         computable if start/end timestamps exist);
      2. fraction of transport rows with no worker/resource attributed
         (secondary, corroborating signal -- only used if that column
         exists and at least some transport rows are present).

    Returns (paradigm, evidence) where evidence is a dict of the raw
    statistics used, for transparency/audit rather than a black-box label.
    """
    proc = total_log.loc[process_mask, ["task_token", "start_time"]].rename(
        columns={"start_time": "proc_start"}
    )
    transport = total_log.loc[~process_mask].copy()

    evidence: dict = {"n_transport_rows": int(len(transport))}

    if transport.empty or proc.empty:
        evidence["reason"] = (
            "insufficient transport or processing rows to detect a paradigm; defaulting to decision_first"
        )
        return "decision_first", evidence

    paired = transport.merge(proc, on="task_token", how="inner")
    if not paired.empty:
        gap_seconds = (
            pd.to_datetime(paired["proc_start"]) - pd.to_datetime(paired["end_time"])
        ).dt.total_seconds()
        near_zero = gap_seconds.abs() < 1.0
        frac_near_zero_gap = float(near_zero.mean())
    else:
        frac_near_zero_gap = None
    evidence["n_transport_processing_pairs"] = int(len(paired))
    evidence["frac_near_zero_gap"] = frac_near_zero_gap
    evidence["median_gap_seconds"] = (
        float(gap_seconds.median()) if not paired.empty else None
    )

    frac_unattributed_transport = None
    for candidate_col in ["resource_1", "worker", "resource1"]:
        if candidate_col in transport.columns:
            frac_unattributed_transport = float(
                (
                    transport[candidate_col].isna()
                    | (transport[candidate_col].astype(str).str.strip() == "")
                ).mean()
            )
            evidence["worker_attribution_column"] = candidate_col
            break
    evidence["frac_unattributed_transport"] = frac_unattributed_transport

    votes_queue_first = 0
    votes_decision_first = 0
    if frac_near_zero_gap is not None:
        if frac_near_zero_gap >= 0.9:
            votes_decision_first += 2
        elif frac_near_zero_gap <= 0.5:
            votes_queue_first += 2
    if frac_unattributed_transport is not None:
        if frac_unattributed_transport >= 0.9:
            votes_queue_first += 1
        elif frac_unattributed_transport <= 0.1:
            votes_decision_first += 1

    paradigm = (
        "queue_first" if votes_queue_first > votes_decision_first else "decision_first"
    )
    evidence["votes_queue_first"] = votes_queue_first
    evidence["votes_decision_first"] = votes_decision_first
    evidence["detected_paradigm"] = paradigm
    return paradigm, evidence


def build_travel_aware_order_flow(
    total_log: pd.DataFrame,
    process_mask: pd.Series,
    transport_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Public entry point: detects which dispatch paradigm produced this log
    (see detect_dispatch_paradigm) and routes to the matching, correct
    arrival-time reconstruction. No paradigm flag needs to be supplied --
    this is exactly what lets the pipeline generalize to real shop-floor
    logs that won't come with that label attached.
    """
    paradigm, evidence = detect_dispatch_paradigm(total_log, process_mask)
    if paradigm == "queue_first":
        flow = _build_order_flow_queue_first(total_log, process_mask, transport_df)
    else:
        flow = _build_order_flow_decision_first(total_log, process_mask)
    flow = flow.copy()
    flow["detected_dispatch_paradigm"] = paradigm
    flow.attrs["dispatch_paradigm_evidence"] = evidence
    return flow
