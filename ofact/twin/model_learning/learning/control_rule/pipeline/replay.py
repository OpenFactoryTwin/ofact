from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from ofact.twin.model_learning.learning.control_rule.config import SETTINGS
from ofact.twin.model_learning.learning.control_rule.pipeline.replay_travel_time import (
    build_transport_matrix_from_execution,
    build_travel_aware_order_flow,
    normalize_transport_matrix,
)

RESOURCE_CANDIDATES = ("resource_1", "resource_0")
# Minimum fraction of CONSECUTIVE decisions by the same candidate resource
# that must belong to a DIFFERENT order for that resource to be considered a
# genuine shared dispatcher (a mobile worker/agent that gets re-assigned to
# whichever order needs it next). A resource permanently bound to one order
# for an extended run (e.g. a transport vehicle/pallet/AGV carrying that
# specific order's item through its ENTIRE multi-station journey) will show
# a switch rate near 0 instead -- it isn't making dispatch decisions, it's
# just accompanying one order. Empirically: a genuine mobile worker switches
# order on ~90%+ of consecutive decisions; a per-order-dedicated carrier
# switches on ~4% or less. 0.5 sits well clear of both.
MIN_DISPATCHER_SWITCH_RATE = 0.5
# A candidate resource also needs enough decisions to trust the switch-rate
# estimate, and (as before) must appear at >=2 distinct stations -- a
# resource fixed to one station can't be a mobile "which station next" agent
# by definition.
MIN_DECISIONS_FOR_DISPATCHER_TEST = 20


def _candidate_resource(row: pd.Series, station: str, column: str):
    if (
        column in row.index
        and pd.notna(row[column])
        and str(row[column]) != str(station)
    ):
        return str(row[column])
    return pd.NA


def _consecutive_switch_rate(order_ids: np.ndarray) -> float:
    """Fraction of consecutive pairs (sorted by time) that belong to a
    DIFFERENT order. High = genuinely re-dispatched between orders. Low =
    stuck accompanying the same order for a long run."""
    if len(order_ids) < 2:
        return 0.0
    changes = (order_ids[1:] != order_ids[:-1]).sum()
    return float(changes) / (len(order_ids) - 1)


def _select_decision_resource_column(
    raw: pd.DataFrame,
    station_col: str,
    order_col: str,
    candidate_cols=RESOURCE_CANDIDATES,
):
    """Pick whichever candidate resource column behaves like a genuine
    shared dispatcher (see MIN_DISPATCHER_SWITCH_RATE), rather than assuming
    a fixed column-priority order. Returns (column_name_or_None, diagnostics).
    column_name is None when no candidate qualifies -- meaning this shop
    floor has no mobile decision-maker at all (a fixed-station topology: each
    station processes its own queue independently, so 'station' itself is
    the only sensible "decision resource" or worker to station relationship is one-to-one
    and switch/routing decisions aren't a meaningful concept for this data)."""
    diagnostics = {}
    best_col, best_rate = None, -1.0

    for col in candidate_cols:
        if col not in raw.columns:
            continue

        # Validate that the candidate resource is not the same as the station
        candidate = raw.apply(
            lambda r: _candidate_resource(r, r[station_col], col), axis=1
        )
        valid = raw.assign(_cand=candidate).dropna(subset=["_cand"])
        support = valid.groupby("_cand")[station_col].nunique()
        multi_station = set(support[support >= 2].index.astype(str))
        valid = valid[valid["_cand"].astype(str).isin(multi_station)]
        if len(valid) < MIN_DECISIONS_FOR_DISPATCHER_TEST:
            diagnostics[col] = {
                "n_decisions": int(len(valid)),
                "switch_rate": None,
                "reason": "too few decisions after station-support filter",
            }
            continue
        rates = (
            valid.sort_values("decision_time")
            .groupby("_cand")[order_col]
            .apply(lambda s: _consecutive_switch_rate(s.to_numpy()))
        )
        weights = valid.groupby("_cand").size()
        weighted_rate = float((rates * weights).sum() / weights.sum())
        diagnostics[col] = {
            "n_decisions": int(len(valid)),
            "switch_rate": weighted_rate,
        }

        if weighted_rate > best_rate:
            best_col, best_rate = col, weighted_rate

    if best_col is not None and best_rate >= MIN_DISPATCHER_SWITCH_RATE:
        return best_col, diagnostics
    return None, diagnostics


def _concat(mapping: dict) -> pd.DataFrame:
    frames = [pd.concat(v, ignore_index=True) for v in mapping.values() if v]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# Creating the raw dataframes
def prepare_event_tables(
    execution_df: pd.DataFrame,
    order_df: pd.DataFrame,
    transport_df: pd.DataFrame,
) -> dict:
    """Prepare the event tables required by event replay."""

    missing_markers = {"", "none", "null", "n/a", "-"}

    def get_missing_mask(series):
        return series.isna() | (
            series.astype(str).str.strip().str.lower().isin(missing_markers)
        )

    missing_start = get_missing_mask(execution_df["start_time"])
    missing_end = get_missing_mask(execution_df["end_time"])
    incomplete_mask = missing_start | missing_end

    if (excluded_count := int(incomplete_mask.sum())) > 0:
        print(
            f"Excluding {excluded_count} execution rows with missing start_time or end_time.\n"
            f"Missing start_time rows: {int(missing_start.sum())}\n"
            f"Missing end_time rows: {int(missing_end.sum())}"
        )

    execution_df = execution_df.loc[~incomplete_mask].copy()

    # 1. Validate non-empty source data & required columns
    for df, name, req in [
        (
            execution_df,
            "execution",
            {
                "order_id",
                "start_time",
                "end_time",
                "main_resource",
                "origin_resource",
                "destination_resource",
            },
        ),
        (order_df, "order", {"order_id", "product_class", "release_date", "due_date"}),
    ]:
        if df is None or df.empty:
            raise ValueError(
                f"prepare_event_tables received an empty {name} dataframe."
            )
        if missing := req - set(df.columns):
            raise KeyError(
                f"{name.capitalize()} dataframe is missing required columns: {sorted(missing)}"
            )

    # 2. Filter exempted product classes
    orders = order_df[~order_df["product_class"].isin(SETTINGS.product_class_exempted)]
    if orders.empty:
        raise RuntimeError("No orders remain after applying product-class exemptions.")

    # 3. Filter order attributes & merge
    order_cols = orders.columns.intersection(
        [
            "order_id",
            "product_class",
            "order_date",
            "release_date",
            "due_date",
            "priority",
            "urgency_flag",
            "price",
            "customer",
            "estimated_processing_time_s",
        ]
    )
    order_attr = orders[order_cols].drop_duplicates(subset=["order_id"], keep="first")

    # Keep only order_attr columns where there is overlap
    overlap_cols = list(
        set(execution_df.columns) & set(order_attr.columns) - {"order_id"}
    )
    # drop overlapping cols from left side
    total = execution_df.merge(
        order_attr.drop(columns=overlap_cols),
        on="order_id",
        how="inner",
        validate="many_to_one",
    )

    if total.empty:
        raise RuntimeError("Execution and order data produced no matching rows.")

    # 4. Normalize Datetimes & Validate
    date_cols = total.columns.intersection(
        ["start_time", "end_time", "release_date", "due_date", "order_date"]
    )
    total[date_cols] = total[date_cols].apply(pd.to_datetime, errors="coerce")

    for col in ["start_time", "end_time"]:
        if total[col].isna().any():
            raise ValueError(
                f"{total[col].isna().sum()} execution rows have invalid {col}."
            )

    # 5. Processing Events Mask & Station Extraction
    process_mask = (
        (total["origin_resource"] == total["destination_resource"])
        & (total["main_resource"] == total["origin_resource"])
        & (total["start_time"] < total["end_time"])
    )

    if not process_mask.any():
        raise RuntimeError("No valid self-processing events were found.")

    process_stations = sorted(
        total.loc[process_mask, "main_resource"].dropna().astype(str).unique().tolist()
    )
    if not process_stations:
        raise RuntimeError("No processing stations were identified.")

    # 6. Task Token Creation
    # Part 0 / Part 1 are populated ONLY for assembly rows (a component's own
    # events, and the parent's final assembly step) -- they're null for every
    # ordinary, non-assembly order, by design (an ordinary order is unique by
    # order_id alone and never revisits a station). So they must NOT be used
    # as the general-purpose leg-uniqueness key: for ordinary multi-operation
    # orders that would collapse every transport leg (and, with the corrected
    # export, every processing leg too) of the same order onto one identical
    # token, since Part 0/1 are simply NaN for all of them.
    #
    # The reliable, always-populated key is (order_id, operation_sequence):
    # sim_engine now tags every row -- transport AND processing -- with the
    # Operation Sequence of the route step it belongs to (a transport leg
    # carries the sequence of the operation it's delivering the worker to).
    # That alone is enough to uniquely pair each transport leg with the exact
    # processing leg it precedes, for any order, assembly or not.
    if "operation_sequence" in total.columns:
        total["task_token"] = (
            total["order_id"].astype(str)
            + "_op"
            + total["operation_sequence"].astype("Int64").astype(str)
        )
    elif {"part_1", "part_0"}.issubset(total.columns):
        # Fallback for older exports without Operation Sequence: at least
        # disambiguate assembly rows correctly; ordinary orders will still
        # collide across hops here, so re-export with the updated sim_engine
        # if you're relying on non-assembly multi-hop precision.
        part1_present = total["part_1"].notna() & (
            total["part_1"].astype(str).str.strip() != ""
        )
        part_suffix = np.where(part1_present, total["part_1"], total["part_0"])
        total["task_token"] = (
            total["order_id"].astype(str) + "_" + part_suffix.astype(str)
        )
    else:
        total["task_token"] = total["order_id"].astype(str)

    # 7. Transport Matrix Matrix setup
    eff_transport = (
        normalize_transport_matrix(transport_df)
        if transport_df is not None and not transport_df.empty
        else build_transport_matrix_from_execution(
            total_log=total, process_stations=process_stations
        )
    )

    # 8. Construct Travel-Aware Order Flow
    order_flow = build_travel_aware_order_flow(
        total_log=total, process_mask=process_mask, transport_df=eff_transport
    )
    if order_flow.empty:
        raise RuntimeError("Travel-aware order-flow construction produced no rows.")

    # 9. Enrich and Validate Order Flow
    enrich_cols = total.columns.intersection(
        [
            "order_id",
            "due_date",
            "priority",
            "urgency_flag",
            "estimated_processing_time_s",
            "price",
            "customer",
            "product_class",
            "order_date",
            "release_date",
        ]
    )
    enrich_df = (
        total[enrich_cols]
        .drop_duplicates(subset=["order_id"], keep="first")
        .assign(order_id=lambda df: df["order_id"].astype(str))
    )

    order_flow = (
        order_flow.assign(order_id=lambda df: df["order_id"].astype(str))
        .drop(columns=enrich_cols.difference(["order_id"]), errors="ignore")
        .merge(enrich_df, on="order_id", how="left", validate="many_to_one")
        .drop_duplicates()
        .sort_values(
            ["task_token", "arrived", "departure", "destination_resource"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    if order_flow["arrived"].isna().any() or order_flow["departure"].isna().any():
        raise ValueError("Order-flow rows contain missing arrival or departure times.")

    if (order_flow["waiting_time"] < 0).any():
        raise ValueError(
            f"{(order_flow['waiting_time'] < 0).sum()} order-flow rows have negative waiting time."
        )

    # 10. Identify Decision Events
    raw = total[process_mask].copy()
    raw["decision_station"] = raw["main_resource"].astype(str)
    # Dispatch occurs when the current processing operation starts.
    raw["decision_time"] = pd.to_datetime(raw["start_time"], errors="coerce")
    # Switch and routing occur when the ***current processing operation ends***.
    raw["routing_time"] = pd.to_datetime(raw["end_time"], errors="coerce")

    # Data-driven: which (if any) secondary resource column actually behaves
    # like a shared dispatcher that gets re-assigned across DIFFERENT orders,
    # versus one that's simply bound to a single order for an extended run
    # (e.g. a transport vehicle/pallet carrying that one order's item through
    # its whole journey -- not a decision-maker). See _select_decision_resource_column.
    resource_col, dispatcher_diagnostics = _select_decision_resource_column(
        raw, "decision_station", "order_id"
    )

    fixed_station_topology = resource_col is None
    if fixed_station_topology:
        print(
            "No candidate resource column showed genuine multi-order dispatcher "
            f"behavior (switch rate >= {MIN_DISPATCHER_SWITCH_RATE:.0%}): {dispatcher_diagnostics}. "
            "Treating this as a fixed-station topology -- each station is its own "
            "decision-maker over its own queue, and there is no mobile worker to "
            "produce switch/routing labels from. decision_resource = the station itself."
        )
        raw["decision_resource_candidate"] = raw["decision_station"]
    else:
        raw["decision_resource_candidate"] = raw.apply(
            lambda r: _candidate_resource(r, r["decision_station"], resource_col),
            axis=1,
        )

    # Check validity
    rt, dt = raw["routing_time"], raw["decision_time"]

    invalid_routing_times = int(rt.isna().sum())
    invalid_decision_intervals = int((rt <= dt).sum())

    if invalid_routing_times:
        raise ValueError(
            f"{invalid_routing_times} decision rows have invalid routing_time values."
        )

    if invalid_decision_intervals:
        raise ValueError(
            f"{invalid_decision_intervals} decision rows have routing_time less than or equal to decision_time."
        )

    if fixed_station_topology:
        # Every processing row is its own decision (the station deciding
        # among its own queue); no cross-station support filter applies since
        # there's no "resource visiting multiple stations" concept here.
        raw["decision_resource"] = raw["decision_resource_candidate"]
    else:
        # Filter resources operating at >= 2 stations
        support = (
            raw.dropna(subset=["decision_resource_candidate"])
            .groupby("decision_resource_candidate")["decision_station"]
            .nunique()
        )
        valid_resources = set(support[support >= 2].index.astype(str))
        raw["decision_resource"] = raw["decision_resource_candidate"].where(
            raw["decision_resource_candidate"].astype(str).isin(valid_resources)
        )

    decisions = (
        raw.dropna(subset=["decision_resource"])
        .sort_values(
            ["decision_time", "decision_station", "decision_resource"], kind="stable"
        )
        .reset_index(drop=True)
        .assign(decision_id=lambda df: np.arange(len(df), dtype=np.int64))
    )

    return {
        "total_log": total,
        "order_flow": order_flow,
        "decision_events": decisions,
        "transport_df": eff_transport,
    }


def run_event_replay(
    execution_df: pd.DataFrame,
    order_df: pd.DataFrame,
    transport_df: pd.DataFrame,
    teacher_forcing: bool = True,
) -> dict:
    """
    1. Identify the worker, decision time, current station, and selected task
    2. Find the workers next historical decision station
    3. Calculate the switch label
    4. Reconstruct all active orders globally
    5. Recalculate waiting time at this decision
    6. Filter the global active orders to obtain the current station queue
    7. Aggregate global active orders by station
    8. Build switch features from the station aggregates
    9. Build routing candidates from the same station aggregates
    10. Build station and global dispatch candidates
    """
    prepared = prepare_event_tables(execution_df, order_df, transport_df)
    order_flow, decisions = prepared["order_flow"], prepared["decision_events"]

    station_data = defaultdict(list)
    global_data = defaultdict(list)
    switch_data = defaultdict(list)
    routing_data = defaultdict(list)

    # Worker chronological sequence used in switch and routing labelling
    worker_sequences = {
        w: g.sort_values("decision_time").reset_index(drop=True)
        for w, g in decisions.groupby("decision_resource")
    }
    last_station, last_time, consecutive = {}, {}, {}
    travel = {}

    # Worker presence frame to be used for routing candidate filtering
    worker_presence = decisions[
        [
            "decision_resource",
            "decision_station",
            "decision_time",
            "routing_time",
        ]
    ].copy()

    worker_presence = worker_presence.rename(
        columns={
            "decision_time": "presence_start",
            "routing_time": "presence_end",
        }
    )

    worker_presence["decision_resource"] = worker_presence["decision_resource"].astype(
        str
    )
    worker_presence["decision_station"] = worker_presence["decision_station"].astype(
        str
    )

    if not transport_df.empty and {
        "from_station",
        "to_station",
        "mean_travel_sec",
    }.issubset(transport_df.columns):
        travel = {
            (str(r.from_station), str(r.to_station)): float(r.mean_travel_sec)
            for r in transport_df.itertuples()
        }

    for row in decisions.itertuples(index=False):
        did, station, worker, token = (
            int(row.decision_id),
            str(row.decision_station),
            str(row.decision_resource),
            row.task_token,
        )
        # Processing start, used for dispatch.
        dispatch_time = pd.Timestamp(row.decision_time)
        # Processing end, used for switch and routing.
        routing_time = pd.Timestamp(row.routing_time)

        # Current worker decision
        seq = worker_sequences[worker]
        # Finding current worker decisions position in the worker’s sequence
        pos = int(seq.index[seq["decision_id"] == did][0])
        # Reading the station of the next worker decision
        nxt = (
            str(seq.loc[pos + 1, "decision_station"]) if pos + 1 < len(seq) else np.nan
        )
        # Using the next station to compute the switch label
        will_switch = int(pd.notna(nxt) and nxt != station)

        # Time variables for the computation of ***dwell time*** can be imporved
        # considering the routing and dispatch times

        dwell = max(
            0.0,
            (
                dispatch_time - last_time.get((worker, station), dispatch_time)
            ).total_seconds(),
        )
        last_time[(worker, station)] = dispatch_time
        consecutive[worker] = (
            consecutive.get(worker, 0) + 1 if last_station.get(worker) == station else 1
        )
        last_station[worker] = station
        # Dispatch snapshot prep at the global level using processing start to trigger event.
        # order_flow's 'departure' means queue-departure: the moment an operation
        # instance actually left the queue and began being served (processing
        # start time), NOT when it finished. Under that definition the candidate
        # actually being decided AT dispatch_time has departure == dispatch_time
        # exactly (that equality is literally what makes it "the decision"), so
        # the boundary must be inclusive ('>=') to keep it in its own active set.
        # This does not let stale, already-departed jobs sneak back in: a job
        # dispatched at some earlier time has a departure timestamp strictly in
        # the past, which fails '>= dispatch_time' regardless of boundary
        # strictness -- there's no equality collision like there would be with
        # an end-time-based definition (where two unrelated events finishing/
        # starting at the same instant is a much more common coincidence).
        dispatch_active = order_flow[
            (order_flow["arrived"] <= dispatch_time)
            & (order_flow["departure"] >= dispatch_time)
        ].copy()

        # Recompute waiting time as observed at this decision.
        dispatch_active["waiting_time"] = (
            dispatch_time
            - pd.to_datetime(
                dispatch_active["arrived"],
                errors="coerce",
            )
        ).dt.total_seconds()
        # Protect against invalid or slightly inconsistent timestamps.
        dispatch_active["waiting_time"] = dispatch_active["waiting_time"].clip(
            lower=0.0
        )

        # Using the Global view to filter out the station perspective
        station_q = dispatch_active[
            dispatch_active["destination_resource"].astype(str) == station
        ].copy()

        # Switch and routing snapshot using processing end datetime to trigger event
        # >  instead of => to indicate that for routing at process end, an order that starts processing exactly at routing_time
        # is no longer waiting and should be excluded
        routing_active = order_flow[
            (order_flow["arrived"] <= routing_time)
            & (order_flow["departure"] > routing_time)
        ].copy()

        # Recompute waiting time as observed at this decision.
        routing_active["waiting_time"] = (
            (
                routing_time
                - pd.to_datetime(
                    routing_active["arrived"],
                    errors="coerce",
                )
            )
            .dt.total_seconds()
            .clip(lower=0.0)
        )

        def enrich_dispatch_candidates(candidate_frame: pd.DataFrame) -> pd.DataFrame:
            enriched = candidate_frame.copy()
            enriched["picked"] = (
                enriched["task_token"].astype(str) == str(token)
            ).astype(int)
            (
                enriched["decision_id"],
                enriched["decision_time"],
                enriched["routing_time"],
                enriched["decision_station"],
                enriched["worker"],
            ) = did, dispatch_time, routing_time, station, worker
            if "due_date" in enriched.columns:
                enriched["time_due"] = (
                    pd.to_datetime(enriched["due_date"]) - dispatch_time
                ).dt.total_seconds()
                enriched["past_due"] = (enriched["time_due"] < 0).astype(int)
            enriched["teacher_forcing"] = teacher_forcing
            return enriched

        if not station_q.empty:
            station_data[worker].append(enrich_dispatch_candidates(station_q))

        if not dispatch_active.empty:
            """
            Global view is as:
            Task   Destination   Waiting time
            A101   Station A     300
            A102   Station A     900
            B201   Station B     1,200
            C301   Station C     600
            C302   Station C     1,000
            """
            global_data[worker].append(
                enrich_dispatch_candidates(dispatch_active.copy())
            )

        if not routing_active.empty:
            # The most observable changes at the station: queue
            """
            Resulting routing state frame will be as:
            Destination  Queue depth  Mean wait  Maximum wait
            Station A     2            600        900
            Station B     1            1,200      1,200
            Station C     2            800        1,000
            """
            routing_states = (
                routing_active.groupby("destination_resource")
                .agg(
                    queue_depth=("task_token", "size"),
                    queue_mean_wait=("waiting_time", "mean"),
                    queue_max_wait=("waiting_time", "max"),
                )
                .reset_index()
            )
        else:
            # station queues when the worker finishes the current process.
            routing_states = pd.DataFrame(
                columns=[
                    "destination_resource",
                    "queue_depth",
                    "queue_mean_wait",
                    "queue_max_wait",
                ]
            )

        # Getting relative context of queue features for good switch comparism
        # State variables for the current station at the decision point
        # Switch features describe the queue when processing ends, which is when the worker decides whether to stay or move
        current = routing_states[
            routing_states["destination_resource"].astype(str) == station
        ]
        cq = int(current["queue_depth"].iloc[0]) if not current.empty else 0
        cm = float(current["queue_mean_wait"].iloc[0]) if not current.empty else 0.0
        cx = float(current["queue_max_wait"].iloc[0]) if not current.empty else 0.0

        # a mask of other workers is actively processing at that station at the decision time.
        other_worker_mask = (
            (worker_presence["presence_start"] <= routing_time)
            & (worker_presence["presence_end"] > routing_time)
            & (worker_presence["decision_resource"] != worker)
        )
        other_worker_presence = worker_presence[other_worker_mask]
        occupied_by_other_workers = set(
            other_worker_presence["decision_station"].dropna().astype(str)
        )

        viable_routing_states = routing_states[
            ~routing_states["destination_resource"]
            .astype(str)
            .isin(occupied_by_other_workers)
        ].copy()

        viable_routing_states = viable_routing_states[
            viable_routing_states["destination_resource"].astype(str) != station
        ].copy()

        # Global station variable context for switch relativity, they are ***snythetic*** for now
        # bq = minimum queue depth among other stations
        # bm = minimum mean waiting time among other stations
        # bx = minimum maximum waiting time among other stations
        others = viable_routing_states[
            viable_routing_states["destination_resource"].astype(str) != station
        ]
        bq = int(others["queue_depth"].min()) if not others.empty else cq
        bm = float(others["queue_mean_wait"].min()) if not others.empty else cm
        bx = float(others["queue_max_wait"].min()) if not others.empty else cx

        # Switch features created from the aggregate
        switch_data[worker].append(
            pd.DataFrame(
                [
                    {
                        "decision_id": did,
                        "decision_time": routing_time,
                        "dispatch_time": dispatch_time,
                        "routing_time": routing_time,
                        "worker": worker,
                        "station_id": station,
                        "next_station_true": nxt,
                        "will_switch": will_switch,
                        "dwell_time_sec": dwell,
                        "queue_depth": cq,
                        "queue_mean_wait": cm,
                        "queue_max_wait": cx,
                        "hour_of_day": routing_time.hour + routing_time.minute / 60,
                        "consecutive_picks_here": consecutive[worker],
                        "best_other_queue_depth": bq,
                        "best_other_queue_mean_wait": bm,
                        "best_other_queue_max_wait": bx,
                        "queue_depth_advantage": cq - bq,
                        "queue_mean_wait_advantage": cm - bm,
                        "queue_max_wait_advantage": cx - bx,
                        "teacher_forcing": teacher_forcing,
                    }
                ]
            )
        )
        # routing context
        """
        1. Station has at least one waiting order
        2. Station is not occupied by another worker
        3. Station is not the current station when routing means switching
        """
        """
        *** future improvement on censored next statio for the last routing decision.
        wrongly labelled as 0 , must be set as Na so it excluded from the traning examples
        """
        if not viable_routing_states.empty:
            # On the global scale, all stations are viable routing candidates
            r = viable_routing_states.rename(
                columns={"destination_resource": "candidate_station"}
            ).copy()
            (
                r["decision_id"],
                r["dispatch_time"],
                r["decision_time"],
                r["worker"],
                r["current_station"],
                r["dwell_time_sec"],
            ) = did, dispatch_time, routing_time, worker, station, dwell
            r["is_current_station"] = (
                r["candidate_station"].astype(str) == station
            ).astype(int)
            # Difference from the largest queue
            r["queue_depth_vs_max"] = r["queue_depth"] - r["queue_depth"].max()
            # Difference from average queue depth
            r["queue_depth_vs_mean"] = r["queue_depth"] - r["queue_depth"].mean()
            r["queue_wait_vs_max"] = r["queue_max_wait"] - r["queue_max_wait"].max()
            r["queue_wait_vs_mean"] = r["queue_max_wait"] - r["queue_max_wait"].mean()
            # Difference from the current station
            r["candidate_vs_current_depth"] = r["queue_depth"] - cq
            r["candidate_vs_current_wait"] = r["queue_max_wait"] - cx
            r["candidate_vs_current_mean_wait"] = r["queue_mean_wait"] - cm
            # Queue rankings
            r["queue_depth_rank"] = r["queue_depth"].rank(
                method="dense", ascending=False
            )
            r["queue_wait_rank"] = r["queue_max_wait"].rank(
                method="dense", ascending=False
            )
            # Transport distance
            r["travel_time_sec"] = r["candidate_station"].map(
                lambda s: travel.get((station, str(s)), 0.0)
            )
            r["travel_rank"] = r["travel_time_sec"].rank(method="dense")
            r["travel_vs_best"] = r["travel_time_sec"] - r["travel_time_sec"].min()
            # Routing label computed from the worker’s chronological decision sequence
            r["next_station_true"] = nxt
            r["picked"] = (r["candidate_station"].astype(str) == str(nxt)).astype(int)
            r["teacher_forcing"] = teacher_forcing
            routing_data[worker].append(r)

    return {
        **prepared,
        "switch_df": _concat(switch_data),
        "routing_df": _concat(routing_data),
        "station_queue_df": _concat(station_data),
        "global_queue_df": _concat(global_data),
    }
