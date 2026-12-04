from __future__ import annotations

import numpy as np
import pandas as pd

from ofact.twin.model_learning.learning.control_rule.config import SETTINGS


def stls(theta, dx, threshold=0.05, max_iter=20):
    xi = np.linalg.lstsq(theta, dx, rcond=None)[0]
    for _ in range(max_iter):
        active_before = np.abs(xi) >= threshold
        xi[np.abs(xi) < threshold] = 0.0
        for state_index in range(dx.shape[1]):
            active_columns = np.where(np.abs(xi[:, state_index]) > 0)[0]
            if len(active_columns):
                xi[active_columns, state_index] = np.linalg.lstsq(
                    theta[:, active_columns], dx[:, state_index], rcond=None
                )[0]
        if np.array_equal(np.abs(xi) >= threshold, active_before):
            break
    return xi


"""
Takes unscaled training candidate examples and the dispatch training features
Returns the discovered state-change equations, bootstrapped coefficient estimates, 
coefficient confidence intervals, one selected action feature, 
the direction in which PINN should prefer that feature, a positive physics-loss weight
"""


def derive_physics_laws(queue_df, available_features):
    # Getting the dynamical variables to study as a rule, if present in the data
    # Rank features are intentionally excluded because they are relative engineered values
    #  rather than original operational quantities.
    supported = [
        feature
        for feature in [
            "waiting_time",
            "estimated_processing_time_s",
            "time_due",
            "priority",
            "urgency_flag",
        ]
        if feature in queue_df.columns and feature in available_features
    ]

    if not supported:
        return {
            "enabled": False,
            "reason": "no supported physical variables",
            "equations": [],
            "coefficient_rows": [],
            "transition_count": 0,
            "threshold": 0.05,
        }

    # For getting the number of candidate rows per decision, using picked because every row has a picked col
    aggregation = {"Q": ("picked", "size")}

    # For every supported feature, this computes the mean value of that.
    # This will be used to contruct the state aggregation for each decision point
    aggregation.update({feature: (feature, "mean") for feature in supported})

    # The aggregates are unpacked here to construct the state vector for each dispatch decision
    state = (
        queue_df.groupby(["decision_station", "decision_id"], dropna=False)
        .agg(decision_time=("decision_time", "first"), **aggregation)
        .reset_index()
        .sort_values(["decision_station", "decision_time", "decision_id"])
    )
    # shifting to get the next station for a transition, and adding a suffix
    next_state = (
        state.groupby("decision_station", dropna=False)[supported]
        .shift(-1)
        .add_suffix("_next")
    )

    # Full transition table. Removing the final decision, has no next state
    transitions = pd.concat([state, next_state], axis=1).dropna().copy()

    # Terms for the physics equation. 1 is the intercept.
    term_names = ["1"] + supported

    # Define this before every return path that reports it. The earlier
    # upgrade referenced minimum_transitions without assigning it.
    minimum_transitions = max(
        int(getattr(SETTINGS, "minimum_physics_transitions", 10)),
        3 * len(term_names),
    )

    if len(transitions) < minimum_transitions:
        return {
            "enabled": False,
            "reason": (
                f"only {len(transitions)} transitions; "
                f"at least {minimum_transitions} required"
            ),
            "equations": [],
            "coefficient_rows": [],
            "transition_count": int(len(transitions)),
            "minimum_transitions": minimum_transitions,
            "threshold": 0.05,
        }

    # State names are identified with 'd' to depict a derivative
    state_names = [f"d{feature}" for feature in supported]

    # a stack of functions for the state variables
    theta = np.column_stack(
        [np.ones(len(transitions))]
        + [transitions[feature].to_numpy(float) for feature in supported]
    )

    # The derivative as a difference between the next and current state
    dx = np.column_stack(
        [
            transitions[f"{feature}_next"].to_numpy(float)
            - transitions[feature].to_numpy(float)
            for feature in supported
        ]
    )

    # Repacing NaN with 0
    theta = np.nan_to_num(theta)
    dx = np.nan_to_num(dx)

    # Standardize before sparse regression. theta/dx mix features on wildly
    # different natural scales (e.g. a 0/1 flag next to a duration in seconds
    # next to a price) -- a FIXED absolute threshold on raw coefficients is
    # not comparable across them: a large-scale feature gets a numerically
    # tiny coefficient for the same real importance, and vice versa, so the
    # threshold ends up pruning by scale rather than by relevance. Standardize
    # each theta column (except the intercept) and each dx column to unit
    # std before running STLS, so `threshold` is applied in comparable units;
    # convert the resulting coefficients back to raw units afterward so
    # everything downstream (equations, action_feature, loss weighting) is
    # unaffected in scale, only in which terms get selected as relevant.
    theta_std = np.ones(theta.shape[1])
    theta_std[1:] = np.maximum(theta[:, 1:].std(axis=0), 1e-8)
    dx_std = np.maximum(dx.std(axis=0), 1e-8)
    theta_scaled = theta / theta_std[None, :]
    dx_scaled = dx / dx_std[None, :]

    # Sparse regression
    threshold = 0.05
    xi_scaled = stls(theta_scaled, dx_scaled, threshold=threshold)
    # Undo standardization: a coefficient in scaled units maps back to raw
    # units via (dx_std / theta_std) for its row/column pair.
    xi = xi_scaled * (dx_std[None, :] / theta_std[:, None])

    bootstrap_count = max(20, int(getattr(SETTINGS, "num_bootstrap_samples", 100)))
    rng = np.random.default_rng(SETTINGS.seed)
    bootstrap_values = []

    for _ in range(bootstrap_count):
        indices = rng.choice(len(theta), size=len(theta), replace=True)
        boot_scaled = stls(
            theta_scaled[indices], dx_scaled[indices], threshold=threshold
        )
        bootstrap_values.append(boot_scaled * (dx_std[None, :] / theta_std[:, None]))

    bootstrap_values = np.asarray(bootstrap_values)

    coefficient_rows = []
    for term_index, term in enumerate(term_names):
        for state_index, state_name in enumerate(state_names):
            samples = bootstrap_values[:, term_index, state_index]
            mean_coefficient = float(samples.mean())
            lower, upper = np.percentile(samples, [2.5, 97.5])
            stable = bool(lower * upper > 0 and abs(mean_coefficient) > 1e-8)

            coefficient_rows.append(
                {
                    "state": state_name,
                    "term": term,
                    "mean_coefficient": mean_coefficient,
                    "coefficient_sign": (
                        "positive"
                        if mean_coefficient > 0
                        else "negative"
                        if mean_coefficient < 0
                        else "zero"
                    ),
                    "absolute_magnitude": abs(mean_coefficient),
                    "ci_lower": float(lower),
                    "ci_upper": float(upper),
                    "stable": stable,
                    "sensitivity_importance": abs(float(xi[term_index, state_index])),
                    "selected_as_action": False,
                    "raw_action_coefficient": np.nan,
                    "positive_loss_weight": np.nan,
                }
            )

    non_intercept = [row for row in coefficient_rows if row["term"] != "1"]
    stable_candidates = [
        row
        for row in non_intercept
        if row["stable"] and row["absolute_magnitude"] > 1e-8
    ]
    if not stable_candidates:
        return {
            "enabled": False,
            "reason": "no stable nonzero physical coefficient",
            "equations": [],
            "coefficient_rows": coefficient_rows,
            "transition_count": int(len(transitions)),
            "minimum_transitions": minimum_transitions,
            "threshold": threshold,
            "bootstrap_samples": bootstrap_count,
        }
    selected = max(stable_candidates, key=lambda row: row["absolute_magnitude"])
    selected_term = selected["term"]
    selected_coefficient = float(selected["mean_coefficient"])
    positive_weight = abs(selected_coefficient)

    for row in coefficient_rows:
        if row["state"] == selected["state"] and row["term"] == selected_term:
            row["selected_as_action"] = True
            row["raw_action_coefficient"] = selected_coefficient
            row["positive_loss_weight"] = positive_weight

    equations = []
    for state_index, state_name in enumerate(state_names):
        terms = [
            f"({xi[term_index, state_index]:+.6f})*{term_names[term_index]}"
            for term_index in range(len(term_names))
            if abs(xi[term_index, state_index]) > 1e-8
        ]
        equations.append(
            {
                "state": state_name,
                "equation": " + ".join(terms) if terms else "0",
            }
        )

    return {
        "enabled": True,
        "reason": None,
        "action_feature": selected_term,
        "direction": -1.0 if selected_coefficient < 0 else 1.0,
        "coefficient": selected_coefficient,
        "positive_loss_weight": positive_weight,
        "equations": equations,
        "coefficient_rows": coefficient_rows,
        "transition_count": int(len(transitions)),
        "minimum_transitions": minimum_transitions,
        "threshold": threshold,
        "bootstrap_samples": bootstrap_count,
    }
