from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional, Dict, Any

# Locate repository root relative to this file's position in ofact/twin/model_learning/learning/control_rule/
REPO_ROOT = Path(__file__).resolve().parents[5]


@dataclass(frozen=True)
class Settings:
    mode: str = "auto"
    seed: int = 42
    teacher_forcing: bool = True
    batch_size: int = 5
    epochs: int = 100
    global_epochs: int = 20
    learning_rate: float = 0.005
    early_stopping_patience: int = 5
    global_early_stopping_patience: int = 3
    dropout_rate: float = 0.20
    num_repeats: int = 20
    global_num_repeats: int = 5
    train_test_split_ratio: float = 0.80
    # min_jobs_per_decision: int = 3
    min_switch_decisions: int = 20
    # min_switch_examples_per_class: int = 3
    switch_max_depth_candidates: tuple = (
        2,
        3,
        4,
        5,
        6,
        8,
        None,
    )
    switch_min_samples_leaf_candidates: tuple = (
        1,
        2,
        3,
        5,
        0.05,
        0.10,
    )
    # switch_ccp_alpha_candidates: tuple = (0.0,0.0001,0.001,0.01,)
    # switch_class_weight_candidates: tuple = (None,"balanced",)
    switch_temporal_cv_splits: int = 3
    switch_min_cv_balanced_accuracy: float = 0.60
    switch_default_threshold: float = 0.50
    switch_threshold_candidates: tuple = (
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
    )
    switch_random_benchmark_repetitions: int = 200
    routing_model_selection_ratio: float = 0.80
    routing_gbm_learning_rate: float = 0.05
    routing_gbm_n_estimators: int = 500
    routing_gbm_num_leaves: int = 15
    routing_gbm_max_depth: int = -1
    routing_gbm_min_child_samples: int = 20
    routing_gbm_subsample: float = 0.90
    routing_gbm_colsample_bytree: float = 0.90
    routing_gbm_reg_alpha: float = 0.0
    routing_gbm_reg_lambda: float = 1.0
    routing_gbm_early_stopping_rounds: int = 40
    routing_gbm_n_jobs: int = -1
    min_routing_rankable_decisions: int = 10
    min_dispatch_decisions: int = 10
    min_transformer_decisions: int = 1000
    min_transformer_validation_decisions: int = 200
    dispatch_model_selection_ratio: float = 0.80
    dispatch_gbm_learning_rate: float = 0.05
    dispatch_gbm_n_estimators: int = 500
    dispatch_gbm_num_leaves: int = 15
    dispatch_gbm_max_depth: int = -1
    dispatch_gbm_min_child_samples: int = 20
    dispatch_gbm_subsample: float = 0.90
    dispatch_gbm_colsample_bytree: float = 0.90
    dispatch_gbm_reg_alpha: float = 0.0
    dispatch_gbm_reg_lambda: float = 1.0
    dispatch_gbm_early_stopping_rounds: int = 40
    dispatch_gbm_n_jobs: int = -1
    embedding_dim: int = 32
    attention_heads: int = 1
    scaling_law_tokens_per_parameter: float = 20.0
    physics_loss_weight: float = 0.025
    minimum_physics_transitions: int = 10
    use_oracle_in_physics: bool = False
    num_bootstrap_samples: int = 100
    sindy_tolerance: float = 0.02
    model_root: Path = Path("models")
    run_root: Path = Path("runs")
    switch_model_path: Path = Path("models/switch/switch_model_bundle.pkl")
    routing_model_path: Path = Path("models/routing/routing_model_bundle.pt")
    station_dispatch_model_path: Path = Path(
        "models/dispatch/station_dispatch_bundle.pt"
    )
    global_dispatch_model_path: Path = Path("models/dispatch/global_dispatch_bundle.pt")
    product_class_exempted: tuple[str, ...] = ("Stocking",)
    dashboard_feature_driver_cnt: int = 5
    base_features: tuple[str, ...] = (
        "waiting_time",
        "time_due",
        "estimated_processing_time_s",
        "urgency_flag",
        "priority",
        "past_due",
    )
    additional_enrichment_features: tuple[str, ...] = (
        "arrival_rank",
        "waiting_time_rank",
        "estimated_processing_time_s_rank",
        "urgency_flag_rank",
        "time_due_rank",
        "priority_rank",
    )
    # Decision-time pool-relative features used only for global dispatch.
    # The PINN challenger receives the same corrected global representation.
    global_dispatch_features: tuple[str, ...] = (
        "waiting_time",
        "time_due",
        "estimated_processing_time_s",
        "urgency_flag",
        "priority",
        "past_due",
        "is_min_wait_candidate",
        "is_max_wait_candidate",
        "wait_rank_ascending",
        "wait_rank_descending",
        "relative_wait_rank",
        "wait_norm_by_max",
        "wait_gap_from_min",
        "wait_gap_from_max",
        "arrival_rank",
        "time_due_rank",
        "priority_rank",
        "candidate_station_queue_depth",
        "candidate_station_mean_wait",
        "candidate_station_max_wait",
        "candidate_station_depth_rank",
        "candidate_station_wait_rank",
        "previous_pick_wait_s",
        "previous_pick_priority",
        "previous_pick_urgency",
        "hour_of_day",
    )

    switch_features: tuple[str, ...] = (
        "dwell_time_sec",
        "consecutive_picks_here",
        "hour_of_day",
        "queue_depth",
        "queue_max_wait",
        "queue_mean_wait",
        "best_other_queue_depth",
        "best_other_queue_max_wait",
        "best_other_queue_mean_wait",
        "queue_depth_advantage",
        "queue_max_wait_advantage",
        "queue_mean_wait_advantage",
    )
    routing_features: tuple[str, ...] = (
        "queue_depth",
        "queue_mean_wait",
        "queue_max_wait",
        "queue_depth_vs_max",
        "queue_depth_vs_mean",
        "queue_wait_vs_max",
        "queue_wait_vs_mean",
        "candidate_vs_current_depth",
        "candidate_vs_current_wait",
        "candidate_vs_current_mean_wait",
        "queue_depth_rank",
        "queue_wait_rank",
        "travel_time_sec",
        "travel_rank",
        "travel_vs_best",
        "dwell_time_sec",
        "is_current_station",
    )


SETTINGS = Settings()
GLOBAL_STATION_LABEL = "GLOBAL"
DISPATCH_TOP_KS = (1, 2, 3, 5)
