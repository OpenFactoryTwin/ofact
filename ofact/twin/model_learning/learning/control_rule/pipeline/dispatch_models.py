from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lightgbm as lgb
    from lightgbm import LGBMRanker
except ImportError as error:
    raise ImportError("Install it with: pip install lightgbm") from error

from ofact.twin.model_learning.learning.control_rule.config import (
    DISPATCH_TOP_KS,
    SETTINGS,
)


class CandidateRanker(nn.Module):
    def __init__(self, n_feature: int, dropout: float | None = None):
        super().__init__()
        d = SETTINGS.dropout_rate if dropout is None else dropout
        h = max(8, n_feature * 2)
        self.net = nn.Sequential(
            nn.Linear(n_feature, h),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h, h * 2),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h * 2, h),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionRanker(nn.Module):
    def __init__(
        self,
        input_features: int,
        embed_dim: int | None = None,
        heads: int | None = None,
        dropout: float | None = None,
    ):
        super().__init__()
        e = embed_dim or SETTINGS.embedding_dim
        h = heads or SETTINGS.attention_heads
        d = SETTINGS.dropout_rate if dropout is None else dropout
        if e % h != 0:
            raise ValueError("embedding_dim must be divisible by attention_heads")
        self.embedding = nn.Linear(input_features, e)
        self.attn = nn.MultiheadAttention(e, h, dropout=d, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(e, e * 2), nn.ReLU(), nn.Dropout(d), nn.Linear(e * 2, e)
        )
        self.n1 = nn.LayerNorm(e)
        self.n2 = nn.LayerNorm(e)
        self.drop = nn.Dropout(d)
        self.out = nn.Linear(e, 1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        z = self.embedding(x)
        attention, _ = self.attn(z, z, z, key_padding_mask=~valid)
        z = self.n1(z + self.drop(attention))
        z = self.n2(z + self.drop(self.ff(z)))
        scores = self.out(z).squeeze(-1).masked_fill(~valid, float("-inf"))
        return F.log_softmax(scores, dim=-1)


def seed_all() -> None:
    random.seed(SETTINGS.seed)
    np.random.seed(SETTINGS.seed)
    torch.manual_seed(SETTINGS.seed)


def _metric_from_ranks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        result: dict[str, Any] = {
            "decisions": 0,
            "mean_candidate_count": np.nan,
            "median_candidate_count": np.nan,
            "minimum_candidate_count": 0,
            "maximum_candidate_count": 0,
            "p25_candidate_count": np.nan,
            "p75_candidate_count": np.nan,
            "p90_candidate_count": np.nan,
            "mrr": 0.0,
            "ndcg": 0.0,
            "reliability_status": "insufficient_sample",
        }
        for k in DISPATCH_TOP_KS:
            result[f"top{k}"] = 0.0
            result[f"random_top{k}"] = 0.0
            result[f"top{k}_lift_vs_random"] = 0.0
        return result

    detail = pd.DataFrame(rows)
    counts = detail["candidate_count"].to_numpy(dtype=int)
    ranks = detail["true_rank"].to_numpy(dtype=int)
    result = {
        "decisions": int(len(detail)),
        "mean_candidate_count": float(np.mean(counts)),
        "median_candidate_count": float(np.median(counts)),
        "minimum_candidate_count": int(np.min(counts)),
        "maximum_candidate_count": int(np.max(counts)),
        "p25_candidate_count": float(np.percentile(counts, 25)),
        "p75_candidate_count": float(np.percentile(counts, 75)),
        "p90_candidate_count": float(np.percentile(counts, 90)),
        "mrr": float(np.mean(1.0 / ranks)),
        "ndcg": float(np.mean(1.0 / np.log2(ranks + 1.0))),
        "reliability_status": (
            "insufficient_sample"
            if len(detail) < 20
            else "low_sample_warning"
            if len(detail) < 50
            else "reportable"
        ),
    }
    for k in DISPATCH_TOP_KS:
        topk = float((ranks <= k).mean())
        random_topk = float(np.mean(np.minimum(k, counts) / counts))
        result[f"top{k}"] = topk
        result[f"random_top{k}"] = random_topk
        result[f"top{k}_lift_vs_random"] = topk - random_topk
    return result


def rank_metrics(
    model: nn.Module,
    df: pd.DataFrame,
    features: list[str],
    ids: list[Any],
    architecture: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for did in ids:
            q = df[df["decision_id"].eq(did)]
            if len(q) <= 1 or int(q["picked"].sum()) != 1:
                continue
            x = torch.tensor(q[features].to_numpy(dtype=np.float32))
            target = int(np.flatnonzero(q["picked"].to_numpy(dtype=int) == 1)[0])
            if architecture == "transformer":
                scores = model(
                    x.unsqueeze(0),
                    torch.ones((1, len(q)), dtype=torch.bool),
                )[0]
            else:
                scores = model(x).reshape(-1)
            order = torch.argsort(scores, descending=True).tolist()
            rank = int(order.index(target) + 1)
            row = {
                "decision_id": did,
                "candidate_count": int(len(q)),
                "true_rank": rank,
            }
            for k in DISPATCH_TOP_KS:
                row[f"top{k}_hit"] = int(rank <= k)
            rows.append(row)
    return _metric_from_ranks(rows), pd.DataFrame(rows)


def _group_sizes(frame: pd.DataFrame) -> list[int]:
    return frame.groupby("decision_id", sort=False).size().astype(int).tolist()


def train_lightgbm_ranker(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    n_estimators: int | None = None,
) -> dict[str, Any]:
    parameters = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "learning_rate": float(getattr(SETTINGS, "dispatch_gbm_learning_rate", 0.05)),
        "n_estimators": int(
            n_estimators
            if n_estimators is not None
            else getattr(SETTINGS, "dispatch_gbm_n_estimators", 500)
        ),
        "num_leaves": int(getattr(SETTINGS, "dispatch_gbm_num_leaves", 15)),
        "max_depth": int(getattr(SETTINGS, "dispatch_gbm_max_depth", -1)),
        "min_child_samples": int(
            getattr(SETTINGS, "dispatch_gbm_min_child_samples", 20)
        ),
        "subsample": float(getattr(SETTINGS, "dispatch_gbm_subsample", 0.9)),
        "colsample_bytree": float(
            getattr(SETTINGS, "dispatch_gbm_colsample_bytree", 0.9)
        ),
        "reg_alpha": float(getattr(SETTINGS, "dispatch_gbm_reg_alpha", 0.0)),
        "reg_lambda": float(getattr(SETTINGS, "dispatch_gbm_reg_lambda", 1.0)),
        "random_state": int(SETTINGS.seed),
        "n_jobs": int(getattr(SETTINGS, "dispatch_gbm_n_jobs", -1)),
        "verbosity": -1,
    }
    model = LGBMRanker(**parameters)
    callbacks = [lgb.log_evaluation(period=0)]
    fit_kwargs: dict[str, Any] = {
        "X": train[features],
        "y": train["picked"].astype(int),
        "group": _group_sizes(train),
        "eval_at": list(DISPATCH_TOP_KS),
        "callbacks": callbacks,
    }
    if not validation.empty:
        callbacks.append(
            lgb.early_stopping(
                int(getattr(SETTINGS, "dispatch_gbm_early_stopping_rounds", 40)),
                verbose=False,
            )
        )
        fit_kwargs["eval_set"] = [
            (validation[features], validation["picked"].astype(int))
        ]
        fit_kwargs["eval_group"] = [_group_sizes(validation)]
    model.fit(**fit_kwargs)
    return {
        "architecture": "lightgbm",
        "model": model,
        "features": list(features),
        "model_config": parameters,
    }


def score_lightgbm(result: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    model = result["model"]
    best_iteration = getattr(model, "best_iteration_", None)
    return model.predict(
        frame[result["features"]],
        num_iteration=best_iteration if best_iteration else None,
    )


def lightgbm_rank_metrics(
    result: dict[str, Any],
    df: pd.DataFrame,
    ids: list[Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for did in ids:
        q = df[df["decision_id"].eq(did)].copy()
        if len(q) <= 1 or int(q["picked"].sum()) != 1:
            continue
        q["_score"] = score_lightgbm(result, q)
        ordered = q.sort_values("_score", ascending=False, kind="stable")
        pos = np.flatnonzero(ordered["picked"].to_numpy(dtype=int) == 1)
        if len(pos) != 1:
            continue
        rank = int(pos[0] + 1)
        row = {
            "decision_id": did,
            "candidate_count": int(len(q)),
            "true_rank": rank,
        }
        for k in DISPATCH_TOP_KS:
            row[f"top{k}_hit"] = int(rank <= k)
        rows.append(row)
    return _metric_from_ranks(rows), pd.DataFrame(rows)


def train_ranker(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    train_ids: list[Any],
    test_ids: list[Any],
    architecture: str,
    epochs: int,
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if architecture == "lightgbm":
        result = train_lightgbm_ranker(train, test, features)
        metric, details = lightgbm_rank_metrics(result, test, test_ids)
        result.update(
            {
                "metrics": metric,
                "details": details,
                "best_loss": np.nan,
                "selected_stage": "predictive",
                "stage_losses": {},
            }
        )
        return result

    seed_all()
    model = (
        AttentionRanker(len(features))
        if architecture == "transformer"
        else CandidateRanker(len(features))
    )
    best = float("inf")
    weights = copy.deepcopy(model.state_dict())
    selected = "stage1"
    stage_losses: dict[str, float | None] = {}

    def stage(name: str, lr: float, physical: bool = False) -> None:
        nonlocal best, weights, selected
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=SETTINGS.learning_rate * lr,
            weight_decay=1e-4,
        )
        local = float("inf")
        local_weights = copy.deepcopy(model.state_dict())
        stall = 0

        for _ in range(epochs):
            model.train()
            decisions = list(train_ids)
            random.shuffle(decisions)
            dispatch_losses: list[float] = []

            for did in decisions:
                q = train[train["decision_id"].eq(did)]
                if len(q) <= 1 or int(q["picked"].sum()) != 1:
                    continue
                x = torch.tensor(q[features].to_numpy(dtype=np.float32))
                target = int(np.flatnonzero(q["picked"].to_numpy(dtype=int) == 1)[0])
                permutation = torch.randperm(len(q))
                x = x[permutation]
                target = int(torch.where(permutation == target)[0].item())

                if architecture == "transformer":
                    logp = model(
                        x.unsqueeze(0),
                        torch.ones((1, len(q)), dtype=torch.bool),
                    )[0]
                else:
                    logp = F.log_softmax(model(x).reshape(-1), dim=0)

                dispatch_loss = -logp[target]
                penalty = torch.tensor(0.0)
                if (
                    physical
                    and physics
                    and physics.get("enabled")
                    and physics.get("action_feature") in features
                ):
                    values = torch.tensor(
                        q[physics["action_feature"]].to_numpy(dtype=np.float32)
                    )[permutation]
                    scale = max(float(values.std(unbiased=False)), 1e-4)
                    target_distribution = torch.softmax(
                        float(physics.get("direction", 1.0)) * values / scale,
                        dim=0,
                    ).detach()
                    penalty = F.kl_div(logp, target_distribution, reduction="sum")

                discovered_weight = float(
                    physics.get("positive_loss_weight", 1.0) if physics else 1.0
                )
                loss = (
                    dispatch_loss
                    + SETTINGS.physics_loss_weight * discovered_weight * penalty
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                dispatch_losses.append(float(dispatch_loss.detach()))

            if not dispatch_losses:
                break
            mean_loss = float(np.mean(dispatch_losses))
            if mean_loss < local - 1e-4:
                local = mean_loss
                local_weights = copy.deepcopy(model.state_dict())
                stall = 0
            else:
                stall += 1
            if stall >= SETTINGS.early_stopping_patience:
                break

        stage_losses[name] = None if not np.isfinite(local) else local
        if local < best:
            best = local
            weights = local_weights
            selected = name
        model.load_state_dict(weights)

    stage("stage1", 1.0, False)
    if architecture == "pinn" and physics and physics.get("enabled"):
        stage("stage2", 0.2, True)
        stage("stage3", 0.05, True)

    model.load_state_dict(weights)
    metric, details = rank_metrics(
        model,
        test,
        features,
        test_ids,
        "transformer" if architecture == "transformer" else "mlp",
    )
    config = (
        {
            "input_features": len(features),
            "embed_dim": SETTINGS.embedding_dim,
            "heads": SETTINGS.attention_heads,
            "dropout": SETTINGS.dropout_rate,
        }
        if architecture == "transformer"
        else {
            "n_feature": len(features),
            "dropout": SETTINGS.dropout_rate,
        }
    )
    return {
        "architecture": architecture,
        "state_dict": copy.deepcopy(model.state_dict()),
        "model_config": config,
        "features": list(features),
        "metrics": metric,
        "details": details,
        "best_loss": best,
        "selected_stage": selected,
        "stage_losses": stage_losses,
    }


def rebuild(result: dict[str, Any]) -> nn.Module:
    if result["architecture"] == "lightgbm":
        raise TypeError("LightGBM models are scored with score_lightgbm().")
    config = result["model_config"]
    model = (
        AttentionRanker(
            config["input_features"],
            config["embed_dim"],
            config["heads"],
            config["dropout"],
        )
        if result["architecture"] == "transformer"
        else CandidateRanker(config["n_feature"], config.get("dropout"))
    )
    model.load_state_dict(result["state_dict"])
    model.eval()
    return model
