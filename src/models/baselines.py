"""Model 0 (constant) and Model 1 (LightGBM snapshot).

Both train per frame and unweighted on the scored training frames (CLAUDE.md
fairness rules). LightGBM early-stops on the validation set's round-weighted
log loss: the validation frames carry weight 1 / (frames in their round), so
LightGBM's weighted `binary_logloss` is exactly the headline metric.
"""
from __future__ import annotations

import time

# Never import torch here: torch and LightGBM each bundle libomp on macOS, and whichever loads second
# segfaults when it runs. Each branch of src/train.py loads only its own library (tests/test_runtime_isolation.py).
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.evaluate import round_weights


class ConstantModel:
    """Always predicts the training CT win rate (per frame, like every other model's loss)."""

    def fit(self, train: pd.DataFrame) -> "ConstantModel":
        self.p_ = float(train.y.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.p_)


def lgb_datasets(train: pd.DataFrame, val: pd.DataFrame, features: list[str]) -> tuple[lgb.Dataset, lgb.Dataset]:
    """Binned once and reused across the grid. `feature_pre_filter=False` so
    min_child_samples can vary between configs on the same Dataset."""
    dtrain = lgb.Dataset(train[features].to_numpy(np.float32), label=train.y.to_numpy(), feature_name=features,
                         params={"feature_pre_filter": False, "verbose": -1}, free_raw_data=False)
    dval = lgb.Dataset(val[features].to_numpy(np.float32), label=val.y.to_numpy(),
                       weight=round_weights(val.round_key.to_numpy()), reference=dtrain, free_raw_data=False)
    return dtrain, dval


def train_lgbm(dtrain: lgb.Dataset, dval: lgb.Dataset, params: dict, seed: int,
               num_boost_round: int, early_stopping_rounds: int) -> tuple[lgb.Booster, dict]:
    p = {
        "objective": "binary", "metric": "binary_logloss", "verbose": -1,
        "deterministic": True, "force_row_wise": True,
        **params, "seed": seed,   # `seed` also derives bagging / feature-fraction / data seeds
    }
    t0 = time.time()
    booster = lgb.train(p, dtrain, num_boost_round=num_boost_round, valid_sets=[dval], valid_names=["val"],
                        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    info = {
        "best_iteration": int(booster.best_iteration),
        "val_rw_logloss": float(booster.best_score["val"]["binary_logloss"]),
        "seconds": round(time.time() - t0, 1),
    }
    return booster, info


def predict_lgbm(booster: lgb.Booster, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return booster.predict(df[features].to_numpy(np.float32), num_iteration=booster.best_iteration)
