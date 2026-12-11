"""Regression metrics required by the course (RMSE, MAE, R²) plus nRMSE."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METRICS = ["rmse", "mae", "r2", "nrmse"]
LOWER_IS_BETTER = {"rmse": True, "mae": True, "r2": False, "nrmse": True}
SEARCH_SCORING = "neg_root_mean_squared_error"


def compute(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "nrmse": rmse / float(np.mean(y_true)),   # RMSE relative to mean consumption
    }
