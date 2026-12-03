"""Metrics and model comparison helpers."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual, predicted):
    """Calculate regression metrics in the original dataset target units."""
    return {
        "r2_score": r2_score(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
    }
