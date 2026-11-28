"""
Model evaluation utilities for MP156 (City Bus Delay - Jaipur).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def compute_mae(y_true, y_pred) -> float:
    """Compute Mean Absolute Error (MAE) in minutes."""
    return float(round(mean_absolute_error(y_true, y_pred), 4))


def evaluate_by_group(
    df: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    group_col: str = "depot_zone",
) -> dict[str, float]:
    """
    Compute MAE separately for each group value (e.g., North, South, East).
    """
    temp = pd.DataFrame(
        {
            group_col: df[group_col].values,
            "y_true": np.asarray(y_true),
            "y_pred": np.asarray(y_pred),
        }
    )
    results: dict[str, float] = {}
    for group_name, group_df in temp.groupby(group_col):
        results[str(group_name)] = compute_mae(group_df["y_true"], group_df["y_pred"])
    return results
