from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred, target_names: List[str]) -> Dict[str, float]:
    """Return R2, MAE and RMSE for one or several regression targets."""
    y_pred = np.asarray(y_pred)
    metrics: Dict[str, float] = {}

    if y_pred.ndim == 1:
        name = target_names[0]
        metrics[f"{name}__r2"] = float(r2_score(y_true, y_pred))
        metrics[f"{name}__mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics[f"{name}__rmse"] = float(mean_squared_error(y_true, y_pred) ** 0.5)
        return metrics

    y_true_df = y_true if isinstance(y_true, pd.DataFrame) else pd.DataFrame(y_true, columns=target_names)
    metrics["r2_avg"] = float(r2_score(y_true_df, y_pred, multioutput="uniform_average"))
    for idx, name in enumerate(target_names):
        metrics[f"{name}__r2"] = float(r2_score(y_true_df.iloc[:, idx], y_pred[:, idx]))
        metrics[f"{name}__mae"] = float(mean_absolute_error(y_true_df.iloc[:, idx], y_pred[:, idx]))
        metrics[f"{name}__rmse"] = float(mean_squared_error(y_true_df.iloc[:, idx], y_pred[:, idx]) ** 0.5)
    return metrics
