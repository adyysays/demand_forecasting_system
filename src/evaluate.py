from __future__ import annotations

import math

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae}


def build_metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for model_name, result in results.items():
        metrics = result["metrics"]
        rows.append({"Model": model_name, "RMSE": metrics["RMSE"], "MAE": metrics["MAE"]})
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
