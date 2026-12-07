"""Hàm đánh giá dự báo: MAE, RMSE, MAPE."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate(y_true, y_pred, model_name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {
        "Model": model_name,
        "MAE (VNĐ/kg)": mae,
        "RMSE (VNĐ/kg)": rmse,
        "MAPE (%)": mape,
    }
