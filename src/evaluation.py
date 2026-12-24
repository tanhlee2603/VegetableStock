"""Hàm đánh giá dự báo: MAE, RMSE, MAPE và kiểm định Diebold-Mariano."""

import numpy as np
from scipy import stats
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


def diebold_mariano_test(y_true, pred_a, pred_b, loss="sq"):
    """Kiểm định Diebold-Mariano (h=1) so sánh sai số dự báo giữa mô hình A và B.

    Trả về (dm_stat, p_value); dm_stat < 0 nghĩa là mô hình A có sai số thấp hơn B.
    """
    y_true = np.asarray(y_true, dtype=float)
    e_a = y_true - np.asarray(pred_a, dtype=float)
    e_b = y_true - np.asarray(pred_b, dtype=float)
    d = (e_a ** 2 - e_b ** 2) if loss == "sq" else (np.abs(e_a) - np.abs(e_b))
    n = len(d)
    if n < 2 or np.std(d, ddof=1) == 0:
        return 0.0, 1.0
    dm_stat = float(np.mean(d) / (np.std(d, ddof=1) / np.sqrt(n)))
    p_val = float(2.0 * stats.t.sf(np.abs(dm_stat), df=n - 1))
    return dm_stat, p_val
