"""ARIMA và SARIMA: kiểm định tính dừng, dự báo một bước, dò lưới cấu hình trên Validation."""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller


# ---------- Kiểm định tính dừng ----------
def choose_d(y_train, alpha=0.05):
    """Kiểm định ADF trên tập Train để chọn bậc sai phân d (0 hoặc 1)."""
    adf_level = adfuller(y_train, autolag="AIC")[1]
    adf_diff = adfuller(np.diff(y_train), autolag="AIC")[1]
    d_order = 0 if adf_level < alpha else 1
    return d_order, adf_level, adf_diff


# ---------- Dự báo một bước ----------
def one_step_ahead(res_train, y_new):
    """Dự báo một bước cho từng điểm của y_new.

    Tham số của mô hình được giữ nguyên (đã ước lượng trên Train).
    Giá thực tế của các tuần trước được đưa dần vào trạng thái mô hình.
    """
    extended = res_train.append(y_new, refit=False)
    start = int(res_train.nobs)
    pred = extended.get_prediction(start=start, end=start + len(y_new) - 1)
    return np.asarray(pred.predicted_mean, dtype=float)


# ---------- ARIMA ----------
def build_arima(y_train, order):
    trend = "n" if order[1] > 0 else "c"
    return ARIMA(y_train, order=order, trend=trend)


def fit_arima_grid(y_train, y_val, y_future, candidates):
    """Ước lượng từng cấu hình trên Train, chấm điểm bằng dự báo một bước trên Validation.

    Trả về bảng kết quả (sắp theo RMSE trên Validation) và dict các mô hình đã fit.
    """
    n_val = len(y_val)
    rows, fits = [], {}
    for order in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = build_arima(y_train, order).fit()
                p_val = one_step_ahead(res, y_future)[:n_val]
        except Exception as exc:
            print(f"Bỏ qua ARIMA{order}: {type(exc).__name__}")
            continue

        fits[order] = res
        rows.append({
            "order": order,
            "AIC (train)": res.aic,
            "MAE (val)": mean_absolute_error(y_val, p_val),
            "RMSE (val)": np.sqrt(mean_squared_error(y_val, p_val)),
        })

    grid = pd.DataFrame(rows).sort_values("RMSE (val)").reset_index(drop=True)
    return grid, fits


# ---------- SARIMA ----------
def build_sarima(y_train, order, seasonal, period):
    trend = "n" if order[1] > 0 or seasonal[1] > 0 else "c"
    return SARIMAX(
        y_train,
        order=order,
        seasonal_order=(*seasonal, period),
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )


def fit_sarima_grid(y_train, y_val, y_future, order, seasonal_candidates, period, maxiter=200):
    """Giữ (p, d, q) của ARIMA tốt nhất, dò các cấu hình mùa vụ (P, D, Q) trên Validation."""
    n_val = len(y_val)
    rows, fits = [], {}
    for seasonal in seasonal_candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = build_sarima(y_train, order, seasonal, period).fit(disp=False, maxiter=maxiter)
                p_val = one_step_ahead(res, y_future)[:n_val]
        except Exception as exc:
            print(f"Bỏ qua seasonal {seasonal}: {type(exc).__name__}")
            continue

        fits[seasonal] = res
        rows.append({
            "seasonal (P,D,Q)": seasonal,
            "AIC (train)": res.aic,
            "MAE (val)": mean_absolute_error(y_val, p_val),
            "RMSE (val)": np.sqrt(mean_squared_error(y_val, p_val)),
        })

    grid = pd.DataFrame(rows).sort_values("RMSE (val)").reset_index(drop=True)
    return grid, fits
