"""Mô hình kết hợp STL-XGBoost: đặc trưng từ STL, tập huấn luyện nhân quả, mô hình, dự báo rolling."""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from xgboost import XGBRegressor

TARGET_COLUMN = "coffee_price_vnd_kg"


def _decompose_stl(y_history, period=52):
    y = pd.Series(y_history).astype(float).dropna()
    if len(y) < 2 * period:
        raise ValueError("Cần ít nhất 104 tuần lịch sử để tạo đặc trưng STL ổn định.")
    decomposition = STL(y, period=period, robust=True).fit()
    return (
        y,
        np.asarray(decomposition.trend),
        np.asarray(decomposition.seasonal),
        np.asarray(decomposition.resid),
    )


def make_stl_features(y_history, exog_row, period=52):
    """Tạo vector đặc trưng cho một thời điểm, chỉ dùng lịch sử trước thời điểm dự báo."""
    y, trend, seasonal, resid = _decompose_stl(y_history, period=period)

    # Ngoại suy trend tuyến tính từ 13 điểm cuối của thành phần trend
    n_trend = min(13, len(trend))
    x = np.arange(n_trend)
    slope, intercept = np.polyfit(x, trend[-n_trend:], 1)
    trend_next = intercept + slope * n_trend

    features = {
        "trend_forecast": trend_next,
        "seasonal_forecast": seasonal[-period],
        "resid_lag_1": resid[-1],
        "resid_lag_4": resid[-4],
        "resid_lag_52": resid[-52],
    }

    for lag in [1, 2, 4, 13, 26, 52]:
        features[f"price_lag_{lag}"] = y.iloc[-lag]

    for window in [4, 13, 52]:
        features[f"price_roll_mean_{window}"] = y.iloc[-window:].mean()

    for col, value in exog_row.items():
        features[f"exog_{col}"] = float(value)

    return features


def build_causal_dataset(y_series, exog_df, start_pos=104, period=52, target_col=TARGET_COLUMN):
    """Xây tập (X, y) trong đó đặc trưng tại vị trí pos chỉ dùng dữ liệu trước pos."""
    X_rows, y_values, dates = [], [], []

    for pos in range(start_pos, len(y_series)):
        history = y_series.iloc[:pos]
        exog_row = exog_df.iloc[pos]
        features = make_stl_features(history, exog_row, period=period)

        X_rows.append(features)
        y_values.append(y_series.iloc[pos])
        dates.append(y_series.index[pos])

    X = pd.DataFrame(X_rows, index=dates)
    y = pd.Series(y_values, index=dates, name=target_col)
    return X, y


def build_stl_xgb_model(**overrides):
    """Cấu hình XGBoost dùng trong đề tài; có thể ghi đè tham số qua overrides."""
    params = dict(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    params.update(overrides)
    return XGBRegressor(**params)


def predict_stl_xgb_rolling(model, history_y, future_df, exog_columns, period=52, target_col=TARGET_COLUMN):
    """Dự báo một bước theo kiểu rolling: sau mỗi bước, giá thực tế được thêm vào lịch sử."""
    history = history_y.copy()
    predictions = []

    for timestamp, row in future_df.iterrows():
        exog_row = row[exog_columns]
        features = make_stl_features(history, exog_row, period=period)
        X_one = pd.DataFrame([features])
        pred = float(model.predict(X_one)[0])
        predictions.append(pred)

        # Rolling one-step: giá thực tế được quan sát sau dự báo
        history.loc[timestamp] = row[target_col]

    return pd.Series(predictions, index=future_df.index, name="STL-XGBoost")


def make_diff_stl_features(y_history, exog_history, exog_row, period=52):
    """Đặc trưng dừng cho dự báo sai phân giá Δy_t = y_t - y_{t-1}."""
    y, trend, seasonal, resid = _decompose_stl(y_history, period=period)

    n_trend = min(13, len(trend))
    slope, _ = np.polyfit(np.arange(n_trend), trend[-n_trend:], 1)

    features = {
        "trend_slope_13": slope,
        "trend_chg_4": trend[-1] - trend[-5] if len(trend) >= 5 else 0.0,
        "seasonal_diff": seasonal[-period] - seasonal[-period - 1] if len(seasonal) > period else 0.0,
        "resid_lag_1": resid[-1],
        "resid_lag_4": resid[-4],
        "resid_lag_52": resid[-52],
    }

    diff_y = y.diff()
    for lag in [1, 2, 4, 13]:
        features[f"price_diff_lag_{lag}"] = float(diff_y.iloc[-lag])

    for window in [4, 13, 52]:
        features[f"price_minus_ma_{window}"] = float(y.iloc[-1] - y.iloc[-window:].mean())

    prev_exog = exog_history.iloc[-1]
    features["london_vnd_chg_1w"] = float(exog_row["london_price_vnd_kg"] - prev_exog["london_price_vnd_kg"])
    features["london_vnd_chg_4w"] = (
        float(exog_row["london_price_vnd_kg"] - exog_history["london_price_vnd_kg"].iloc[-4])
        if len(exog_history) >= 4
        else 0.0
    )
    features["usd_vnd_chg_1w"] = float(exog_row["usd_vnd_rate"] - prev_exog["usd_vnd_rate"])
    features["brent_chg_1w"] = float(exog_row["brent_price_usd_barrel"] - prev_exog["brent_price_usd_barrel"])
    features["spread_lag_1"] = float(y.iloc[-1] - prev_exog["london_price_vnd_kg"])
    features["temp_mean"] = float(exog_row["temperature_2m_mean"])
    features["precip_sum"] = float(exog_row["precipitation_sum"])
    return features


def build_diff_causal_dataset(y_series, exog_df, start_pos=104, period=52):
    """Xây tập (X, Δy) nhân quả tại vị trí pos."""
    X_rows, dy_values, dates = [], [], []
    for pos in range(start_pos, len(y_series)):
        features = make_diff_stl_features(
            y_series.iloc[:pos], exog_df.iloc[:pos], exog_df.iloc[pos], period=period
        )
        X_rows.append(features)
        dy_values.append(float(y_series.iloc[pos] - y_series.iloc[pos - 1]))
        dates.append(y_series.index[pos])
    return pd.DataFrame(X_rows, index=dates), pd.Series(dy_values, index=dates, name="delta_y")


def build_diff_stl_xgb_model(**overrides):
    """XGBoost tinh chỉnh cho Δy_t: hàm mất mát L1 chống outlier, cây nông chống quá khớp."""
    params = dict(
        n_estimators=52,
        max_depth=2,
        min_child_weight=10,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=0.1,
        reg_lambda=5.0,
        objective="reg:absoluteerror",
        random_state=42,
        n_jobs=-1,
    )
    params.update(overrides)
    return XGBRegressor(**params)


def predict_diff_stl_xgb_rolling(
    model,
    history_y,
    history_exog,
    future_df,
    exog_columns,
    period=52,
    target_col=TARGET_COLUMN,
    refit_every=None,
    start_pos=104,
):
    """Dự báo rolling Δy_t rồi cộng vào giá tuần trước; tùy chọn refit định kỳ."""
    hist_y = history_y.copy()
    hist_exog = history_exog[exog_columns].copy()
    active_model = model
    predictions = []

    for step, (timestamp, row) in enumerate(future_df.iterrows()):
        if refit_every and step > 0 and step % refit_every == 0:
            X_hist, dy_hist = build_diff_causal_dataset(hist_y, hist_exog, start_pos=start_pos, period=period)
            active_model = build_diff_stl_xgb_model()
            active_model.fit(X_hist, dy_hist)

        exog_row = row[exog_columns]
        features = make_diff_stl_features(hist_y, hist_exog, exog_row, period=period)
        pred_dy = float(active_model.predict(pd.DataFrame([features]))[0])
        predictions.append(float(hist_y.iloc[-1]) + pred_dy)

        hist_y.loc[timestamp] = row[target_col]
        hist_exog.loc[timestamp] = exog_row

    return pd.Series(predictions, index=future_df.index, name="STL-XGBoost-Diff")


def make_stl_diff_features(y_history, exog_history, exog_row, period=52):
    """Tạo đặc trưng dự báo sai phân giá Δy_t = y_t - y_{t-1} chỉ từ lịch sử nhân quả."""
    y = pd.Series(y_history).astype(float).dropna()
    if len(y) < 2 * period:
        raise ValueError("Cần ít nhất 104 tuần lịch sử để tạo đặc trưng STL ổn định.")

    decomposition = STL(y, period=period, robust=True).fit()
    trend = np.asarray(decomposition.trend)
    seasonal = np.asarray(decomposition.seasonal)
    resid = np.asarray(decomposition.resid)

    n_trend = min(13, len(trend))
    slope, _ = np.polyfit(np.arange(n_trend), trend[-n_trend:], 1)

    features = {
        "trend_slope_13": float(slope),
        "trend_chg_4": float(trend[-1] - trend[-5]) if len(trend) >= 5 else 0.0,
        "seasonal_diff": float(seasonal[-period] - seasonal[-period - 1]) if len(seasonal) > period else 0.0,
        "resid_lag_1": float(resid[-1]),
        "resid_lag_4": float(resid[-4]),
        "resid_lag_52": float(resid[-52]),
    }

    diff_y = y.diff()
    for lag in [1, 2, 4, 13]:
        features[f"price_diff_lag_{lag}"] = float(diff_y.iloc[-lag])

    for window in [4, 13, 52]:
        features[f"price_minus_ma_{window}"] = float(y.iloc[-1] - y.iloc[-window:].mean())

    prev_exog = exog_history.iloc[-1]
    features["london_vnd_chg_1w"] = float(exog_row["london_price_vnd_kg"] - prev_exog["london_price_vnd_kg"])
    features["london_vnd_chg_4w"] = (
        float(exog_row["london_price_vnd_kg"] - exog_history["london_price_vnd_kg"].iloc[-4])
        if len(exog_history) >= 4
        else 0.0
    )
    features["usd_vnd_chg_1w"] = float(exog_row["usd_vnd_rate"] - prev_exog["usd_vnd_rate"])
    features["brent_chg_1w"] = float(exog_row["brent_price_usd_barrel"] - prev_exog["brent_price_usd_barrel"])
    features["spread_lag_1"] = float(y.iloc[-1] - prev_exog["london_price_vnd_kg"])
    features["temp_mean"] = float(exog_row["temperature_2m_mean"])
    features["precip_sum"] = float(exog_row["precipitation_sum"])
    return features


def build_causal_diff_dataset(y_series, exog_df, start_pos=104, period=52, target_col="delta_y"):
    """Xây tập (X, Δy) nhân quả cho mô hình dự báo mức thay đổi giá."""
    X_rows, dy_values, dates = [], [], []
    for pos in range(start_pos, len(y_series)):
        features = make_stl_diff_features(
            y_series.iloc[:pos], exog_df.iloc[:pos], exog_df.iloc[pos], period=period
        )
        X_rows.append(features)
        dy_values.append(float(y_series.iloc[pos] - y_series.iloc[pos - 1]))
        dates.append(y_series.index[pos])

    return pd.DataFrame(X_rows, index=dates), pd.Series(dy_values, index=dates, name=target_col)


def build_stl_xgb_diff_model(**overrides):
    """Cấu hình XGBoost tinh chỉnh cho Δy_t (L1 loss, cây nông, điều chuẩn mạnh)."""
    params = dict(
        n_estimators=52,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_alpha=0.1,
        reg_lambda=5.0,
        objective="reg:absoluteerror",
        random_state=42,
        n_jobs=-1,
    )
    params.update(overrides)
    return XGBRegressor(**params)


def predict_stl_xgb_diff_rolling(
    model,
    history_y,
    history_exog,
    future_df,
    exog_columns,
    period=52,
    target_col=TARGET_COLUMN,
    refit_interval=None,
    start_pos=104,
):
    """Dự báo rolling Δy_t rồi cộng lại giá tuần trước; hỗ trợ refit định kỳ nếu đặt refit_interval."""
    hist_y = history_y.copy()
    hist_exog = history_exog[exog_columns].copy()
    active_model = model
    predictions = []

    for step, (timestamp, row) in enumerate(future_df.iterrows()):
        if refit_interval and step > 0 and step % refit_interval == 0:
            X_hist, dy_hist = build_causal_diff_dataset(hist_y, hist_exog, start_pos=start_pos, period=period)
            active_model = build_stl_xgb_diff_model(**{
                k: v for k, v in model.get_params().items() if v is not None
            })
            active_model.fit(X_hist, dy_hist)

        exog_row = row[exog_columns]
        features = make_stl_diff_features(hist_y, hist_exog, exog_row, period=period)
        pred_delta = float(active_model.predict(pd.DataFrame([features]))[0])
        predictions.append(float(hist_y.iloc[-1]) + pred_delta)

        hist_y.loc[timestamp] = row[target_col]
        hist_exog.loc[timestamp] = exog_row

    return pd.Series(predictions, index=future_df.index, name="STL-XGBoost (Diff)")
