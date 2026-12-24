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


def make_diff_stl_features(y_history, exog_history, period=52):
    """Đặc trưng dừng và nhân quả (chỉ dùng dữ liệu đến hết tuần t-1) cho Δy_t = y_t - y_{t-1}."""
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

    prev = exog_history.iloc[-1]
    prev2 = exog_history.iloc[-2] if len(exog_history) >= 2 else prev
    prev5 = exog_history.iloc[-5] if len(exog_history) >= 5 else exog_history.iloc[0]

    features["london_vnd_chg_1w_lag1"] = float(prev["london_price_vnd_kg"] - prev2["london_price_vnd_kg"])
    features["london_vnd_chg_4w_lag1"] = float(prev["london_price_vnd_kg"] - prev5["london_price_vnd_kg"])
    features["usd_vnd_chg_1w_lag1"] = float(prev["usd_vnd_rate"] - prev2["usd_vnd_rate"])
    features["brent_chg_1w_lag1"] = float(prev["brent_price_usd_barrel"] - prev2["brent_price_usd_barrel"])
    features["spread_lag_1"] = float(y.iloc[-1] - prev["london_price_vnd_kg"])
    features["temp_mean_lag1"] = float(prev["temperature_2m_mean"])
    features["precip_sum_lag1"] = float(prev["precipitation_sum"])

    if "eow_london_price_vnd_kg" in exog_history.columns:
        features["london_eow_minus_mean_lag1"] = float(
            prev["eow_london_price_vnd_kg"] - prev["london_price_vnd_kg"]
        )
        features["london_eow_chg_1w_lag1"] = float(
            prev["eow_london_price_vnd_kg"] - prev2["eow_london_price_vnd_kg"]
        )
        features["spread_eow_lag1"] = float(y.iloc[-1] - prev["eow_london_price_vnd_kg"])
    if "eow_usd_vnd_rate" in exog_history.columns:
        features["usd_eow_minus_mean_lag1"] = float(prev["eow_usd_vnd_rate"] - prev["usd_vnd_rate"])
    if "eow_brent_price_usd_barrel" in exog_history.columns:
        features["brent_eow_minus_mean_lag1"] = float(
            prev["eow_brent_price_usd_barrel"] - prev["brent_price_usd_barrel"]
        )
    return features


def build_diff_causal_dataset(y_series, exog_df, start_pos=104, period=52):
    """Xây tập (X, Δy) nhân quả tại vị trí pos (chỉ dùng dữ liệu trước pos)."""
    X_rows, dy_values, dates = [], [], []
    for pos in range(start_pos, len(y_series)):
        features = make_diff_stl_features(
            y_series.iloc[:pos], exog_df.iloc[:pos], period=period
        )
        X_rows.append(features)
        dy_values.append(float(y_series.iloc[pos] - y_series.iloc[pos - 1]))
        dates.append(y_series.index[pos])
    return pd.DataFrame(X_rows, index=dates), pd.Series(dy_values, index=dates, name="delta_y")


def build_diff_stl_xgb_model(**overrides):
    """XGBoost tinh chỉnh cho Δy_t nhân quả qua dò lưới trên Validation (RMSE thấp nhất)."""
    params = dict(
        n_estimators=50,
        max_depth=3,
        min_child_weight=5,
        learning_rate=0.1,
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
    """Dự báo rolling Δy_t (chỉ dùng ngoại sinh đến t-1) rồi cộng vào giá tuần trước."""
    hist_y = history_y.copy()
    hist_exog = history_exog[exog_columns].copy()
    active_model = model
    predictions = []

    # Tích lũy đặc trưng theo từng bước để refit_every không phải chạy lại STL từ đầu
    X_hist, dy_hist = (
        build_diff_causal_dataset(hist_y, hist_exog, start_pos=start_pos, period=period)
        if refit_every
        else (None, None)
    )
    new_rows, new_dys, new_dates = [], [], []

    for step, (timestamp, row) in enumerate(future_df.iterrows()):
        if refit_every and step > 0 and step % refit_every == 0:
            X_full = pd.concat([X_hist, pd.DataFrame(new_rows, index=new_dates)])
            dy_full = pd.concat([dy_hist, pd.Series(new_dys, index=new_dates, name="delta_y")])
            active_model = build_diff_stl_xgb_model()
            active_model.fit(X_full, dy_full)

        features = make_diff_stl_features(hist_y, hist_exog, period=period)
        pred_dy = float(active_model.predict(pd.DataFrame([features]))[0])
        prev_y = float(hist_y.iloc[-1])
        predictions.append(prev_y + pred_dy)

        actual_y = float(row[target_col])
        if refit_every:
            new_rows.append(features)
            new_dys.append(actual_y - prev_y)
            new_dates.append(timestamp)

        hist_y.loc[timestamp] = actual_y
        hist_exog.loc[timestamp] = row[exog_columns]

    return pd.Series(predictions, index=future_df.index, name="STL-XGBoost-Diff")
