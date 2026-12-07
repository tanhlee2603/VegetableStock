"""Mô hình kết hợp STL-XGBoost: đặc trưng từ STL, tập huấn luyện nhân quả, mô hình, dự báo rolling."""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from xgboost import XGBRegressor

TARGET_COLUMN = "coffee_price_vnd_kg"


def make_stl_features(y_history, exog_row, period=52):
    """Tạo vector đặc trưng cho một thời điểm, chỉ dùng lịch sử trước thời điểm dự báo."""
    y = pd.Series(y_history).astype(float).dropna()

    if len(y) < 2 * period:
        raise ValueError("Cần ít nhất 104 tuần lịch sử để tạo đặc trưng STL ổn định.")

    decomposition = STL(y, period=period, robust=True).fit()

    trend = np.asarray(decomposition.trend)
    seasonal = np.asarray(decomposition.seasonal)
    resid = np.asarray(decomposition.resid)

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
