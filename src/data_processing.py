"""Xử lý dữ liệu: nạp, làm sạch, điền khuyết, loại trùng, chuẩn hóa chuỗi thời gian, chia tập."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMN = "coffee_price_vnd_kg"

DATASET_FILENAME = "vietnam_coffee_price_dataset.csv"
DATASET_DIRNAME = "VNCoffeePrice_mendeley_package_EN_v5 2"

EXOG_COLUMNS = [
    "london_price_usd_ton",
    "london_price_vnd_kg",
    "usd_vnd_rate",
    "brent_price_usd_barrel",
    "wti_price_usd_barrel",
    "ron95_price_vnd_liter",
    "diesel_price_vnd_liter",
    "temperature_2m_mean",
    "precipitation_sum",
]
EOW_COLUMNS = [
    "london_price_vnd_kg",
    "usd_vnd_rate",
    "brent_price_usd_barrel",
]

REQUIRED_COLUMNS = {
    "date", "split", "province", "commodity", TARGET_COLUMN,
    "london_price_usd_ton", "usd_vnd_rate", "temperature_2m_mean",
}
NON_NUMERIC_COLUMNS = {"date", "split", "province", "commodity", "coord_source"}
VALID_SPLITS = {"train", "val", "test"}


# ---------- 1. Nạp dữ liệu ----------
def find_dataset(start_dir=None):
    """Tìm file dữ liệu trong thư mục hiện tại, thư mục cha hoặc thư mục ông."""
    start = Path(start_dir or Path.cwd()).resolve()
    for base in [start, start.parent, start.parent.parent]:
        candidate = base / DATASET_DIRNAME / DATASET_FILENAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy {DATASET_FILENAME}. "
        f"Hãy đặt thư mục {DATASET_DIRNAME} cạnh notebook hoặc ở thư mục cha."
    )


def load_dataset(path):
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"])


# ---------- 2. Làm sạch dữ liệu không nhất quán ----------
def clean_data(df, target_col=TARGET_COLUMN):
    """Chuẩn hóa kiểu dữ liệu, nhãn tập và loại các dòng không hợp lệ."""
    df = df.copy()
    df.columns = df.columns.str.strip()

    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset thiếu các cột bắt buộc: {sorted(missing_columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    numeric_columns = [c for c in df.columns if c not in NON_NUMERIC_COLUMNS]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["split", "province", "commodity", "coord_source"]:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()
    df["split"] = df["split"].str.lower()

    invalid_rows = (
        df["date"].isna()
        | df["province"].isna()
        | df["province"].eq("")
        | df["commodity"].isna()
        | df["commodity"].eq("")
        | ~df["split"].isin(VALID_SPLITS)
        | df[target_col].isna()
        | ~np.isfinite(df[target_col])
        | df[target_col].le(0)
    )
    print(f"Số dòng không hợp lệ bị loại: {int(invalid_rows.sum())}")
    df = df.loc[~invalid_rows].copy()
    df = df.sort_values(["province", "date"]).reset_index(drop=True)
    print("Số dòng sau khi chuẩn hóa ngày, nhãn và giá mục tiêu:", len(df))
    return df


# ---------- 3. Xử lý giá trị thiếu ----------
def fill_missing(df, target_col=TARGET_COLUMN):
    """Loại dòng thiếu biến mục tiêu; điền trung vị tập train (theo tỉnh) cho biến đầu vào."""
    df = df.copy()

    # Không điền giá cà phê mục tiêu; loại bỏ dòng thiếu nhãn để tránh tạo giá dự báo giả.
    missing_target = int(df[target_col].isna().sum())
    if missing_target:
        print(f"Loại {missing_target} dòng thiếu {target_col}.")
        df = df.dropna(subset=[target_col]).copy()

    feature_columns = [
        c for c in df.select_dtypes(include=np.number).columns if c != target_col
    ]
    if feature_columns:
        train_rows = df["split"].eq("train")
        if not train_rows.any():
            raise ValueError("Không có dòng train để tính giá trị điền khuyết.")

        train_medians = df.loc[train_rows].groupby("province")[feature_columns].median()
        global_train_medians = df.loc[train_rows, feature_columns].median()
        for column in feature_columns:
            province_medians = df["province"].map(train_medians[column])
            df[column] = df[column].fillna(province_medians).fillna(global_train_medians[column])

    remaining_missing = df.isna().sum()
    remaining_missing = remaining_missing[remaining_missing.gt(0)]
    if not remaining_missing.empty:
        raise ValueError(f"Vẫn còn giá trị thiếu chưa xử lý:\n{remaining_missing}")
    print("Tổng số ô thiếu sau khi xử lý:", int(df.isna().sum().sum()))
    return df


# ---------- 4. Loại bỏ dữ liệu trùng lặp ----------
def drop_duplicates(df):
    """Loại dòng trùng hoàn toàn và trùng khóa (date, province)."""
    df = df.copy()

    duplicate_rows = int(df.duplicated().sum())
    print(f"Số bản ghi trùng hoàn toàn: {duplicate_rows}")
    if duplicate_rows:
        df = df.drop_duplicates().copy()

    # Mỗi tỉnh chỉ nên có một giá tại mỗi ngày; giữ bản ghi đầu sau khi đã sắp xếp.
    duplicate_observations = int(df.duplicated(subset=["date", "province"]).sum())
    print(f"Số bản ghi trùng khóa (date, province): {duplicate_observations}")
    if duplicate_observations:
        df = df.drop_duplicates(subset=["date", "province"], keep="first").copy()

    df = df.sort_values(["province", "date"]).reset_index(drop=True)
    print("Kích thước cuối cùng:", df.shape)
    print("Ngày:", df["date"].min().date(), "đến", df["date"].max().date())
    print("Tập dữ liệu:", df["split"].value_counts().to_dict())
    return df


# ---------- 5. Chuẩn hóa chuỗi thời gian ----------
def to_weekly(df, target_col=TARGET_COLUMN, exog_cols=EXOG_COLUMNS, freq="W-FRI", limit=2, eow_cols=None):
    """Trung bình các tỉnh theo ngày, resample sang tuần, nội suy khoảng trống ngắn."""
    daily = (
        df.groupby("date")
          .agg({target_col: "mean", **{c: "mean" for c in exog_cols}})
          .sort_index()
    )

    weekly = daily.resample(freq).mean()
    weekly = weekly.interpolate(method="time", limit=limit)

    # Loại các tuần còn thiếu dữ liệu sau khi chỉ nội suy khoảng trống ngắn
    weekly = weekly.dropna(subset=[target_col])

    if eow_cols:
        eow = daily[list(eow_cols)].resample(freq).last().reindex(weekly.index).ffill()
        for col in eow_cols:
            weekly[f"eow_{col}"] = eow[col]

    return weekly


# ---------- 6. Chia Train / Validation / Test theo thời gian ----------
def split_by_time(weekly, val_start="2025-01-01", test_start="2026-01-01"):
    train = weekly.loc[weekly.index < val_start].copy()
    val = weekly.loc[(weekly.index >= val_start) & (weekly.index < test_start)].copy()
    test = weekly.loc[weekly.index >= test_start].copy()
    return train, val, test
