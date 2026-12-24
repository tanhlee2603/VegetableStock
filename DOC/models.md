# Các mô hình dự báo

Ba mô hình cùng dự báo giá cà phê Robusta tuần kế tiếp (VND/kg) trên chuỗi tuần trung bình 5 tỉnh. Cơ sở lý thuyết đầy đủ xem `baseTheory_STL-XGBoost.docx`.

| Mô hình | Loại | Dữ liệu vào | Vai trò |
|---|---|---|---|
| Naive | Quy tắc | Giá tuần trước | Mốc tối thiểu |
| ARIMA | Thống kê, đơn biến | Lịch sử giá | Baseline |
| SARIMA | Thống kê, đơn biến, có mùa vụ | Lịch sử giá | Baseline |
| STL-XGBoost | Học máy, đa biến | Lịch sử giá + 9 biến ngoại sinh | Mô hình đề xuất |

---

## 1. Naive

Dự báo tuần t bằng giá thực tế tuần t−1. Không có tham số. Mọi mô hình phải vượt mốc này mới có giá trị.

---

## 2. ARIMA(p, d, q)

**Ý tưởng.** Mô hình hóa chuỗi sau khi lấy sai phân d lần bằng tổ hợp p giá trị trễ (AR) và q sai số trễ (MA).

**Chọn d.** Kiểm định ADF trên Train: chuỗi gốc p = 0,996 (không dừng), sai phân bậc 1 p < 0,001 (dừng) → d = 1.

**Dò (p, q).** 16 cấu hình (p, q) ∈ {0,1,2,3}², mỗi cấu hình ước lượng trên Train và chấm bằng RMSE dự báo một bước trên Validation.

| Hạng | (p, d, q) | AIC train | MAE val | RMSE val |
|---:|---|---:|---:|---:|
| 1 | **(1, 1, 0)** | 4.903,6 | 3.346,6 | **4.509,9** |
| 2 | (0, 1, 1) | 4.902,7 | 3.360,2 | 4.514,2 |
| 3 | (1, 1, 1) | 4.903,7 | 3.381,7 | 4.536,2 |
| 4 | (0, 1, 0) | 4.905,1 | 3.360,3 | 4.559,7 |

**Cấu hình chọn: ARIMA(1, 1, 0)**, trend = "n" (vì d > 0).

| Tham số | Ước lượng | Sai số chuẩn | p-value |
|---|---:|---:|---:|
| ar.L1 | 0,098 | 0,029 | 0,001 |
| σ² | 8,94 × 10⁶ | 1,33 × 10⁵ | < 0,001 |

Hệ số AR nhỏ nên mô hình gần với bước ngẫu nhiên, tức là gần Naive.

![ARIMA](../NoteBook/images/04_arima.png)

---

## 3. SARIMA(p, d, q)(P, D, Q, s)

**Ý tưởng.** ARIMA cộng thêm thành phần tự hồi quy, sai phân và trung bình trượt theo mùa với chu kỳ s. Dữ liệu tuần nên s = 52 (xấp xỉ một năm), trùng `period` của STL.

**Dò (P, D, Q).** Giữ (1, 1, 0) từ ARIMA; thử 5 cấu hình mùa vụ nhỏ vì Train chỉ có khoảng 5 chu kỳ năm. Dùng `enforce_stationarity=False`, `enforce_invertibility=False` để ước lượng ổn định với chu kỳ dài.

| Hạng | (P, D, Q, 52) | AIC train | MAE val | RMSE val |
|---:|---|---:|---:|---:|
| 1 | **(0, 0, 1)** | 3.956,1 | 3.483,1 | **4.568,9** |
| 2 | (1, 0, 0) | 3.950,1 | 3.782,5 | 4.923,0 |
| 3 | (1, 1, 0) | 2.998,6 | 3.909,5 | 4.979,9 |
| 4 | (1, 0, 1) | 3.951,6 | 3.909,4 | 5.074,0 |
| 5 | (0, 1, 0) | 3.954,6 | 5.286,9 | 7.669,6 |

**Cấu hình chọn: SARIMA(1, 1, 0)(0, 0, 1, 52).**

| Tham số | Ước lượng | Sai số chuẩn | p-value |
|---|---:|---:|---:|
| ar.L1 | 0,126 | 0,029 | < 0,001 |
| ma.S.L52 | 0,168 | 0,184 | 0,362 |
| σ² | 8,94 × 10⁶ | 2,31 × 10⁵ | < 0,001 |

Hệ số mùa vụ không có ý nghĩa thống kê (p = 0,36): chu kỳ 52 tuần đóng góp rất ít vào giá cà phê trong giai đoạn này.

![SARIMA](../NoteBook/images/05_sarima.png)

---

## 4. STL-XGBoost

**Ý tưởng.** STL tách chuỗi giá thành xu hướng, mùa vụ, phần dư. Các thành phần này cùng biến động giá gần đây và biến động của biến ngoại sinh tạo thành vector đặc trưng cho XGBoost, một mô hình gradient boosting trên cây quyết định học được quan hệ phi tuyến.

**Nhãn là mức thay đổi giá**, không phải mức giá: mô hình học Δy_t = y_t − y_{t−1}, dự báo giá = y_{t−1} + Δŷ_t. Cây quyết định không ngoại suy được ra ngoài khoảng giá đã thấy khi huấn luyện, nên học mức thay đổi giúp mô hình theo kịp khi giá sang vùng mới.

### 4.1 Phân rã STL

`STL(y, period=52, robust=True)`. Chế độ robust giảm ảnh hưởng của giá trị bất thường (như cú sốc 4–5/2024) lên trend và seasonal.

![STL](../NoteBook/images/03_phan_ra_stl.png)

### 4.2 Đặc trưng (20 chiều, đều là đại lượng dừng)

| Nhóm | Đặc trưng | Cách tính |
|---|---|---|
| STL (6) | `trend_slope_13` | Độ dốc hồi quy tuyến tính trên 13 điểm cuối của trend |
| | `trend_chg_4` | trend[t−1] − trend[t−5] |
| | `seasonal_diff` | seasonal[t−52] − seasonal[t−53] |
| | `resid_lag_1`, `resid_lag_4`, `resid_lag_52` | Phần dư trễ 1, 4, 52 tuần |
| Biến động giá (4) | `price_diff_lag_{1,2,4,13}` | Δy tại 1, 2, 4, 13 tuần trước |
| Giá so với trung bình trượt (3) | `price_minus_ma_{4,13,52}` | y[t−1] − trung bình 4, 13, 52 tuần gần nhất |
| Ngoại sinh (7) | `london_vnd_chg_1w`, `london_vnd_chg_4w` | Giá London (VND/kg) tuần t trừ tuần t−1, t−4 |
| | `usd_vnd_chg_1w`, `brent_chg_1w` | Tỷ giá, dầu Brent tuần t trừ tuần t−1 |
| | `spread_lag_1` | y[t−1] − giá London (VND/kg) tuần t−1 |
| | `temp_mean`, `precip_sum` | Nhiệt độ trung bình, lượng mưa tuần t |

Mọi đặc trưng lịch sử tại tuần t chỉ dùng dữ liệu **trước** tuần t: STL được phân rã lại trên `y[:t]` cho từng mẫu (`make_diff_stl_features`, `build_diff_causal_dataset`). Biến ngoại sinh dùng giá trị tuần t (xem [validation.md](validation.md) mục 4).

### 4.3 Tập huấn luyện

- Bắt đầu từ tuần thứ 104 của Train (cần ≥ 2 chu kỳ để STL ổn định) → 157 mẫu, từ 31/12/2021 đến 27/12/2024.
- Nhãn: Δy_t = y_t − y_{t−1} (VND/kg).

### 4.4 Siêu tham số XGBoost

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `n_estimators` | 30 | Số cây, vừa đủ tránh quá khớp với 157 mẫu |
| `max_depth` | 3 | Cây độ sâu 3 (tối đa 8 lá) |
| `min_child_weight` | 5 | Mỗi lá phải có đủ mẫu |
| `learning_rate` | 0,1 | Bước học |
| `subsample` | 0,85 | Tỷ lệ mẫu cho mỗi cây |
| `colsample_bytree` | 0,6 | Tỷ lệ đặc trưng cho mỗi cây, buộc dùng nhiều đặc trưng khác nhau |
| `reg_alpha` | 0,1 | Điều chuẩn L1 |
| `reg_lambda` | 1,0 | Điều chuẩn L2 |
| `objective` | reg:squarederror | Hàm mất mát bình phương (RMSE) |
| `random_state` | 42 | Cố định để tái lập |

Các giá trị này được **dò lưới 1.152 tổ hợp trên Validation** (chọn RMSE thấp nhất).

### 4.5 Tầm quan trọng đặc trưng sau huấn luyện

| Đặc trưng | Tỷ trọng |
|---|---:|
| `london_vnd_chg_1w` | 0,137 |
| `london_vnd_chg_4w` | 0,130 |
| `price_diff_lag_4` | 0,103 |
| `price_minus_ma_4` | 0,095 |
| `spread_lag_1` | 0,095 |
| `price_minus_ma_52` | 0,081 |
| `price_diff_lag_1` | 0,079 |
| `temp_mean` | 0,067 |
| `resid_lag_1` | 0,061 |
| `price_diff_lag_2` | 0,052 |
| `price_minus_ma_13`, `resid_lag_4`, `price_diff_lag_13`, `resid_lag_52`, `precip_sum` | 0,008–0,027 |
| `trend_slope_13`, `trend_chg_4`, `seasonal_diff`, `usd_vnd_chg_1w`, `brent_chg_1w` | 0 (không được dùng) |

Biến động giá London chiếm khoảng 27 %, biến động giá nội địa gần đây khoảng 43 %, chênh lệch giá (`spread_lag_1`) ~10 %, phần dư STL đóng góp khoảng 10 %.

### 4.6 Dự báo rolling

```
history = Train (giá và ngoại sinh)
for mỗi tuần t trong Validation + Test:
    features = make_diff_stl_features(history_y, history_exog, exog[t])
    Δŷ[t]    = model.predict(features)
    pred[t]  = y[t−1] + Δŷ[t]
    history  = history + giá thực tế[t], ngoại sinh[t]      # tham số XGBoost không đổi
```

![STL-XGBoost](../NoteBook/images/06_stl_xgboost.png)

---

## 5. So sánh nhanh

| | ARIMA | SARIMA | STL-XGBoost |
|---|---|---|---|
| Số tham số ước lượng | 2 | 3 | 50 cây × ≤ 8 lá (`refit_every=13`) |
| Dùng biến ngoại sinh | Không | Không | Có (12 đặc trưng trễ t−1 + cuối tuần t−1) |
| Mùa vụ | Không | Có, không có ý nghĩa | Có qua STL |
| Chọn siêu tham số | Trên Validation | Trên Validation | Dò lưới trên Validation |
| MAPE Test | 1,60 % | 1,64 % | **1,14 %** |

Kết quả chi tiết xem [evaluation.md](evaluation.md).
