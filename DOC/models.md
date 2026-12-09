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

**Ý tưởng.** STL tách chuỗi giá thành xu hướng, mùa vụ, phần dư. Các thành phần này cùng giá trễ, trung bình trượt và biến ngoại sinh tạo thành vector đặc trưng cho XGBoost, một mô hình gradient boosting trên cây quyết định học được quan hệ phi tuyến.

### 4.1 Phân rã STL

`STL(y, period=52, robust=True)`. Chế độ robust giảm ảnh hưởng của giá trị bất thường (như cú sốc 4–5/2024) lên trend và seasonal.

![STL](../NoteBook/images/03_phan_ra_stl.png)

### 4.2 Đặc trưng (23 chiều)

| Nhóm | Đặc trưng | Cách tính |
|---|---|---|
| STL (5) | `trend_forecast` | Hồi quy tuyến tính trên 13 điểm cuối của trend, ngoại suy 1 bước |
| | `seasonal_forecast` | Giá trị seasonal cách 52 tuần (cùng pha năm trước) |
| | `resid_lag_1`, `resid_lag_4`, `resid_lag_52` | Phần dư trễ 1, 4, 52 tuần |
| Giá trễ (6) | `price_lag_{1,2,4,13,26,52}` | Giá 1, 2, 4, 13, 26, 52 tuần trước |
| Trung bình trượt (3) | `price_roll_mean_{4,13,52}` | Trung bình 4, 13, 52 tuần gần nhất |
| Ngoại sinh (9) | `exog_*` | Giá London (USD/tấn, VND/kg), tỷ giá, Brent, WTI, RON95, Diesel, nhiệt độ, lượng mưa của tuần cần dự báo |

Tất cả đặc trưng STL, giá trễ và trung bình trượt tại tuần t chỉ dùng dữ liệu **trước** tuần t: STL được phân rã lại trên lịch sử `y[:t]` cho từng mẫu (`make_stl_features`, `build_causal_dataset`).

### 4.3 Tập huấn luyện

- Bắt đầu từ tuần thứ 104 của Train (cần ≥ 2 chu kỳ để STL ổn định) → 157 mẫu, từ 31/12/2021 đến 27/12/2024.
- Nhãn: mức giá tuần t (VND/kg).

### 4.4 Siêu tham số XGBoost

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `n_estimators` | 500 | Số cây |
| `max_depth` | 3 | Độ sâu mỗi cây, nhỏ để hạn chế quá khớp với 157 mẫu |
| `learning_rate` | 0,03 | Bước học |
| `subsample` | 0,85 | Tỷ lệ mẫu cho mỗi cây |
| `colsample_bytree` | 0,85 | Tỷ lệ đặc trưng cho mỗi cây |
| `reg_alpha` | 0,1 | Điều chuẩn L1 |
| `reg_lambda` | 1,0 | Điều chuẩn L2 |
| `objective` | reg:squarederror | Hàm mất mát bình phương |
| `random_state` | 42 | Cố định để tái lập |

Các giá trị này đặt theo kinh nghiệm, **chưa dò trên Validation**. Đây là một hướng cải thiện.

### 4.5 Tầm quan trọng đặc trưng sau huấn luyện

| Đặc trưng | Tỷ trọng |
|---|---:|
| `trend_forecast` | 0,810 |
| `price_lag_1` | 0,128 |
| `exog_london_price_usd_ton` | 0,029 |
| `exog_london_price_vnd_kg` | 0,009 |
| `price_lag_2` | 0,006 |
| còn lại (18 đặc trưng) | < 0,005 mỗi cái |

Mô hình gần như chỉ dựa vào trend ngoại suy và giá tuần trước.

### 4.6 Dự báo rolling

```
history = Train
for mỗi tuần t trong Validation + Test:
    features = make_stl_features(history, exog[t])
    pred[t]  = model.predict(features)
    history  = history + giá thực tế[t]      # tham số XGBoost không đổi
```

![STL-XGBoost](../NoteBook/images/06_stl_xgboost.png)

---

## 5. So sánh nhanh

| | ARIMA | SARIMA | STL-XGBoost |
|---|---|---|---|
| Số tham số ước lượng | 2 | 3 | 500 cây × ≤ 8 lá |
| Dùng biến ngoại sinh | Không | Không | Có (9) |
| Mùa vụ | Không | Có, không có ý nghĩa | Có, qua `seasonal_forecast` |
| Chọn siêu tham số | Trên Validation | Trên Validation | Chưa |
| MAPE Test | 1,60 % | 1,64 % | 10,29 % |

Kết quả chi tiết xem [evaluation.md](evaluation.md).
