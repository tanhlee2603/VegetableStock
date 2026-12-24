# Tham số, siêu tham số và ngưỡng trong bài

Ba loại "con số" xuất hiện trong ba mô hình, khác nhau về ai quyết định và khi nào:

| Loại | Ai quyết định | Khi nào | Ví dụ trong bài |
|---|---|---|---|
| **Tham số (trọng số)** | Mô hình tự học từ Train | Trong lúc huấn luyện | Hệ số AR của ARIMA; ngưỡng chia và giá trị lá của cây XGBoost |
| **Siêu tham số** | Người làm chọn trước | Trước khi huấn luyện | Bậc (p, d, q); số cây, độ sâu của XGBoost |
| **Ngưỡng quyết định** | Người làm đặt | Khi chọn cấu hình, kiểm định | p-value < 0,05 trong ADF; chọn RMSE Validation thấp nhất |

---

## 1. Ngưỡng dùng chung

| Ngưỡng | Giá trị | Dùng ở đâu | Kết quả |
|---|---|---|---|
| Mức ý nghĩa ADF | α = 0,05 | Chọn bậc sai phân d | p chuỗi gốc = 0,996 > 0,05 → không dừng; p sai phân = 0,000 < 0,05 → dừng → **d = 1** |
| Tiêu chí chọn cấu hình | RMSE trên Validation thấp nhất | ARIMA, SARIMA, STL-XGBoost | Chọn (1,1,0), (0,0,1,52) và cấu hình XGBoost 30 cây |
| Mức ý nghĩa hệ số | p < 0,05 | Đọc summary ARIMA, SARIMA | `ma.S.L52` p = 0,36 → không có ý nghĩa |
| Số tuần lịch sử tối thiểu cho STL | 2 × period = 104 | `make_diff_stl_features` | Tập huấn luyện XGBoost bắt đầu từ tuần 104 → 157 mẫu |
| Nội suy khoảng trống | ≤ 2 tuần | `to_weekly` | Tuần thiếu dài hơn bị bỏ |
| Mốc chia tập | 01/01/2025 và 01/01/2026 | `split_by_time` | 261 / 52 / 21 tuần |

---

## 2. ARIMA(1, 1, 0)

### 2.1 Siêu tham số (chọn trước)

| Siêu tham số | Giá trị | Cách chọn |
|---|---:|---|
| d (bậc sai phân) | 1 | Kiểm định ADF trên Train |
| p (bậc AR) | 1 | Dò 0–3, chọn RMSE Validation thấp nhất |
| q (bậc MA) | 0 | Dò 0–3, chọn RMSE Validation thấp nhất |
| trend | "n" | Không có hằng số vì d > 0 |

Lưới dò: 16 cấu hình (p, q) ∈ {0,1,2,3}². Bốn cấu hình tốt nhất:

| (p, d, q) | AIC train | MAE val | RMSE val |
|---|---:|---:|---:|
| **(1, 1, 0)** | 4.903,6 | 3.346,6 | **4.509,9** |
| (0, 1, 1) | 4.902,7 | 3.360,2 | 4.514,2 |
| (1, 1, 1) | 4.903,7 | 3.381,7 | 4.536,2 |
| (0, 1, 0) | 4.905,1 | 3.360,3 | 4.559,7 |

### 2.2 Tham số (mô hình học được trên Train)

Phương trình: Δy_t = φ₁ · Δy_{t−1} + ε_t, với ε_t ~ N(0, σ²)

| Tham số | Ước lượng | Sai số chuẩn | z | p-value | Khoảng tin cậy 95 % |
|---|---:|---:|---:|---:|---|
| φ₁ (`ar.L1`) | 0,0982 | 0,029 | 3,44 | 0,001 | [0,042 ; 0,154] |
| σ² (`sigma2`) | 8,936 × 10⁶ | 1,33 × 10⁵ | 67,0 | < 0,001 | [8,67 × 10⁶ ; 9,20 × 10⁶] |

Đọc: chỉ khoảng 10 % mức thay đổi của tuần trước được mang sang tuần sau. Mô hình gần với bước ngẫu nhiên, nên kết quả gần Naive.

Chẩn đoán phần dư: Ljung-Box Q = 0,52 (p = 0,47, không còn tự tương quan); Jarque-Bera p < 0,001, độ lệch −5,97, độ nhọn 83 (phần dư không chuẩn, có đuôi rất dày do cú sốc giá).

---

## 3. SARIMA(1, 1, 0)(0, 0, 1, 52)

### 3.1 Siêu tham số

| Siêu tham số | Giá trị | Cách chọn |
|---|---:|---|
| (p, d, q) | (1, 1, 0) | Giữ từ ARIMA tốt nhất |
| s (chu kỳ mùa vụ) | 52 | Dữ liệu tuần, một năm ≈ 52 tuần, trùng `period` của STL |
| P (AR mùa vụ) | 0 | Dò 5 cấu hình, chọn RMSE Validation thấp nhất |
| D (sai phân mùa vụ) | 0 | như trên |
| Q (MA mùa vụ) | 1 | như trên |
| `enforce_stationarity` | False | Ước lượng ổn định với chu kỳ dài |
| `enforce_invertibility` | False | như trên |
| `maxiter` | 200 | Số vòng tối ưu tối đa |

Lưới dò 5 cấu hình (P, D, Q):

| (P, D, Q, 52) | AIC train | MAE val | RMSE val |
|---|---:|---:|---:|
| **(0, 0, 1)** | 3.956,1 | 3.483,1 | **4.568,9** |
| (1, 0, 0) | 3.950,1 | 3.782,5 | 4.923,0 |
| (1, 1, 0) | 2.998,6 | 3.909,5 | 4.979,9 |
| (1, 0, 1) | 3.951,6 | 3.909,4 | 5.074,0 |
| (0, 1, 0) | 3.954,6 | 5.286,9 | 7.669,6 |

Lưu ý (1, 1, 0) có AIC thấp nhất nhưng RMSE Validation kém hơn; đây là lý do chọn theo Validation chứ không theo AIC.

### 3.2 Tham số

Phương trình: Δy_t = φ₁ · Δy_{t−1} + ε_t + Θ₁ · ε_{t−52}

| Tham số | Ước lượng | Sai số chuẩn | z | p-value | Khoảng tin cậy 95 % |
|---|---:|---:|---:|---:|---|
| φ₁ (`ar.L1`) | 0,1257 | 0,029 | 4,36 | < 0,001 | [0,069 ; 0,182] |
| Θ₁ (`ma.S.L52`) | 0,1682 | 0,184 | 0,91 | **0,362** | [−0,193 ; 0,530] |
| σ² (`sigma2`) | 8,936 × 10⁶ | 2,31 × 10⁵ | 38,7 | < 0,001 | [8,48 × 10⁶ ; 9,39 × 10⁶] |

Đọc: Θ₁ có khoảng tin cậy chứa 0, nghĩa là thành phần mùa vụ 52 tuần không đóng góp có ý nghĩa. SARIMA về bản chất là ARIMA cộng thêm nhiễu.

---

## 4. STL-XGBoost

Mô hình dự báo **mức thay đổi giá** Δy_t = y_t − y_{t−1} rồi cộng vào giá tuần trước.

### 4.1 Siêu tham số của STL và đặc trưng

| Siêu tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `period` | 52 | Chu kỳ mùa vụ (tuần) |
| `robust` | True | Dùng trọng số robustness, giảm ảnh hưởng của điểm bất thường lên trend và seasonal |
| Số điểm tính độ dốc trend | 13 | Hồi quy tuyến tính trên 13 tuần cuối của trend để lấy `trend_slope_13` |
| Cửa sổ thay đổi trend | 4 | `trend_chg_4` = trend[t−1] − trend[t−5] |
| Độ trễ phần dư | 1, 4, 52 | `resid_lag_*` |
| Độ trễ thay đổi giá | 1, 2, 4, 13 | `price_diff_lag_*` |
| Cửa sổ trung bình trượt | 4, 13, 52 | `price_minus_ma_*` = y[t−1] − trung bình cửa sổ |
| Cửa sổ thay đổi giá London (trễ t−1) | 1, 4 | `london_vnd_chg_1w_lag1`, `london_vnd_chg_4w_lag1` |
| Tín hiệu giá đóng cửa cuối tuần t−1 (`eow_*`) | — | `london_eow_minus_mean_lag1`, `london_eow_chg_1w_lag1`, `spread_eow_lag1`, `usd_eow_minus_mean_lag1`, `brent_eow_minus_mean_lag1` |
| `start_pos` | 104 | Mẫu huấn luyện đầu tiên, cần ≥ 2 chu kỳ lịch sử |

### 4.2 Siêu tham số của XGBoost

| Siêu tham số | Giá trị | Vai trò | Tác dụng chống quá khớp |
|---|---:|---|---|
| `n_estimators` | 50 | Số cây (số vòng boosting) | Ít cây → mô hình đơn giản |
| `max_depth` | 3 | Độ sâu tối đa mỗi cây (≤ 8 lá) | Giới hạn tương tác sâu |
| `min_child_weight` | 5 | Tổng Hessian tối thiểu ở một lá | Lá phải có đủ mẫu, không bám vài điểm lẻ |
| `learning_rate` (η) | 0,1 | Hệ số co mỗi cây đóng góp | Cân bằng tốc độ học với 50 cây |
| `subsample` | 0,85 | Tỷ lệ mẫu ngẫu nhiên cho mỗi cây | < 1 giảm phương sai |
| `colsample_bytree` | 0,85 | Tỷ lệ đặc trưng cho mỗi cây | Giảm lệ thuộc vào một biến đơn lẻ |
| `reg_alpha` (α) | 0,1 | Điều chuẩn L1 trên giá trị lá | Kéo giá trị lá về 0 |
| `reg_lambda` (λ) | 1,0 | Điều chuẩn L2 trên giá trị lá | Làm trơn giá trị lá |
| `gamma` (γ) | 0 (mặc định) | Độ lợi tối thiểu để tách một nút | |
| `objective` | reg:squarederror | Hàm mất mát bình phương | Tối ưu trực tiếp theo RMSE trên Validation |
| `refit_every` | 13 | Chu kỳ huấn luyện lại khi rolling (tuần) | Cập nhật trọng số cây theo pha thị trường mới |
| `random_state` | 42 | Hạt giống ngẫu nhiên | Tái lập kết quả |

Các giá trị này được **chọn qua dò lưới trên Validation** (tiêu chí RMSE thấp nhất với bộ đặc trưng nhân quả trễ t−1 + cuối tuần t−1).

Hàm mục tiêu mà XGBoost tối thiểu hoá (xem chương lý thuyết 2.3.2):

Obj = Σ loss(y_i, ŷ_i) + Σ_k [ γ·T_k + ½·λ·‖w_k‖² + α·‖w_k‖₁ ]

với T_k số lá và w_k giá trị lá của cây k; loss ở đây là (Δy − Δŷ)².

### 4.3 Tham số (mô hình học được)

XGBoost không có vài hệ số như ARIMA mà có **50 cây**, mỗi cây tối đa 8 lá (độ sâu 3) trên **25 đặc trưng** (chỉ dùng dữ liệu đến hết tuần t−1). Tham số học được gồm:

| Thành phần | Mô tả | Số lượng |
|---|---|---|
| Đặc trưng chia tại mỗi nút | Biến nào được dùng để rẽ nhánh | ≤ 7 nút × 50 cây |
| **Ngưỡng chia** (split threshold) | Giá trị so sánh tại nút, ví dụ `spread_eow_lag1 ≤ −12.000` | ≤ 7 × 50 |
| Giá trị lá (leaf weight) | Số cộng vào dự báo Δŷ khi mẫu rơi vào lá đó, nhân với η | ≤ 8 × 50 |

Dự báo Δŷ = giá trị khởi tạo + η · Σ (giá trị lá mà mẫu rơi vào ở mỗi cây); giá dự báo = y_{t−1} + Δŷ.

Tóm tắt bằng **tầm quan trọng đặc trưng** (trên tập Train 2020–2024):

| Đặc trưng | Tầm quan trọng |
|---|---:|
| `spread_eow_lag1` | 0,1510 |
| `usd_eow_minus_mean_lag1` | 0,0852 |
| `london_eow_minus_mean_lag1` | 0,0812 |
| `london_eow_chg_1w_lag1` | 0,0763 |
| `price_minus_ma_52` | 0,0617 |
| `price_diff_lag_1` | 0,0594 |
| `temp_mean_lag1` | 0,0575 |
| `price_diff_lag_4` | 0,0558 |
| `spread_lag_1` | 0,0496 |
| `price_minus_ma_4` | 0,0385 |
| `resid_lag_1` | 0,0376 |
| `price_diff_lag_2` | 0,0362 |
| `usd_vnd_chg_1w_lag1` | 0,0291 |
| 10 đặc trưng khác (`price_diff_lag_13`, `trend_slope_13`, `london_vnd_chg_1w_lag1`, `seasonal_diff`, `resid_lag_4`, `price_minus_ma_13`, `resid_lag_52`, `london_vnd_chg_4w_lag1`, `precip_sum_lag1`, `brent_eow_minus_mean_lag1`) | 0,0063–0,0277 |
| 2 đặc trưng không được dùng (`trend_chg_4`, `brent_chg_1w_lag1`) | 0,0000 |

Đọc: 4 đặc trưng có tầm quan trọng cao nhất đều là tín hiệu giá đóng cửa cuối tuần t−1 (`spread_eow_lag1`, `usd_eow_minus_mean_lag1`, `london_eow_minus_mean_lag1`, `london_eow_chg_1w_lag1`), chiếm tổng cộng ~39,4 %. Các đặc trưng nội địa trễ và STL đóng góp phần lớn phần còn lại.

---

## 5. Tham số nào đang gây vấn đề

| Mô hình | Vấn đề quan sát được | Tham số liên quan | Nên làm |
|---|---|---|---|
| ARIMA | ≈ Naive | φ₁ nhỏ (0,098) | Chuỗi gần bước ngẫu nhiên, ARIMA đơn biến không cải thiện được nhiều; chấp nhận làm baseline |
| SARIMA | Kém ARIMA | Θ₁ không có ý nghĩa (p = 0,36) | Bỏ thành phần mùa vụ, hoặc thử s khác 52 |
| STL-XGBoost | Chỉ có 157 mẫu đầu vào khi gộp trung bình 5 tỉnh | `start_pos` = 104, tổng hợp trung bình vùng | Thử mô hình Global Panel theo từng tỉnh để tăng lên ~600–700 mẫu |
| STL-XGBoost | `trend_chg_4` và `brent_chg_1w_lag1` không được dùng; STL tách trên thang cộng | `STL(y)` cộng, `period = 52` | Có thể bỏ 2 đặc trưng bằng 0 hoặc thử tách STL trên `log(y)` |

Nguyên tắc tinh chỉnh: thay đổi siêu tham số → huấn luyện lại trên Train → đo trên Validation → chọn cấu hình tốt nhất → báo cáo một lần duy nhất trên Test.
