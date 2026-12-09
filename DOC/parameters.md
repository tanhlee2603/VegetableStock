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
| Tiêu chí chọn cấu hình | RMSE trên Validation thấp nhất | ARIMA, SARIMA | Chọn (1,1,0) và (0,0,1,52) |
| Mức ý nghĩa hệ số | p < 0,05 | Đọc summary ARIMA, SARIMA | `ma.S.L52` p = 0,36 → không có ý nghĩa |
| Số tuần lịch sử tối thiểu cho STL | 2 × period = 104 | `make_stl_features` | Tập huấn luyện XGBoost bắt đầu từ tuần 104 → 157 mẫu |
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

### 4.1 Siêu tham số của STL

| Siêu tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `period` | 52 | Chu kỳ mùa vụ (tuần) |
| `robust` | True | Dùng trọng số robustness, giảm ảnh hưởng của điểm bất thường lên trend và seasonal |
| Số điểm ngoại suy trend | 13 | Hồi quy tuyến tính trên 13 tuần cuối của trend để lấy `trend_forecast` |
| Độ trễ phần dư | 1, 4, 52 | `resid_lag_*` |
| Độ trễ giá | 1, 2, 4, 13, 26, 52 | `price_lag_*` |
| Cửa sổ trung bình trượt | 4, 13, 52 | `price_roll_mean_*` |
| `start_pos` | 104 | Mẫu huấn luyện đầu tiên, cần ≥ 2 chu kỳ lịch sử |

### 4.2 Siêu tham số của XGBoost

| Siêu tham số | Giá trị | Vai trò | Tác dụng chống quá khớp |
|---|---:|---|---|
| `n_estimators` | 500 | Số cây (số vòng boosting) | Nhiều cây hơn → khớp hơn; nên kết hợp early stopping |
| `max_depth` | 3 | Độ sâu tối đa mỗi cây | Nhỏ → cây đơn giản, ít quá khớp |
| `learning_rate` (η) | 0,03 | Hệ số co mỗi cây đóng góp | Nhỏ → học chậm, ổn định hơn |
| `subsample` | 0,85 | Tỷ lệ mẫu ngẫu nhiên cho mỗi cây | < 1 giảm phương sai |
| `colsample_bytree` | 0,85 | Tỷ lệ đặc trưng cho mỗi cây | < 1 giảm phụ thuộc vào vài đặc trưng |
| `reg_alpha` (α) | 0,1 | Điều chuẩn L1 trên giá trị lá | Kéo giá trị lá về 0 |
| `reg_lambda` (λ) | 1,0 | Điều chuẩn L2 trên giá trị lá | Làm trơn giá trị lá |
| `gamma` (γ) | 0 (mặc định) | Độ lợi tối thiểu để tách một nút | Tăng → ít tách hơn |
| `min_child_weight` | 1 (mặc định) | Tổng Hessian tối thiểu ở một lá | Tăng → lá phải có đủ mẫu |
| `objective` | reg:squarederror | Hàm mất mát bình phương | |
| `random_state` | 42 | Hạt giống ngẫu nhiên | Tái lập kết quả |

Các giá trị này **đặt theo kinh nghiệm, chưa dò trên Validation**.

Hàm mục tiêu mà XGBoost tối thiểu hoá (xem chương lý thuyết 2.3.2):

Obj = Σ loss(y_i, ŷ_i) + Σ_k [ γ·T_k + ½·λ·‖w_k‖² + α·‖w_k‖₁ ]

với T_k số lá và w_k giá trị lá của cây k.

### 4.3 Tham số (mô hình học được)

XGBoost không có vài hệ số như ARIMA mà có **500 cây**, mỗi cây tối đa 8 lá (độ sâu 3). Tham số học được gồm:

| Thành phần | Mô tả | Số lượng |
|---|---|---|
| Đặc trưng chia tại mỗi nút | Biến nào được dùng để rẽ nhánh | ≤ 7 nút × 500 cây |
| **Ngưỡng chia** (split threshold) | Giá trị so sánh tại nút, ví dụ `trend_forecast ≤ 95.000` | ≤ 7 × 500 |
| Giá trị lá (leaf weight) | Số cộng vào dự báo khi mẫu rơi vào lá đó, nhân với η | ≤ 8 × 500 |

Dự báo = giá trị khởi tạo + η · Σ (giá trị lá mà mẫu rơi vào ở mỗi cây).

Vì có hàng nghìn tham số, người ta không đọc từng ngưỡng mà tóm tắt bằng **tầm quan trọng đặc trưng** (tần suất và độ lợi khi đặc trưng được dùng để chia):

| Đặc trưng | Tầm quan trọng |
|---|---:|
| `trend_forecast` | 0,810 |
| `price_lag_1` | 0,128 |
| `exog_london_price_usd_ton` | 0,029 |
| `exog_london_price_vnd_kg` | 0,009 |
| `price_lag_2` | 0,006 |
| `resid_lag_52` | 0,003 |
| `price_lag_13` | 0,002 |
| `price_roll_mean_52` | 0,002 |
| 15 đặc trưng còn lại | < 0,002 mỗi cái |

Đọc: 81 % các quyết định chia dựa vào `trend_forecast`. Mô hình gần như là "ngoại suy trend rồi chỉnh theo giá tuần trước".

---

## 5. Tham số nào đang gây vấn đề và cách tinh chỉnh

| Mô hình | Vấn đề quan sát được | Tham số liên quan | Cách tinh chỉnh |
|---|---|---|---|
| ARIMA | ≈ Naive | φ₁ nhỏ (0,098) | Chuỗi gần bước ngẫu nhiên, ARIMA đơn biến không cải thiện được nhiều; chấp nhận làm baseline |
| SARIMA | Kém ARIMA | Θ₁ không có ý nghĩa (p = 0,36) | Bỏ thành phần mùa vụ, hoặc thử s khác 52 |
| STL-XGBoost | Quá khớp: Val MAPE 4,3 %, Test 10,3 % | `n_estimators` 500 không có early stopping; `max_depth` 3 với 157 mẫu | Early stopping trên Validation; dò `n_estimators`, `max_depth`, `learning_rate` |
| STL-XGBoost | Lệch hệ thống +9.500 trên Test | `trend_forecast` chiếm 81 %; nhãn là mức giá | Đổi nhãn sang mức thay đổi giá; bỏ hoặc thay `trend_forecast` bằng độ dốc trend |
| STL-XGBoost | Biến ngoại sinh gần như không dùng | `colsample_bytree` 0,85 vẫn để `trend_forecast` xuất hiện hầu hết cây | Giảm `colsample_bytree`, thêm đặc trưng thay đổi của London (`london_chg`) |

Nguyên tắc tinh chỉnh: thay đổi siêu tham số → huấn luyện lại trên Train → đo trên Validation → chọn cấu hình tốt nhất → báo cáo một lần duy nhất trên Test.
