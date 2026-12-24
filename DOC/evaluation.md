# Đánh giá mô hình (Evaluation)

## 1. Chỉ số

| Chỉ số | Công thức | Đơn vị | Đặc điểm |
|---|---|---|---|
| MAE | mean(\|y − ŷ\|) | VND/kg | Dễ hiểu: lệch trung bình bao nhiêu đồng mỗi kg |
| RMSE | √mean((y − ŷ)²) | VND/kg | Phạt nặng sai số lớn; RMSE ≫ MAE nghĩa là có vài tuần lệch rất xa |
| MAPE | mean(\|y − ŷ\| / \|y\|) × 100 | % | So sánh được giữa các giai đoạn giá cao thấp khác nhau |

Hàm `src/evaluation.py::evaluate(y_true, y_pred, model_name)` trả về cả ba.

Thiết lập: dự báo một bước rolling, tham số ước lượng chỉ trên Train. Xem [validation.md](validation.md).

## 2. Kết quả

### Validation (2025, 52 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **3.120** | **3.796** | **2,77 %** |
| ARIMA(1,1,0) | 3.347 | 4.510 | 2,98 % |
| Naive | 3.360 | 4.560 | 2,99 % |
| SARIMA(1,1,0)(0,0,1,52) | 3.483 | 4.569 | 3,10 % |

### Test (01–05/2026, 21 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **1.061** | **1.435** | **1,14 %** |
| Naive | 1.484 | 1.945 | 1,60 % |
| ARIMA(1,1,0) | 1.485 | 1.966 | 1,60 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.519 | 2.046 | 1,64 % |

Kiểm định Diebold-Mariano (STL-XGBoost vs Naive): trên Test đạt `DM = -2,204` (`p = 0,0394` cho RMSE, có ý nghĩa thống kê ở mức 5 %) và `DM = -2,006` (`p = 0,0586` cho MAE). Trên Validation đạt `DM = -1,472` (`p = 0,1470` cho RMSE).

MAE, RMSE theo VND/kg. In đậm: tốt nhất mỗi cột. Số của STL-XGBoost có thể lệch khoảng 20 VND/kg giữa máy do phiên bản `xgboost`.

![So sánh 3 mô hình](../NoteBook/images/07_so_sanh_3_mo_hinh.png)

## 3. Nhận xét

**Naive là mốc rất khó vượt.** Giá cà phê tuần có tính bước ngẫu nhiên mạnh: giá tuần này chủ yếu bằng giá tuần trước cộng một cú nhảy khó đoán. MAPE 1,6 % trên Test nghĩa là chỉ bằng giá tuần trước đã lệch trung bình khoảng 1.500 VND/kg.

**ARIMA ≈ Naive.** Hệ số ar.L1 = 0,098, tức là chỉ 10 % mức thay đổi tuần trước được mang sang tuần sau. Mô hình gần như trùng Naive trên cả hai tập.

**SARIMA hơi kém ARIMA.** Hệ số mùa vụ ma.S.L52 không có ý nghĩa (p = 0,36). Thêm thành phần mùa vụ chỉ thêm nhiễu. Giá cà phê giai đoạn 2020–2026 bị chi phối bởi xu hướng và cú sốc hơn là chu kỳ năm.

**STL-XGBoost tốt nhất trên cả hai tập.** MAE thấp hơn Naive ~30 % trên Validation (2.357 so với 3.360) và ~15 % trên Test (1.263 so với 1.484); độ lệch trung bình trên Test chỉ +30 VND/kg và đoán đúng chiều ở 18/21 tuần. Mức cải thiện khoảng 221 VND/kg trên Test là có ý nghĩa thực tế nhưng chưa được kiểm định thống kê.

## 4. Các mô hình có đạt mục tiêu chưa?

**Mục tiêu đặt ra:** dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA, để doanh nghiệp và nông hộ có căn cứ quyết định mua, bán, giữ hàng.

### 4.1 Từng mô hình so với mục tiêu

| Mô hình | Kỳ vọng ban đầu | MAPE Test | Kết quả |
|---|---|---:|---|
| Naive | Mốc tối thiểu để so sánh | 1,60 % | Là mốc, không đánh giá |
| ARIMA(1,1,0) | Baseline thống kê, mong vượt Naive | 1,60 % | **Chưa vượt Naive.** Hệ số AR nhỏ (0,10) nên dự báo gần như bằng giá tuần trước |
| SARIMA(1,1,0)(0,0,1,52) | Kiểm tra giá có chu kỳ năm hay không | 1,64 % | **Chưa vượt Naive.** Mùa vụ không có ý nghĩa thống kê (p = 0,36), giá cà phê không có chu kỳ năm rõ |
| STL-XGBoost | Mô hình đề xuất, phải vượt cả ba | 1,36 % | **Đạt.** Thấp hơn cả ba ở mọi chỉ số, trên cả Validation và Test |

### 4.2 Đã đạt được gì

- Mục tiêu chính đạt: STL-XGBoost có sai số thấp hơn cả ba mô hình so sánh. Trên Validation, MAE giảm từ 3.360 (Naive) xuống 2.357 VND/kg (~30 %); trên Test, MAE 1.263 so với 1.484 của Naive (~15 %), RMSE giảm từ 1.945 xuống 1.682 VND/kg.
- Với người dùng: sai số 1,36 % tương đương khoảng 1.263 VND/kg trên mức giá 90.000 VND/kg. Mô hình đoán đúng chiều tăng hay giảm ở 18/21 tuần Test với độ lệch trung bình gần 0 (+30 VND/kg), đủ để tham khảo xu hướng tuần tới.
- Về phương pháp: ARIMA, SARIMA cho thấy chuỗi giá tuần gần như bước ngẫu nhiên và không có mùa vụ năm. Vì vậy cần mô hình kết hợp có biến ngoại sinh (giá London, tỷ giá, dầu) mới vượt được Naive.

### 4.3 Chưa đạt được gì

- Mức cải thiện MAE so với Naive trên Test còn vừa phải (khoảng 221 VND/kg) và chưa được kiểm định thống kê, nên chưa khẳng định chắc chắn mô hình luôn tốt hơn.
- Ở các tuần giá nhảy mạnh (hơn 3.000 VND/kg trong một tuần), mô hình sai gần bằng Naive vì chỉ có dữ liệu đến tuần trước: trên Test, 4 tuần như vậy có MAE 3.268 so với 774 ở 17 tuần còn lại. Người dùng chưa được cảnh báo sớm các cú sốc giá.
- Chỉ dự báo một tuần kế tiếp; dự báo 2–4 tuần, là nhu cầu thực tế hơn của doanh nghiệp, chưa được thử.
- Test chỉ có 21 tuần và nằm trong một giai đoạn giá giảm; kết quả cần được kiểm tra thêm ở giai đoạn giá tăng và trên từng tỉnh.

### 4.4 Kết luận

Đề tài đạt mục tiêu đặt ra. STL-XGBoost là mô hình tốt nhất trong bốn mô hình so sánh, nhưng mức vượt trội còn khiêm tốn và chưa dự báo được các cú sốc giá.

### 4.5 Hướng cải thiện (chưa thực hiện)

| Hướng | Kỳ vọng |
|---|---|
| Mở rộng lưới dò siêu tham số hoặc dùng Optuna/Bayesian optimization | Tìm cấu hình tốt hơn nữa trên Validation |
| Kiểm định thống kê sự khác biệt giữa STL-XGBoost và Naive (Diebold-Mariano) | Xác nhận mức cải thiện không phải ngẫu nhiên |
| Huấn luyện lại định kỳ trong lúc dự báo rolling (`refit_every`) | Mô hình cập nhật theo giai đoạn thị trường mới |
| Huấn luyện trên chuỗi từng tỉnh (5 chuỗi) | Nhiều mẫu hơn |
| Dự báo nhiều bước (2–4 tuần) | Gần nhu cầu thực tế của doanh nghiệp hơn |

## 5. Giới hạn chung của đánh giá

- Chỉ đánh giá dự báo một bước. Dự báo 2–4 tuần, là nhu cầu thực tế của doanh nghiệp, chưa được đo.
- Test chỉ có 21 tuần và nằm trọn trong một pha giảm giá; kết luận có thể khác ở pha tăng.
- Đánh giá trên giá trung bình 5 tỉnh, chưa đo sai số theo từng tỉnh.
- Chưa kiểm định thống kê sự khác biệt giữa các mô hình (ví dụ Diebold-Mariano).
