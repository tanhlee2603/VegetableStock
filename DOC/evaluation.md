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
| Naive | 3.360 | 4.560 | 2,99 % |
| ARIMA(1,1,0) | **3.347** | **4.510** | **2,98 %** |
| SARIMA(1,1,0)(0,0,1,52) | 3.483 | 4.569 | 3,10 % |
| STL-XGBoost | 5.039 | 6.188 | 4,31 % |

### Test (01–05/2026, 21 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Naive | **1.484** | **1.945** | **1,60 %** |
| ARIMA(1,1,0) | 1.485 | 1.966 | 1,60 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.519 | 2.046 | 1,64 % |
| STL-XGBoost | 9.540 | 9.903 | 10,29 % |

MAE, RMSE theo VND/kg. In đậm: tốt nhất mỗi cột.

![So sánh 3 mô hình](../NoteBook/images/07_so_sanh_3_mo_hinh.png)

## 3. Nhận xét

**Naive là mốc rất khó vượt.** Giá cà phê tuần có tính bước ngẫu nhiên mạnh: giá tuần này chủ yếu bằng giá tuần trước cộng một cú nhảy khó đoán. MAPE 1,6 % trên Test nghĩa là chỉ bằng giá tuần trước đã lệch trung bình khoảng 1.500 VND/kg.

**ARIMA ≈ Naive.** Hệ số ar.L1 = 0,098, tức là chỉ 10 % mức thay đổi tuần trước được mang sang tuần sau. Mô hình gần như trùng Naive trên cả hai tập.

**SARIMA hơi kém ARIMA.** Hệ số mùa vụ ma.S.L52 không có ý nghĩa (p = 0,36). Thêm thành phần mùa vụ chỉ thêm nhiễu. Giá cà phê giai đoạn 2020–2026 bị chi phối bởi xu hướng và cú sốc hơn là chu kỳ năm.

**STL-XGBoost chưa vượt baseline.** Sai số lớn hơn 3 lần ARIMA trên Validation và hơn 6 lần trên Test.

## 4. Phân tích lỗi STL-XGBoost

### 4.1 Hướng lệch

| Tập | Sai số trung bình (ŷ − y) | Diễn giải |
|---|---:|---|
| Validation | −1.609 VND/kg | Dự báo thấp hơn thực tế, bỏ lỡ hai đợt tăng tháng 3 và tháng 9/2025 |
| Test | +9.540 VND/kg | Dự báo cao hơn thực tế ở **toàn bộ 21/21 tuần** |

Trên Test, MAE ≈ RMSE (9.540 so với 9.903) nghĩa là sai số gần như đều nhau mọi tuần, là **lệch hệ thống** chứ không phải vài tuần bất thường.

### 4.2 Sai số từng tuần trên Test

| Tuần | Thực tế | Dự báo | Sai số |
|---|---:|---:|---:|
| 02/01/2026 | 97.379 | 109.481 | +12.102 |
| 30/01/2026 | 101.422 | 112.899 | +11.477 |
| 13/02/2026 | 96.932 | 101.367 | +4.435 |
| 20/03/2026 | 91.395 | 101.318 | +9.923 |
| 17/04/2026 | 86.782 | 95.953 | +9.171 |
| 22/05/2026 | 85.989 | 96.826 | +10.837 |

Sai số nhỏ nhất (tháng 2) rơi vào lúc giá tạm ngừng giảm; sai số lớn khi giá đang giảm.

### 4.3 Nguyên nhân

| Quan sát | Hệ quả |
|---|---|
| `trend_forecast` chiếm 81 % tầm quan trọng đặc trưng, được ngoại suy tuyến tính từ 13 tuần cuối | Khi xu hướng đổi chiều, trend ngoại suy vẫn kéo dài hướng cũ; mô hình bám theo |
| Chỉ 157 mẫu huấn luyện (2022–2024), giá đi từ 39.000 lên 133.000, hầu hết là giai đoạn tăng | Cây quyết định không ngoại suy ngoài khoảng đã thấy và có rất ít mẫu về giai đoạn giảm kéo dài |
| Nhãn là mức giá tuyệt đối | Mô hình học "mức giá" theo từng vùng giá trị, không học "quy luật thay đổi" |
| STL phân rã lại trên lịch sử mới mỗi tuần | Phân phối đặc trưng lúc dự báo khác lúc huấn luyện |
| Biến ngoại sinh và phần dư STL có tầm quan trọng gần 0 | Thông tin thị trường (London, tỷ giá) gần như không được dùng dù tương quan với giá rất cao (0,977) |

### 4.4 Hướng cải thiện (chưa thực hiện)

| Hướng | Kỳ vọng |
|---|---|
| Dự báo **mức thay đổi** giá (y_t − y_{t−1}) rồi cộng lại giá tuần trước | Bỏ lệch hệ thống; mô hình chỉ cần học phần nhảy |
| Dò siêu tham số XGBoost trên Validation (số cây, độ sâu, learning rate) | Giảm quá khớp với 157 mẫu |
| Bỏ hoặc giảm trọng số `trend_forecast`, thêm `london_chg` (thay đổi giá London) | Buộc mô hình dùng tín hiệu thị trường |
| Tăng số mẫu: giảm `start_pos`, hoặc huấn luyện trên chuỗi từng tỉnh (5 chuỗi) | Nhiều mẫu hơn, nhiều giai đoạn giá hơn |
| Thử chu kỳ STL khác 52 | Kiểm tra lại giả thuyết mùa vụ năm |

## 5. Giới hạn chung của đánh giá

- Chỉ đánh giá dự báo một bước. Dự báo 2–4 tuần, là nhu cầu thực tế của doanh nghiệp, chưa được đo.
- Test chỉ có 21 tuần và nằm trọn trong một pha giảm giá; kết luận có thể khác ở pha tăng.
- Đánh giá trên giá trung bình 5 tỉnh, chưa đo sai số theo từng tỉnh.
- Chưa kiểm định thống kê sự khác biệt giữa các mô hình (ví dụ Diebold-Mariano).
