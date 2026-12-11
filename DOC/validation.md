# Chiến lược kiểm chứng (Validation)

Tài liệu mô tả cách chia dữ liệu, cách chọn mô hình và các biện pháp tránh rò rỉ thông tin tương lai, để kết quả trên Test phản ánh đúng khả năng dự báo thực tế.

## 1. Chia dữ liệu theo thời gian

Không dùng `train_test_split` xáo trộn, vì với chuỗi thời gian việc xáo trộn đưa thông tin tương lai vào tập huấn luyện.

| Tập | Thời gian | Số tuần | Dùng để |
|---|---|---:|---|
| Train | 03/01/2020 → 27/12/2024 | 261 | Ước lượng tham số; phân rã STL; xây tập huấn luyện XGBoost |
| Validation | 03/01/2025 → 26/12/2025 | 52 | Chọn cấu hình ARIMA, SARIMA; đánh giá STL-XGBoost |
| Test | 02/01/2026 → 22/05/2026 | 21 | Báo cáo kết quả cuối, **không** dùng để chọn bất cứ thứ gì |

![Chia tập](../NoteBook/images/02_chia_tap.png)

Ba tập ứng với ba tình huống thị trường khác nhau:

| Tập | Tình huống | Ý nghĩa kiểm chứng |
|---|---|---|
| Train | Giá tăng dài hạn 2020–2024, có cú sốc 4–5/2024 | Mô hình học được xu hướng và nhìn thấy một cú sốc |
| Validation | Dao động mạnh quanh đỉnh 90.000–135.000 | Chọn cấu hình trên giai đoạn khó |
| Test | Giảm dần từ 101.000 về 86.000 | Kiểm tra khả năng theo kịp xu hướng đổi chiều |

## 2. Quy tắc chọn mô hình

| Mô hình | Siêu tham số | Cách chọn |
|---|---|---|
| ARIMA | d | Kiểm định ADF trên **Train** |
| | (p, q) | Dò 16 cấu hình, fit trên Train, chọn RMSE thấp nhất trên **Validation** |
| SARIMA | (P, D, Q) | Dò 5 cấu hình, fit trên Train, chọn RMSE thấp nhất trên **Validation** |
| STL-XGBoost | 8 siêu tham số chính | Dò lưới 1.152 cấu hình trên **Validation** (chọn RMSE thấp nhất); Test chỉ báo cáo |

AIC trên Train chỉ để tham khảo, không dùng để chọn, vì AIC đo độ khớp trong mẫu còn mục tiêu là sai số ngoài mẫu.

## 3. Dự báo một bước rolling

Mô phỏng đúng tình huống sử dụng thực tế: cuối mỗi tuần đã biết giá tuần đó, cần dự báo tuần sau.

```mermaid
sequenceDiagram
    participant H as Lịch sử
    participant M as Mô hình (tham số cố định)
    loop mỗi tuần t trong Validation + Test
        H->>M: lịch sử đến t−1 (+ ngoại sinh tuần t với STL-XGBoost)
        M-->>M: dự báo ŷ(t)
        Note over H: quan sát giá thực tế y(t)
        H->>H: thêm y(t) vào lịch sử
    end
```

| Mô hình | Cách cập nhật lịch sử | Huấn luyện lại? |
|---|---|---|
| ARIMA, SARIMA | `res.append(y_new, refit=False)`: cập nhật trạng thái, giữ nguyên hệ số | Không |
| STL-XGBoost | Thêm giá và ngoại sinh thực tế vào lịch sử, phân rã STL lại, tính đặc trưng mới, dự báo Δy rồi cộng giá tuần trước | Không (có tùy chọn `refit_every`, chưa dùng) |

Cả ba mô hình dùng cùng cơ chế nên chỉ số so sánh được với nhau.

## 4. Biện pháp tránh rò rỉ dữ liệu

| Nguy cơ | Biện pháp |
|---|---|
| Thống kê điền khuyết lấy từ toàn bộ dữ liệu | Chỉ dùng trung vị của tập Train |
| Biến `domestic_london_price_gap_vnd_kg` tính từ giá mục tiêu | Loại khỏi tập biến đầu vào |
| STL dùng LOESS hai phía, nhìn được cả tương lai | STL cho mẫu tuần t chỉ chạy trên `y[:t]` (`build_diff_causal_dataset`, `make_diff_stl_features`) |
| Thay đổi giá trễ, giá trừ trung bình trượt dùng dữ liệu tuần t | Tất cả tính trên lịch sử đến t−1; nhãn Δy_t chỉ dùng để huấn luyện |
| Chọn cấu hình bằng Test | Mọi lựa chọn chỉ dựa vào Train và Validation |
| Kết quả phụ thuộc ngẫu nhiên | `random_state = 42` cho XGBoost |

**Điểm còn mở:** biến ngoại sinh của STL-XGBoost dùng giá trị **cùng tuần t**. Với giá London và tỷ giá điều này chấp nhận được (có gần như tức thời), với thời tiết thì tuần t chưa biết tại thời điểm dự báo. Khi triển khai thực tế cần dùng giá trị trễ hoặc dự báo riêng.

## 5. Tái lập kết quả

- Chạy lại toàn bộ notebook cho cùng bảng kết quả trên macOS (Python 3.13, statsmodels 0.15, xgboost 3.4) và Google Colab.
- ARIMA, SARIMA tái lập chính xác. STL-XGBoost lệch nhỏ giữa máy do phiên bản `xgboost` (Test MAE 1.249 trên máy này, 1.273 trên máy khác), không đổi kết luận.
