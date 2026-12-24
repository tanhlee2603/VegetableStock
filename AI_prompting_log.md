# AI prompting log - Nguyen Huu Hiep

# Tiểu luận dự báo giá cà phê Robusta

Dec 24, 2026 · @Hiệp

| STT | Ngày | Prompt (tóm tắt) | AI đã làm gì trong việc xây dựng ARIMA/SARIMA |
| --- | --- | --- | --- |
| 1 | 2026-12-10 | Kiểm tra phần ARIMA và SARIMA | Đọc notebook và xác nhận hai phần này còn trống |
| 2 | 2026-12-10 | Hoàn thiện ARIMA và SARIMA | Viết code ARIMA: kiểm định ADF để chọn d = 1, grid search p, q ∈ {0, 1, 2, 3} (16 cấu hình), chọn cấu hình theo RMSE trên Validation |
| 3 | 2026-12-10 |  | Viết code SARIMA: giữ (p, d, q) = (1, 1, 0), grid search (P, D, Q) với chu kỳ s = 52 (5 cấu hình), chọn theo RMSE trên Validation |
| 4 | 2026-12-10 |  | Viết code đánh giá rolling one-step-ahead cho ARIMA và SARIMA (tham số cố định sau Train, thêm giá thực tế mỗi tuần), tính MAE, RMSE, MAPE và so với Naive |
| 5 | 2026-12-11 | Cập nhật tiểu luận theo repo mới, có so sánh ARIMA/SARIMA với Naive | Tự tính kiểm định Diebold-Mariano (h = 1, hiệu chỉnh Harvey-Leybourne-Newbold) cho ARIMA và SARIMA so với Naive từ file dự báo CSV: mọi p ≥ 0,28 |
| 6 | 2026-12-12 | Thêm kiểm định ADF làm trên EViews | Viết phần diễn giải kết quả ADF (giá gốc p = 0,8849; sai phân bậc 1 p = 0,0000) để giải thích việc chọn d = 1 |
