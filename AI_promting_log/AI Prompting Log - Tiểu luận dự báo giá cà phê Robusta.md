# Nhật ký sử dụng AI (AI Prompting Log)

## Tiểu luận: Dự báo giá cà phê Robusta

- **Người thực hiện:** Nguyễn Đức Bình
- **Ngày cập nhật:** 24/12/2026
- **Nội dung chính:** Xây dựng, tối ưu và đánh giá mô hình ARIMA / SARIMA

---

| STT | Ngày | Prompt (tóm tắt) | AI đã làm gì trong việc xây dựng ARIMA/SARIMA |
| :---: | :---: | :--- | :--- |
| 1 | 2026-12-10 | Kiểm tra phần ARIMA và SARIMA | Đọc notebook và xác nhận hai phần này còn trống. |
| 2 | 2026-12-10 | Hoàn thiện ARIMA và SARIMA | Viết code ARIMA: kiểm định ADF để chọn $d = 1$, grid search $p, q \in \{0, 1, 2, 3\}$ (16 cấu hình), chọn cấu hình tối ưu theo RMSE trên tập Validation. |
| 3 | 2026-12-10 | Hoàn thiện ARIMA và SARIMA *(tiếp theo - phần SARIMA)* | Viết code SARIMA: giữ cố định $(p, d, q) = (1, 1, 0)$, grid search $(P, D, Q)$ với chu kỳ mùa vụ $s = 52$ (5 cấu hình), chọn cấu hình tối ưu theo RMSE trên tập Validation. |
| 4 | 2026-12-10 | Hoàn thiện ARIMA và SARIMA *(tiếp theo - phần đánh giá)* | Viết code đánh giá rolling one-step-ahead cho ARIMA và SARIMA (tham số cố định sau tập Train, cập nhật thêm giá thực tế mỗi tuần), tính các chỉ số MAE, RMSE, MAPE và so sánh với mô hình Naive. |
| 5 | 2026-12-11 | Cập nhật tiểu luận theo repo mới, có so sánh ARIMA/SARIMA với Naive | Tự tính kiểm định Diebold-Mariano ($h = 1$, hiệu chỉnh Harvey-Leybourne-Newbold) cho ARIMA và SARIMA so với Naive từ file dự báo CSV: tất cả đều cho kết quả $p \ge 0,28$. |
| 6 | 2026-12-12 | Thêm kiểm định ADF làm trên EViews | Viết phần diễn giải kết quả kiểm định ADF (chuỗi giá gốc $p = 0,8849$; chuỗi sai phân bậc 1 $p = 0,0000$) để giải thích cơ sở chọn $d = 1$. |