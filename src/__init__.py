"""Mã nguồn cho đề tài dự báo giá cà phê Robusta.

- data_processing: nạp, làm sạch, điền khuyết, loại trùng, chuyển sang tuần, chia tập.
- evaluation: hàm đánh giá MAE, RMSE, MAPE.
- arima_sarima: kiểm định ADF, dự báo một bước, dò lưới ARIMA và SARIMA.
- stl_xgboost: tạo đặc trưng từ STL, xây tập huấn luyện nhân quả, mô hình và dự báo rolling.
"""
