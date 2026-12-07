<div align="center">

# ☕ Dự báo giá cà phê Robusta tại Việt Nam

### Ứng dụng các mô hình học máy kết hợp trong dự báo biến động giá cà phê Robusta<br>hỗ trợ ra quyết định kinh doanh tại Việt Nam

**Hướng chính: AI dự đoán** · Dữ liệu 2020–2026 · 5 tỉnh Tây Nguyên · 3 mô hình: ARIMA · SARIMA · STL-XGBoost

<img src="DOC/images/01_gia_theo_tinh.png" width="850" alt="Giá cà phê Robusta theo tỉnh 2020–2026">

</div>

---

## Mục lục

<table>
<tr>
<td valign="top" width="50%">

**Phần A. Đăng ký đề tài**

1. [Tên đề tài](#1-tên-đề-tài)
2. [Hướng chính](#2-hướng-chính)
3. [Người sử dụng và vấn đề](#3-người-sử-dụng-và-vấn-đề)
4. [Mục tiêu](#4-mục-tiêu)
5. [Dữ liệu](#5-dữ-liệu)
6. [Phạm vi](#6-phạm-vi)
7. [Phương pháp](#7-phương-pháp)
8. [Sản phẩm](#8-sản-phẩm)
9. [Đánh giá](#9-đánh-giá)
10. [Kế hoạch và rủi ro](#10-kế-hoạch-và-rủi-ro)

</td>
<td valign="top" width="50%">

**Phần B. Báo cáo**

11. [Báo cáo vấn đề và phạm vi](#11-báo-cáo-vấn-đề-và-phạm-vi)
12. [Dữ liệu mẫu và mô tả](#12-dữ-liệu-mẫu-và-mô-tả)
13. [Mã nguồn](#13-mã-nguồn)
14. [Hướng dẫn cài đặt và chạy](#14-hướng-dẫn-cài-đặt-và-chạy)
15. [Demo](#15-demo)
16. [Kết quả so sánh với baseline](#16-kết-quả-so-sánh-với-baseline)
17. [Phân tích lỗi và giới hạn](#17-phân-tích-lỗi-và-giới-hạn)

</td>
</tr>
</table>

---

# Phần A. Đăng ký đề tài

## 1. Tên đề tài

**Ứng dụng các mô hình học máy kết hợp trong dự báo biến động giá cà phê Robusta hỗ trợ ra quyết định kinh doanh tại Việt Nam.**

| Thành phần | Nội dung |
|---|---|
| 🔧 Công nghệ / hành động | Mô hình học máy kết hợp STL-XGBoost, so sánh với ARIMA và SARIMA |
| 🎯 Bài toán | Dự báo giá cà phê Robusta nhân theo tuần, một bước (tuần kế tiếp) |
| 📍 Phạm vi | Giá thu mua trong nước tại 5 tỉnh Tây Nguyên, giai đoạn 2020–2026 |

## 2. Hướng chính

**AI dự đoán.** Đề tài xây dựng mô hình dự báo chuỗi thời gian, không thuộc nhóm realtime, tối ưu toàn cục hay tự động hoá.

## 3. Người sử dụng và vấn đề

<table>
<tr>
<td valign="top" width="50%">

**👥 Người sử dụng**

- Doanh nghiệp và đại lý thu mua cà phê nhân tại Tây Nguyên.
- Bộ phận kế hoạch, quản lý tồn kho và xuất khẩu của doanh nghiệp cà phê.
- Nông hộ và hợp tác xã cần chọn thời điểm bán.

</td>
<td valign="top" width="50%">

**⚠️ Khó khăn hiện tại**

- Giá biến động mạnh và nhanh: cuối tháng 4/2024 vượt 130.000 VND/kg rồi giảm khoảng 30.000 VND/kg chỉ trong một tuần.
- Giá chịu tác động đồng thời của giá kỳ hạn London, tỷ giá, giá dầu, thời tiết, nguồn cung.
- Quyết định mua, bán, giữ hàng dựa nhiều vào kinh nghiệm, thiếu công cụ định lượng.

</td>
</tr>
</table>

## 4. Mục tiêu

**Đầu ra cần đạt**

1. Pipeline hoàn chỉnh từ dữ liệu thô đến dự báo giá tuần kế tiếp, tái lập được.
2. Ba mô hình được huấn luyện và so sánh trên cùng một quy trình: ARIMA, SARIMA (baseline) và STL-XGBoost (mô hình đề xuất).
3. Bảng so sánh chỉ số và phân tích nguyên nhân sai số để làm cơ sở ra quyết định.

**Mục tiêu đo lường dự kiến**

| Chỉ số | Mục tiêu |
|---|---|
| MAPE trên tập Test (2026) | Thấp hơn mốc Naive (dự báo bằng giá tuần trước) |
| MAE, RMSE trên tập Test | Thấp hơn ARIMA và SARIMA |
| Tính tái lập | Chạy lại notebook từ đầu cho ra cùng kết quả |

## 5. Dữ liệu

| Hạng mục | Nội dung |
|---|---|
| **Nguồn** | Bộ dữ liệu **VNCoffeePrice** trên Mendeley Data, DOI [10.17632/p8fhcw59b7.1](https://doi.org/10.17632/p8fhcw59b7.1), do nhóm tác giả Đại học Yersin Đà Lạt công bố kèm bài báo ISDS 2026 |
| **Quy mô** | 5.445 bản ghi theo ngày · 25 trường · không có giá trị thiếu · 01/01/2020 đến 22/05/2026 |
| **Phạm vi địa lý** | Đắk Lắk, Đắk Nông, Gia Lai, Kon Tum, Lâm Đồng |
| **Biến mục tiêu** | `coffee_price_vnd_kg`: giá cà phê Robusta nhân trong nước (VND/kg) |
| **Nhóm trường** | Giá nội địa · giá kỳ hạn London · tỷ giá USD/VND · giá dầu Brent, WTI · giá xăng dầu bán lẻ · thời tiết · toạ độ tỉnh |
| **Quyền sử dụng** | Tác giả khuyến nghị CC BY 4.0, dùng cho nghiên cứu có trích dẫn |
| **Phương án thay thế** | Tự thu thập giá nội địa từ trang tin giá nông sản, giá London và tỷ giá từ investing.com, thời tiết từ Open-Meteo, rồi gộp theo ngày |

Từ điển đầy đủ 25 trường xem tại [mục 12](#12-dữ-liệu-mẫu-và-mô-tả).

## 6. Phạm vi

<table>
<tr>
<td valign="top" width="50%">

**✅ Phần bắt buộc (đã thực hiện)**

- Khám phá, tiền xử lý và chuẩn hoá dữ liệu sang chuỗi tuần.
- Phân rã STL để tách xu hướng, mùa vụ, phần dư và phân tích cú sốc giá.
- Hai mô hình baseline: ARIMA, SARIMA.
- Mô hình đề xuất: STL-XGBoost.
- So sánh ba mô hình bằng MAE, RMSE, MAPE trên Validation và Test.

</td>
<td valign="top" width="50%">

**🔜 Phần mở rộng (chưa thực hiện)**

- Dự báo nhiều bước (2 đến 4 tuần).
- Dự báo riêng cho từng tỉnh thay vì trung bình 5 tỉnh.
- Cải thiện STL-XGBoost: dự báo mức thay đổi giá, dùng Validation để chọn tham số.
- Giao diện web hoặc API để người dùng nhập ngày và nhận dự báo.

</td>
</tr>
</table>

## 7. Phương pháp

### Quy trình tổng thể

```mermaid
flowchart LR
    A[(Dữ liệu ngày<br>5.445 dòng × 25 cột)] --> B[Tiền xử lý<br>làm sạch · điền khuyết · loại trùng]
    B --> C[Chuỗi tuần<br>trung bình 5 tỉnh · W-FRI · 334 tuần]
    C --> D{Chia theo thời gian}
    D --> E[Train<br>2020–2024 · 261 tuần]
    D --> F[Validation<br>2025 · 52 tuần]
    D --> G[Test<br>2026 · 21 tuần]
    E --> H[ARIMA]
    E --> I[SARIMA]
    E --> J[STL-XGBoost]
    F -. chọn cấu hình .-> H
    F -. chọn cấu hình .-> I
    H & I & J --> K[Dự báo một bước<br>rolling]
    K --> L[Đánh giá<br>MAE · RMSE · MAPE]
```

### Phân rã STL trên tập Train

Chuỗi giá tuần được tách thành ba thành phần: xu hướng (Trend), mùa vụ (Seasonal, chu kỳ 52 tuần) và phần dư (Residual). Phần dư tăng vọt tại tuần 26/4 và 3/5/2024 (hơn 40.000 VND/kg) ứng với cú sốc giá thực tế trên thị trường.

<div align="center">
<img src="DOC/images/03_phan_ra_stl.png" width="850" alt="Phân rã STL: chuỗi gốc, trend, mùa vụ, phần dư">
</div>

### Baseline

| Mô hình | Cách xây dựng |
|---|---|
| **Naive** | Giá tuần này bằng giá tuần trước. Mốc tối thiểu mọi mô hình phải vượt |
| **ARIMA(p, d, q)** | Chọn d bằng kiểm định ADF trên Train (p = 0,996 chuỗi gốc, p < 0,001 sai phân bậc 1 ⇒ d = 1); dò 16 cặp (p, q) từ 0 đến 3; chọn theo RMSE trên Validation ⇒ **ARIMA(1,1,0)** |
| **SARIMA(p, d, q)(P, D, Q, 52)** | Giữ (1,1,0) của ARIMA; dò 5 cấu hình mùa vụ (P, D, Q) với chu kỳ 52 tuần ⇒ **SARIMA(1,1,0)(0,0,1,52)** |

<table>
<tr>
<td align="center" width="50%"><img src="DOC/images/04_arima.png" alt="ARIMA"><br><sub>ARIMA(1,1,0): giá thực tế và dự báo một bước</sub></td>
<td align="center" width="50%"><img src="DOC/images/05_sarima.png" alt="SARIMA"><br><sub>SARIMA(1,1,0)(0,0,1,52): giá thực tế và dự báo một bước</sub></td>
</tr>
</table>

### Giải pháp đề xuất: STL-XGBoost

```mermaid
flowchart LR
    H[Lịch sử giá<br>trước thời điểm t] --> S[STL<br>period = 52, robust]
    S --> T[trend_forecast<br>ngoại suy 13 tuần cuối]
    S --> Se[seasonal_forecast<br>cùng pha năm trước]
    S --> R[resid_lag 1 · 4 · 52]
    H --> L[price_lag<br>1 · 2 · 4 · 13 · 26 · 52]
    H --> M[roll_mean<br>4 · 13 · 52]
    X[9 biến ngoại sinh<br>London · tỷ giá · dầu · xăng · thời tiết] --> F
    T & Se & R & L & M --> F[Vector đặc trưng<br>23 chiều]
    F --> G[XGBoost<br>500 cây · depth 3 · lr 0,03]
    G --> P[Giá dự báo tuần t]
    P -. giá thực tế tuần t<br>thêm vào lịch sử .-> H
```

1. Phân rã STL (chu kỳ 52, robust) chỉ trên lịch sử giá có trước thời điểm dự báo, tránh rò rỉ tương lai.
2. Tạo vector đặc trưng 23 chiều từ ba thành phần STL, giá trễ, trung bình trượt và biến ngoại sinh.
3. Huấn luyện XGBoost trên 157 mẫu Train (từ tuần thứ 104 trở đi để STL ổn định).
4. Dự báo một bước theo kiểu rolling: sau mỗi tuần, giá thực tế được thêm vào lịch sử, STL phân rã lại, tham số XGBoost giữ nguyên.

<div align="center">
<img src="DOC/images/06_stl_xgboost.png" width="850" alt="STL-XGBoost: giá thực tế và dự báo một bước">
</div>

Cả ba mô hình dùng cùng cách dự báo rolling one-step và cùng tập dữ liệu nên so sánh được với nhau. Cơ sở lý thuyết của STL, XGBoost và mô hình kết hợp trình bày trong `DOC/baseTheory_STL-XGBoost.docx`.

## 8. Sản phẩm

| Loại | Sản phẩm | Vị trí |
|---|---|---|
| 📓 Ứng dụng / demo | Notebook chạy toàn bộ quy trình, có biểu đồ và bảng kết quả | `DOC/Agriculture_Prediction.ipynb` |
| 🧩 Mô hình | Mã nguồn ba mô hình dưới dạng module Python tái sử dụng được | `src/` |
| 📊 Dữ liệu mẫu | Bộ dữ liệu đã gộp | `VNCoffeePrice_mendeley_package_EN_v5 2/` |
| 📄 Tài liệu | Chương cơ sở lý thuyết; README này; ảnh biểu đồ | `DOC/`, `README.md`, `DOC/images/` |

## 9. Đánh giá

**Chỉ số**

| Chỉ số | Ý nghĩa |
|---|---|
| MAE (VND/kg) | Sai số tuyệt đối trung bình, dễ diễn giải theo đơn vị giá |
| RMSE (VND/kg) | Phạt nặng các sai số lớn |
| MAPE (%) | Sai số tương đối, so sánh được giữa các giai đoạn giá khác nhau |

**Cách chia dữ liệu** (theo thời gian, không xáo trộn)

| Tập | Thời gian | Số tuần | Vai trò |
|---|---|---:|---|
| Train | 01/2020 – 12/2024 | 261 | Ước lượng tham số, phân rã STL |
| Validation | 01/2025 – 12/2025 | 52 | Chọn cấu hình ARIMA, SARIMA |
| Test | 01/2026 – 05/2026 | 21 | Đánh giá cuối cùng, không dùng để chọn mô hình |

<div align="center">
<img src="DOC/images/02_chia_tap.png" width="850" alt="Phân chia Train, Validation, Test theo thời gian">
</div>

**Bộ tình huống**

| Tình huống | Giai đoạn | Tập | Mục đích |
|---|---|---|---|
| Giá tăng mạnh rồi đảo chiều đột ngột | 4–5/2024 | Train | Kiểm tra phần dư STL phát hiện cú sốc |
| Giá dao động quanh đỉnh | 2025 | Validation | Chọn cấu hình mô hình |
| Giá giảm dần, xu hướng đổi chiều | 1–5/2026 | Test | Kiểm tra khả năng theo kịp xu hướng mới |

## 10. Kế hoạch và rủi ro

**Phân công và mốc hoàn thành** (theo lịch sử commit)

| Mốc | Nội dung | Người thực hiện |
|---|---|---|
| 07/11 – 16/11/2026 | Khởi tạo repo, đưa dữ liệu, dựng khung notebook, mô tả dữ liệu | Tanhlee, Bảo |
| 26/11/2026 | EDA, tiền xử lý, chuẩn bị STL | Tanhlee |
| 03/12/2026 | Phân rã STL, phân tích cú sốc giá 5/2024, pipeline STL-XGBoost | Tanhlee |
| 04/12/2026 | Chương cơ sở lý thuyết STL-XGBoost | Tanhlee |
| 06/12/2026 | Mô hình ARIMA và SARIMA, bảng kết quả chung | Hiệp |
| 07/12/2026 | Dọn repo, tách mã nguồn vào `src/`, đánh giá so sánh 3 mô hình, README | Bảo |
| Tiếp theo | Cải thiện STL-XGBoost, hoàn thiện báo cáo | Nhóm |

**Phụ thuộc**

- Bộ dữ liệu Mendeley: nếu bị gỡ, dùng phương án tự thu thập ở mục 5.
- Thư viện `statsmodels`, `xgboost`, `scikit-learn`: pin phiên bản khi nộp.

**Rủi ro và cách xử lý**

| Rủi ro | Cách xử lý |
|---|---|
| Mô hình kết hợp không vượt baseline (đang xảy ra, xem mục 16) | Đổi mục tiêu dự báo sang mức thay đổi giá, dùng Validation để tinh chỉnh, giảm phụ thuộc vào trend ngoại suy |
| Rò rỉ dữ liệu tương lai khi phân rã STL | STL chỉ chạy trên lịch sử trước thời điểm dự báo (đã áp dụng trong `make_stl_features`) |
| Tập Train ngắn (157 mẫu cho XGBoost) | Cân nhắc giảm `start_pos`, hoặc dùng chuỗi theo tỉnh để tăng số mẫu |
| Kết quả khác nhau giữa máy (Colab, Windows, macOS) | Cố định `random_state`, ghi phiên bản thư viện, lưu bảng kết quả |
| Xung đột khi nhiều người sửa cùng notebook | Code logic để trong `src/`, notebook chỉ gọi hàm; làm việc trên nhánh `dev` và merge qua PR |

---

# Phần B. Báo cáo

## 11. Báo cáo vấn đề và phạm vi

Cà phê Robusta là mặt hàng nông sản xuất khẩu chủ lực của Việt Nam, nhưng giá thu mua trong nước biến động rất mạnh. Trong giai đoạn 2020–2026, giá đi từ khoảng 30.000 VND/kg lên đỉnh hơn 130.000 VND/kg (tháng 4/2024), dao động quanh 90.000–135.000 VND/kg trong năm 2025 và giảm dần về 86.000 VND/kg vào tháng 5/2026. Biến động này gây khó cho việc thu mua, quản lý tồn kho và chốt giá xuất khẩu.

Đề tài giải quyết bài toán **dự báo giá cà phê Robusta trung bình 5 tỉnh Tây Nguyên cho tuần kế tiếp**, dựa trên lịch sử giá và các biến ngoại sinh. Phạm vi gồm toàn bộ quy trình từ tiền xử lý đến so sánh ba mô hình như mục 6. Phần ngoài phạm vi: dự báo nhiều bước, dự báo theo từng tỉnh, triển khai ứng dụng.

## 12. Dữ liệu mẫu và mô tả

**Dữ liệu gốc theo ngày** (một số cột tiêu biểu, 2 dòng đầu):

| date | split | province | coffee_price_vnd_kg | london_price_usd_ton | usd_vnd_rate | london_price_vnd_kg | temperature_2m_mean | precipitation_sum |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 2020-01-01 | train | Dak Lak | 32.639 | 1.380 | 23.171 | 31.976 | 21,6 | 3,7 |
| 2020-01-02 | train | Dak Lak | 32.639 | 1.380 | 23.168 | 31.972 | 21,7 | 0,6 |

**Từ điển dữ liệu** (25 trường, theo mô tả của tác giả bộ dữ liệu)

| Nhóm | Trường | Ý nghĩa | Đơn vị |
|---|---|---|---|
| Thời gian, khu vực | `date` | Ngày quan sát | YYYY-MM-DD |
| | `split` | Nhãn tập theo thời gian: train (2020–2024), val (2025), test (2026) | |
| | `province` | Tỉnh: Dak Lak, Dak Nong, Gia Lai, Kon Tum, Lam Dong | |
| | `commodity` | Loại hàng: Robusta coffee (raw beans) | |
| Giá nội địa | `coffee_price_vnd_kg` | **Biến mục tiêu**, giá cà phê Robusta nhân trong nước | VND/kg |
| Thị trường quốc tế | `london_price_usd_ton` | Giá kỳ hạn Robusta sàn ICE London | USD/tấn |
| | `london_price_vnd_kg` | Giá London quy đổi: USD/tấn × VND/USD ÷ 1000 | VND/kg |
| | `domestic_london_price_gap_vnd_kg` | Giá nội địa trừ giá London quy đổi | VND/kg |
| Tỷ giá | `usd_vnd_rate` | Tỷ giá USD/VND | VND/USD |
| Năng lượng thế giới | `brent_price_usd_barrel`, `wti_price_usd_barrel` | Giá dầu thô Brent, WTI | USD/thùng |
| | `brent_price_vnd_liter_converted`, `wti_price_vnd_liter_converted` | Giá dầu thô quy đổi: USD/thùng × VND/USD ÷ 158,987 (chưa gồm lọc, thuế, phân phối) | VND/lít |
| Nhiên liệu nội địa | `ron95_price_vnd_liter`, `e5ron92_price_vnd_liter`, `diesel_price_vnd_liter`, `kerosene_price_vnd_liter` | Giá bán lẻ RON95-III, E5 RON92, Diesel 0,05S, Dầu hoả | VND/lít |
| Thời tiết | `temperature_2m_mean`, `temperature_2m_min`, `temperature_2m_max` | Nhiệt độ không khí trung bình, thấp nhất, cao nhất ở độ cao 2 m | °C |
| | `precipitation_sum`, `rain_sum` | Tổng lượng giáng thuỷ, lượng mưa | mm |
| Toạ độ | `lat`, `lon` | Toạ độ đại diện của tỉnh | độ thập phân |
| | `coord_source` | Nguồn toạ độ (`manual_fallback` = tâm tỉnh, không phải điểm thu mua) | |

**Cách tác giả xây dựng bộ dữ liệu**

- Giá cà phê nội địa theo ngày của từng tỉnh là trục thời gian chính.
- Các chuỗi tần suất thấp hơn (London và tỷ giá chỉ có ngày giao dịch; giá dầu có ngày trống; xăng dầu nội địa chỉ đổi giá theo kỳ điều hành 7–10 ngày) được đưa về theo ngày bằng cách giữ giá trị gần nhất (forward-fill); chỉ vài quan sát đầu trước khi có giá trị đầu tiên được backward-fill.
- Đã kiểm tra chéo hai sự kiện thị trường: giá WTI âm (-36,98 USD/thùng) ngày 20/04/2020 và đợt tăng đồng loạt 4 loại xăng dầu tháng 3–4/2026.
- Hạn chế: Gia Lai, Kon Tum, Đắk Nông chỉ có dữ liệu từ 03/2021; thời tiết lấy tại một toạ độ đại diện mỗi tỉnh; nguồn gốc giá nội địa và giá xăng dầu cần tự xác minh nếu cần độ tin cậy cấp thống kê chính thức.

**Thống kê theo tỉnh** (giá VND/kg, toàn bộ giai đoạn)

| Tỉnh | Số ngày | Trung bình | Trung vị | Min | Max |
|---|---:|---:|---:|---:|---:|
| Đắk Lắk | 1.613 | 65.644 | 47.633 | 29.000 | 135.467 |
| Lâm Đồng | 1.616 | 65.087 | 47.150 | 28.367 | 134.000 |
| Đắk Nông | 721 | 92.694 | 100.850 | 32.050 | 135.450 |
| Gia Lai | 801 | 92.207 | 97.233 | 31.900 | 135.267 |
| Kon Tum | 694 | 91.784 | 98.900 | 31.800 | 135.300 |

Đắk Nông, Gia Lai, Kon Tum có dữ liệu từ 03/2021 nên trung bình cao hơn, không phải do giá tại các tỉnh này cao hơn.

**Tiền xử lý thành chuỗi tuần**

1. Lấy trung bình 5 tỉnh theo ngày cho giá và 9 biến ngoại sinh.
2. Resample sang tuần, mốc thứ Sáu; nội suy tối đa 2 tuần liên tiếp cho khoảng trống ngắn.
3. Kết quả: 334 tuần từ 03/01/2020 đến 22/05/2026, không thiếu giá trị.
4. Không dùng `domestic_london_price_gap_vnd_kg` làm đầu vào vì biến này tính trực tiếp từ giá mục tiêu.

**Tương quan với giá cà phê** (mức giá, toàn bộ dữ liệu)

| Biến | Hệ số tương quan |
|---|---:|
| Giá London quy đổi VND/kg | 0,977 |
| Giá London USD/tấn | 0,973 |
| Tỷ giá USD/VND | 0,872 |
| Dầu hoả, WTI, Brent, Diesel | 0,23 – 0,31 |
| Nhiệt độ, lượng mưa | < 0,11 |

## 13. Mã nguồn

```
VegetableStock/
├── README.md
├── DOC/
│   ├── Agriculture_Prediction.ipynb      Notebook chính (EDA → tiền xử lý → STL → ARIMA → SARIMA → STL-XGBoost → đánh giá)
│   ├── baseTheory_STL-XGBoost.docx       Chương cơ sở lý thuyết
│   └── images/                           Biểu đồ trích từ notebook, dùng trong README
├── src/
│   ├── data_processing.py                Nạp, làm sạch, điền khuyết, loại trùng, chuyển sang tuần, chia tập
│   ├── evaluation.py                     Hàm evaluate: MAE, RMSE, MAPE
│   ├── arima_sarima.py                   Kiểm định ADF, dự báo một bước, dò lưới ARIMA và SARIMA
│   └── stl_xgboost.py                    Đặc trưng STL, tập huấn luyện nhân quả, mô hình XGBoost, dự báo rolling
└── VNCoffeePrice_mendeley_package_EN_v5 2/
    └── vietnam_coffee_price_dataset.csv  Bộ dữ liệu đã gộp
```

**Hàm chính trong `src/`**

| Module | Hàm | Chức năng |
|---|---|---|
| `data_processing` | `find_dataset`, `load_dataset` | Tìm và đọc file CSV |
| | `clean_data`, `fill_missing`, `drop_duplicates` | Ba bước tiền xử lý |
| | `to_weekly`, `split_by_time` | Chuỗi tuần và chia Train/Validation/Test |
| `evaluation` | `evaluate` | Trả về dict MAE, RMSE, MAPE |
| `arima_sarima` | `choose_d` | Kiểm định ADF, chọn bậc sai phân |
| | `one_step_ahead` | Dự báo một bước rolling với tham số cố định |
| | `fit_arima_grid`, `fit_sarima_grid` | Dò lưới cấu hình, chấm điểm trên Validation |
| `stl_xgboost` | `make_stl_features` | Vector đặc trưng tại một thời điểm, chỉ dùng lịch sử trước đó |
| | `build_causal_dataset` | Tập (X, y) nhân quả cho huấn luyện |
| | `build_stl_xgb_model` | Cấu hình XGBoost của đề tài |
| | `predict_stl_xgb_rolling` | Dự báo rolling một bước trên Validation và Test |

Notebook chỉ gọi các hàm trên; phần hiển thị bảng, biểu đồ và nhận xét nằm trong notebook.

## 14. Hướng dẫn cài đặt và chạy

**Yêu cầu:** Python 3.10 trở lên, Jupyter.

**Bước 1. Lấy mã nguồn**

```bash
git clone https://github.com/tanhlee2603/VegetableStock.git
```

```bash
cd VegetableStock
```

**Bước 2. Cài thư viện**

```bash
pip install pandas numpy matplotlib statsmodels xgboost scikit-learn jupyter
```

Trên macOS, `xgboost` cần thêm OpenMP:

```bash
brew install libomp
```

**Bước 3. Chạy notebook**

```bash
jupyter notebook DOC/Agriculture_Prediction.ipynb
```

Chạy tuần tự từ cell đầu. Notebook tự tìm thư mục `src/` và file dữ liệu ở thư mục gốc repo, nên có thể mở từ `DOC/` hoặc từ gốc. Phần dò lưới SARIMA mất khoảng 2 đến 5 phút; phần dự báo STL-XGBoost khoảng 1 đến 2 phút.

Chạy toàn bộ không cần mở giao diện:

```bash
jupyter nbconvert --to notebook --execute --inplace DOC/Agriculture_Prediction.ipynb
```

**Dùng `src/` ngoài notebook** (ví dụ)

```python
from src.data_processing import (
    TARGET_COLUMN, EXOG_COLUMNS,
    find_dataset, load_dataset, clean_data, fill_missing, drop_duplicates,
    to_weekly, split_by_time,
)
from src.stl_xgboost import build_causal_dataset, build_stl_xgb_model, predict_stl_xgb_rolling

df = drop_duplicates(fill_missing(clean_data(load_dataset(find_dataset()))))
weekly = to_weekly(df)
train, val, test = split_by_time(weekly)

X_train, y_train = build_causal_dataset(train[TARGET_COLUMN], train[EXOG_COLUMNS])
model = build_stl_xgb_model().fit(X_train, y_train)
pred = predict_stl_xgb_rolling(model, train[TARGET_COLUMN], test, EXOG_COLUMNS)
```

## 15. Demo

Demo là notebook `DOC/Agriculture_Prediction.ipynb` đã chạy sẵn, lưu kèm toàn bộ output. Mở file là xem được ngay, không cần chạy lại.

| Mục trong notebook | Nội dung demo | Ảnh |
|---|---|---|
| 5. EDA | Biểu đồ giá 5 tỉnh 2020–2026, bảng tương quan | `01_gia_theo_tinh.png` |
| 8. Chia tập | Biểu đồ phân chia Train, Validation, Test | `02_chia_tap.png` |
| 9. STL | Bốn biểu đồ chuỗi gốc, trend, mùa vụ, phần dư; phân tích cú sốc 26/4 – 3/5/2024 | `03_phan_ra_stl.png` |
| 11. ARIMA | Bảng dò lưới 16 cấu hình, summary, biểu đồ dự báo | `04_arima.png` |
| 12. SARIMA | Bảng dò lưới 5 cấu hình mùa vụ, summary, biểu đồ dự báo | `05_sarima.png` |
| 14.2. STL-XGBoost | Biểu đồ dự báo trên Validation và Test | `06_stl_xgboost.png` |
| 15. Đánh giá | Bảng chỉ số 4 mô hình, biểu đồ so sánh chung, nhận xét | `07_so_sanh_3_mo_hinh.png` |

Tất cả ảnh nằm trong `DOC/images/`.

## 16. Kết quả so sánh với baseline

Dự báo một bước rolling, tham số ước lượng chỉ trên Train. Giá trị tốt nhất mỗi cột được in đậm.

<table>
<tr>
<td valign="top" width="50%">

**Tập Validation** (2025, 52 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Naive | 3.360 | 4.560 | 2,99 % |
| ARIMA(1,1,0) | **3.347** | **4.510** | **2,98 %** |
| SARIMA(1,1,0)(0,0,1,52) | 3.483 | 4.569 | 3,10 % |
| STL-XGBoost | 5.039 | 6.188 | 4,31 % |

</td>
<td valign="top" width="50%">

**Tập Test** (01–05/2026, 21 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Naive | **1.484** | **1.945** | **1,60 %** |
| ARIMA(1,1,0) | 1.485 | 1.966 | 1,60 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.519 | 2.046 | 1,64 % |
| STL-XGBoost | 9.540 | 9.903 | 10,29 % |

</td>
</tr>
</table>

<sub>MAE và RMSE tính theo VND/kg.</sub>

<div align="center">
<img src="DOC/images/07_so_sanh_3_mo_hinh.png" width="900" alt="So sánh 3 mô hình trên Validation và Test">
</div>

**Nhận xét**

- **ARIMA và SARIMA gần như trùng với Naive.** Hệ số AR(1) nhỏ (0,10) và hệ số mùa vụ của SARIMA không có ý nghĩa thống kê (p = 0,36), nên hai mô hình về bản chất vẫn dự báo "giá tuần này xấp xỉ giá tuần trước". Trên biểu đồ, hai đường xanh dương và cam gần như trượt theo đường đen với độ trễ một tuần.
- **STL-XGBoost ở cấu hình hiện tại chưa vượt baseline.** Trên Test, đường xanh lá nằm trên đường thực tế ở toàn bộ 21 tuần, lệch trung bình khoảng +9.500 VND/kg. Trên Validation, mô hình không bắt kịp hai đợt tăng giá tháng 3 và tháng 9/2025.
- Kết quả này phù hợp với lưu ý ở chương lý thuyết: mô hình kết hợp không mặc nhiên tốt hơn mô hình đơn lẻ, phải kiểm chứng trên dữ liệu chưa dùng để huấn luyện. Bảng và ảnh sẽ được cập nhật khi STL-XGBoost được cải thiện.

## 17. Phân tích lỗi và giới hạn

**Nguyên nhân sai số của STL-XGBoost**

| Quan sát | Giải thích |
|---|---|
| `trend_forecast` chiếm 81 % tầm quan trọng đặc trưng, `price_lag_1` 13 %, các biến ngoại sinh và phần dư STL gần như không được dùng | Mô hình phụ thuộc chủ yếu vào đường trend ngoại suy tuyến tính từ 13 tuần cuối. Khi giá 2026 đổi chiều giảm từ 101.000 xuống 86.000 VND/kg, dự báo vẫn bám xu hướng cũ |
| Lệch âm 1.600 VND/kg trên Validation, lệch dương 9.500 VND/kg trên Test | Sai số đổi theo giai đoạn, cho thấy mô hình học mức giá chứ không học quy luật biến động |
| Tập Train cho XGBoost chỉ 157 mẫu (2022–2024), giá đi từ 39.000 lên 133.000 VND/kg, chủ yếu là giai đoạn tăng | Cây quyết định không ngoại suy được ngoài khoảng đã thấy và có rất ít mẫu về giai đoạn giảm kéo dài |
| STL được phân rã lại mỗi tuần trên lịch sử mới | Đặc trưng lúc dự báo không hoàn toàn cùng phân phối với lúc huấn luyện |

**Giới hạn của đề tài**

| Giới hạn | Ảnh hưởng |
|---|---|
| Chỉ dự báo một bước (tuần kế tiếp) | Chưa đánh giá dự báo 2 đến 4 tuần, là khoảng thời gian doanh nghiệp thường cần |
| Dự báo trên giá trung bình 5 tỉnh | Bỏ qua chênh lệch giữa các tỉnh; Đắk Nông, Gia Lai, Kon Tum thiếu dữ liệu 2020 đến 02/2021 |
| Biến ngoại sinh dùng giá trị cùng tuần với tuần cần dự báo | Giá London, tỷ giá có gần như tức thời, nhưng thời tiết tuần tới thì không; khi triển khai cần dùng giá trị trễ hoặc dự báo riêng |
| Hệ số mùa vụ không có ý nghĩa thống kê | Chu kỳ 52 tuần có thể không phù hợp với giá cà phê giai đoạn này; chưa thử chu kỳ khác |
| Dữ liệu giá nội địa và xăng dầu lấy từ gói Mendeley | Tác giả gói khuyến nghị tự xác minh nguồn gốc nếu cần độ tin cậy cấp thống kê chính thức |
| Chưa có giao diện người dùng | Sản phẩm hiện ở dạng notebook và module Python |

---

<div align="center">

**Nhóm thực hiện:** Tanhlee · Hiệp · Quốc Bảo

[github.com/tanhlee2603/VegetableStock](https://github.com/tanhlee2603/VegetableStock)

</div>
