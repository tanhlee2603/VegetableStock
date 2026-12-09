<div align="center">

# ☕ Dự báo giá cà phê Robusta tại Việt Nam

**Ứng dụng các mô hình học máy kết hợp trong dự báo biến động giá cà phê Robusta<br>hỗ trợ ra quyết định kinh doanh tại Việt Nam**

Hướng chính: **AI dự đoán** · Dữ liệu 2020–2026 · 5 tỉnh Tây Nguyên · ARIMA · SARIMA · STL-XGBoost

<img src="NoteBook/images/01_gia_theo_tinh.png" width="820" alt="Giá cà phê Robusta theo tỉnh 2020–2026">

</div>

---

## 1. Bài toán

| | |
|---|---|
| **Vấn đề** | Giá cà phê Robusta biến động mạnh (đỉnh hơn 130.000 VND/kg tháng 4/2024, giảm 30.000 VND/kg trong một tuần). Doanh nghiệp thu mua, nông hộ thiếu công cụ dự báo định lượng để quyết định mua, bán, giữ hàng |
| **Người dùng** | Doanh nghiệp và đại lý thu mua, bộ phận tồn kho và xuất khẩu, nông hộ và hợp tác xã |
| **Mục tiêu** | Dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA |

### Input / Output

```mermaid
flowchart LR
    I["<b>INPUT</b><br>Lịch sử giá tuần (trung bình 5 tỉnh)<br>+ 9 biến ngoại sinh cùng tuần<br>London · tỷ giá · dầu · xăng · thời tiết"] --> M["<b>MÔ HÌNH</b><br>ARIMA / SARIMA / STL-XGBoost"] --> O["<b>OUTPUT</b><br>Giá cà phê Robusta<br>tuần kế tiếp (VND/kg)"]
```

---

## 2. Dữ liệu

**Nguồn:** bộ dữ liệu **VNCoffeePrice** trên Mendeley Data (Đại học Yersin Đà Lạt, kèm bài báo ISDS 2026)
🔗 https://data.mendeley.com/datasets/p8fhcw59b7/3 · DOI [10.17632/p8fhcw59b7.1](https://doi.org/10.17632/p8fhcw59b7.1) · giấy phép CC BY 4.0

| Hạng mục | Giá trị |
|---|---|
| Kích thước | 5.445 bản ghi theo ngày × 25 trường, không có giá trị thiếu |
| Thời gian | 01/01/2020 → 22/05/2026 |
| Địa điểm | Đắk Lắk, Lâm Đồng (từ 2020); Đắk Nông, Gia Lai, Kon Tum (từ 03/2021) |
| Biến mục tiêu | `coffee_price_vnd_kg` – giá cà phê Robusta nhân trong nước (VND/kg) |
| File dùng | `VNCoffeePrice_mendeley_package_EN_v5 2/vietnam_coffee_price_dataset.csv` |

**Các trường dữ liệu**

| Nhóm | Trường | Đơn vị |
|---|---|---|
| Thời gian, khu vực | `date`, `split` (train/val/test), `province`, `commodity` | |
| Giá nội địa (mục tiêu) | `coffee_price_vnd_kg` | VND/kg |
| Thị trường quốc tế | `london_price_usd_ton`, `london_price_vnd_kg`, `domestic_london_price_gap_vnd_kg` | USD/tấn, VND/kg |
| Tỷ giá | `usd_vnd_rate` | VND/USD |
| Dầu thế giới | `brent_price_usd_barrel`, `wti_price_usd_barrel`, `*_vnd_liter_converted` | USD/thùng, VND/lít |
| Xăng dầu nội địa | `ron95_price_vnd_liter`, `e5ron92_price_vnd_liter`, `diesel_price_vnd_liter`, `kerosene_price_vnd_liter` | VND/lít |
| Thời tiết | `temperature_2m_mean/min/max`, `precipitation_sum`, `rain_sum` | °C, mm |
| Toạ độ | `lat`, `lon`, `coord_source` | độ |

**Mẫu dữ liệu** (2 dòng đầu, một số cột)

| date | province | coffee_price_vnd_kg | london_price_usd_ton | usd_vnd_rate | temperature_2m_mean | precipitation_sum |
|---|---|---:|---:|---:|---:|---:|
| 2020-01-01 | Dak Lak | 32.639 | 1.380 | 23.171 | 21,6 | 3,7 |
| 2020-01-02 | Dak Lak | 32.639 | 1.380 | 23.168 | 21,7 | 0,6 |

**Tương quan với giá cà phê:** London quy đổi 0,977 · London USD 0,973 · tỷ giá 0,872 · dầu và xăng 0,23–0,31 · thời tiết dưới 0,11.

---

## 3. Xử lý dữ liệu

```mermaid
flowchart LR
    A[(CSV ngày<br>5.445 × 25)] --> B[Làm sạch<br>kiểu dữ liệu, nhãn, giá > 0]
    B --> C[Điền khuyết<br>trung vị train theo tỉnh]
    C --> D[Loại trùng<br>khóa date + province]
    D --> E[Chuỗi tuần<br>trung bình 5 tỉnh · W-FRI<br>nội suy ≤ 2 tuần]
    E --> F[(334 tuần × 10 cột)]
    F --> G[Train 261 tuần<br>2020–2024]
    F --> H[Validation 52 tuần<br>2025]
    F --> I[Test 21 tuần<br>01–05/2026]
```

| Bước | Cách làm | Kết quả |
|---|---|---|
| Làm sạch | Chuẩn kiểu ngày, số; nhãn tập về chữ thường; loại dòng thiếu ngày/tỉnh/giá hoặc giá ≤ 0 | 0 dòng bị loại |
| Điền khuyết | Không điền biến mục tiêu; biến đầu vào điền trung vị của tập train theo tỉnh | 0 ô thiếu |
| Loại trùng | Trùng hoàn toàn và trùng khóa (date, province) | 0 dòng trùng |
| Chuỗi tuần | Trung bình 5 tỉnh theo ngày → resample tuần (thứ Sáu) → nội suy tối đa 2 tuần | 334 tuần |
| Chọn biến vào | 9 biến ngoại sinh; bỏ `domestic_london_price_gap_vnd_kg` vì tính từ giá mục tiêu (rò rỉ) | 1 mục tiêu + 9 ngoại sinh |
| Chia tập | Theo thời gian, không xáo trộn | 261 / 52 / 21 tuần |

<div align="center"><img src="NoteBook/images/02_chia_tap.png" width="820" alt="Chia Train / Validation / Test"></div>

---

## 4. Lựa chọn thuật toán

| Mô hình | Vai trò | Lý do chọn |
|---|---|---|
| **Naive** | Mốc tối thiểu | Giá tuần này = giá tuần trước; mọi mô hình phải vượt mốc này |
| **ARIMA** | Baseline thống kê | Chuỗi không dừng (ADF p = 0,996), sai phân bậc 1 dừng (p < 0,001) → phù hợp ARIMA d = 1 |
| **SARIMA** | Baseline có mùa vụ | Kiểm tra giả thuyết giá có chu kỳ năm (52 tuần) |
| **STL-XGBoost** | Mô hình đề xuất | STL tách xu hướng, mùa vụ, phần dư làm đặc trưng; XGBoost học quan hệ phi tuyến với biến ngoại sinh |

**Phân rã STL trên tập Train** (chu kỳ 52, robust). Phần dư vọt lên hơn 40.000 VND/kg tại tuần 26/4 và 3/5/2024, trùng cú sốc giá thực tế.

<div align="center"><img src="NoteBook/images/03_phan_ra_stl.png" width="820" alt="Phân rã STL"></div>

---

## 5. Huấn luyện và chọn siêu tham số

Nguyên tắc chung: **ước lượng tham số chỉ trên Train**, **chọn siêu tham số trên Validation**, **Test chỉ dùng để báo cáo**. Cả ba mô hình dự báo một bước theo kiểu rolling: sau mỗi tuần, giá thực tế được đưa vào lịch sử, tham số mô hình giữ nguyên.

### 5.1 ARIMA

| | |
|---|---|
| Siêu tham số dò | d = 1 (từ ADF); (p, q) ∈ {0,1,2,3}² → 16 cấu hình |
| Tiêu chí chọn | RMSE thấp nhất trên Validation |
| **Cấu hình chọn** | **ARIMA(1, 1, 0)** |
| Trọng số ước lượng | ar.L1 = 0,098 (p = 0,001) · σ² = 8,94 × 10⁶ · AIC = 4.903,6 |

### 5.2 SARIMA

| | |
|---|---|
| Siêu tham số dò | Giữ (1, 1, 0); (P, D, Q, 52) ∈ {(1,0,0), (0,0,1), (1,0,1), (0,1,0), (1,1,0)} |
| Tiêu chí chọn | RMSE thấp nhất trên Validation |
| **Cấu hình chọn** | **SARIMA(1, 1, 0)(0, 0, 1, 52)** |
| Trọng số ước lượng | ar.L1 = 0,126 (p < 0,001) · ma.S.L52 = 0,168 (p = 0,36, không có ý nghĩa) · AIC = 3.956,1 |

<table>
<tr>
<td align="center" width="50%"><img src="NoteBook/images/04_arima.png" alt="ARIMA"><br><sub>ARIMA(1,1,0)</sub></td>
<td align="center" width="50%"><img src="NoteBook/images/05_sarima.png" alt="SARIMA"><br><sub>SARIMA(1,1,0)(0,0,1,52)</sub></td>
</tr>
</table>

### 5.3 STL-XGBoost

```mermaid
flowchart LR
    H[Lịch sử giá<br>trước tuần t] --> S[STL<br>period 52 · robust]
    S --> T[trend_forecast<br>ngoại suy tuyến tính 13 tuần cuối]
    S --> Se[seasonal_forecast<br>cùng pha năm trước]
    S --> R[resid_lag 1 · 4 · 52]
    H --> L[price_lag 1 · 2 · 4 · 13 · 26 · 52]
    H --> Mv[roll_mean 4 · 13 · 52]
    X[9 biến ngoại sinh tuần t] --> F
    T & Se & R & L & Mv --> F[Vector đặc trưng 23 chiều]
    F --> G[XGBoost] --> P[Giá tuần t]
    P -. giá thực tế tuần t<br>thêm vào lịch sử .-> H
```

| | |
|---|---|
| Đặc trưng đầu vào | 23 chiều: 5 từ STL, 6 giá trễ, 3 trung bình trượt, 9 ngoại sinh |
| Tập huấn luyện | 157 mẫu (tuần thứ 104 → 261 của Train), mỗi mẫu chỉ dùng lịch sử trước nó (tránh rò rỉ) |
| Nhãn | Mức giá tuần t (VND/kg) |

**Siêu tham số XGBoost** (cố định theo kinh nghiệm, chưa dò trên Validation)

| Tham số | Giá trị | Tham số | Giá trị |
|---|---:|---|---:|
| `n_estimators` | 500 | `subsample` | 0,85 |
| `max_depth` | 3 | `colsample_bytree` | 0,85 |
| `learning_rate` | 0,03 | `reg_alpha` (L1) | 0,1 |
| `objective` | reg:squarederror | `reg_lambda` (L2) | 1,0 |
| `random_state` | 42 | | |

**Tầm quan trọng đặc trưng sau huấn luyện:** `trend_forecast` 81 % · `price_lag_1` 13 % · `london_price_usd_ton` 3 % · còn lại dưới 1 %.

<div align="center"><img src="NoteBook/images/06_stl_xgboost.png" width="820" alt="STL-XGBoost"></div>

---

## 6. Đánh giá

**Chỉ số:** MAE và RMSE (VND/kg), MAPE (%). Dự báo một bước rolling trên Validation và Test. Giá trị tốt nhất mỗi cột in đậm.

<table>
<tr>
<td valign="top" width="50%">

**Validation** (2025, 52 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Naive | 3.360 | 4.560 | 2,99 % |
| ARIMA(1,1,0) | **3.347** | **4.510** | **2,98 %** |
| SARIMA(1,1,0)(0,0,1,52) | 3.483 | 4.569 | 3,10 % |
| STL-XGBoost | 5.039 | 6.188 | 4,31 % |

</td>
<td valign="top" width="50%">

**Test** (01–05/2026, 21 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Naive | **1.484** | **1.945** | **1,60 %** |
| ARIMA(1,1,0) | 1.485 | 1.966 | 1,60 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.519 | 2.046 | 1,64 % |
| STL-XGBoost | 9.540 | 9.903 | 10,29 % |

</td>
</tr>
</table>

<div align="center"><img src="NoteBook/images/07_so_sanh_3_mo_hinh.png" width="880" alt="So sánh 3 mô hình"></div>

**Nhận xét**

- ARIMA và SARIMA gần bằng Naive: hệ số AR nhỏ, hệ số mùa vụ không có ý nghĩa thống kê → về bản chất vẫn là "giá tuần này ≈ giá tuần trước".
- STL-XGBoost ở cấu hình hiện tại **chưa vượt baseline**: trên Test dự báo cao hơn thực tế ở cả 21 tuần, lệch trung bình +9.500 VND/kg.
- Kết quả đúng với lưu ý ở chương lý thuyết: mô hình kết hợp phải được kiểm chứng, không mặc nhiên tốt hơn mô hình đơn.

---

## 7. Phân tích lỗi và giới hạn

| Nguyên nhân sai số của STL-XGBoost | Giới hạn của đề tài |
|---|---|
| `trend_forecast` chiếm 81 % tầm quan trọng → khi giá 2026 đổi chiều giảm, dự báo vẫn bám xu hướng tăng cũ | Chỉ dự báo một bước (tuần kế tiếp) |
| Chỉ 157 mẫu huấn luyện, phần lớn là giai đoạn giá tăng 2022–2024 → cây không ngoại suy được | Dự báo trên trung bình 5 tỉnh, chưa dự báo từng tỉnh |
| Dự báo mức giá thay vì mức thay đổi → học mức giá, không học quy luật biến động | Biến ngoại sinh dùng giá trị cùng tuần; thời tiết tuần tới thực tế chưa có |
| STL phân rã lại mỗi tuần → đặc trưng lúc dự báo lệch phân phối so với lúc huấn luyện | Siêu tham số XGBoost chưa dò trên Validation |

**Hướng cải thiện:** dự báo mức thay đổi giá thay vì mức giá; dò siêu tham số XGBoost trên Validation; giảm phụ thuộc vào `trend_forecast`; thử chu kỳ mùa vụ khác 52.

---

## 8. Mã nguồn và cách chạy

**Tài liệu chi tiết:** [Quy trình](DOC/workflow.md) · [Mô hình](DOC/models.md) · [Tham số](DOC/parameters.md) · [Kiểm chứng](DOC/validation.md) · [Đánh giá](DOC/evaluation.md) · [Quy tắc nhóm và AI](DOC/rules.md) · [Cơ sở lý thuyết](DOC/baseTheory_STL-XGBoost.docx)

```
VegetableStock/
├── README.md
├── NoteBook/
│   ├── Agriculture_Prediction.ipynb      Notebook chính, đã chạy sẵn kèm output (demo)
│   └── images/                           Biểu đồ trích từ notebook, dùng trong README và DOC/
├── DOC/
│   ├── baseTheory_STL-XGBoost.docx       Chương cơ sở lý thuyết
│   ├── workflow.md                       Quy trình từ dữ liệu thô đến kết quả, ánh xạ sang src/
│   ├── models.md                         Chi tiết 3 mô hình: cấu hình, tham số, siêu tham số
│   ├── parameters.md                     Bảng tham số, siêu tham số, ngưỡng của từng mô hình và cách tinh chỉnh
│   ├── validation.md                     Chia tập, chọn mô hình, rolling, chống rò rỉ dữ liệu
│   ├── evaluation.md                     Chỉ số, kết quả, phân tích lỗi, hướng cải thiện
│   └── rules.md                          Nguyên tắc làm việc nhóm và quy tắc sử dụng AI
├── src/
│   ├── data_processing.py                Nạp, làm sạch, điền khuyết, loại trùng, chuỗi tuần, chia tập
│   ├── evaluation.py                     MAE, RMSE, MAPE
│   ├── arima_sarima.py                   ADF, dự báo một bước, dò lưới ARIMA / SARIMA
│   └── stl_xgboost.py                    Đặc trưng STL, tập huấn luyện, XGBoost, dự báo rolling
└── VNCoffeePrice_mendeley_package_EN_v5 2/
    └── vietnam_coffee_price_dataset.csv  Dữ liệu đầu vào
```

**Cài đặt** (Python 3.10+)

```bash
pip install pandas numpy matplotlib statsmodels xgboost scikit-learn jupyter
```

macOS cần thêm OpenMP cho `xgboost`:

```bash
brew install libomp
```

**Chạy notebook**

```bash
jupyter notebook NoteBook/Agriculture_Prediction.ipynb
```

Chạy tuần tự từ cell đầu. SARIMA mất 2–5 phút, STL-XGBoost 1–2 phút. Notebook tự tìm `src/` và file dữ liệu ở thư mục gốc.

---

## 9. Nhóm và tiến độ

| Mốc | Nội dung | Người làm |
|---|---|---|
| 11/2026 | Khởi tạo repo, dữ liệu, EDA, tiền xử lý | Tanhlee, Bảo |
| 03–04/12/2026 | STL, phân tích cú sốc giá, pipeline STL-XGBoost, cơ sở lý thuyết | Tanhlee |
| 06/12/2026 | ARIMA, SARIMA | Hiệp |
| 07/12/2026 | Dọn repo, tách `src/`, so sánh 3 mô hình, README | Bảo |
| Tiếp theo | Cải thiện STL-XGBoost, hoàn thiện báo cáo | Nhóm |

**Rủi ro chính:** mô hình kết hợp chưa vượt baseline (đang xử lý theo hướng cải thiện ở mục 7); kết quả có thể lệch nhỏ giữa máy do phiên bản thư viện (đã cố định `random_state = 42`).

<div align="center">

Tanhlee · Hiệp · Quốc Bảo — [github.com/tanhlee2603/VegetableStock](https://github.com/tanhlee2603/VegetableStock)

</div>
