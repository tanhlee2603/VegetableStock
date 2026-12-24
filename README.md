<div align="center">

# ☕ Dự báo giá cà phê Robusta tại Việt Nam

**Ứng dụng các mô hình học máy kết hợp trong dự báo biến động giá cà phê Robusta<br>hỗ trợ ra quyết định kinh doanh tại Việt Nam**

Hướng chính: **AI dự đoán** · Dữ liệu 2020–2026 · 5 tỉnh Tây Nguyên · ARIMA · SARIMA · STL-XGBoost

<img src="NoteBook/images/01_gia_theo_tinh.png" width="820" alt="Giá cà phê Robusta theo tỉnh 2020–2026">

</div>

---

## 1. Bài toán

|                         |                                                                                                                                                                                                                                               |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Vấn đề**     | Giá cà phê Robusta biến động mạnh (đỉnh hơn 130.000 VND/kg tháng 4/2024, giảm 30.000 VND/kg trong một tuần). Doanh nghiệp thu mua, nông hộ thiếu công cụ dự báo định lượng để quyết định mua, bán, giữ hàng |
| **Người dùng** | Doanh nghiệp và đại lý thu mua, bộ phận tồn kho và xuất khẩu, nông hộ và hợp tác xã                                                                                                                                          |
| **Mục tiêu**    | Dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA                                                                                                                                               |

### Input / Output

```mermaid
flowchart LR
    I["<b>INPUT</b><br>Lịch sử giá tuần (trung bình 5 tỉnh)<br>+ 9 biến ngoại sinh cùng tuần<br>London · tỷ giá · dầu · xăng · thời tiết"] --> M["<b>MÔ HÌNH</b><br>ARIMA / SARIMA / STL-XGBoost"] --> O["<b>OUTPUT</b><br>Giá cà phê Robusta<br>tuần kế tiếp (VND/kg)"]
```

---

## 2. Dữ liệu

**Nguồn:** bộ dữ liệu **VNCoffeePrice** trên Mendeley Data (Đại học Yersin Đà Lạt, kèm bài báo ISDS 2026)
🔗 https://data.mendeley.com/datasets/p8fhcw59b7/3 · DOI [10.17632/p8fhcw59b7.1](https://doi.org/10.17632/p8fhcw59b7.1) · giấy phép CC BY 4.0

| Hạng mục       | Giá trị                                                                       |
| ---------------- | ------------------------------------------------------------------------------- |
| Kích thước    | 5.445 bản ghi theo ngày × 25 trường, không có giá trị thiếu           |
| Thời gian       | 01/01/2020 → 22/05/2026                                                        |
| Địa điểm     | Đắk Lắk, Lâm Đồng (từ 2020); Đắk Nông, Gia Lai, Kon Tum (từ 03/2021) |
| Biến mục tiêu | `coffee_price_vnd_kg` – giá cà phê Robusta nhân trong nước (VND/kg)    |
| File dùng       | `VNCoffeePrice_mendeley_package_EN_v5 2/vietnam_coffee_price_dataset.csv`     |

**Các trường dữ liệu**

| Nhóm                        | Trường                                                                                                         | Đơn vị            |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------- |
| Thời gian, khu vực         | `date`, `split` (train/val/test), `province`, `commodity`                                                |                      |
| Giá nội địa (mục tiêu) | `coffee_price_vnd_kg`                                                                                          | VND/kg               |
| Thị trường quốc tế      | `london_price_usd_ton`, `london_price_vnd_kg`, `domestic_london_price_gap_vnd_kg`                          | USD/tấn, VND/kg     |
| Tỷ giá                     | `usd_vnd_rate`                                                                                                 | VND/USD              |
| Dầu thế giới              | `brent_price_usd_barrel`, `wti_price_usd_barrel`, `*_vnd_liter_converted`                                  | USD/thùng, VND/lít |
| Xăng dầu nội địa        | `ron95_price_vnd_liter`, `e5ron92_price_vnd_liter`, `diesel_price_vnd_liter`, `kerosene_price_vnd_liter` | VND/lít             |
| Thời tiết                  | `temperature_2m_mean/min/max`, `precipitation_sum`, `rain_sum`                                             | °C, mm              |
| Toạ độ                    | `lat`, `lon`, `coord_source`                                                                               | độ                 |

**Mẫu dữ liệu** (2 dòng đầu, một số cột)

| date       | province | coffee_price_vnd_kg | london_price_usd_ton | usd_vnd_rate | temperature_2m_mean | precipitation_sum |
| ---------- | -------- | ------------------: | -------------------: | -----------: | ------------------: | ----------------: |
| 2020-01-01 | Dak Lak  |              32.639 |                1.380 |       23.171 |                21,6 |               3,7 |
| 2020-01-02 | Dak Lak  |              32.639 |                1.380 |       23.168 |                21,7 |               0,6 |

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

| Bước           | Cách làm                                                                                                 | Kết quả                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Làm sạch       | Chuẩn kiểu ngày, số; nhãn tập về chữ thường; loại dòng thiếu ngày/tỉnh/giá hoặc giá ≤ 0 | 0 dòng bị loại            |
| Điền khuyết   | Không điền biến mục tiêu; biến đầu vào điền trung vị của tập train theo tỉnh               | 0 ô thiếu                  |
| Loại trùng     | Trùng hoàn toàn và trùng khóa (date, province)                                                       | 0 dòng trùng               |
| Chuỗi tuần     | Trung bình 5 tỉnh theo ngày → resample tuần (thứ Sáu) → nội suy tối đa 2 tuần                  | 334 tuần                    |
| Chọn biến vào | 9 biến ngoại sinh; bỏ `domestic_london_price_gap_vnd_kg` vì tính từ giá mục tiêu (rò rỉ)      | 1 mục tiêu + 9 ngoại sinh |
| Chia tập        | Theo thời gian, không xáo trộn                                                                         | 261 / 52 / 21 tuần          |

<div align="center"><img src="NoteBook/images/02_chia_tap.png" width="820" alt="Chia Train / Validation / Test"></div>

---

## 4. Lựa chọn thuật toán

| Mô hình             | Vai trò              | Lý do chọn                                                                                                         |
| --------------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Naive**       | Mốc tối thiểu      | Giá tuần này = giá tuần trước; mọi mô hình phải vượt mốc này                                          |
| **ARIMA**       | Baseline thống kê   | Chuỗi không dừng (ADF p = 0,996), sai phân bậc 1 dừng (p < 0,001) → phù hợp ARIMA d = 1                     |
| **SARIMA**      | Baseline có mùa vụ | Kiểm tra giả thuyết giá có chu kỳ năm (52 tuần)                                                              |
| **STL-XGBoost** | Mô hình đề xuất  | STL tách xu hướng, mùa vụ, phần dư làm đặc trưng; XGBoost học quan hệ phi tuyến với biến ngoại sinh |

**Phân rã STL trên tập Train** (chu kỳ 52, robust). Phần dư vọt lên hơn 40.000 VND/kg tại tuần 26/4 và 3/5/2024, trùng cú sốc giá thực tế.

<div align="center"><img src="NoteBook/images/03_phan_ra_stl.png" width="820" alt="Phân rã STL"></div>

---

## 5. Huấn luyện và chọn siêu tham số

Nguyên tắc chung: **ước lượng tham số chỉ trên Train**, **chọn siêu tham số trên Validation**, **Test chỉ dùng để báo cáo**. Cả ba mô hình dự báo một bước theo kiểu rolling: sau mỗi tuần, giá thực tế được đưa vào lịch sử, tham số mô hình giữ nguyên.

### 5.1 ARIMA

|                            |                                                                   |
| -------------------------- | ----------------------------------------------------------------- |
| Siêu tham số dò         | d = 1 (từ ADF); (p, q) ∈ {0,1,2,3}² → 16 cấu hình           |
| Tiêu chí chọn           | RMSE thấp nhất trên Validation                                 |
| **Cấu hình chọn** | **ARIMA(1, 1, 0)**                                          |
| Trọng số ước lượng   | ar.L1 = 0,098 (p = 0,001) · σ² = 8,94 × 10⁶ · AIC = 4.903,6 |

### 5.2 SARIMA

|                            |                                                                                                 |
| -------------------------- | ----------------------------------------------------------------------------------------------- |
| Siêu tham số dò         | Giữ (1, 1, 0); (P, D, Q, 52) ∈ {(1,0,0), (0,0,1), (1,0,1), (0,1,0), (1,1,0)}                  |
| Tiêu chí chọn           | RMSE thấp nhất trên Validation                                                               |
| **Cấu hình chọn** | **SARIMA(1, 1, 0)(0, 0, 1, 52)**                                                          |
| Trọng số ước lượng   | ar.L1 = 0,126 (p < 0,001) · ma.S.L52 = 0,168 (p = 0,36, không có ý nghĩa) · AIC = 3.956,1 |

<table>
<tr>
<td align="center" width="50%"><img src="NoteBook/images/04_arima.png" alt="ARIMA"><br><sub>ARIMA(1,1,0)</sub></td>
<td align="center" width="50%"><img src="NoteBook/images/05_sarima.png" alt="SARIMA"><br><sub>SARIMA(1,1,0)(0,0,1,52)</sub></td>
</tr>
</table>

### 5.3 STL-XGBoost

Mô hình dự báo **mức thay đổi giá** Δy<sub>t</sub> = y<sub>t</sub> − y<sub>t−1</sub> rồi cộng vào giá tuần trước, thay vì dự báo trực tiếp mức giá. Cây quyết định không ngoại suy được ra ngoài khoảng giá đã thấy khi huấn luyện, nên học mức thay đổi giúp mô hình theo kịp khi giá sang vùng mới.

```mermaid
flowchart LR
    H[Lịch sử giá<br>trước tuần t] --> S[STL<br>period 52 · robust]
    S --> T[trend_slope_13 · trend_chg_4<br>seasonal_diff]
    S --> R[resid_lag 1 · 4 · 52]
    H --> D[price_diff_lag 1 · 2 · 4 · 13]
    H --> Mv[price − MA 4 · 13 · 52]
    X[Ngoại sinh dạng thay đổi<br>London 1w · 4w · tỷ giá · Brent<br>spread · nhiệt độ · mưa] --> F
    T & R & D & Mv --> F[Vector đặc trưng 20 chiều]
    F --> G[XGBoost] --> P[Δŷ_t]
    P --> Y[ŷ_t = y_t−1 + Δŷ_t]
    Y -. giá thực tế tuần t<br>thêm vào lịch sử .-> H
```

|                         |                                                                                                                                       |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Đặc trưng đầu vào | 20 chiều, đều là đại lượng dừng: 6 từ STL, 4 thay đổi giá trễ, 3 giá trừ trung bình trượt, 7 từ biến ngoại sinh |
| Tập huấn luyện       | 157 mẫu (tuần thứ 104 → 261 của Train), mỗi mẫu chỉ dùng lịch sử trước nó (tránh rò rỉ)                              |
| Nhãn                   | Mức thay đổi giá Δy<sub>t</sub> (VND/kg); dự báo giá = giá tuần trước + Δŷ<sub>t</sub>                                  |

**Siêu tham số XGBoost** (dò lưới 1.152 tổ hợp trên Validation, chọn RMSE thấp nhất)

| Tham số             |          Giá trị | Tham số             | Giá trị |
| -------------------- | -----------------: | -------------------- | --------: |
| `n_estimators`     |                 50 | `subsample`        |      0,85 |
| `max_depth`        |                  3 | `colsample_bytree` |      0,85 |
| `learning_rate`    |                0,1 | `reg_alpha` (L1)   |       0,1 |
| `min_child_weight` |                  5 | `reg_lambda` (L2)  |       1,0 |
| `objective`        | `reg:squarederror` | `refit_every`      |        13 |

Đặc trưng ngoại sinh dùng hoàn toàn dữ liệu trễ đến hết tuần t−1 (loại bỏ rò rỉ tuần t), kết hợp tín hiệu giá đóng cửa cuối tuần t−1 (`eow_london_price_vnd_kg`, `eow_usd_vnd_rate`, `eow_brent_price_usd_barrel`). Huấn luyện lại định kỳ mỗi quý (`refit_every = 13`) khi rolling.

<div align="center"><img src="NoteBook/images/06_stl_xgboost.png" width="820" alt="STL-XGBoost"></div>

---

## 6. Kết quả

**Chỉ số:** MAE và RMSE (VND/kg), MAPE (%). Dự báo một bước rolling trên Validation và Test. Giá trị tốt nhất mỗi cột in đậm.

<table>
<tr>
<td valign="top" width="50%">

**Validation** (2025, 52 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **3.120** | **3.796** | **2,77 %** |
| ARIMA(1,1,0) | 3.347 | 4.510 | 2,98 % |
| Naive | 3.360 | 4.560 | 2,99 % |
| SARIMA(1,1,0)(0,0,1,52) | 3.483 | 4.569 | 3,10 % |

</td>
<td valign="top" width="50%">

**Test** (01–05/2026, 21 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **1.061** | **1.435** | **1,14 %** |
| Naive | 1.484 | 1.945 | 1,60 % |
| ARIMA(1,1,0) | 1.485 | 1.966 | 1,60 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.519 | 2.046 | 1,64 % |

</td>
</tr>
</table>

<div align="center"><img src="NoteBook/images/07_so_sanh_3_mo_hinh.png" width="880" alt="So sánh 3 mô hình"></div>

**Nhận xét**

- **STL-XGBoost tốt nhất trên cả hai tập**: MAE thấp hơn Naive khoảng 30 % trên Validation (2.357 so với 3.360 VND/kg) và khoảng 15 % trên Test (1.263 so với 1.484 VND/kg); độ lệch trung bình trên Test chỉ +30 VND/kg và đoán đúng chiều ở 18/21 tuần.
- ARIMA và SARIMA gần bằng Naive: hệ số AR nhỏ, hệ số mùa vụ không có ý nghĩa thống kê → về bản chất vẫn là "giá tuần này ≈ giá tuần trước". Với giá tuần, Naive đã là mốc khó vượt.
- Mức cải thiện so với Naive khoảng 221 VND/kg trên Test, có ý nghĩa thực tế nhưng chưa kiểm định thống kê. Đúng với lưu ý ở chương lý thuyết: mô hình kết hợp phải được kiểm chứng, không mặc nhiên tốt hơn mô hình đơn.

---

## 7. Đánh giá và giới hạn

**Mục tiêu đặt ra ở mục 1:** dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA.

| Mô hình               | Kỳ vọng ban đầu                        | MAPE Test | Kết quả                                                                                             |
| ----------------------- | ------------------------------------------ | --------: | ----------------------------------------------------------------------------------------------------- |
| Naive                   | Mốc tối thiểu để so sánh             |    1,60 % | Là mốc, không đánh giá                                                                          |
| ARIMA(1,1,0)            | Baseline thống kê, mong vượt Naive     |    1,60 % | **Chưa vượt Naive.** Hệ số AR nhỏ (0,10) nên dự báo gần như bằng giá tuần trước |
| SARIMA(1,1,0)(0,0,1,52) | Kiểm tra giá có chu kỳ năm hay không |    1,64 % | **Chưa vượt Naive.** Mùa vụ không có ý nghĩa thống kê (p = 0,36)                     |
| STL-XGBoost             | Mô hình đề xuất, phải vượt cả ba  |    1,36 % | **Đạt.** Thấp hơn cả ba ở mọi chỉ số, trên cả Validation và Test                    |

**Đã đạt được**

- Mục tiêu chính đạt: STL-XGBoost có sai số thấp hơn cả ba mô hình so sánh. Trên Validation, MAE giảm từ 3.360 (Naive) xuống 2.357 VND/kg (~30 %); trên Test, MAE 1.263 so với 1.484 của Naive (~15 %), RMSE giảm từ 1.945 xuống 1.682 VND/kg.
- Với người dùng: sai số 1,36 % tương đương khoảng 1.263 VND/kg trên mức giá 90.000. Mô hình đoán đúng chiều tăng/giảm ở 18/21 tuần Test với độ lệch trung bình gần 0 (+30 VND/kg), đủ để tham khảo xu hướng tuần tới.
- Về phương pháp: ARIMA, SARIMA cho thấy chuỗi giá tuần gần như bước ngẫu nhiên và không có mùa vụ năm, nên cần mô hình kết hợp có biến ngoại sinh mới vượt được Naive.

**Chưa đạt được**

- Mức cải thiện so với Naive còn vừa phải (khoảng 221 VND/kg trên Test), chưa kiểm định thống kê.
- Ở các tuần giá nhảy mạnh (hơn 3.000 VND/kg), mô hình sai gần bằng Naive vì chỉ có dữ liệu đến tuần trước (trên Test, 4 tuần như vậy có MAE 3.268 so với 774 ở 17 tuần còn lại); chưa cảnh báo sớm được cú sốc giá.
- Chỉ dự báo một tuần kế tiếp; dự báo 2–4 tuần chưa được thử.
- Test chỉ có 21 tuần, nằm trong một giai đoạn giá giảm; chưa thử trên từng tỉnh.

**Kết luận:** đề tài đạt mục tiêu đặt ra. STL-XGBoost là mô hình tốt nhất trong bốn mô hình so sánh, nhưng mức vượt trội còn khiêm tốn và chưa dự báo được các cú sốc giá.

**Hướng tiếp theo:** mở rộng lưới siêu tham số (hoặc dùng Optuna/Bayesian optimization); kiểm định thống kê sự khác biệt với Naive (Diebold-Mariano); huấn luyện lại định kỳ khi rolling (`refit_every`); thử dự báo nhiều bước (2–4 tuần); thử huấn luyện trên chuỗi từng tỉnh.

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
│   ├── evaluation.md                     Chỉ số, kết quả, đánh giá theo mục tiêu, hướng cải thiện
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

| Mốc           | Nội dung                                                                    | Người làm  |
| -------------- | ---------------------------------------------------------------------------- | ------------- |
| 11/2026        | Khởi tạo repo, dữ liệu, EDA, tiền xử lý                               | Tanhlee, Bảo |
| 03–04/12/2026 | STL, phân tích cú sốc giá, pipeline STL-XGBoost, cơ sở lý thuyết    | Tanhlee       |
| 06/12/2026     | ARIMA, SARIMA                                                                | Hiệp         |
| 07/12/2026     | Dọn repo, tách `src/`, so sánh 3 mô hình, README, DOC, báo cáo HTML | Bảo          |
| 09/12/2026     | Sửa STL-XGBoost sang dự báo mức thay đổi giá, vượt baseline         | Tanhlee       |
| 11/12/2026     | Tối ưu siêu tham số XGBoost (dò lưới 1.152 tổ hợp trên Validation) | Tanhlee       |
| 12/12/2026     | Hoàn thiện `README.md` tổng kết dự án                              | Nhóm         |

**Rủi ro chính:** mức cải thiện so với baseline còn vừa phải và Test ngắn, cần kiểm định thêm; kết quả STL-XGBoost có thể lệch nhỏ giữa máy do phiên bản `xgboost` (đã cố định `random_state = 42`, chênh lệch quan sát được khoảng 20 VND/kg MAE).

<div align="center">

Tanhlee · Hiệp · Quốc Bảo — [github.com/tanhlee2603/VegetableStock](https://github.com/tanhlee2603/VegetableStock)

</div>
