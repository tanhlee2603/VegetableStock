# Nguyên tắc làm việc nhóm và quy tắc sử dụng AI

Áp dụng cho mọi thành viên: Tanhlee, Hiệp, Quốc Bảo. Mục tiêu: kết quả tái lập được, lịch sử rõ ràng, không ai phải sửa lại việc người khác đã làm.

---

## Phần 1. Nguyên tắc làm việc nhóm

### 1.1 Git và nhánh

| Quy tắc | Cụ thể |
|---|---|
| Không commit thẳng lên `main` | Làm trên nhánh `dev` (hoặc nhánh riêng theo tính năng), tạo Pull Request vào `main` |
| Pull trước khi làm | `git pull origin dev` trước mỗi phiên làm việc để tránh xung đột notebook |
| Một commit, một việc | Mỗi commit hoàn thành một phần rõ ràng; thông điệp tiếng Việt, mô tả việc đã làm, ví dụ "hoàn thành pipeline STL-XGBoost" |
| Không commit file rác | `.DS_Store`, `__pycache__/`, `.ipynb_checkpoints/`, file CSV sinh ra khi chạy (`arima_sarima_*.csv`) |
| Không commit dữ liệu thô mới | Chỉ giữ `vietnam_coffee_price_dataset.csv`. Dữ liệu khác ghi nguồn vào README và tải khi cần |
| PR phải có mô tả | Làm gì, thay đổi file nào, kết quả chạy ra sao |

### 1.2 Mã nguồn

| Quy tắc | Cụ thể |
|---|---|
| Logic nằm trong `src/` | Hàm xử lý dữ liệu, mô hình, đánh giá viết trong `src/`. Notebook chỉ gọi hàm, hiển thị bảng và biểu đồ |
| Không sửa hàm đang được dùng mà không báo | Đổi chữ ký hàm trong `src/` phải chạy lại notebook và báo nhóm |
| Đặt tên nhất quán | Hàm và biến tiếng Anh, snake_case; chú thích và docstring tiếng Việt |
| Không hard-code đường dẫn | Dùng `find_dataset()`; không ghi đường dẫn máy cá nhân hay `/content/` của Colab vào code |
| Cố định ngẫu nhiên | `random_state = 42` cho mọi mô hình có yếu tố ngẫu nhiên |

### 1.3 Notebook

| Quy tắc | Cụ thể |
|---|---|
| Chạy lại từ đầu trước khi push | Kernel → Restart & Run All. Notebook push lên phải chạy được liền mạch, không lỗi |
| Lưu kèm output | Output là demo cho người không chạy lại; không xoá output trước khi commit |
| Một mục, một việc | Giữ đúng cấu trúc đánh số 1 → 14; thêm mục mới thì đánh số tiếp, không chèn khung mẫu từ bài khác |
| Không để cell trống, cell Colab | Xoá `!git clone`, `%cd`, cell rỗng trước khi commit |
| Số liệu trong markdown phải khớp output | Khi chạy lại mà số đổi, sửa lại phần nhận xét |

### 1.4 Thí nghiệm và đánh giá

| Quy tắc | Cụ thể |
|---|---|
| Chia tập theo thời gian | Train 2020–2024, Validation 2025, Test 2026. Không xáo trộn, không đổi mốc nếu chưa thống nhất nhóm |
| Test chỉ để báo cáo | Mọi lựa chọn mô hình, siêu tham số, đặc trưng đều dựa trên Train và Validation. Không nhìn Test rồi chỉnh |
| Không rò rỉ tương lai | Đặc trưng tại tuần t chỉ dùng dữ liệu trước t; thống kê điền khuyết lấy từ Train; STL chạy trên lịch sử trước thời điểm dự báo |
| So sánh công bằng | Mọi mô hình dùng cùng tập, cùng cách dự báo rolling một bước, cùng ba chỉ số MAE, RMSE, MAPE |
| Báo cáo kết quả thật | Mô hình kém hơn baseline vẫn phải ghi đúng, kèm phân tích nguyên nhân. Không bỏ bớt, không chọn kết quả đẹp |
| Ghi lại cấu hình | Mỗi lần thay đổi siêu tham số, ghi vào `DOC/parameters.md` kèm kết quả Validation |

### 1.5 Tài liệu

| Quy tắc | Cụ thể |
|---|---|
| Một README duy nhất | Ở gốc repo. Tài liệu chi tiết đặt trong `DOC/` và liên kết từ README |
| Ảnh lấy từ notebook | Biểu đồ trong tài liệu phải trích từ output notebook, lưu `NoteBook/images/`, đặt tên có số thứ tự |
| Trích nguồn | Dữ liệu, công thức, nhận định từ bài báo phải ghi nguồn (DOI, tác giả) |
| Cập nhật đồng bộ | Đổi kết quả thì cập nhật cả notebook, README và `DOC/evaluation.md` |

---

## Phần 2. Quy tắc sử dụng AI

AI (ChatGPT, Claude, Copilot, Gemini và tương tự) được dùng như công cụ hỗ trợ. Người commit chịu trách nhiệm cuối cùng về mọi dòng code và mọi con số.

### 2.1 Được dùng AI để

- Giải thích lý thuyết, thuật toán, thông báo lỗi.
- Gợi ý cấu trúc code, viết nháp hàm, refactor, viết docstring.
- Soát chính tả, trình bày lại văn bản, dịch thuật ngữ.
- Tóm tắt tài liệu, gợi ý hướng cải thiện mô hình.
- Dọn repo, viết README, tạo sơ đồ.

### 2.2 Không được dùng AI để

| Không được | Lý do |
|---|---|
| Bịa số liệu, kết quả, trích dẫn | Mọi con số trong báo cáo phải có output notebook hoặc nguồn kiểm chứng được |
| Dán nguyên văn vào báo cáo mà không đọc hiểu | Hội đồng có thể hỏi bất kỳ câu nào; phải giải thích được |
| Tự ý thêm, xoá, đổi ngoài yêu cầu | AI chỉ làm đúng việc được giao; thêm gì phải hỏi trước và được người giao việc đồng ý |
| Thay thế việc chạy thực nghiệm | AI không được "ước lượng" kết quả thay cho việc chạy notebook |
| Đưa dữ liệu nhạy cảm | Không dán thông tin cá nhân, tài khoản, mật khẩu, file nội bộ không thuộc đề tài |
| Chọn mô hình thay nhóm | AI đề xuất, nhóm quyết định và ghi lý do |

### 2.3 Quy trình khi dùng AI

```mermaid
flowchart LR
    A[Giao việc rõ ràng<br>phạm vi · file · đầu ra] --> B[AI làm]
    B --> C{Đọc hiểu<br>từng dòng?}
    C -- chưa --> D[Hỏi AI giải thích<br>hoặc tự tra tài liệu]
    D --> C
    C -- rồi --> E[Chạy lại<br>kiểm tra output]
    E --> F{Khớp kỳ vọng?}
    F -- không --> B
    F -- có --> G[Commit<br>ghi rõ phần AI hỗ trợ]
```

| Bước | Yêu cầu |
|---|---|
| Giao việc | Nói rõ sửa file nào, không sửa file nào, đầu ra mong muốn. Ví dụ: "chỉ chỉnh khung notebook, không sửa mô hình" |
| Kiểm tra code | Đọc hiểu từng hàm AI viết. Không hiểu thì chưa commit |
| Kiểm tra số liệu | Mọi con số AI viết vào tài liệu phải đối chiếu với output notebook |
| Kiểm tra lý thuyết | Công thức, nhận định về STL, ARIMA, XGBoost phải so với tài liệu gốc (Cleveland 1990, Chen & Guestrin 2016, giáo trình) |
| Chạy lại | Code AI viết phải chạy được trên máy mình trước khi push |
| Ghi nhận | Commit hoặc PR ghi "có hỗ trợ của AI" ở phần tương ứng; không cần ghi cho từng dòng |

### 2.4 Trong báo cáo và bảo vệ

- Phần phương pháp, kết quả, phân tích do nhóm viết hoặc đã sửa lại bằng lời của mình; AI chỉ hỗ trợ trình bày.
- Nếu trường hoặc giảng viên có quy định riêng về khai báo sử dụng AI, tuân theo quy định đó và ghi vào phần phụ lục.
- Khi được hỏi "phần này ai làm", trả lời đúng: ai giao việc, AI hỗ trợ gì, ai kiểm tra.

### 2.5 Ví dụ đã áp dụng trong đề tài

| Việc | AI hỗ trợ | Thành viên kiểm tra |
|---|---|---|
| Dọn repo, xoá file không dùng | Liệt kê file và lý do, nhóm duyệt từng mục rồi mới xoá | Bảo |
| Tách code vào `src/` | AI viết module, chạy lại toàn bộ notebook để xác nhận kết quả không đổi | Bảo |
| README và tài liệu `DOC/` | AI soạn, số liệu lấy từ output notebook, nhóm đối chiếu | Bảo |
| Đánh giá mô hình theo mục tiêu | AI tính feature importance và sai số từng tuần từ notebook, nhóm đọc và kết luận | Bảo |

---

## Phần 3. Checklist trước khi push

- [ ] Đã `git pull origin dev`
- [ ] Notebook Restart & Run All không lỗi, output đã lưu
- [ ] Không có file rác, file CSV sinh ra, cell trống, cell Colab
- [ ] Số liệu trong README và `DOC/` khớp output notebook
- [ ] Code AI viết đã đọc hiểu và chạy thử
- [ ] Commit message mô tả đúng việc đã làm
- [ ] Tạo PR vào `main`, không push thẳng `main`
