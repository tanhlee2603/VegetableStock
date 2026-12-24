# Nhật ký AI Prompting cá nhân

**Đề tài:** Dự báo giá cà phê Việt Nam bằng ARIMA, SARIMA và STL-XGBoost  
**Mục đích:** Lưu lại các prompt đã dùng, phần câu trả lời nào giữ lại để xài và cách mình tự kiểm tra trước khi đưa vào code hay báo cáo.

## Mấy nguyên tắc tự nhắc mình

- Hỏi gì cũng nói rõ bối cảnh trước: đang làm tới đâu, tên file/hàm, đầu vào, đầu ra mong muốn và giới hạn liên quan.
- Không nhờ AI tự bịa số liệu, tài liệu tham khảo, kết quả chạy hay thông tin chưa có trong dữ liệu.
- Bài chuỗi thời gian nên lúc nào cũng nhắc rõ không xáo trộn dữ liệu và tránh rò rỉ thông tin từ Validation/Test vào Train.
- Câu nào AI trả lời cũng phải tự check lại bằng code, notebook, tài liệu gốc hoặc tự tính lại trước khi dùng.
- Không gửi thông tin cá nhân, mật khẩu/thông tin đăng nhập hay dữ liệu không được phép chia sẻ.
- Tự viết lại phần giải thích theo cách hiểu của mình, và ghi chú việc dùng AI hỗ trợ theo yêu cầu của giảng viên hoặc khoa.

## Prompt mẫu dùng cho đề tài

### 1. Hiểu dữ liệu và quy trình

```text
Mình đang làm đề tài dự báo giá cà phê Việt Nam. Bạn đọc phần code/tài liệu mình gửi rồi giải thích lại quy trình theo đúng thứ tự: đọc dữ liệu, làm sạch, gộp giá 5 tỉnh theo ngày, chuyển sang tuần W-FRI, chia Train/Validation/Test theo thời gian, huấn luyện và đánh giá.

Trong nội dung gửi có gì thì nói đúng cái đó, thiếu chỗ nào cứ ghi rõ để mình tự mở file kiểm tra chứ đừng đoán. Xem giúp luôn có chỗ nào dễ bị rò rỉ dữ liệu không nhé. Giải thích bằng tiếng Việt dễ hiểu cho sinh viên, tách rõ đâu là cái có thật trong code và đâu là bạn đề xuất thêm.

[Dán code hoặc tài liệu]
```

### 2. Rà soát tiền xử lý và chia tập

```text
Bạn rà giúp mình đoạn code [dán code hoặc tên hàm] xử lý chuỗi giá cà phê theo tuần. Bài mình dùng tần suất W-FRI, chia Train 2020-2024, Validation 2025 và Test 01-05/2026.

Kiểm tra kỹ ngày tháng, dữ liệu thiếu/trùng, cách chia theo thời gian và mấy bước dễ bị rò rỉ tương lai như nội suy, điền giá trị thiếu, chuẩn hóa hay tạo lag. Nếu thấy vấn đề thì chỉ rõ chỗ nào, vì sao và gợi ý cách sửa tối thiểu thôi, không tự ý đổi thiết kế mô hình. Với lại nếu bạn không chạy thử được code thì đừng nói như thể code đã chạy xong rồi nha.
```

### 3. Giải thích STL-XGBoost

```text
Nhờ bạn giải thích cách pipeline STL-XGBoost trong [tên file/hàm] dự báo giá cà phê. Trong bài mình, mô hình dự báo mức thay đổi Δy_t rồi cộng vào giá tuần trước, chạy rolling 1 bước.

Nói rõ giúp mình vai trò của STL, các biến đầu vào, cách tạo target và cách đoạn code tránh dùng thông tin tương lai. Chỉ bám vào code/tài liệu mình dán thôi, chỗ nào chưa rõ thì liệt kê câu hỏi để mình tự kiểm tra lại. Cuối cùng gợi ý giúp mình một đoạn ngắn để mình tự diễn đạt lại đưa vào báo cáo.

[Dán code hoặc tài liệu]
```

### 4. Đọc và diễn giải kết quả

```text
Đây là bảng MAE, RMSE, MAPE trên Validation (2025) và Test (01-05/2026) của các mô hình Naive, ARIMA, SARIMA và STL-XGBoost trong bài mình. Bạn giúp mình đọc và nhận xét bảng này với.

Không cần tự tính thêm chỉ số mới nếu thiếu dữ liệu gốc. Chỉ rõ mô hình nào tốt nhất theo từng chỉ số, chênh lệch nhiều hay ít và kết luận còn giới hạn gì. Tách bạch giúp mình giữa điều thấy thẳng trên bảng với phần suy đoán nguyên nhân; vì chưa có kiểm định thống kê nên đừng khẳng định kiểu "tốt hơn có ý nghĩa thống kê" nhé. Viết tiếng Việt giọng báo cáo nhưng dễ đọc.

[Dán bảng kết quả]
```

### 5. Hỗ trợ sửa lỗi Python

```text
Mình chạy [tên hàm/cell] trong bài giá cà phê thì gặp lỗi này.
Traceback: [dán full traceback]
Đầu vào và kết quả mình mong đợi: [mô tả ngắn]

Bạn xem giúp lỗi nằm ở đâu dựa trên traceback với đoạn code bên dưới. Gợi ý cách sửa nhỏ nhất thôi, giải thích ngắn gọn vì sao sửa vậy là ổn, và chỉ mình một cách test nhỏ để tự kiểm tra lại. Đừng viết lại cả pipeline hay đoán kết quả sau khi chạy nha.

[Dán đoạn code bị lỗi]
```

### 6. Soạn nội dung báo cáo

```text
Mình cần lên dàn ý cho mục [tên mục] trong báo cáo dự báo giá cà phê Việt Nam bằng ARIMA, SARIMA và STL-XGBoost.

Thông tin và số liệu mình đã kiểm tra sẵn:
[dán số liệu / định nghĩa / kết quả]

Giữ nguyên số liệu với đơn vị giúp mình, đừng thêm nguồn tham khảo hay kết quả nào mình chưa đưa. Chỗ nào cần trích dẫn thì đánh dấu [cần trích dẫn] để mình tự bổ sung. Lưu ý thêm các giới hạn cho sát thiết kế bài mình (đánh giá rolling 1 bước, tập Test có 21 tuần). Viết tiếng Việt tự nhiên, tránh nói quá mức dữ liệu cho phép.
```