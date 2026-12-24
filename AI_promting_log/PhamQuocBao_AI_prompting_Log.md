Hãy đọc phần mô tả bộ dữ liệu trong notebook dự báo giá cà phê Robusta và tóm tắt bộ dữ liệu gồm những thông tin chính nào. Trình bày bằng ngôn ngữ dễ hiểu, chỉ dựa trên nội dung notebook.

Dựa vào tên và ý nghĩa các cột trong bộ dữ liệu, hãy phân nhóm chúng thành những nhóm thông tin phù hợp như thời gian, giá cà phê, thị trường, thời tiết và địa lý. Giải thích ngắn gọn mỗi nhóm chứa loại thông tin gì.

Trong dự án này, cột `coffee_price_vnd_kg` đại diện cho thông tin nào? Hãy giải thích ý nghĩa của tên cột và đơn vị đo theo cách người mới học khoa học dữ liệu có thể hiểu.

Hãy giải thích vì sao `coffee_price_vnd_kg` được chọn làm biến mục tiêu cho bài toán. Liên hệ câu trả lời với mục đích dự báo của dự án, không đưa ra kết luận vượt quá thông tin trong notebook.

Hãy phân biệt biến mục tiêu và biến đầu vào trong bài toán dự báo giá cà phê. Dùng ví dụ từ các cột thực tế của bộ dữ liệu để giải thích vai trò của từng loại biến.

Các biến về giá cà phê London, tỷ giá, năng lượng và thời tiết có thể cung cấp những thông tin gì cho mô hình? Hãy giải thích đây là các yếu tố đầu vào được xem xét, không khẳng định chúng chắc chắn gây ra thay đổi giá.

Hãy phân tích biểu đồ diễn biến giá cà phê của 5 tỉnh trong notebook. Nêu những điểm giống và khác nhau đáng chú ý, đồng thời chỉ sử dụng nhận xét có thể quan sát được từ biểu đồ.

Dựa vào kết quả so sánh giá giữa 5 tỉnh, hãy giải thích liệu diễn biến giá có đủ tương đồng để cân nhắc tạo một chuỗi giá đại diện hay không. Nêu căn cứ từ kết quả notebook và tránh khẳng định quá mức.

Vì sao cần khảo sát và so sánh giá cà phê giữa các tỉnh trước khi chuẩn hóa dữ liệu thành một chuỗi chung? Hãy giải thích mối liên hệ giữa bước EDA này với quyết định xử lý dữ liệu ở bước tiếp theo.

Hãy giải thích ma trận tương quan trong phần EDA cho biết điều gì và cách đọc hệ số tương quan giữa giá cà phê với các biến khác. Trình bày đơn giản, không xem tương quan là bằng chứng nhân quả.

Dựa trên ma trận tương quan thực tế trong notebook, biến nào có mức tương quan cao nhất với giá cà phê? Hãy nêu giá trị nếu có trong kết quả và giải thích ý nghĩa của nó trong phạm vi phân tích thăm dò.

Nếu một biến có tương quan cao với giá cà phê, điều đó có chứng minh biến ấy làm giá cà phê tăng hoặc giảm không? Hãy giải thích sự khác biệt giữa mối liên hệ thống kê và quan hệ nhân quả bằng ví dụ phù hợp với dự án.

Kết quả EDA có thể hỗ trợ nhóm cân nhắc các biến đầu vào như thế nào? Hãy nêu giới hạn của việc chọn biến chỉ dựa trên biểu đồ hoặc tương quan, và không tự kết luận biến nào chắc chắn cải thiện mô hình.

Hãy giải thích vì sao cần làm sạch dữ liệu trước khi đưa vào mô hình dự báo chuỗi thời gian. Liên hệ với những rủi ro như sai định dạng, giá trị không hợp lệ hoặc một bản ghi bị tính nhiều lần.

Trong bước làm sạch, notebook đã chuẩn hóa những loại thông tin nào, chẳng hạn ngày tháng, kiểu số hoặc tên tỉnh? Hãy tóm tắt thao tác và mục đích của từng loại theo đúng quy trình đã cài đặt.

Hãy giải thích quy tắc notebook dùng để xử lý các dòng thiếu ngày, thiếu tỉnh, thiếu giá hoặc có giá không hợp lệ. Phân biệt rõ điều kiện xử lý với số dòng thực tế bị loại sau khi chạy.

Vì sao không nên tùy tiện điền giá cà phê bị thiếu khi giá đó là biến mục tiêu? Hãy giải thích nguy cơ tạo ra giá trị không có thật và ảnh hưởng của việc đó đến quá trình huấn luyện, đánh giá mô hình.

Nếu một biến đầu vào bị thiếu, notebook có thể xử lý bằng cách nào và vì sao cần chọn phương pháp điền phù hợp? Hãy giải thích trung vị theo cách dễ hiểu, đồng thời kiểm tra cách làm thực tế trong notebook trước khi nêu kết luận.

Vì sao cần tính giá trị điền cho biến đầu vào từ tập Train thay vì dùng toàn bộ dữ liệu? Hãy giải thích khái niệm rò rỉ thông tin từ tương lai trong bài toán chuỗi thời gian một cách dễ hiểu.

Hãy kiểm tra cách notebook xác định các bản ghi trùng lặp, bao gồm những cột nào được dùng để nhận diện một quan sát lặp. Giải thích vì sao loại bỏ bản ghi trùng là cần thiết trước khi tổng hợp giá.

Dựa vào kết quả chạy tiền xử lý trong notebook, hãy cho biết có bao nhiêu dòng bị loại, ô thiếu và bản ghi trùng. Trình bày đúng số liệu thực tế, đồng thời phân biệt kết quả kiểm tra với các quy tắc xử lý được viết trong mã.
