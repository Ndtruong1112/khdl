# Hướng dẫn Bảo vệ & Vấn đáp Đồ án CSE3040 — Nguyễn Duy Trường (`24110276`)

Tài liệu này tổng hợp sẵn lời giải đáp ngắn gọn cho các câu hỏi trọng tâm khi trình bày trên **Dashboard sống (IBM Carbon v11)** và **6 trang [slide gốc.pdf](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/reports/slides/slide%20g%E1%BB%91c.pdf)** + bộ slide chi tiết [Representing Data Presentation.pdf](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/reports/slides/Representing%20Data%20Presentation.pdf).

---

## 1. Phát biểu bài toán trong 30 giây (Khớp Slide 1–5)
- **Tên đề tài:** *Dự đoán và cảnh báo sớm nguy cơ vi phạm SLA nhằm hỗ trợ ra quyết định ở cấp Quản lý tác nghiệp trong dịch vụ CNTT.*
- **Áp lực nghiệp vụ (Slide 2):** Mức độ ưu tiên ban đầu không phản ánh hết rủi ro (`1 - Critical` vẫn có `19,5%` đúng hạn, `4 - Low` vẫn có `14,7%` trễ, còn `3 - Moderate` tuy trễ `36,1%` lại chiếm tới **`93,86%`** tổng ca trễ). Nếu xử lý trễ sẽ bị phạt tiền hợp đồng SLA.
- **Loại bài toán ML:** **Phân lớp nhị phân có xác suất** tính $p_i = P(Y_i=1 \mid X_i) = \frac{1}{1 + e^{-(\beta_0 + \sum \beta_j X_{ij})}}$ ngay lúc mở ticket (`t = 0`).
- **Định nghĩa Vi phạm SLA:** `sla_violation = 1` khi `made_sla == False`.
- **Dữ liệu (Slide 4):** Nhật ký gốc ServiceNow UCI `141.712 × 36` → file sạch `clean_incident_data.csv` chuẩn hóa **`24.918 × 10` cột** (`9` đặc trưng lúc mở + `sla_violation`, 0 null). Các cột vận hành bổ sung (`number`, `resolution_time_hours`, `reassignment_count`) chỉ ghép trong bộ nhớ từ raw CSV để hiển thị thống kê mô tả, không nằm trong dữ liệu sạch hay mô hình.

---

## 2. Kịch bản Demo theo đúng Quy trình 5 bước (Slide 6) ngay trên Dashboard

1. **Bước 1 & 2 (Tab 1 — `1. Dự đoán & Tổng quan`):**
   - Kéo thanh trượt Ngưỡng Vàng/Đỏ (`0.35 / 0.55`): giải thích máy chỉ xuất xác suất (`ROC-AUC = 0.8075` đứng yên), còn ngưỡng do quản lý chọn theo tải xử lý (`73,6%` độ phủ ca trễ trong `44,6%` ticket Đỏ + Vàng).
   - Chỉ Biểu đồ 2 (`Rủi ro thực tế theo Priority`) và Biểu đồ 4 (`Beta & Odds Ratio`).
2. **Bước 3 & 4 (Tab 2 — `2. Đề xuất & Kịch bản`):**
   - Thừa nhận ngay với thầy: nếu dồn lực toàn bộ tầng Đỏ không xét giới hạn (**Kịch bản A**, `1.270` ca so với trần `450` ca) sẽ **vượt tải `820` ca** và làm chậm thêm nhóm Vàng (`~115` ca **ngoài ngưỡng**).
   - Nêu rõ với thầy: vì dữ liệu UCI không có cột tiền tệ nên trần công suất/ngân sách/hiệu quả là **tham số giả định minh họa**; còn **Kịch bản B** (định tuyến `Cat/Subcat t=0`), **Kịch bản C** (đo `X→X'` trực tiếp từ mô hình `-13,0` ca), và **Kịch bản D** (điều phối nhóm Moderate trong giới hạn ca trực `0` tràn tải) cho quản lý tác nghiệp tự chọn và lưu quyết định.
3. **Bước 5 (Tab 4 — `4. Mô phỏng & Theo dõi`):**
   - Dưới **Bảng cảnh báo sớm**, bấm nút **`Mô phỏng t=0`** trên một dòng ticket bất kỳ (ví dụ `INC0119390`, `Self service`, `Unknown_Symptom`, `85,3%`) → Form phía trên tự nạp đủ **9 biến `t=0`**, hiển thị đúng công thức $z = \beta_0 + \sum \beta_j X_j$ (Slide 5) và 8 yếu tố `Beta × x`.
   - Bấm **`Thử chuẩn hóa Triệu chứng t=0 (Symptom 491)`** → cho thấy ngay xác suất giảm từ `85,3% → 84,3%` (`-1,0 điểm %`).
   - Bấm 2 mẫu thật đều là `3 - Moderate` (`INC0000820` ~`87,9%` vs `INC0014595` ~`8,0%`) để chứng minh lý do phải chấm điểm lúc `t=0`.
4. **Kiểm chứng & Dữ liệu gốc (Tab 5 — `5. Mô hình & Dữ liệu`):**
   - Cho xem nhanh bảng đối chiếu 3 thuật toán (`0.8075` / `0.7647` / `0.8084`), kiểm chứng `Out-of-time` Tháng 5 (`23,1%` vs thực tế `22,5%`, `ROC-AUC = 0.7665`), và chuyển qua lại **`Dữ liệu sạch (10 cột - Slide 4)`**, **`Ghép vận hành từ Raw (18 cột)`**, **`Dữ liệu gốc thô (36 cột)`** (tìm `INC0000045`).

---

## 3. Bộ câu hỏi phản biện thầy hay hỏi khi vấn đáp

| Câu hỏi của thầy | Cách trả lời & Bằng chứng mở ngay trên Dashboard / Code |
| :--- | :--- |
| **"Tại sao dùng `Logistic Regression` mà không dùng `Random Forest` hay kết hợp thêm?"** | Trên `80/20`, `LR` (`AUC 0.8075`) dẫn đầu cả `F1@0.50` (`0.6095`) và `F1@0.35` (`0.6637`) so với `RF` (`0.5152` và `0.6594`). Quan trọng nhất khi test **tương lai Tháng 5 (Out-of-time, `7.508` ca)**, **`LR` vượt `RF`** cả về `ROC-AUC` (`0.7665` vs `0.7532`), `PR-AUC` (`0.5000` vs `0.4861`) và độ khớp xác suất (`23,1%` vs thực tế `22,5%`, trong khi `RF` bị lệch lên `30,6%`). Ngoài ra `LR` giải trình được trực tiếp `Beta / z` ở Tab 4 theo đúng công thức Slide 5. |
| **"Tại sao trong Form mô phỏng đẩy từ `2 - High` lên `1 - Critical` xác suất lại thấp hơn?"** | Đây là quy luật thật trong dữ liệu: `2 - High` trễ tới **`97,11%` (`302/311` ca)**, còn `1 - Critical` trễ **`80,54%` (`149/185` ca)**. Lý do vận hành: ticket `Critical` được đội trực tập trung xử lý khẩn nên vẫn cứu được `~19,5%`, còn `High` độ phức tạp tương đương (trung vị `49,2h`, chuyển tuyến TB `1,31` lần) nhưng dễ bị dồn hàng đợi. Lưu ý `1 - Critical` vẫn có `Beta = +0,88` (`OR = 2,40`, tăng rủi ro mạnh so với `Moderate -0,88` và `Low -2,59`). |
| **"141.712 dòng gốc rút xuống 24.918 dòng có vứt bỏ mất dữ liệu hay dính Survivorship Bias không?"** | Không mất ticket nào: `141.712` dòng là **nhật ký từng lần đổi trạng thái** (ở Tab 5 tìm `INC0000045` sẽ thấy riêng 1 ticket đã có 4 dòng `New → Resolved → Resolved → Closed`). Gộp theo mã `number` còn đúng `24.918` ticket duy nhất, giữ đủ cả `15.803` ca đúng hạn (`63,42%`) lẫn `9.115` ca trễ (`36,58%`) nên không dính Survivorship Bias đơn thuần. |
| **"Biến ngày, tháng, giờ xử lý thế nào để không bị sập khi dự báo tháng mới?"** | Chuyển `open_hour`, `open_dayofweek` thành đặc trưng chu kỳ **`sin/cos`** (`23h` nối với `0h`) và thay `open_month` tuyến tính bằng cờ cao điểm **`is_peak_q1`** (`T1–T3` trễ `60,1%`). Nhờ vậy khi Train `T1–T4` rồi Test tương lai `T5`, dự đoán TB đạt **`23,1%`** khớp sát thực tế **`22,5%`**. |
| **"Có bị Data Leakage (nhìn trộm tương lai) không?"** | Tuyệt đối không: cả mô hình lẫn các kịch bản `t=0` đều chỉ dùng `9` thông tin có sẵn lúc mở ticket (`cols_10` trừ nhãn), loại bỏ hoàn toàn `8` biến hậu kiểm (`resolution_time_hours`, `reassignment_count`, `assignment_group`, `reopen_count`...). |

---

## 4. Nếu thầy yêu cầu sửa nhanh Dashboard tại chỗ

1. **Đổi ngưỡng mặc định `Đỏ / Vàng` hoặc trần công suất/ngân sách:** Sửa `DEFAULT_RED_THR`, `DEFAULT_YELLOW_THR`, `DEFAULT_CAPACITY_LIMIT`, `DEFAULT_BUDGET_MILLION` ở mục 1 đầu [src/dashboard_app.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/dashboard_app.py).
2. **Thêm hành động trong dropdown của bảng hoặc sửa kịch bản What-If:** Sửa `MANAGER_ACTIONS` ở [src/dashboard_app.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/dashboard_app.py) hoặc hàm `evaluate_what_if_scenarios()` trong [src/du_bao_sla_logistic_regression.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/du_bao_sla_logistic_regression.py).
3. **Đổi màu Carbon token / lưới 2x Grid:** Sửa `:root` ở đầu [src/static/style.css](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/static/style.css).
4. **Đổi cột hoặc bộ lọc bảng ticket:** Sửa `filter_tickets()` ở `src/dashboard_app.py`, `.filters-grid` ở `src/templates/dashboard.html`, và `loadTickets()` ở `src/static/dashboard.js`.
