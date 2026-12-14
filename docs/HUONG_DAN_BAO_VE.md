# Hướng dẫn Bảo vệ & Vấn đáp Đồ án CSE3040 — Nguyễn Duy Trường (`24110276`)

Tài liệu ôn tập **siêu gọn – dễ nhớ** theo đúng mạch **16 trang [Representing Data Presentation.pdf](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/reports/slides/Representing%20Data%20Presentation.pdf)** và **Dashboard sống (IBM Carbon v11)**.

---

## 1. Khung trả lời 30 giây (Thuộc lòng 4 gạch đầu dòng)
1. **Bài toán & Áp lực:** IT nhận hàng trăm ticket/ngày; trễ cam kết **SLA** (`made_sla == False → sla_violation = 1`) sẽ **bị phạt hợp đồng**.
2. **Vì sao không nhìn Priority ban đầu?** `3 - Moderate` chỉ trễ `36,1%` nội bộ nhưng chiếm tới **`93,86%` (`8.555/9.115`) tổng số ca trễ**; còn `1 - Critical` vẫn có `19,5%` đúng hạn. Cần chấm điểm xác suất ngay lúc mở ticket **`t = 0`**.
3. **Loại bài toán:** **Phân lớp nhị phân có xác suất** (`Logistic Regression`, $C=0.3$) + **Hỗ trợ ra quyết định Bán cấu trúc** ở cấp Quản lý tác nghiệp (*Human-in-the-loop* — máy cảnh báo & mô phỏng tải, quản lý chốt).
4. **Dữ liệu & Con số vàng:** Log gốc `141.712 × 36` → gộp theo `number` thành **`24.918 × 10` cột** (`0` null, `63,42%` đúng hạn / `36,58%` trễ, `9` biến lúc mở).

---

## 2. Mạch trình bày 16 Slide (Đi tuần tự, KHÔNG đọc slide)

| Slide | Nói đúng 1–2 ý chốt |
| :--- | :--- |
| **1–2** | Bối cảnh phạt hợp đồng SLA + Sơ đồ Bán cấu trúc *Human-in-the-loop* ngay lúc `t = 0`. |
| **3** | Lướt nhanh 15 giây: Log gốc `141.712 × 36` bị lặp vòng đời & chứa biến tương lai → gộp `number`, lấy `8/36` cột gốc (loại `28` cột hậu kiểm/rỗng `>99%`/trùng) thành **`24.918 × 10` cột (`0` null)**, giữ đủ 2 lớp (`Survivorship check`), mã hóa OHE (`min_frequency=5`) + `sin/cos` + `is_peak_q1` = **`488` chiều**. |
| **4–7** | **EDA 4 trang chứng minh cách chọn bài toán:** (4) `resolution_time_hours` lệch dương cực mạnh (`Mean 177,3h >> Median 25,8h`, `Skew = 7,11`) nên **phân lớp nhị phân** ổn định hơn hồi quy giờ; (5) Nghịch lý `3 - Moderate` (`93,86%`); (6) `Email (63,9%)`, `Self-service (43,5%)` & Top Category trễ cao; (7) Heatmap (`is_peak_q1` tương quan `r = +0,36` tại `t=0` vs hậu kiểm). |
| **8–9** | Chọn **Logistic Regression (`C=0.3`, `lbfgs`)** và **Kiểm chứng 2 giai đoạn**: Test `80/20` đạt `AUC = 0.8075`; Test tương lai (`<01/05` `17.136` ca → `>=01/05` `7.782` ca, trễ giảm `42,8% → 22,9%`): **LR đạt `AUC = 0.7578`**, dự đoán TB **`24,3%`** sát thực tế **`22,9%`** (RF lệch lên `30,7%`). |
| **10–12** | (10) Hạ ngưỡng `0.50 → 0.35` vì `FN` (phạt SLA) nặng hơn `FP` (nhắc 4h) → Recall đạt `73,6%` (`F1 = 0.6637`); (11) XAI `Beta / Odds Ratio` của LR (`Priority 2-High`, `Subcategory 43`, `Category 41`); (12) XAI `Random Forest MDI` (`Mùa cao điểm Q1 = 25,16%`). |
| **13–14** | (13) Phân tầng `Đỏ (69,8% trễ) / Vàng (47,9%) / Xanh (17,4% — tự chạy, không cần duyệt tay)`; (14) So sánh 4 kịch bản `A/B/C/D`: **A** dồn hết Đỏ vượt trần `450` gây "hở sườn" `+115` ca Vàng; **C** đo thật `-13,0` ca từ `X→X'`; **D** giữ gọn trong trần công suất. |
| **15–16** | (15) Mở **Dashboard sống** (`http://127.0.0.1:5000`) thao tác 3 bước: kéo ngưỡng → thử What-If → nạp ticket `t=0` & show dữ liệu gốc 36 cột ở Tab 5; (16) Sơ đồ 5 bước vận hành khép kín & vòng phản hồi kiểm tra định kỳ. |

---

## 3. Bộ câu hỏi thầy hay xoáy trong buổi thi (Tổng hợp từ file ghi âm `20261208_132406.m4a`)

### 3.1. Trọng tâm: "Tại sao data gốc có 36 cột mà rút xuống còn 10 cột? Tại sao dùng biến này mà bỏ biến kia?"

*(Câu hỏi sống còn — ngay Sinh viên 1 ở đầu file ghi âm đã bị dừng bài vì không giải thích được *"Tại sao lại dùng 4 biến đấy? Tại sao không dùng nhiều cái khác?"*. Trả lời theo đúng bảng kiểm toán dưới đây trên tập gốc `141.712 × 36` → `24.918 × 10`)*

1. **Giữ & trích xuất từ `8` cột gốc tại `t=0` → thành đúng `10` cột sạch ([clean_incident_data.csv](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/data/processed/clean_incident_data.csv)):**
   - **`6` cột phân loại có sẵn ngay lúc mở ticket (`t=0`):** `category`, `subcategory`, `u_symptom`, `priority`, `contact_type`, `location` *(nếu khuyết dấu `?` thì điền nhãn riêng `'Unknown_*'` thay vì xóa dòng)*.
   - **`1` cột thời điểm mở `opened_at` → tách thành `3` biến số chu kỳ lúc mở:** `open_hour`, `open_dayofweek`, `open_month` *(vì chuỗi ngày giờ thô có tới `19.849` mốc giờ rời rạc không học trực tiếp được; khi vào mô hình biến đổi tiếp thành `hour_sin/cos`, `dow_sin/cos` và `is_peak_q1`)*.
   - **`1` cột nhãn mục tiêu `made_sla` → lấy giá trị cuối vòng đời (`.last()`) thành `sla_violation`** (`False → 1`, `True → 0`).
   - *(Cộng lại: `6 + 3 + 1 = 10` cột sạch, `0` ô null).*

2. **Loại bỏ `28` cột gốc còn lại (`8 + 28 = 36` cột) dựa trên 5 nhóm lý do khoa học rành mạch:**

| Nhóm cột bỏ (Tổng `28` cột) | Tên cột cụ thể trong 36 cột gốc | Lý do khoa học buộc phải bỏ (số liệu đo thật từ `incident_event_log.csv`) |
| :--- | :--- | :--- |
| **1. Khóa định danh gộp dòng (`1` cột)** | `number` | Chỉ là mã phiếu (`INC0000045`, `24.918` mã duy nhất). Dùng để `groupby('number')` gom `141.712` dòng sự kiện bị lặp vòng đời về `24.918` ticket rồi bỏ để tránh học vẹt theo số thứ tự phiếu. |
| **2. Khuyết gần như toàn bộ `> 99% '?'` (`5` cột)** | `caused_by` (`99,99% ?`), `vendor` (`99,94% ?`), `cmdb_ci` (`99,80% ?`), `rfc` (`99,61% ?`), `problem_id` (`99,03% ?`) | Hầu như trống trơn tại lúc mở ticket `t=0`, giữ lại chỉ làm phình chiều dữ liệu và gây nhiễu. |
| **3. Rò rỉ tương lai `Data Leakage` & log vòng đời (`13` cột)** | • Xử lý sau mở (`5`): `incident_state`, `active` (`100% True` ở `t=0`), `reassignment_count` (`100% = 0` ở `t=0`), `reopen_count` (`100% = 0` ở `t=0`), `sys_mod_count`<br>• Phân công về sau (`2`): `assignment_group`, `assigned_to` (`28,65% ?` ở `t=0`)<br>• Cập nhật cuối (`2`): `sys_updated_by`, `sys_updated_at`<br>• Kết quả đóng ca (`4`): `closed_code`, `resolved_by`, `resolved_at`, `closed_at` | Toàn bộ chỉ phát sinh **sau khi ticket đã được tiếp nhận/chuyển tuyến/đóng**. Nếu đưa vào mô hình dự đoán lúc vừa mở `t=0` là vi phạm nghiêm trọng **Data Leakage** *(giống lỗi chiếu phim xong lấy lợi nhuận hay xem hành vi trong lớp rồi chia lớp bị thầy đánh rớt trong ghi âm)*. |
| **4. Đa cộng tuyến / Trùng thông tin (`4` cột)** | • `impact`, `urgency`<br>• `sys_created_by`, `sys_created_at` | • Theo chuẩn ServiceNow, tổ hợp **`impact × urgency` ánh xạ 100% đơn trị ra `priority`** trên toàn bộ `24.918` ticket (giữ cả 3 gây đa cộng tuyến nặng cho Logistic Regression).<br>• `sys_created_by`, `sys_created_at` vừa khuyết tới **`46,13%` dấu `?`** ở `t=0`, vừa trùng thông tin giờ tạo với `opened_at`. |
| **5. Hằng số thực tế / Đứt gãy quy trình / Quá nhiều mã ID (`5` cột)** | • `u_priority_confirmation`, `notify`<br>• `knowledge`<br>• `caller_id`, `opened_by` | • `u_priority_confirmation` có **`99,92% False`** tại `t=0` (và đổi `19.122` lần về sau); `notify` có **`99,86% Do Not Notify`** → gần như không chứa thông tin phân biệt.<br>• `knowledge` thay đổi sau `t=0` (`208` ca) và bị đứt gãy thu thập giữa các tháng (`20,73% True` trước `01/05/2016` tụt xuống **`0,03%`** sau `01/05/2016`).<br>• `caller_id` (`5.245` mã) & `opened_by` (`208` mã) quá phân mảnh theo cá nhân, dễ học vẹt nhân sự thay vì đặc trưng sự cố. |

---

### 3.2. Tất cả các câu hỏi bẫy khác thầy hay hỏi (từ file ghi âm & cách trả lời chuẩn)

1. **"Biến gây rò rỉ tương lai là biến gì? Có bị `Survivorship Bias` hay chia nhãn nhân tạo theo trung vị không?"** *(nhắc lại vụ thầy cho `0 điểm` ở `chunk_02` vì chia cột `sales` theo trung vị, và kiểm tra leakage bài Nguyễn Hoàng Minh ở `chunk_08`)*
   - **Trả lời:** Nhãn `sla_violation` lấy trực tiếp từ cột kết quả có sẵn `made_sla == False` của ServiceNow (**không tự bịa nhãn từ trung vị**). Tập sạch giữ đủ `15.803` ca đúng hạn (`63,42%`) và `9.115` ca trễ (`36,58%`) nên không dính *Survivorship Bias*. Toàn bộ `13` cột hậu kiểm đã loại từ lúc đọc CSV thô ở `preprocess_data.py`.
2. **"Mở dữ liệu gốc / mở code / chỉ chỗ tính các biến tự tạo (`is_peak_q1`, `sin/cos`) và công thức vẽ biểu đồ ra xem!"** *(thầy đòi xem data gốc & link ở `chunk_04`, `14`, `16–18`)*
   - **Trả lời:** Bấm ngay vào **Tab 5** trên Dashboard, chuyển chế độ **`Dữ liệu gốc thô (36 cột)`** và gõ `INC0000045` cho thầy xem đủ 4 dòng gốc; cần code mở ngay các dòng ở Mục 4 bên dưới. Giải thích nhanh: `sin/cos` nối vòng tròn `23h → 0h`, `is_peak_q1` đánh dấu T1–T3 (vì T3/2016 tỷ lệ trễ `60,1%`, tương quan dương mạnh nhất tại `t=0` với `r = +0,36`).
3. **"Dữ liệu bị ẩn danh (`Category 41`, `Subcategory 43`, `Symptom 534`), hàm Sigmoid có bị sai trọng số không?"**
   - **Trả lời:** **Không.** Mình dùng **`OneHotEncoder(min_frequency=5)`**, KHÔNG ép số `41, 43` thành đại lượng lớn bé. Với OHE `0/1`, tên thật hay tên ẩn danh cho ra trọng số $\beta$ và xác suất $p_i$ **y hệt nhau**. Hạn chế duy nhất mình nhận là **không giải thích được lỗi kỹ thuật vật lý phía sau mã**, nên DSS hướng vào **định tuyến, khóa chuyển tuyến và chuẩn hóa form theo mã**.
4. **"Tại sao lại làm Phân lớp mà không Hồi quy số giờ? Tại sao chọn `Logistic Regression` chứ không dùng `Random Forest` (hay K-Means)?"** *(thầy vặn rất nhiều bài chọn sai thuật toán ở `chunk_06`, `07`)*
   - **Trả lời:** (1) EDA (`Slide 5`) cho thấy `resolution_time_hours` lệch dương cực mạnh (`Mean 177,3h >> Median 25,8h`, `Skew = 7,11`) nên hồi quy giờ dễ sai số lớn ở đuôi dài; doanh nghiệp thực tế cần **cờ xác suất trễ `made_sla`** → chọn **Phân lớp nhị phân có xác suất**. (2) Trên `488` chiều OHE thưa khi kiểm chứng tương lai `>= 01/05/2016` (`7.782` ca), **LR thắng RF** ở cả `ROC-AUC` (`0.7578` vs `0.7527`), `PR-AUC` (`0.4744` vs `0.4701`), hiệu chuẩn TB (`24,3%` sát thực tế `22,9%`, còn **RF lệch lên `30,7%`**). Ở ngưỡng `0.25`, LR chỉ gắn cờ `36,6%` ticket trong khi RF báo động giả tới `78,7%`.
5. **"`seed = 42` (`random_state=42`) dùng để làm gì?"** *(thầy từng bác ngay câu giải thích nhầm ở `chunk_09`)*
   - **Trả lời:** Chỉ dùng trong `train_test_split(..., stratify=y, random_state=42)` để cố định tập chia `80/20` phục vụ tái lập kết quả; riêng Logistic Regression (`lbfgs`) tối ưu hàm lồi Log-Loss nên hội tụ nghiệm toàn cục, không phụ thuộc seed.
6. **"Giải thích ngắn các từ viết tắt & thuật ngữ trong slide (`SLA`, `DSS`, `OHE`, `ROC-AUC`, `Recall`, `OR`, `MDI`)?"** *(thầy rất hay hỏi ngược từ viết tắt như `AOV` ở `chunk_16`, `Naive` ở `chunk_03`)*
   - **Trả lời:** Học thuộc bảng **Phần B** trong [TU_A_DEN_Z_NGUOI_MOI.md](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/docs/TU_A_DEN_Z_NGUOI_MOI.md) — nhớ nhất **Recall** = tỷ lệ bắt trúng trong tổng ca trễ thật (`TP/(TP+FN)`), chọn ngưỡng `0.35` vì phạt hợp đồng `FN` đắt hơn công nhắc `FP`.
7. **"Tại sao ở dữ liệu mới `>= 01/05`, giữ ngưỡng `0.35` thì Recall lại giảm?"**
   - **Trả lời:** Do tỷ lệ trễ thực tế của tập mới giảm gần một nửa (`42,8% → 22,9%`, gọi là *Label Shift*). Xác suất LR hiệu chuẩn đúng theo thực tế về TB `24,3%`, nên ngưỡng `0.35` bị quá chặt (Recall còn `39,6%`). Kéo thanh trượt về **`0.25`** kéo Recall lên lại **`65,9%`**, `F1 = 0.5078` → chứng minh lý do Dashboard cần thanh trượt chỉnh ngưỡng theo mùa.
8. **"Dự đoán xong rồi để làm gì? (`Xong rồi sao nữa?`) Những số `450` ca, `120` triệu, `45%` ở Kịch bản What-If lấy đâu ra, có bịa không?"** *(câu hỏi xoáy nhiều nhất của thầy ở `chunk_02`, `12`, `13`: "Bài toán ra quyết định đâu?", "Tại sao lại đoán?!")*
   - **Trả lời:** Dự đoán xong đưa vào **hệ thống hỗ trợ ra quyết định (DSS)** 3 tầng (`Đỏ >= 0.55`, `Vàng 0.35–0.55`, `Xanh < 0.35`) và **4 kịch bản What-If**. Vì dữ liệu UCI không có cột chi phí hay lịch trực, các con số `450` ca, `120` triệu, `45%` là **ô tham số giả định để Quản lý tự nhập trên Dashboard sống** so sánh đánh đổi quá tải ("hở sườn" `+115` ca Vàng ở Kịch bản A). **Riêng mức giảm `-13,0` ca ở Kịch bản C là đo trực tiếp bằng `MODEL.predict_proba()` khi đổi `X → X'` (`Unknown_Symptom → Symptom 491`, `Self-service/Email → Phone`).**
9. **"Nếu sửa đầu vào như Kịch bản C (`X → X'`) thì ngoài đời có chắc chắn giảm được `13` ca trễ thật không? Làm theo AI mà sai thì ai chịu trách nhiệm? Lần thứ 10 có kiểm tra nữa không?"** *(từ slide & ghi chú trên lớp của thầy trong `năm 3 kỳ 1 (2).docx`)*
   - **Trả lời:** (1) Con số **`-13,0` ca** là mức giảm kỳ vọng **trên mô hình toán học (tương quan)** chứ chưa tự động là nhân quả tuyệt đối ngoài thực tế — muốn chắc phải qua vòng **Phản hồi & đo lại dữ liệu sau triển khai** (*kết luận chỉ đúng trên tập dữ liệu hiện tại, sang tập/mùa mới phải phân tích lại*). (2) **Trách nhiệm AI:** Bản thân mô hình Logistic Regression chỉ là công cụ tính xác suất, **không có ý thức pháp lý nên không thể chịu trách nhiệm**. Khi triển khai quyết định sai: **Quản lý tác nghiệp (người sử dụng trực tiếp)** chịu trách nhiệm điều phối nếu bấm duyệt mà không kiểm tra; **Lãnh đạo đơn vị** chịu trách nhiệm quản lý chung & quy trình; **người xây mô hình (mình)** chịu trách nhiệm kỹ thuật & phải cảnh báo trung thực giới hạn dữ liệu/trôi ngưỡng. (3) Vì vậy **dù AI đúng 9 lần liên tiếp, lần thứ 10 vẫn phải kiểm tra** (*Human-in-the-loop* qua tầng Vàng 4h/lần và theo dõi *Label Shift* hàng tháng).
10. **"Tại sao Logistic Regression cần biến độc lập mà vẫn giữ `Category/Subcategory` & chạy `StandardScaler`? Biểu đồ `Log10` gọi là thang gì?"** *(từ ghi chú ngày `22/09`, `6/10`, `20/10`, `1/12`)*
    - **Trả lời:** Chính vì bảo vệ tính độc lập của LR nên mình **đã loại `impact` & `urgency`** (vì chúng xác định 100% ra `priority`), chỉ giữ nhóm biến độc lập tại `t=0`; phạt **L2 (`C=0.3`)** giúp ổn định trọng số khi `Category` & `Subcategory` có liên hệ chéo. `StandardScaler(with_mean=False)` dùng để đồng nhất biên độ phạt L2 giữa OHE và `sin/cos/is_peak_q1` (không đòi hỏi biến `0/1` phân phối chuẩn). Biểu đồ `Log10(giờ + 1)` ở Slide 4 gọi đúng thuật ngữ là **thang bán logarit (*semi-log*)** do chỉ lấy log ở trục giá trị thời gian.
11. **"Có phải mọi ticket mở ra Quản lý đều phải ngồi duyệt tay từng cái không?"**
    - **Trả lời:** **Không.** Hệ thống lọc theo **nguyên tắc quản trị ngoại lệ**: hơn nửa số phiếu (**Tầng Xanh `P < 0.35`**: `55,4%` ca test, hay `63,4%` ở ngưỡng `0.25`) **tự chạy theo luồng chuẩn, Quản lý không cần duyệt**. Quản lý **chỉ duyệt can thiệp ở nhóm cảnh báo Đỏ (`P >= 0.55`) & rà soát ngoại lệ Vàng (`0.35–0.55`)**, hoặc bấm chốt kịch bản tối ưu hóa nguồn lực khi đội trực sắp vượt trần công suất.

---

## 4. Vị trí mở code nhanh trong 5 giây (nếu thầy yêu cầu chỉ dòng code)
- **Gộp dòng nhật ký & lọc `36 → 10` cột `t=0`:** hàm `clean_raw_events()` trong [src/preprocess_data.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/preprocess_data.py#L33-L56).
- **Pipeline `OHE(min_frequency=5)` + `sin/cos` + `LogisticRegression(C=0.3)`:** hàm `add_time_features()` & `build_model_pipeline()` trong [src/du_bao_sla_logistic_regression.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/du_bao_sla_logistic_regression.py#L97-L122).
- **Kiểm chứng 2 giai đoạn `17.136 → 7.782` & ngưỡng `0.25 / 0.35 / 0.50`:** hàm `evaluate_two_step_chronological()` trong [src/du_bao_sla_logistic_regression.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/du_bao_sla_logistic_regression.py#L521-L618).
- **4 kịch bản What-If & Counterfactual `X → X'`:** hàm `evaluate_what_if_scenarios()` trong [src/du_bao_sla_logistic_regression.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/du_bao_sla_logistic_regression.py#L988-L1208).
