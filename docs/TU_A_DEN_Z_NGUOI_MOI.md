# Cẩm Nang Từ A Đến Z Cho Người Mới Học — Đồ Án CSE3040 (Dự Đoán Vi Phạm SLA)

Tài liệu này viết dành cho người **chưa từng làm Khoa học Dữ liệu**, đọc xong sẽ hiểu trọn vẹn: **(1) bài toán đang giải cái gì**, **(2) mọi thuật ngữ & chữ viết tắt tiếng Anh trong 16 slide**, **(3) tại sao 16 slide sắp xếp đúng thứ tự như vậy**, và **(4) đọc hiểu cấu trúc từng file code mà không bị ngợp**.

---

## Phần A — Hiểu bài toán trong 3 phút (Từ con số 0)

1. **Bối cảnh thực tế:** Khi máy tính nhân viên hỏng, mạng chậm hay phần mềm lỗi, người dùng gửi một phiếu báo sự cố gọi là **ticket** cho bộ phận IT.
2. **Vi phạm SLA là gì?** Công ty cam kết thời hạn xử lý mỗi phiếu (gọi là **SLA**). Nếu xử lý chậm hơn thời hạn cam kết (`made_sla == False`), công ty **bị phạt tiền hợp đồng**.
3. **Vấn đề quản lý gặp phải:** Ngày nào cũng có hàng trăm ticket mới, đội ngũ IT không đủ người kèm sát hết mọi ticket. Bình thường quản lý nhìn vào cột mức ưu tiên **`Priority`** (`Critical`, `High`, `Moderate`, `Low`) để ưu tiên trực. Nhưng dữ liệu thật lại chỉ ra một **nghịch lý**: nhóm `3 - Moderate` (trung bình) chiếm số lượng quá áp đảo nên đóng góp tới **`93,86%` tổng số ca bị phạt SLA**! Nếu chỉ nhìn `Priority`, quản lý sẽ bỏ sót gần như toàn bộ ca trễ.
4. **Giải pháp của đồ án:** Xây dựng một hệ thống **vừa dự đoán, vừa hỗ trợ con người ra quyết định** ngay tại giây phút ticket vừa được tạo (**`t = 0`**):
   - **Máy làm:** Đọc `9` thông tin ban đầu lúc mở ticket → tính ra một con số **xác suất trễ từ `0%` đến `100%`** bằng thuật toán **Logistic Regression** → xếp vào 3 tầng `Đỏ / Vàng / Xanh`.
   - **Người làm:** Quản lý nhìn trên **Dashboard sống**, thử thay đổi ngưỡng cảnh báo hoặc thử nhập trần số ca đội trực làm nổi (`What-If`), rồi tự chốt phương án hợp lý (**Human-in-the-loop** — máy không tự động ra lệnh thay con người).

---

## Phần B — Từ điển toàn bộ Định nghĩa & Từ viết tắt Tiếng Anh trong 16 Slide

Dưới đây là **tất cả** chữ viết tắt, thuật ngữ tiếng Anh và ký hiệu xuất hiện trong [Representing Data Presentation.pdf](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/reports/slides/Representing%20Data%20Presentation.pdf), xếp theo đúng nhóm kiến thức:

### 1. Nhóm Nghiệp vụ & Khung Ra Quyết Định (Slide 1–2, 13–16)
| Thuật ngữ / Viết tắt | Tên đầy đủ tiếng Anh | Nghĩa tiếng Việt & Vai trò trong bài |
| :--- | :--- | :--- |
| **SLA** | *Service Level Agreement* | **Thỏa thuận Mức Dịch vụ:** Cam kết thời hạn & chất lượng xử lý sự cố với khách hàng. Trễ SLA = bị phạt hợp đồng. |
| **DSS** | *Decision Support System* | **Hệ thống Hỗ trợ Ra quyết định:** Phần mềm tổng hợp số liệu, dự báo và mô phỏng kịch bản giúp quản lý chọn phương án tốt nhất. |
| **Bán cấu trúc** | *Semi-structured Decision* | Bài toán mà một nửa tính toán được bằng công thức/máy học (tính xác suất trễ), nửa còn lại cần kinh nghiệm con người cân nhắc (sức người, ca trực, bối cảnh thực tế). |
| **Human-in-the-loop** | *Con người trong vòng quyết định* | Nguyên tắc bắt buộc: AI chỉ **gợi ý & cảnh báo**, **quản lý mới là người bấm nút chọn phương án** (tránh AI tự dồn người gây quá tải dây chuyền). |
| **`t = 0`** | *Time zero / Ticket open time* | **Thời điểm mở ticket:** Mọi biến đầu vào đưa vào mô hình bắt buộc phải có sẵn ngay lúc khách vừa tạo ticket, chưa hề biết chuyện gì xảy ra về sau. |
| **Guardrail** | *Rào chắn / Kiểm soát tiến độ* | Quy tắc theo dõi trung gian (ví dụ: nhắc tiến độ 4 giờ/lần cho tầng Vàng) để ticket không trượt sang trễ mà chưa cần tốn quân can thiệp trực tiếp. |
| **What-If** | *Phân tích Giả sử – Nếu thì* | Cho phép quản lý nhập thử các giả định (*"Nếu trần đội trực chỉ xử lý nổi 450 ca và ngân sách 120 triệu thì phương án nào tối ưu?"*) để xem kết quả đổi ra sao. |
| **Counterfactual (`X → X'`)** | *Phản thực tế* | Thử giữ nguyên mọi thứ của ticket, chỉ sửa 1 thông tin đầu vào lúc mở (`X` thành `X'`, ví dụ đổi `Unknown_Symptom` sang `Symptom 491`), rồi cho mô hình tính lại xem xác suất trễ giảm thực sự bao nhiêu ca (`-13,0` ca ở Kịch bản C). |

### 2. Nhóm Dữ liệu & Tiền xử lý (Slide 3)
| Thuật ngữ / Viết tắt | Tên đầy đủ tiếng Anh | Nghĩa tiếng Việt & Vai trò trong bài |
| :--- | :--- | :--- |
| **UCI** | *UCI Machine Learning Repository* | Kho dữ liệu học máy mở nổi tiếng của Đại học California Irvine (nguồn bộ `ServiceNow Incident Management Event Log` `141.712 × 36`). |
| **Null / Missing** | *Giá trị bị khuyết / trống* | Ô dữ liệu bị rỗng hoặc chứa dấu `?`. Tập sạch của bài có **`0` ô null**. |
| **Data Leakage** | *Rò rỉ dữ liệu (tương lai)* | Lỗi gian lận phổ biến: vô tình dùng các cột chỉ xuất hiện **sau khi đóng ticket** (như `resolved_at`, `reassignment_count`, `assignment_group`) để dự đoán lúc mới mở `t=0`. |
| **Zero Leakage** | *Không rò rỉ dữ liệu* | Cam kết quy trình chỉ dùng đúng `9` cột có sẵn tại `t=0` trong `clean_incident_data.csv` để train/test và chạy kịch bản. |
| **Survivorship Bias** | *Thiên lệch kẻ sống sót* | Lỗi chỉ giữ dữ liệu của nhóm thành công hoặc nhóm thất bại (ví dụ chỉ lấy ticket trễ mà vứt ticket đúng hạn). Bài đã kiểm chứng giữ đủ `63,42%` đúng hạn + `36,58%` trễ → **không dính lỗi này**. |
| **OHE** | *One-Hot Encoding* | Kỹ thuật biến đổi dữ liệu chữ/mã ẩn danh (ví dụ `Category 41`, `Phone`, `Email`) thành các cột nhị phân `0 / 1`. Giúp mô hình học công bằng mà **không áp đặt thứ tự số giả** kiểu `Category 42 > Category 41`. |
| **`min_frequency=5`** | *Ngưỡng tần suất tối thiểu* | Quy tắc trong `OneHotEncoder`: mã nào xuất hiện `< 5` lần trong tập Train sẽ gộp chung vào nhóm `infrequent` (giúp gom `300` triệu chứng hiếm tránh nhiễu). |
| **`sin / cos` (Chu kỳ)** | *Cyclical Sin/Cos Encoding* | Cách mã hóa giờ (`0–23h`) và thứ (`0–6`) lên vòng tròn lượng giác để máy hiểu `23 giờ` nằm ngay sát `0 giờ`, không bị hiểu nhầm là `0` và `23` cách xa nhau nhất. |
| **`is_peak_q1`** | *Cờ mùa cao điểm Quý 1 (T1–T3)* | Biến `0/1` đánh dấu tháng 1–3 (vì T3/2016 cao điểm trễ tới `60,1%`), giúp mô hình tách riêng mùa cao điểm với các tháng bình thường về sau. |

### 3. Nhóm Thống kê mô tả EDA (Slide 4–7)
| Thuật ngữ / Viết tắt | Tên đầy đủ tiếng Anh | Nghĩa tiếng Việt & Vai trò trong bài |
| :--- | :--- | :--- |
| **EDA** | *Exploratory Data Analysis* | **Phân tích dữ liệu khám phá:** Soi phân phối, trung bình, tương quan trước khi chọn mô hình để chứng minh lựa chọn thuật toán có căn cứ. |
| **Mean / Median** | *Trung bình cộng / Trung vị* | `Mean` = tổng chia số lượng; `Median (Q2)` = giá trị đứng chính giữa chia đôi tập dữ liệu (`50%` nhỏ hơn, `50%` lớn hơn). Khi `Mean (177,3h) >> Median (25,8h)` là dấu hiệu dữ liệu bị vài ca cực dài kéo lệch mạnh. |
| **Q1, Q3 & IQR** | *Tứ phân vị & Interquartile Range* | `Q1` = mốc `25%`, `Q3` = mốc `75%`, `IQR = Q3 - Q1` (khoảng trải của `50%` dữ liệu ở giữa — ít bị ảnh hưởng bởi ngoại lai). |
| **Skewness (Skew)** | *Hệ số bất đối xứng (Độ lệch)* | Đo phân phối có cân đối hình chuông không. `Skew = 7,11 > 0` là **lệch dương (lệch phải mạnh)** → lý do chọn phân lớp nhị phân thay vì hồi quy số giờ. |
| **Log10** | *Logarit cơ số 10* | Hàm nén thang đo `log10(giờ + 1)` biến số lớn (ví dụ `10` → `1`, `100` → `2`, `1000` → `3`) để vẽ **Histogram & Box Plot** nhìn rõ từng nhóm thay vì bị nén bẹp sát trục 0. |
| **Outlier (`1,5 × IQR`)** | *Điểm ngoại lai* | Quy tắc chuẩn của Box Plot: điểm nào vượt quá `Q3 + 1,5 × IQR` hoặc nhỏ hơn `Q1 - 1,5 × IQR` bị coi là ngoại lai (chấm tròn bên ngoài râu hộp). |
| **Pearson `r` & Heatmap** | *Hệ số tương quan tuyến tính & Bản đồ nhiệt* | `r ∈ [-1, +1]`: gần `+1` là 2 biến tăng cùng chiều, gần `-1` là ngược chiều, gần `0` là không có quan hệ đường thẳng. Heatmap tô màu đỏ/xanh toàn bộ cặp biến để nhìn nhanh biến nào liên quan mạnh nhất tới nhãn. |

### 4. Nhóm Thuật toán, Kiểm chứng & XAI (Slide 8–12)
| Thuật ngữ / Viết tắt | Tên đầy đủ tiếng Anh | Nghĩa tiếng Việt & Vai trò trong bài |
| :--- | :--- | :--- |
| **Sigmoid** | *Hàm kích hoạt Logistic (chữ S)* | Công thức $p = \frac{1}{1 + e^{-z}}$, nén mọi giá trị tuyến tính $z \in (-\infty, +\infty)$ về đúng xác suất hợp lệ trong khoảng **`(0, 1)`**. |
| **Log-Loss** | *Binary Cross-Entropy Loss* | Hàm đo sai số khi huấn luyện Logistic Regression; là **hàm lồi toàn cục** nên luôn tìm được nghiệm tối ưu duy nhất, phạt rất nặng nếu mô hình tự tin đoán sai. |
| **L2 & `C = 0.3`** | *Chuẩn hóa phạt Ridge (`Regularization`)* | Kỹ thuật kìm bớt trọng số $\beta$ quá lớn trên `488` chiều OHE để tránh học vẹt (`overfitting`). `C` càng nhỏ thì phạt càng chặt (`C = 0.3` chặt hơn mặc định `1.0`). |
| **Solver `lbfgs`** | *Limited-memory BFGS* | Thuật toán tối ưu số dùng để tìm bộ trọng số $\beta$ cực tiểu hóa hàm `Log-Loss` nhanh và chính xác. |
| **$\beta_0$, $\beta_j$, $z$** | *Intercept, Trọng số hồi quy, Logit* | $z = \beta_0 + \sum \beta_j X_j$. $\beta_j > 0$ = tăng nguy cơ trễ SLA; $\beta_j < 0$ = giảm nguy cơ trễ SLA. |
| **OR** | *Odds Ratio ($e^{\beta_j}$)* | **Tỷ số chênh:** Nếu `OR = 5,99` (`Subcategory 43`), nghĩa là khi có đặc trưng này, tỷ lệ chênh *(trễ / đúng hạn)* tăng gần **6 lần** so với không có (giữ các biến khác cố định). |
| **5-Fold CV** | *5-Fold Stratified Cross-Validation* | Chia `80%` tập Train thành `5` phần đều tỷ lệ nhãn, xoay vòng `4` phần học – `1` phần kiểm tra `5` lần để chắc chắn mô hình không ăn may do cách chia dữ liệu. |
| **Out-of-Time** | *Kiểm chứng ngoài khung thời gian* | Train trên dữ liệu quá khứ (`< 01/05/2016`) rồi mang test trên dữ liệu tương lai (`>= 01/05/2016`) để mô phỏng vận hành thật sau khi triển khai. |
| **Label Shift** | *Dịch chuyển tỷ lệ nhãn nền* | Hiện tượng thực tế tỷ lệ trễ đổi mạnh theo thời gian (`42,8%` ở mùa cao điểm → `22,9%` ở các tháng sau). |
| **ROC-AUC** | *Area Under ROC Curve* | Diện tích dưới đường cong `(FPR, TPR)` độc lập hoàn toàn với ngưỡng cắt (`0.50` hay `0.35`). Đo năng lực **xếp hạng đúng ticket nào dễ trễ hơn ticket nào** (`1.0` hoàn hảo, `0.5` đoán mò). |
| **PR-AUC** | *Precision–Recall AUC* | Diện tích dưới đường cong Precision–Recall; rất quan trọng khi lớp trễ bị ít đi (như tập mới chỉ còn `22,9%` ca trễ). |
| **TP, FP, FN, TN** | *True/False Positive/Negative* | 4 ô của **Ma trận nhầm lẫn (Confusion Matrix)**: `TP` (bắt đúng trễ), `TN` (bắt đúng hạn), **`FN`** (bỏ sót ca trễ — **thiệt hại phạt SLA lớn**), **`FP`** (báo động nhầm — **tốn chút công kiểm tra**). |
| **Accuracy / Precision / Recall / F1** | *Độ chính xác / Độ chuẩn / Độ phủ / Trung bình điều hòa* | • `Accuracy`: tỷ lệ đoán đúng chung `(TP+TN)/Tổng`.<br>• `Precision`: trong số báo Đỏ/Vàng, bao nhiêu % trễ thật `TP/(TP+FP)`.<br>• **`Recall`**: trong tổng số ca trễ thật, bắt được bao nhiêu % `TP/(TP+FN)` **(ưu tiên cao nhất trong bài này)**.<br>• `F1`: trung bình điều hòa cân bằng Precision & Recall. |
| **DT / RF / Gini** | *Decision Tree / Random Forest / Gini Impurity* | `DT`: 1 cây quyết định chia nhánh theo độ thuần **Gini**; `RF`: rừng `100` cây bỏ phiếu mềm để giảm quá khớp. Dùng để **đối chiếu** chứng minh `LR` thắng ở bài này. |
| **XAI & MDI** | *Explainable AI & Mean Decrease in Impurity* | AI có thể giải thích được. `MDI` là cách `Random Forest` đo xem mỗi đặc trưng đóng góp bao nhiêu `%` vào việc làm sạch các nhánh cây (`Mùa cao điểm Q1 = 25,16%`). |

### 5. Nhóm Kỹ thuật & Giao diện (Slide 15–16)
| Thuật ngữ / Viết tắt | Tên đầy đủ tiếng Anh | Nghĩa tiếng Việt & Vai trò trong bài |
| :--- | :--- | :--- |
| **IBM Carbon v11** | *IBM Carbon Design System v11* | Bộ tiêu chuẩn giao diện doanh nghiệp (`g10` nền xám nhạt, lưới `2x Grid`, tag màu Đỏ/Vàng/Xanh) giúp Dashboard trông sạch sẽ, chuyên nghiệp. |
| **Flask / REST API / JSON / CSV** | *Web Framework / Giao diện lập trình / Định dạng dữ liệu* | `Flask` chạy server web Python nội bộ (`127.0.0.1:5000`); giao diện `dashboard.js` gọi `API` nhận `JSON` khi kéo thanh trượt hoặc tải bảng `CSV`. |

---

## Phần C — Soát lại toàn bộ 16 Slide theo trình tự logic (Tại sao đứng ở vị trí này?)

| Thứ tự Slide | Nội dung chính | Mạch liên kết logic (Vì sao đi tiếp sang slide sau?) |
| :---: | :--- | :--- |
| **1 → 2** | Bìa + Sơ đồ Bán cấu trúc `t=0` + Nghịch lý Priority | Chốt bài toán quản trị (*Human-in-the-loop* ngay lúc mở ticket) → Muốn giải quyết, bước đầu tiên là **làm sạch dữ liệu gốc**. |
| **3** | Làm sạch `141.712×36` → Dữ liệu sạch (`24.918×10`) | Gom mã `number`, lấy `8/36` cột gốc (loại `28` cột hậu kiểm/rỗng/trùng), chống leakage và mã hóa `488` chiều → Sang **khám phá dữ liệu EDA**. |
| **4 → 7** | **EDA 4 trang** (Phân phối `Log10` → Priority → Kênh/Category → Heatmap) | *(Mỗi biểu đồ nằm trọn 1 trang thoáng mắt)* EDA chứng minh đuôi lệch phải `Skew = 7,11` nên chọn **Phân lớp nhị phân**; `3 - Moderate`, `Email/Self-service` & `Q1` rủi ro cao → Đủ căn cứ sang **chọn thuật toán**. |
| **8 → 9** | Công thức **Logistic Regression** → **Kiểm chứng 2 giai đoạn** | Giải thích hàm Sigmoid & Log-Loss xong phải kiểm chứng ngay trên **Test 20% nội bộ** và **Dữ liệu mới `>= 01/05`** (`Label Shift` dùng ngưỡng `0.25` chứng minh `LR` ổn định hơn `RF`). |
| **10 → 12** | Chọn ngưỡng `0.35` theo chi phí `FN/FP` → **XAI `Beta/OR`** (Slide 11) → **XAI `RF MDI`** (Slide 12) | Đã chứng minh mô hình chạy tốt rồi mới bàn **cắt ở ngưỡng nào** (`0.35` kéo Recall `73,6%`) và mở hộp xem **biến nào làm tăng/giảm rủi ro** để biết cách can thiệp. |
| **13 → 14** | Phân tầng `Đỏ / Vàng / Xanh` → **4 Kịch bản What-If `t=0`** | Phải có ngưỡng `0.35 / 0.55` (Slide 10) và biến nguyên nhân (Slide 11–12) thì mới đẻ ra được 3 tầng hành động (Slide 13: tầng Xanh tự chạy) và 4 kịch bản so sánh tràn tải vs trong trần (Slide 14). |
| **15 → 16** | **Live Demo Dashboard** → **Kiến trúc khép kín & Kết luận** | Đưa toàn bộ mô hình, thanh trượt ngưỡng, kịch bản What-If và bảng dữ liệu 10/18/36 cột vào sản phẩm web chạy thực tế, rồi chốt vòng lặp phản hồi & giới hạn khoa học. |

---

## Phần D — Đọc hiểu nhanh 4 file code Python chính (Đã chia Khối rõ ràng)

1. **[src/preprocess_data.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/preprocess_data.py)** *(70+ dòng — Làm sạch)*:
   - `Khối 1`: Khai báo `9` cột đầu vào hợp lệ lúc mở ticket + nhãn `made_sla`.
   - `Khối 2`: `clean_raw_events()` gộp theo `number` (lấy thông tin lúc mở `.first()`, chốt nhãn lúc đóng `.last() == False`), xuất `24.918 × 10`.
   - `Khối 3`: `run_preprocessing()` kiểm tra `assert 0 null` và ghi `data/processed/clean_incident_data.csv`.
2. **[src/du_bao_sla_logistic_regression.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/du_bao_sla_logistic_regression.py)** *(Lõi Khoa học Dữ liệu — chia 7 Khối rõ ràng)*:
   - `Khối 1`: Cấu hình cột đầu vào & tên nhóm rủi ro cao tại `t=0`.
   - `Khối 2`: `add_time_features()` tạo `sin/cos` + `is_peak_q1`, `build_model_pipeline()` ghép `OneHotEncoder(min_frequency=5)` + `StandardScaler` + `LogisticRegression(C=0.3)`.
   - `Khối 3–4`: Vẽ `chart1..4`, chia `80/20` (`load_and_train_model`), ghép 8 cột hậu kiểm chỉ để hiển thị mô tả.
   - `Khối 5`: `evaluate_two_step_chronological()` cắt mốc `01/05/2016` (`17.136 → 7.782`), chạy `5-Fold CV` và xuất `evaluation_metrics.json`, `roc_comparison.png`, `feature_importance.png`.
   - `Khối 6`: `run_extended_eda()` xuất `eda_summary.csv`, `eda_distribution.png`, `eda_delay_by_category.png`, `eda_correlation_heatmap.png`, `eda_boxplot_log10.png`.
   - `Khối 7`: Đối chiếu 3 thuật toán, hàm mô phỏng 4 kịch bản `evaluate_what_if_scenarios()` và `main()`.
3. **[src/dashboard_app.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/dashboard_app.py)** *(Server Flask Dashboard)*:
   - `Mục 1–2`: Nạp sẵn mô hình và cache thống kê một lần khi bật server.
   - `Mục 3`: Các hàm tính ngưỡng, lọc bảng ticket, tính đóng góp $\beta_j X_j$ cho từng ticket.
   - `Mục 4`: Các đường dẫn Web & API (`/api/overview`, `/api/scenarios`, `/api/descriptive`, `/api/predict`, `/api/verification`, `/api/data-preview`).
4. **[src/generate_presentation.py](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/src/generate_presentation.py)** *(Tạo PDF 16 Slide)*:
   - `Khối 1–2`: Khai báo màu sắc sáng, font `Segoe UI` tiếng Việt và hàm vẽ thẻ/bảng chữ to, sơ đồ mũi tên.
   - `Khối 3–4`: Tính trực tiếp mọi con số từ mô hình (`compute_live_summary`) rồi vẽ tuần tự từ Slide 1 đến Slide 16 ra [Representing Data Presentation.pdf](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/reports/slides/Representing%20Data%20Presentation.pdf).
