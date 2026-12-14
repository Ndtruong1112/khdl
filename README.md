# Dự án cuối kỳ CSE3040 — Dự đoán và cảnh báo sớm nguy cơ vi phạm SLA

- **Sinh viên thực hiện:** Nguyễn Duy Trường — **MSV:** `24110276`
- **Học phần:** Khoa học dữ liệu (`CSE3040`)
- **Loại bài toán:** Phân lớp nhị phân có xác suất (`Logistic Regression`) + Hệ hỗ trợ ra quyết định **Bán cấu trúc** ở **Cấp Quản lý tác nghiệp** trong dịch vụ CNTT (`Human-in-the-loop`).
- **Tài liệu dành cho người mới học từ đầu:** Xem đầy đủ định nghĩa, từ viết tắt tiếng Anh, công thức, giải thích từng slide & từng khối code tại [docs/TU_A_DEN_Z_NGUOI_MOI.md](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/docs/TU_A_DEN_Z_NGUOI_MOI.md) và tờ ôn bảo vệ nhanh tại [docs/HUONG_DAN_BAO_VE.md](file:///D:/CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/docs/HUONG_DAN_BAO_VE.md).

---

## 1. Cấu trúc thư mục dự án

```text
CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/
├── README.md
├── requirements.txt
├── du_bao_sla_cse3040.ipynb                       # Notebook tổng hợp 6 cell để chạy & nộp bài
│
├── src/                                           # Mã nguồn Python & giao diện Dashboard
│   ├── __init__.py
│   ├── paths.py                                   # Quản lý tập trung toàn bộ đường dẫn dữ liệu/báo cáo
│   ├── preprocess_data.py                         # Tiền xử lý raw (141.712 × 36) → clean (24.918 × 10)
│   ├── du_bao_sla_logistic_regression.py          # Lõi ML: OHE+LR, EDA mở rộng, 2-step Out-of-time, What-If
│   ├── dashboard_app.py                           # Server Flask phục vụ Dashboard 5 tab & REST API
│   ├── generate_presentation.py                   # Script sinh tự động bộ slide PDF 16 trang tuần tự
│   ├── templates/
│   │   └── dashboard.html                         # Giao diện HTML 5 tab chuẩn IBM Carbon Design System v11
│   └── static/
│       ├── style.css                              # Stylesheet IBM Carbon g10 & 2x Grid
│       └── dashboard.js                           # Vanilla JS điều khiển biểu đồ SVG, Form & bảng cảnh báo
│
├── data/                                          # Toàn bộ tập dữ liệu CSV
│   ├── raw/
│   │   └── incident_event_log.csv                 # Nhật ký sự cố gốc ServiceNow UCI (141.712 × 36)
│   ├── processed/
│   │   └── clean_incident_data.csv                # Tập sạch chuẩn hóa t=0 (24.918 × 10 cột, 0 null)
│   └── outputs/
│       └── danh_sach_ticket_canh_bao_SLA.csv      # 4.984 ticket test kèm xác suất & phân tầng Đỏ/Vàng/Xanh
│
├── reports/                                       # Bảng số liệu kiểm chứng, biểu đồ & slide
│   ├── eda_summary.csv                            # Thống kê mô tả (Toàn tập vs Giai đoạn gốc vs Dữ liệu mới)
│   ├── eda_correlation_with_target.csv            # Tương quan Pearson (r) giữa các biến và sla_violation
│   ├── evaluation_metrics.json                    # 5-Fold CV, Test 20%, Out-of-time >=01/05 (ngưỡng 0.50/0.35/0.25)
│   ├── feature_importance.csv                     # Độ quan trọng đặc trưng Random Forest (MDI)
│   ├── figures/
│   │   ├── eda_distribution.png                   # Histogram Log10(giờ xử lý) & Giờ mở ticket 0–23h
│   │   ├── eda_delay_by_category.png              # Tỷ lệ trễ SLA theo Kênh tiếp nhận & Top 8 Category
│   │   ├── eda_correlation_heatmap.png            # Ma trận tương quan Pearson (biến t=0 vs hậu kiểm)
│   │   ├── eda_boxplot_log10.png                  # Box Plot Log10(giờ+1) & ngoại lai 1,5×IQR (thuần EDA)
│   │   ├── chart1_priority_paradox.png            # Nghịch lý Priority: 3 - Moderate chiếm 93,86% ca trễ
│   │   ├── chart2_roc_and_threshold.png           # Đường cong ROC (0.8075) & Đánh đổi Precision–Recall
│   │   ├── chart3_beta_coefficients.png           # Top yếu tố tăng/giảm rủi ro (Beta & Odds Ratio của LR)
│   │   ├── chart4_operational_tiers.png           # Phân tầng Đỏ / Vàng / Xanh trên 4.984 ticket test
│   │   ├── chart5_descriptive_boxplot_distribution.png # Histogram xác suất P(Y=1|X) & Box Plot Log10
│   │   ├── roc_comparison.png                     # So sánh ROC 2 bước: Test 20% nội bộ vs Mới >= 01/05/2016
│   │   ├── feature_importance.png                 # Top 10 đặc trưng quan trọng nhất (Random Forest MDI)
│   │   └── dashboard_preview.png                  # Ảnh chụp thực tế giao diện Dashboard Carbon v11
│   └── slides/
│       ├── slide gốc.pdf                          # Bộ slide khung 6 trang ban đầu
│       └── Representing Data Presentation.pdf     # Bộ slide hoàn chỉnh 16 trang theo mạch logic tuần tự
│
└── docs/                                          # Tài liệu học & bảo vệ đồ án
    ├── TU_A_DEN_Z_NGUOI_MOI.md                    # Cẩm nang từ A–Z: định nghĩa, từ viết tắt, slide & code
    ├── HUONG_DAN_BAO_VE.md                        # Tờ ôn nhanh trước giờ bảo vệ & bộ câu hỏi phản biện
    └── transcript_20261201_133208.md              # Bản gỡ băng góp ý trực tiếp của giảng viên (01/12)
```

---

## 2. Mạch logic 16 Slide & Luồng phân tích tuần tự

1. **Vấn đề & Định nghĩa bài toán (`Slide 1–2`):** Sơ đồ DSS Bán cấu trúc tại **`t = 0`** (*Có cấu trúc → LR* & *Phi cấu trúc → Quản lý chốt* đổ vào 3 tầng `Đỏ/Vàng/Xanh`); `made_sla == False → sla_violation = 1`.
2. **Tiền xử lý sạch `t=0` (`Slide 3`):** Gộp `141.712` dòng nhật ký trùng vòng đời về **`24.918 × 10` cột** (`0` null, lấy `8/36` cột gốc, loại `28` cột hậu kiểm/rỗng `>99%`/trùng, giữ đủ `63,42%` đúng hạn / `36,58%` trễ chống *Survivorship Bias*), mã hóa **`OneHotEncoder(min_frequency=5)`** + chu kỳ **`sin/cos`** + cờ **`is_peak_q1`** thành **`488` chiều**.
3. **Phân tích mô tả EDA 4 trang (`Slide 4–7`):** Phân phối `resolution_time_hours` lệch dương mạnh (`Skew = 7,11`, `Mean = 177,34h >> Median = 25,75h`) → chọn **Phân lớp nhị phân**; `3 - Moderate` chiếm **`93,86%`** tổng ca trễ; kênh `Email (63,9%)` / `Self-service (43,5%)`; Heatmap tương quan (`is_peak_q1 r = +0,36` tại `t=0` vs biến hậu kiểm).
4. **Mô hình lõi & Kiểm chứng 2 giai đoạn (`Slide 8–9`):** Chọn **Logistic Regression (`C=0.3`, `lbfgs`)** và kiểm chứng cắt thời gian chuẩn `01/05/2016` (*mẫu gốc `< 01/05`: `17.136` ca → dữ liệu mới `>= 01/05`: `7.782` ca*) kèm thích ứng ngưỡng **`0.25`** khi xảy ra *Label Shift* (`42,8% → 22,9%`).
5. **Đánh đổi chi phí `FN/FP`, XAI & Hỗ trợ ra quyết định DSS (`Slide 10–16`):** Hạ ngưỡng **`0.35`** ưu tiên **Recall** (`73,61%`), tách 2 slide XAI (`Beta/OR` và `Random Forest MDI`), phân 3 tầng (`Xanh 55,4%` tự chạy không cần duyệt tay, chỉ tập trung Đỏ/Vàng), mô phỏng **4 kịch bản What-If dưới trần công suất**, Demo **Dashboard sống Carbon v11**, và Kết luận + Vòng phản hồi vận hành khép kín.

---

## 3. Hướng dẫn chạy toàn bộ dự án & Dashboard

Chạy tại thư mục gốc `CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2`:

```bash
pip install -r requirements.txt
python src/preprocess_data.py
python src/du_bao_sla_logistic_regression.py
python src/generate_presentation.py
python src/dashboard_app.py
```

Mở trình duyệt tại `http://127.0.0.1:5000` (hoặc đặt biến môi trường `PORT=5050` nếu cần đổi cổng).

### Bảng tra nhanh vị trí chỉnh sửa thường gặp

| Yêu cầu chỉnh sửa | File cần mở | Vị trí |
| :--- | :--- | :--- |
| Đổi đường dẫn dữ liệu / ảnh / PDF | `src/paths.py` | Các hằng `RAW_DATA_PATH`, `FIGURES_DIR`, `EVAL_METRICS_JSON_PATH`... |
| Đổi logic gộp ticket & lọc biến `t=0` | `src/preprocess_data.py` | Khối 1 & 2 (`CAT_DEFAULTS`, `clean_raw_events`) |
| Đổi thuật toán, EDA mở rộng hoặc mốc `01/05/2016` | `src/du_bao_sla_logistic_regression.py` | Khối 2, 5, 6 (`build_model_pipeline`, `evaluate_two_step_chronological`, `run_extended_eda`) |
| Đổi tham số kịch bản What-If (`A/B/C/D`) | `src/du_bao_sla_logistic_regression.py` | Khối 7 (`evaluate_what_if_scenarios`) |
| Đổi ngưỡng Đỏ/Vàng (`0.55 / 0.35`), công suất, ngân sách mặc định | `src/dashboard_app.py` | Mục `1. CẤU HÌNH CHUNG` đầu file |
| Đổi nội dung/bố cục 16 trang Slide PDF | `src/generate_presentation.py` | Khối 4 (`build_pdf`) |

---

## 4. Tóm tắt kết quả đã kiểm chứng

- **Đặc trưng mô hình (`t=0`):** `6` biến phân loại ẩn danh (`OHE min_frequency=5` → `483` cột, gom `300` triệu chứng hiếm `<5` ca) + `hour_sin/cos`, `dow_sin/cos`, `is_peak_q1` → **`488` chiều**.
- **Đối chiếu 3 thuật toán trên cùng tập `80/20` (`19.934 / 4.984`):**
  - **Logistic Regression (`L2, C=0.3, lbfgs`):** **ROC-AUC = `0.8075`**, **Acc@0.50 = `0.7386`**, **F1@0.50 = `0.6095`**, **Recall@0.35 = `0.7361`**, **F1@0.35 = `0.6637`**.
  - **Decision Tree (`gini, max_depth=10`):** ROC-AUC = `0.7647`, Acc@0.50 = `0.7169`, F1@0.50 = `0.5914`, Recall@0.35 = `0.6637`.
  - **Random Forest (`n_estimators=100, max_depth=15`):** ROC-AUC = `0.8084`, Acc@0.50 = `0.7251`, F1@0.50 = `0.5152`, Recall@0.35 = `0.7274`.
- **Kiểm chứng 2 giai đoạn theo thời gian (mốc cắt `01/05/2016`):** Mẫu gốc `< 01/05/2016` (`17.136` ca, Train `80% = 13.708`, `5-Fold CV AUC = 0.8041 ± 0.0056`, Test nội bộ `20% = 3.428` AUC `0.8089`) → Dữ liệu mới `>= 01/05/2016` (`7.782` ca, trễ giảm còn `22,9%`): **LR** đạt **ROC-AUC = `0.7578`**, `PR-AUC = 0.4744`, dự đoán TB **`24,3%`** sát thực tế **`22,9%`** (RF lệch lên `30,7%`); hạ ngưỡng trên Dashboard xuống **`0.25`** giữ **`F1 = 0.5078`** (`Recall 65,9%`, chỉ gắn cờ **`36,6%`** ticket thay vì RF **`78,7%`**).
- **Phân tầng hành động trên tập kiểm thử (`4.984` ticket):**
  - **Đỏ (`P >= 0.55`):** `1.270` ticket (`25,5%`) — trễ thực tế `69,8%` (`886/1.270`)
  - **Vàng (`0.35 <= P < 0.55`):** `951` ticket (`19,1%`) — trễ thực tế `47,9%` (`456/951`)
  - **Xanh (`P < 0.35`):** `2.763` ticket (`55,4%`) — trễ thực tế `17,4%` (`481/2.763`)
