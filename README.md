# Dự án cuối kỳ CSE3040 — Dự đoán và cảnh báo sớm nguy cơ vi phạm SLA

- **Sinh viên thực hiện:** Nguyễn Duy Trường — **MSV:** `24110276`
- **Học phần:** Khoa học dữ liệu (`CSE3040`)
- **Loại bài toán:** Phân lớp nhị phân có xác suất (`Logistic Regression`) + Hệ hỗ trợ ra quyết định **Bán cấu trúc** ở **Cấp Quản lý tác nghiệp** trong dịch vụ CNTT (`Human-in-the-loop`).

## 1. Cấu trúc thư mục dự án

```text
CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2/
├── README.md
├── requirements.txt
├── du_bao_sla_cse3040.ipynb                     # Notebook tổng hợp 6 cell để chạy & nộp bài
│
├── src/                                         # Mã nguồn Python & giao diện Dashboard
│   ├── __init__.py
│   ├── paths.py                                 # Quản lý tập trung toàn bộ đường dẫn dữ liệu/báo cáo
│   ├── du_bao_sla_logistic_regression.py        # Lõi ML: LogisticRegression, đối chiếu 3 mô hình, Out-of-time, EDA, What-If
│   ├── dashboard_app.py                         # Server Flask phục vụ Dashboard 5 tab & API REST
│   ├── generate_presentation.py                 # Script sinh tự động bộ slide PDF 13 trang
│   ├── templates/
│   │   └── dashboard.html                       # Giao diện HTML 5 tab chuẩn IBM Carbon Design System v11
│   └── static/
│       ├── style.css                            # Stylesheet IBM Carbon g10 & 2x Grid
│       └── dashboard.js                         # Vanilla JS điều khiển biểu đồ SVG, Form & bảng cảnh báo
│
├── data/                                        # Toàn bộ tập dữ liệu CSV
│   ├── raw/
│   │   └── incident_event_log.csv               # Dữ liệu nhật ký sự cố gốc ServiceNow (141.712 x 36)
│   ├── processed/
│   │   └── clean_incident_data.csv              # Dữ liệu sạch chuẩn hóa t=0 (24.918 x 10 cột, 0 null, khớp Slide 4)
│   └── outputs/
│       └── danh_sach_ticket_canh_bao_SLA.csv    # Danh sách 4.984 ticket test kèm xác suất & phân tầng
│
├── reports/                                     # Biểu đồ & slide thuyết trình
│   ├── figures/
│   │   ├── chart1_priority_paradox.png          # Biểu đồ tỷ lệ & tỷ trọng trễ theo Priority
│   │   ├── chart2_roc_and_threshold.png         # Đường cong ROC (AUC = 0.8075) & Precision–Recall
│   │   ├── chart3_beta_coefficients.png         # Top yếu tố tăng/giảm rủi ro (Beta & Odds Ratio)
│   │   ├── chart4_operational_tiers.png         # Hiệu quả phân tầng Đỏ / Vàng / Xanh trên tập test
│   │   └── chart5_descriptive_boxplot_distribution.png # Histogram xác suất & Box Plot Log10 (1,5×IQR)
│   └── slides/
│       ├── slide gốc.pdf                        # Slide khung 6 trang đối chiếu cấp Quản lý tác nghiệp
│       └── Representing Data Presentation.pdf   # Bộ slide báo cáo hoàn chỉnh (13 trang)
│
└── docs/                                        # Tài liệu bảo vệ & ghi chép tham khảo
    ├── HUONG_DAN_BAO_VE.md                      # Kịch bản demo 5 bước & giải đáp phản biện vấn đáp
    ├── transcript_20261201_133208.md            # Bản gỡ băng buổi học góp ý của giảng viên
    └── media/
        └── 34f86959-15e4-4f74-8068-861225f83f33_20261201_133208.m4a
```

## 2. Hướng dẫn chạy dự án & mở Dashboard

Chạy tại thư mục gốc `CSE3040_DuAnCuoiKy_NguyenDuyTruong_v2`:

```bash
pip install -r requirements.txt
python src/du_bao_sla_logistic_regression.py
python src/generate_presentation.py
python src/dashboard_app.py
```

Sau khi chạy `python src/dashboard_app.py`, mở trình duyệt tại: `http://127.0.0.1:5000` (hoặc đặt biến môi trường `PORT=5050` nếu cần đổi cổng).

## 3. Hướng dẫn sửa nhanh chức năng Dashboard (khi giảng viên yêu cầu)

| Yêu cầu chỉnh sửa thường gặp | Sửa ở file nào | Vị trí cụ thể |
| :--- | :--- | :--- |
| Đổi đường dẫn dữ liệu hoặc thư mục xuất ảnh/PDF | `src/paths.py` | Các hằng `RAW_DATA_PATH`, `CLEAN_DATA_PATH`, `FIGURES_DIR`... |
| Đổi ngưỡng Đỏ / Vàng mặc định (`0.55` / `0.35`) | `src/dashboard_app.py` | `DEFAULT_RED_THR`, `DEFAULT_YELLOW_THR` (mục 1 đầu file) |
| Đổi trần công suất, ngân sách, hiệu quả mặc định | `src/dashboard_app.py` | `DEFAULT_CAPACITY_LIMIT`, `DEFAULT_BUDGET_MILLION`, `DEFAULT_EFFECT_PCT` |
| Đổi giả định / công thức 4 kịch bản What-If | `src/du_bao_sla_logistic_regression.py` | Hàm `evaluate_what_if_scenarios()` |
| Thêm/sửa lựa chọn hành động của quản lý | `src/dashboard_app.py` | Danh sách `MANAGER_ACTIONS` (mục 1 đầu file) |
| Thêm khoảng chia `Bin width` cho Histogram | `src/du_bao_sla_logistic_regression.py` & `src/templates/dashboard.html` | `allowed` trong `build_histogram_data()` & nhóm `.js-bin-btn` |
| Đổi số dòng bảng cảnh báo hoặc thêm bộ lọc mới | `src/dashboard_app.py`, `src/templates/dashboard.html`, `src/static/dashboard.js` | `filter_tickets()`, khối `.filters-grid`, `loadTickets()` |
| Đổi thuật toán hoặc tham số mô hình | `src/du_bao_sla_logistic_regression.py` | Hàm `load_and_train_model()` & `compare_candidate_models()` |
| Đổi màu sắc Carbon token giao diện | `src/static/style.css` | Khối biến `:root` ở đầu file |

## 4. Tóm tắt kết quả đã kiểm chứng

- **Đặc trưng mô hình:** Từ `9` thông tin lúc mở ticket trong `clean_incident_data.csv` (`24.918 × 10` cột `cols_10`, `CAT_COLS` + `open_hour, open_dayofweek, open_month`, loại bỏ hoàn toàn 8 cột hậu kiểm khỏi dữ liệu sạch và tự bổ sung từ `incident_event_log.csv` chỉ để hiển thị Boxplot/bảng vận hành), mã hóa chu kỳ **`hour_sin/cos`, `dow_sin/cos`** + cờ mùa cao điểm **`is_peak_q1`** (`open_month <= 3`) → `488` chiều đặc trưng.
- **Đối chiếu 3 thuật toán (cùng tập chia `80/20` & đặc trưng, `C=0.3`):**
  - `Logistic Regression (L2, C=0.3, solver=lbfgs)`: **ROC-AUC = `0.8075`**, **Acc@0.50 = `0.7386`**, **F1@0.50 = `0.6095`**, **Recall@0.35 = `0.7361`**, **F1@0.35 = `0.6637`**.
  - `Decision Tree (gini, max_depth=10)`: ROC-AUC = `0.7647`, Acc@0.50 = `0.7169`, F1@0.50 = `0.5914`, Recall@0.35 = `0.6637`.
  - `Random Forest (n_estimators=100, max_depth=15)`: ROC-AUC = `0.8084`, Acc@0.50 = `0.7251`, F1@0.50 = `0.5152`, Recall@0.35 = `0.7274`.
- **Kiểm chứng thời gian thực (Out-of-time):** Train Tháng 1–4 (`17.285` ca) → Test Tháng 5 (`7.508` ca) đạt **ROC-AUC = `0.7665`**, xác suất dự đoán trung bình **`23,1%`** khớp sát tỷ lệ trễ thực tế **`22,5%`**.
- **Thống kê mô tả (`resolution_time_hours`):** Toàn tập `Mean = 177.34h >> Median = 25.75h`, `Q1 = 0.50h`, `Q3 = 145.75h`, `IQR = 145.25h`, `Skewness = 7.11` (lệch dương mạnh), ngoại lai `1.5×IQR` chiếm `10.18%`.
- **Phân tầng hành động trên tập kiểm thử (`4.984` ticket):**
  - **Đỏ (`P >= 0.55`):** `1.270` ticket (`25,5%`) — trễ thực tế `69,8%` (`886/1.270`)
  - **Vàng (`0.35 <= P < 0.55`):** `951` ticket (`19,1%`) — trễ thực tế `47,9%` (`456/951`)
  - **Xanh (`P < 0.35`):** `2.763` ticket (`55,4%`) — trễ thực tế `17,4%` (`481/2.763`)
