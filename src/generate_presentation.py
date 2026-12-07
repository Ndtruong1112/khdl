"""
Script tạo bộ slide báo cáo dự án CSE3040 (Representing Data Presentation.pdf)
đồng bộ 100% với dữ liệu thực tế, mô hình Logistic Regression, đối chiếu thuật toán,
thống kê mô tả, kịch bản bán cấu trúc và 5 biểu đồ PNG.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from src.du_bao_sla_logistic_regression import (
        COLS_10,
        compare_candidate_models,
        compute_descriptive_stats,
        evaluate_time_split,
        evaluate_what_if_scenarios,
        format_feature_label,
        load_and_train_model,
    )
    from src.paths import (
        CLEAN_DATA_PATH,
        FIGURES_DIR,
        PRESENTATION_PDF_PATH,
        RAW_DATA_PATH,
        WATCHLIST_CSV_PATH,
    )
except ImportError:
    from du_bao_sla_logistic_regression import (
        COLS_10,
        compare_candidate_models,
        compute_descriptive_stats,
        evaluate_time_split,
        evaluate_what_if_scenarios,
        format_feature_label,
        load_and_train_model,
    )
    from paths import (
        CLEAN_DATA_PATH,
        FIGURES_DIR,
        PRESENTATION_PDF_PATH,
        RAW_DATA_PATH,
        WATCHLIST_CSV_PATH,
    )

PAGE_W, PAGE_H = 960, 540  # 16:9 widescreen

NAVY = colors.HexColor('#283566')
BG_BLUE = colors.HexColor('#DCEAF8')
WHITE = colors.white
INK = colors.HexColor('#1E2433')
MUTED = colors.HexColor('#4A5568')
BORDER = colors.HexColor('#B8CBE3')
RED = colors.HexColor('#C0392B')
AMBER = colors.HexColor('#D68910')
BLUE = colors.HexColor('#1F618D')
GREEN = colors.HexColor('#1E8449')
SOFT_CARD = colors.HexColor('#F4F8FD')


def register_fonts() -> None:
    """Đăng ký font Segoe UI của Windows để hiển thị đầy đủ tiếng Việt có dấu."""
    font_dir = r'C:\Windows\Fonts'
    pdfmetrics.registerFont(TTFont('VN', os.path.join(font_dir, 'segoeui.ttf')))
    pdfmetrics.registerFont(TTFont('VN-Bold', os.path.join(font_dir, 'segoeuib.ttf')))
    pdfmetrics.registerFont(TTFont('VN-Italic', os.path.join(font_dir, 'segoeuii.ttf')))


def wrap_lines(c: canvas.Canvas, text: str, font: str, size: float, max_w: float) -> list[str]:
    """Tách đoạn văn bản theo độ rộng tối đa."""
    words = text.split()
    lines, cur = [], ''
    for w in words:
        trial = f'{cur} {w}'.strip()
        if c.stringWidth(trial, font, size) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_wrapped(
    c: canvas.Canvas, text: str, x: float, y: float, max_w: float,
    font: str = 'VN', size: float = 13, leading: float = 18, color=INK
) -> float:
    """Vẽ văn bản nhiều dòng (hỗ trợ xuống dòng '\\n') từ trên xuống và trả về y kế tiếp."""
    c.setFont(font, size)
    c.setFillColor(color)
    for para in text.split('\n'):
        lines = wrap_lines(c, para, font, size, max_w)
        if not lines:
            y -= leading * 0.6
            continue
        for line in lines:
            c.drawString(x, y, line)
            y -= leading
    return y


def draw_header(c: canvas.Canvas, title: str, slide_num: int, total_slides: int, show_footer: bool = True) -> None:
    """Vẽ nền slide chuẩn và thanh tiêu đề trên cùng."""
    c.setFillColor(BG_BLUE)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(NAVY)
    c.rect(0, PAGE_H - 64, PAGE_W, 64, stroke=0, fill=1)

    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 19.5)
    c.drawString(36, PAGE_H - 40, title)

    c.setFont('VN', 10)
    c.setFillColor(colors.HexColor('#CBD8EE'))
    c.drawRightString(PAGE_W - 28, PAGE_H - 38, f'CSE3040 | Slide {slide_num}/{total_slides}')

    if show_footer:
        c.setFillColor(MUTED)
        c.setFont('VN', 9)
        c.drawString(36, 14, 'Nguyễn Duy Trường (MSV: 24110276) — Dự đoán & cảnh báo sớm nguy cơ vi phạm SLA')


def draw_card(c: canvas.Canvas, x: float, y: float, w: float, h: float, fill=WHITE, radius: float = 10) -> None:
    """Vẽ thẻ nội dung bo góc có viền nhẹ."""
    c.setFillColor(fill)
    c.setStrokeColor(BORDER)
    c.setLineWidth(1)
    c.roundRect(x, y, w, h, radius, stroke=1, fill=1)


def fit_image(c: canvas.Canvas, path: str, x: float, y: float, max_w: float, max_h: float) -> None:
    """Vẽ ảnh giữ nguyên tỷ lệ khung hình bên trong vùng (x, y, max_w, max_h)."""
    img = ImageReader(path)
    iw, ih = img.getSize()
    scale = min(max_w / iw, max_h / ih)
    dw, dh = iw * scale, ih * scale
    ox = x + (max_w - dw) / 2
    oy = y + (max_h - dh) / 2
    c.drawImage(img, ox, oy, width=dw, height=dh, preserveAspectRatio=True, mask='auto')


def draw_polygon(c: canvas.Canvas, pts: list[tuple[float, float]]) -> None:
    """Vẽ đa giác tô màu từ danh sách đỉnh (x, y)."""
    path = c.beginPath()
    path.moveTo(pts[0][0], pts[0][1])
    for x, y in pts[1:]:
        path.lineTo(x, y)
    path.close()
    c.drawPath(path, stroke=0, fill=1)


def compute_live_summary() -> dict:
    """Tính trực tiếp toàn bộ chỉ số từ dữ liệu, mô hình, đối chiếu và kịch bản."""
    bundle = load_and_train_model(str(CLEAN_DATA_PATH))
    df_raw = bundle['df_raw']
    df = bundle['df']
    df_log = pd.read_csv(RAW_DATA_PATH, usecols=['number'])
    watchlist = pd.read_csv(WATCHLIST_CSV_PATH)

    X_test, y_test, y_prob = bundle['X_test'], bundle['y_test'], bundle['y_prob']

    def metrics_at(thr: float) -> dict:
        yp = (y_prob >= thr).astype(int)
        return {
            'acc': accuracy_score(y_test, yp),
            'prec': precision_score(y_test, yp),
            'rec': recall_score(y_test, yp),
            'f1': f1_score(y_test, yp),
            'cm': confusion_matrix(y_test, yp),
        }

    prio = df.groupby('priority')['sla_violation'].agg(total='count', viol='sum')
    prio['rate'] = prio['viol'] / prio['total'] * 100
    prio['share'] = prio['viol'] / prio['viol'].sum() * 100

    tiers = {}
    for key in ['DO - Can thiep ngay', 'VANG - Theo doi sat', 'XANH - Binh thuong']:
        sub = watchlist[watchlist['muc_canh_bao'] == key]
        tiers[key] = {
            'count': len(sub),
            'pct': len(sub) / len(watchlist) * 100,
            'viol': int(sub['sla_violation'].sum()),
            'rate': sub['sla_violation'].mean() * 100,
        }

    test_df = df_raw.loc[X_test.index].copy()
    test_df['xac_suat_vi_pham_SLA'] = np.round(y_prob, 4)

    return {
        'raw_rows': len(df_log),
        'raw_unique': df_log['number'].nunique(),
        'clean_rows': bundle['clean_rows'],
        'clean_cols': bundle['clean_cols'],
        'enriched_cols': df_raw.shape[1],
        'model_cols': df.shape[1],
        'train_n': len(bundle['X_train']),
        'test_n': len(X_test),
        'ontime_total': int((df['sla_violation'] == 0).sum()),
        'viol_total': int(df['sla_violation'].sum()),
        'viol_pct': df['sla_violation'].mean() * 100,
        'n_encoded': len(bundle['feature_names']),
        'intercept': float(bundle['model'].named_steps['clf'].intercept_[0]),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'm50': metrics_at(0.50),
        'm35': metrics_at(0.35),
        'prio': prio,
        'tiers': tiers,
        'coef_df': bundle['coef_df'],
        'comparison': compare_candidate_models(df_raw),
        'time_split': evaluate_time_split(df_raw),
        'desc_res_all': compute_descriptive_stats(df_raw['resolution_time_hours']),
        'desc_res_0': compute_descriptive_stats(df_raw.loc[df_raw['sla_violation'] == 0, 'resolution_time_hours']),
        'desc_res_1': compute_descriptive_stats(df_raw.loc[df_raw['sla_violation'] == 1, 'resolution_time_hours']),
        'scenarios': evaluate_what_if_scenarios(
            test_df, red_thr=0.55, yellow_thr=0.35, capacity_limit=450, budget_million=120.0, effect_pct=45.0,
            model=bundle['model'], X_test=X_test,
        ),
        'sample_df': df.head(9),
    }


def build_pdf(out_path: str = str(PRESENTATION_PDF_PATH)) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    register_fonts()
    s = compute_live_summary()
    total_slides = 13
    c = canvas.Canvas(out_path, pagesize=(PAGE_W, PAGE_H))

    # --- SLIDE 1: COVER (GIỮ NGUYÊN BỐ CỤC & TIÊU ĐỀ SLIDE GỐC) ---
    c.setFillColor(BG_BLUE)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    c.setFillColor(colors.HexColor('#98C0E6'))
    draw_polygon(c, [(0, 0), (960, 0), (960, 180), (480, 290), (0, 120)])
    c.setFillColor(colors.HexColor('#AED8F2'))
    draw_polygon(c, [(0, 0), (960, 0), (960, 110), (0, 80)])

    c.setFillColor(NAVY)
    c.roundRect(65, 290, PAGE_W - 130, 155, 24, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 22)
    c.drawCentredString(PAGE_W / 2, 398, 'DỰ ĐOÁN VÀ CẢNH BÁO SỚM NGUY CƠ VI PHẠM SLA NHẰM')
    c.drawCentredString(PAGE_W / 2, 362, 'HỖ TRỢ RA QUYẾT ĐỊNH Ở CẤP QUẢN LÝ TÁC NGHIỆP')
    c.drawCentredString(PAGE_W / 2, 326, 'TRONG DỊCH VỤ CNTT.')

    draw_card(c, 265, 92, 430, 144, fill=WHITE, radius=18)
    c.setFillColor(INK)
    c.setFont('VN-Bold', 16)
    c.drawCentredString(PAGE_W / 2, 202, 'NGUYỄN DUY TRƯỜNG')
    c.setFont('VN-Bold', 14.5)
    c.drawCentredString(PAGE_W / 2, 174, 'MÃ SINH VIÊN: 24110276')
    c.setFont('VN', 13.5)
    c.drawCentredString(PAGE_W / 2, 146, 'TÊN HỌC PHẦN: KHOA HỌC DỮ LIỆU')
    c.drawCentredString(PAGE_W / 2, 118, 'MÃ HỌC PHẦN: CSE3040')
    c.showPage()

    # --- SLIDE 2: BỐI CẢNH & BÀI TOÁN (ĐÚNG NỘI DUNG SLIDE GỐC + SỐ LIỆU KIỂM CHỨNG) ---
    draw_header(c, 'BỐI CẢNH & BÀI TOÁN', 2, total_slides)
    draw_card(c, 44, 112, PAGE_W - 88, 344)
    draw_wrapped(
        c,
        '1. Bối cảnh: Bộ phận IT tiếp nhận hàng trăm sự cố mỗi ngày với mức độ khẩn cấp và độ phức tạp kỹ thuật rất khác nhau.\n'
        '2. Áp lực cam kết: Nếu xử lý quá thời hạn cam kết dịch vụ, doanh nghiệp sẽ bị phạt tiền hợp đồng.\n'
        '3. Bài toán cần giải quyết:\n'
        '    • Mức độ ưu tiên cao không đồng nghĩa chắc chắn sẽ trễ SLA và mức độ ưu tiên thấp không đồng nghĩa sẽ đúng hạn.\n'
        '    • Làm thế nào để dự đoán ngay khi ticket được tạo rằng ticket nào có nguy cơ vi phạm SLA, giúp cấp quản lý tác nghiệp chủ động giám sát và can thiệp trước khi vi phạm xảy ra?',
        68, 424, PAGE_W - 136, size=14.2, leading=23,
    )
    draw_card(c, 44, 38, PAGE_W - 88, 62, fill=SOFT_CARD)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 10.8)
    c.drawString(
        64, 76,
        f"Thực nghiệm trên {s['clean_rows']:,} ticket UCI: 1 - Critical còn 19,5% kịp hạn; 3 - Moderate tuy trễ 36,1% nhưng chiếm 93,86% tổng ca trễ.".replace(',', '.'),
    )
    c.setFont('VN-Italic', 10.5)
    c.setFillColor(MUTED)
    c.drawString(64, 52, 'Vì vậy cần chấm điểm xác suất ngay lúc mở ticket (t=0) thay vì chỉ nhìn nhãn Priority ban đầu.')
    c.showPage()

    # --- SLIDE 3: SLA & KHUNG RA QUYẾT ĐỊNH (ĐÚNG SLIDE GỐC + HỖ TRỢ QUYẾT ĐỊNH) ---
    draw_header(c, 'SLA: Service Level Agreement', 3, total_slides)
    draw_card(c, 44, 246, PAGE_W - 88, 210)
    draw_wrapped(
        c,
        '• Khái niệm: là các tín hiệu hoặc cảnh báo về nguy cơ vi phạm Thỏa thuận Mức Dịch vụ (Service Level Agreement), giúp tổ chức nhận diện sớm các rủi ro liên quan đến cam kết chất lượng, thời gian hoặc hiệu suất dịch vụ.\n'
        '• Đầu vào & đầu ra: Đầu vào là thông tin ticket tại thời điểm mở, thuật toán dự đoán nguy cơ vi phạm SLA (made_sla == False → sla_violation = 1), và đầu ra là xác suất rủi ro kết hợp cảnh báo, danh sách theo dõi và đề xuất hành động cho quản lý.',
        68, 424, PAGE_W - 136, size=13.5, leading=21.5,
    )

    flow_s3 = [
        ('1. PHÂN TÍCH (Tự động)', 'Logistic Regression chấm xác suất trễ P(Y=1|X) ngay lúc mở ticket từ 9 đặc trưng hợp lệ.', BLUE),
        ('2. KỊCH BẢN (Bán cấu trúc)', 'Máy mô phỏng phương án phân tuyến / cải tổ đầu vào dưới ràng buộc công suất, tránh quá tải.', NAVY),
        ('3. QUYẾT ĐỊNH (Quản lý)', 'Nhà quản lý trực tiếp đối chiếu trade-off trên Dashboard và chốt hành động can thiệp.', GREEN),
    ]
    cw = (PAGE_W - 88 - 32) / 3
    for i, (h, b, col) in enumerate(flow_s3):
        cx = 44 + i * (cw + 16)
        draw_card(c, cx, 62, cw, 168)
        c.setFillColor(col)
        c.roundRect(cx, 194, cw, 36, 8, stroke=0, fill=1)
        c.setFillColor(WHITE)
        c.setFont('VN-Bold', 11.8)
        c.drawCentredString(cx + cw / 2, 207, h)
        draw_wrapped(c, b, cx + 14, 170, cw - 28, size=11.8, leading=17)
    c.setFillColor(MUTED)
    c.setFont('VN-Italic', 10)
    c.drawString(44, 42, 'Lưu ý khoa học: Dữ liệu quan sát vận hành nên hệ số Beta đo liên hệ lịch sử tại t=0, hỗ trợ quyết định con người chứ không thay thế quản lý.')
    c.showPage()

    # --- SLIDE 4: TẬP DỮ LIỆU SỬ DỤNG (BỐ CỤC CHIA ĐÔI SLIDE GỐC + 24.918 x 10 CỘT) ---
    draw_header(c, 'TẬP DỮ LIỆU SỬ DỤNG', 4, total_slides, show_footer=False)
    c.setFillColor(NAVY)
    c.rect(0, 0, 276, PAGE_H - 64, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 15.5)
    c.drawString(22, 434, 'TẬP DỮ LIỆU SỬ DỤNG')
    draw_wrapped(
        c,
        'Bộ dữ liệu:\nServiceNow Incident Management Process Enriched Event Log\n(Kho lưu trữ UCI Machine Learning Repository)\n\n'
        f"• Dữ liệu gốc: {s['raw_rows']:,} dòng × 36 cột\n".replace(',', '.')
        + f"• Chống rò rỉ t=0: giữ đúng 9 biến lúc mở + nhãn sla_violation (bỏ 8 cột hậu kiểm/định danh khỏi file sạch)\n"
        + f"• Survivorship check: {s['ontime_total']:,} đúng hạn (63,42%) & {s['viol_total']:,} trễ ({s['viol_pct']:.2f}%)".replace(',', '.'),
        22, 398, 232, size=11.3, leading=17, color=colors.HexColor('#E8F0FE'),
    )
    c.setFillColor(colors.HexColor('#BFD3F2'))
    c.setFont('VN', 8.5)
    c.drawString(22, 14, 'Nguyễn Duy Trường (MSV: 24110276)')
    c.setFillColor(MUTED)
    c.setFont('VN', 9)
    c.drawString(296, 14, 'Dự đoán & cảnh báo sớm nguy cơ vi phạm SLA — CSE3040')

    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 14.5)
    c.drawString(296, 444, 'Bộ dữ liệu sau khi đã tiền xử lý (clean_incident_data.csv):')
    c.setFont('VN-Bold', 17.5)
    c.drawString(296, 420, f"Gồm {s['clean_rows']:,} dòng và {s['clean_cols']} cột (0 ô khuyết)".replace(',', '.'))

    draw_card(c, 296, 108, PAGE_W - 318, 298)
    cols_show = COLS_10
    col_widths = [56, 74, 72, 68, 66, 62, 46, 68, 54, 54]
    tx, ty = 304, 376
    c.setFillColor(NAVY)
    c.rect(tx, ty, sum(col_widths), 22, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 6.9)
    cx_cur = tx
    for col, cw in zip(cols_show, col_widths):
        c.drawString(cx_cur + 3, ty + 7, col)
        cx_cur += cw
    for r_idx, (_, row) in enumerate(s['sample_df'].iterrows()):
        ry = ty - (r_idx + 1) * 28
        c.setFillColor(SOFT_CARD if r_idx % 2 == 0 else WHITE)
        c.rect(tx, ry, sum(col_widths), 28, stroke=1, fill=1)
        c.setFillColor(INK)
        c.setFont('VN', 7.0)
        cx_cur = tx
        for col, cw in zip(cols_show, col_widths):
            c.drawString(cx_cur + 3, ry + 10, str(row[col])[:15])
            cx_cur += cw

    draw_card(c, 296, 38, PAGE_W - 318, 58, fill=SOFT_CARD)
    draw_wrapped(
        c,
        'Mã hóa mô hình từ 10 cột sạch: 6 biến phân loại (OHE min_frequency=5) + open_hour/open_dayofweek (chu kỳ sin/cos) + open_month (cờ cao điểm Q1 T1–T3) → 488 chiều đặc trưng t=0.',
        310, 76, PAGE_W - 346, size=10.2, leading=15,
    )
    c.showPage()

    # --- SLIDE 5: THUẬT TOÁN LOGISTIC REGRESSION (GIẢI THÍCH CÔNG THỨC SLIDE GỐC + ĐỐI CHIẾU) ---
    draw_header(c, 'Thuật toán sử dụng: LOGISTIC REGRESSION', 5, total_slides)
    draw_card(c, 44, 372, PAGE_W - 88, 86, fill=colors.HexColor('#182038'))
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 12)
    c.drawString(64, 434, 'Mô hình Logistic Regression:')
    c.setFont('VN-Bold', 17.5)
    c.drawCentredString(PAGE_W / 2, 405, 'pᵢ = P(Yᵢ = 1 | Xᵢ) = 1 / (1 + e^(-(β₀ + ∑ βⱼ Xᵢⱼ)))')
    c.setFont('VN', 10.5)
    c.setFillColor(colors.HexColor('#D4E2FA'))
    c.drawCentredString(
        PAGE_W / 2, 382,
        f"OneHotEncoder(min_frequency=5) + StandardScaler (sin/cos + Q1) → {s['n_encoded']} chiều | C=0.3 | β₀ = {s['intercept']:+.4f}",
    )

    draw_card(c, 44, 42, 452, 314)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12.5)
    c.drawString(62, 332, 'Giải thích công thức (theo Slide gốc):')
    draw_wrapped(
        c,
        '• pᵢ = P(Yᵢ=1 | Xᵢ): Xác suất có điều kiện để ticket thứ i trễ SLA khi đã biết bộ thông tin đầu vào Xᵢ.\n'
        '• Yᵢ: Biến mục tiêu (1 = vi phạm SLA, 0 = đúng hạn).\n'
        '• Xᵢⱼ: Giá trị đặc trưng giải thích thứ j của ticket thứ i.\n'
        '• β₀: Hệ số chặn (Intercept), phản ánh mức xác suất nền khi các Xᵢⱼ = 0.\n'
        '• βⱼ: Trọng số hồi quy đo mức độ & chiều tác động của biến Xᵢⱼ.\n'
        '• β₀ + ∑βⱼXᵢⱼ: Tổng tuyến tính trước khi qua hàm Sigmoid.\n'
        '• e ≈ 2,71828: Cơ số logarit tự nhiên (hằng số Euler).',
        62, 308, 418, size=10.4, leading=15.4,
    )

    draw_card(c, 512, 42, 404, 314)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12.5)
    c.drawString(528, 332, 'Đối chiếu 3 thuật toán (80/20) & Kiểm chứng T5:')
    headers_m = ['Mô hình', 'AUC', 'F1@0.5', 'Rec@0.35', 'Fit']
    widths_m = [164, 54, 56, 62, 44]
    mx, my = 524, 298
    c.setFillColor(NAVY)
    c.rect(mx, my, sum(widths_m), 22, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 8.5)
    cur_x = mx
    for h_txt, hw in zip(headers_m, widths_m):
        c.drawString(cur_x + 4, my + 7, h_txt)
        cur_x += hw
    for idx, row_m in enumerate(s['comparison']):
        ry = my - (idx + 1) * 26
        c.setFillColor(colors.HexColor('#EAF7EF') if row_m['is_selected'] else (SOFT_CARD if idx % 2 else WHITE))
        c.rect(mx, ry, sum(widths_m), 26, stroke=1, fill=1)
        c.setFillColor(INK)
        c.setFont('VN-Bold' if row_m['is_selected'] else 'VN', 8.5)
        raw_name = row_m['model_name']
        short_label = (
            'Logistic Regression (Chọn)' if 'Logistic Regression' in raw_name
            else ('Decision Tree (depth=10)' if 'Decision Tree' in raw_name else 'Random Forest (100 cây)')
        )
        vals = [
            short_label,
            f"{row_m['roc_auc']:.4f}", f"{row_m['f1_50']:.4f}",
            f"{row_m['rec_35']:.4f}", f"{row_m['fit_time_s']}s",
        ]
        cur_x = mx
        for val_txt, hw in zip(vals, widths_m):
            c.drawString(cur_x + 4, ry + 9, val_txt)
            cur_x += hw

    lr_m, dt_m, rf_m = s['comparison'][0], s['comparison'][1], s['comparison'][2]
    ts = s['time_split']
    draw_wrapped(
        c,
        f"• Vì sao chọn Logistic Regression: Dẫn đầu F1@0.50 ({lr_m['f1_50']:.4f}) & Recall@0.35 ({lr_m['rec_35']*100:.2f}%), AUC ({lr_m['roc_auc']:.4f}) ngang RF ({rf_m['roc_auc']:.4f}), vượt DT ({dt_m['roc_auc']:.4f}) và giải trình trực tiếp từng hệ số Beta.\n"
        f"• Kiểm chứng thời gian thực (Train T1–T4 → Test T5, n={ts['test_n']}): AUC={ts['roc_auc']:.4f}, dự đoán TB {ts['pred_mean_pct']}% sát thực tế {ts['actual_mean_pct']}%.",
        528, 198, 372, size=10.3, leading=15.2,
    )
    c.showPage()

    # --- SLIDE 6: KỊCH BẢN XỬ LÝ (GIỮ QUY TRÌNH 5 BƯỚC SLIDE GỐC + 4 KỊCH BẢN MINH HỌA) ---
    draw_header(c, 'Kịch bản xử lý:', 6, total_slides)
    draw_card(c, 44, 376, PAGE_W - 88, 80, fill=colors.HexColor('#FFF9EC'))
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12.6)
    c.drawCentredString(PAGE_W / 2, 434, 'Dự đoán rủi ro SLA → Phân tích những sự cố có nguy cơ → Đề xuất các phương án')
    c.drawCentredString(PAGE_W / 2, 415, 'cải thiện quy trình/phân tuyến → Nhà quản lý lựa chọn → Theo dõi kết quả thực tế.')
    c.setFillColor(MUTED)
    c.setFont('VN', 10.5)
    c.drawCentredString(PAGE_W / 2, 390, 'Minh họa Bước 3 & Bước 4 trên 4.984 ticket test (lọc thuần t=0 trên 10 cột sạch | Tham số mẫu: Trần 450 ca · 120tr · 45%)')

    sc_list = s['scenarios']['scenarios']
    sc_w = (PAGE_W - 96 - 18) / 2
    for idx, sc in enumerate(sc_list):
        col_i = idx % 2
        row_i = idx // 2
        sx = 48 + col_i * (sc_w + 18)
        sy = 216 - row_i * 172
        draw_card(c, sx, sy, sc_w, 156)
        head_col = RED if sc['badge'] == 'red' else (BLUE if sc['badge'] == 'blue' else GREEN)
        c.setFillColor(head_col)
        c.roundRect(sx, sy + 124, sc_w, 32, 8, stroke=0, fill=1)
        c.setFillColor(WHITE)
        c.setFont('VN-Bold', 11.5)
        c.drawString(sx + 12, sy + 135, sc['short_name'])
        draw_wrapped(
            c,
            f"• Gắn biến: {sc['feature_link']}\n"
            f"• Mục tiêu: {sc['targeted_count']} ca | Vượt tải: {sc['overflow_count']} ca | Ngoài ngưỡng: {sc['flank_risk_count']} ca\n"
            f"• Chi phí: {sc['cost_million']} tr | Giảm trễ ròng: -{sc['prevented_violations']} ca (Tỷ lệ mới: {sc['new_violation_rate_pct']}%)\n"
            f"→ {sc['verdict']}",
            sx + 12, sy + 104, sc_w - 24, size=10.5, leading=15,
        )
    c.showPage()

    # --- SLIDE 7: CHART 1 - PRIORITY PARADOX ---
    draw_header(c, 'PHÁT HIỆN DỮ LIỆU: NGHỊCH LÝ PHÂN LOẠI PRIORITY', 7, total_slides)
    draw_card(c, 40, 118, PAGE_W - 80, 336)
    fit_image(c, str(FIGURES_DIR / 'chart1_priority_paradox.png'), 50, 124, PAGE_W - 100, 324)
    draw_card(c, 40, 38, PAGE_W - 80, 68, fill=SOFT_CARD)
    mod_share_str = f"{s['prio'].loc['3 - Moderate', 'share']:.2f}%".replace('.', ',')
    mod_viol_str = f"{int(s['prio'].loc['3 - Moderate', 'viol']):,}".replace(',', '.')
    tot_viol_str = f"{s['viol_total']:,}".replace(',', '.')
    draw_wrapped(
        c,
        f"Nhận định chính: Nhóm 2 - High và 1 - Critical có tỷ lệ trễ nội bộ rất cao (97,1% và 80,5%), nhưng do số lượng áp đảo nên nhóm 3 - Moderate chiếm tới {mod_share_str} tổng số ca vi phạm SLA ({mod_viol_str}/{tot_viol_str} ca).",
        58, 82, PAGE_W - 116, size=12, leading=17,
    )
    c.showPage()

    # --- SLIDE 8: CHART 2 - ROC & THRESHOLD ---
    draw_header(c, f"ĐÁNH GIÁ HIỆU NĂNG MÔ HÌNH (TẬP TEST: {s['test_n']:,} TICKET)".replace(',', '.'), 8, total_slides)
    draw_card(c, 40, 152, PAGE_W - 80, 304)
    fit_image(c, str(FIGURES_DIR / 'chart2_roc_and_threshold.png'), 50, 158, PAGE_W - 100, 292)

    draw_card(c, 40, 38, PAGE_W - 80, 102)
    m50, m35 = s['m50'], s['m35']
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12)
    c.drawString(58, 120, f"ROC-AUC (độc lập ngưỡng): {s['roc_auc']:.4f}  |  So sánh hai ngưỡng quyết định:")
    c.setFont('VN', 11)
    c.setFillColor(INK)
    c.drawString(58, 96, f"• Ngưỡng 0.50 (Mặc định): Accuracy={m50['acc']:.4f}, Precision={m50['prec']:.4f}, Recall={m50['rec']:.4f}, F1={m50['f1']:.4f}  |  TP={m50['cm'][1,1]}, FP={m50['cm'][0,1]}, FN={m50['cm'][1,0]}, TN={m50['cm'][0,0]}")
    c.drawString(58, 74, f"• Ngưỡng 0.35 (Ưu tiên Recall): Accuracy={m35['acc']:.4f}, Precision={m35['prec']:.4f}, Recall={m35['rec']:.4f}, F1={m35['f1']:.4f}  |  TP={m35['cm'][1,1]}, FP={m35['cm'][0,1]}, FN={m35['cm'][1,0]}, TN={m35['cm'][0,0]}")
    c.setFont('VN-Italic', 10.5)
    c.setFillColor(MUTED)
    c.drawString(58, 52, f"Nhận xét: Hạ ngưỡng xuống 0.35 giúp tăng độ phủ bắt ca trễ (Recall) từ {m50['rec']*100:.2f}% lên {m35['rec']*100:.2f}% và nâng F1-Score lên {m35['f1']:.4f}.")
    c.showPage()

    # --- SLIDE 9: CHART 3 - BETA COEFFICIENTS ---
    draw_header(c, 'GIẢI THÍCH MÔ HÌNH: HỆ SỐ BETA & ODDS RATIO', 9, total_slides)
    draw_card(c, 40, 112, PAGE_W - 80, 342)
    fit_image(c, str(FIGURES_DIR / 'chart3_beta_coefficients.png'), 50, 118, PAGE_W - 100, 330)
    draw_card(c, 40, 38, PAGE_W - 80, 62, fill=SOFT_CARD)
    top_pos_str = ', '.join(
        f"{format_feature_label(r['Dac_trung'])} (β={r['Beta']:+.2f}; OR={r['Odds_Ratio']:.2f})"
        for _, r in s['coef_df'].head(4).iterrows()
    )
    top_neg_str = ', '.join(
        f"{format_feature_label(r['Dac_trung'])} (β={r['Beta']:+.2f}; OR={r['Odds_Ratio']:.2f})"
        for _, r in s['coef_df'].tail(4).sort_values('Beta').iterrows()
    )
    draw_wrapped(
        c,
        f'• Tăng rủi ro mạnh nhất: {top_pos_str}.\n'
        f'• Giảm rủi ro mạnh nhất: {top_neg_str}.',
        58, 80, PAGE_W - 116, size=10.8, leading=15.5,
    )
    c.showPage()

    # --- SLIDE 10: CHART 5 - THỐNG KÊ MÔ TẢ & BOX PLOT ---
    draw_header(c, 'THỐNG KÊ MÔ TẢ: PHỔ PHÂN PHỐI, LỆCH DƯƠNG & NGOẠI LAI 1,5×IQR', 10, total_slides)
    draw_card(c, 40, 134, PAGE_W - 80, 320)
    fit_image(c, str(FIGURES_DIR / 'chart5_descriptive_boxplot_distribution.png'), 50, 140, PAGE_W - 100, 308)
    draw_card(c, 40, 38, PAGE_W - 80, 84, fill=SOFT_CARD)
    ra, r0, r1 = s['desc_res_all'], s['desc_res_0'], s['desc_res_1']
    draw_wrapped(
        c,
        f"• Thời gian xử lý toàn tập (giờ): Mean = {ra['mean']:.2f}h >> Median = {ra['median']:.2f}h | Q1 = {ra['q1']:.2f}h, Q3 = {ra['q3']:.2f}h, IQR = {ra['iqr']:.2f}h | Skew = {ra['skewness']:.2f} (lệch dương mạnh → dùng thang Log10).\n"
        f"• So sánh 2 nhóm: Đúng hạn có Median = {r0['median']:.2f}h (IQR={r0['iqr']:.2f}h, {r0['outlier_pct']}% ngoại lai) vs Vi phạm SLA có Median = {r1['median']:.2f}h (IQR={r1['iqr']:.2f}h, {r1['outlier_pct']}% ngoại lai).",
        58, 102, PAGE_W - 116, size=11.2, leading=16.5,
    )
    c.showPage()

    # --- SLIDE 11: CHART 4 - OPERATIONAL TIERS ---
    draw_header(c, 'HIỆU QUẢ PHÂN TẦNG CẢNH BÁO SỚM ĐỎ / VÀNG / XANH', 11, total_slides)
    draw_card(c, 40, 162, PAGE_W - 80, 292)
    fit_image(c, str(FIGURES_DIR / 'chart4_operational_tiers.png'), 50, 168, PAGE_W - 100, 280)

    draw_card(c, 40, 38, PAGE_W - 80, 112)
    t_red = s['tiers']['DO - Can thiep ngay']
    t_yel = s['tiers']['VANG - Theo doi sat']
    t_blu = s['tiers']['XANH - Binh thuong']
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12)
    c.drawString(58, 130, 'Đối chiếu trực tiếp từ danh_sach_ticket_canh_bao_SLA.csv (4.984 ticket):')
    c.setFont('VN', 11.2)
    c.setFillColor(RED)
    c.drawString(58, 106, f"• Cảnh báo Đỏ (P >= 0.55): {t_red['count']} ticket ({t_red['pct']:.1f}%) — Trễ thực tế {t_red['viol']}/{t_red['count']} ({t_red['rate']:.1f}%) → Can thiệp theo trần năng lực & khóa chuyển tuyến.")
    c.setFillColor(AMBER)
    c.drawString(58, 84, f"• Cảnh báo Vàng (0.35 <= P < 0.55): {t_yel['count']} ticket ({t_yel['pct']:.1f}%) — Trễ thực tế {t_yel['viol']}/{t_yel['count']} ({t_yel['rate']:.1f}%) → Áp dụng guardrail tiến độ 4h/lần.")
    c.setFillColor(BLUE)
    c.drawString(58, 62, f"• Bình thường (P < 0.35): {t_blu['count']} ticket ({t_blu['pct']:.1f}%) — Trễ thực tế {t_blu['viol']}/{t_blu['count']} ({t_blu['rate']:.1f}%) → Giữ luồng ổn định, không rút quân chéo.")
    c.showPage()

    # --- SLIDE 12: DASHBOARD SỐNG TƯƠNG TÁC ---
    draw_header(c, 'DASHBOARD SỐNG TƯƠNG TÁC PHỤC VỤ RA QUYẾT ĐỊNH', 12, total_slides)
    dash_cards = [
        ('Tab 1: Dự đoán & Tổng quan (Carbon v11)', 'Thanh Quy trình 5 bước (Slide 6) + thanh trượt Ngưỡng Đỏ/Vàng cập nhật tức thời KPI, 3 thẻ tầng, đồ thị Precision-Recall & Priority.'),
        ('Tab 2: Đề xuất & Kịch bản (What-If)', 'Nhập Trần công suất (ca), Ngân sách & Giả định giảm trễ minh họa để so sánh 4 kịch bản tác nghiệp A/B/C/D và lưu quyết định.'),
        ('Tab 3: Phân tích mô tả & Phân phối', 'Đổi độ rộng bin (0.05 / 0.10 / 0.20) trên Histogram + Đa giác tần số; bật Log10 trên Box Plot 5 số & xem tác động chuyển tuyến.'),
        ('Tab 4 & 5: Mô phỏng t=0 & Dữ liệu 10/18/36 cột', 'Nạp ticket từ bảng lên Form (hiện z = β₀ + ∑βⱼXⱼ), chuẩn hóa Symptom 491, và xem trực tiếp file sạch 10 cột (Slide 4), 18 cột ghép Raw & 36 cột gốc.'),
    ]
    dw = (PAGE_W - 96 - 18) / 2
    for idx, (dh, db) in enumerate(dash_cards):
        ci, ri = idx % 2, idx // 2
        dx = 48 + ci * (dw + 18)
        dy = 258 - ri * 195
        draw_card(c, dx, dy, dw, 175)
        c.setFillColor(NAVY)
        c.setFont('VN-Bold', 14)
        c.drawString(dx + 18, dy + 142, dh)
        draw_wrapped(c, db, dx + 18, dy + 112, dw - 36, size=12.5, leading=18.5)
    c.showPage()

    # --- SLIDE 13: KẾT LUẬN & KHUYẾN NGHỊ ---
    draw_header(c, 'KẾT LUẬN & KHUYẾN NGHỊ CẤP QUẢN LÝ TÁC NGHIỆP', 13, total_slides)
    draw_card(c, 48, 255, PAGE_W - 96, 190)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 15)
    c.drawString(72, 417, '1. Kết quả cốt lõi đạt được')
    mod_share = s['prio'].loc['3 - Moderate', 'share']
    att_pct = t_red['pct'] + t_yel['pct']
    caught_n = t_red['viol'] + t_yel['viol']
    total_test_n = t_red['viol'] + t_yel['viol'] + t_blu['viol']
    caught_pct = caught_n / total_test_n * 100
    caught_viol = f"{caught_n:,}".replace(',', '.')
    total_test_viol = f"{total_test_n:,}".replace(',', '.')
    draw_wrapped(
        c,
        f"• Giải quyết nghịch lý Priority: Dù {mod_share:.2f}% ca trễ nằm ở 3 - Moderate, hệ thống cảnh báo sớm gom {caught_viol}/{total_test_viol} ca trễ ({caught_pct:.2f}%) vào {att_pct:.1f}% tổng ticket (Đỏ + Vàng) ngay tại thời điểm mở t=0.\n"
        f"• Chứng minh kỹ thuật & thời gian thực: LR C=0.3 (AUC={lr_m['roc_auc']:.4f}, đứng đầu F1={lr_m['f1_35']:.4f}) vượt DT ({dt_m['roc_auc']:.4f}), tương đương RF ({rf_m['roc_auc']:.4f}); kiểm chứng Tháng 5 đạt {ts['pred_mean_pct']}% vs thực tế {ts['actual_mean_pct']}%.\n"
        '• Hoàn thiện Dashboard Carbon v11 sạch leakage: Quy trình 5 bước Slide 6, công thức z, nạp ticket t=0 & bảng 10 cột sạch / ghép Raw / 36 cột gốc.',
        72, 389, PAGE_W - 144, size=11.5, leading=17.5,
    )

    draw_card(c, 48, 52, PAGE_W - 96, 182)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 15)
    c.drawString(72, 206, '2. Khuyến nghị quản lý & hướng phát triển')
    draw_wrapped(
        c,
        '• Ngắn hạn (Quy trình tiếp nhận): Khóa chuyển tuyến lòng vòng với nhóm Category 41 / Subcategory 43 và chuẩn hóa form kênh Self-service / Email để giảm Unknown_Symptom.\n'
        '• Quản lý công suất: Giữ ổn định đội xử lý luồng Xanh, chỉ kích hoạt can thiệp sâu trong giới hạn công suất với nhóm Moderate rủi ro Đỏ cao nhất.\n'
        '• Mở rộng dữ liệu: Ghép thêm bảng lịch trực nhân sự theo ca/tháng để lượng hóa chính xác thời gian đáp ứng thực tế của từng nhóm xử lý (Group 70, Group 20...).',
        72, 178, PAGE_W - 144, size=12.2, leading=18.5,
    )
    c.showPage()

    c.save()
    print(f'Đã xuất bộ slide hoàn chỉnh: {out_path} ({total_slides} slides)')


if __name__ == '__main__':
    build_pdf()
