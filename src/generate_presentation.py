"""
Script tạo bộ slide báo cáo dự án (Representing Data Presentation.pdf)
theo mạch logic tuần tự 16 trang (< 20 trang, không chân trang/nhãn góc thừa, chữ to rõ):
1. Bìa tối giản + 4 thẻ tổng quan
2. Bối cảnh & Sơ đồ DSS Bán cấu trúc (Có cấu trúc vs Phi cấu trúc tại t=0)
3. Quy trình 5 bước làm sạch (Lấy 8/36 cột gốc -> Tập sạch 24.918 x 10)
4. EDA 1/4: Phân phối thời gian xử lý & Giờ mở ticket
5. EDA 2/4: Nghịch lý Priority (3 - Moderate 93,86%)
6. EDA 3/4: Tỷ lệ trễ theo Kênh tiếp nhận & Top 8 Category
7. EDA 4/4: Ma trận tương quan Pearson Heatmap (t=0 vs hậu kiểm)
8. Thuật toán Logistic Regression & Công thức Sigmoid
9. Kiểm chứng thực tế 2 giai đoạn (<01/05 vs >=01/05) & Thích ứng Label Shift (0.25)
10. Đánh đổi Precision-Recall & Chọn ngưỡng 0.35 theo chi phí FN > FP
11. XAI 1/2: Hệ số Beta & Odds Ratio (Logistic Regression)
12. XAI 2/2: Đối chiếu Top 10 Feature Importance (Random Forest MDI)
13. Ma trận hành động DSS (Phân tầng Đỏ / Vàng / Xanh)
14. So sánh 4 Kịch bản What-If Bán cấu trúc (t=0)
15. Live Demo Dashboard Carbon v11
16. Kết luận, Kiến trúc vận hành khép kín & Khuyến nghị Quản lý
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

try:
    from src.du_bao_sla_logistic_regression import (
        _load_opened_datetimes,
        compare_candidate_models,
        compute_descriptive_stats,
        evaluate_two_step_chronological,
        evaluate_what_if_scenarios,
        load_and_train_model,
    )
    from src.paths import (
        CLEAN_DATA_PATH,
        EVAL_METRICS_JSON_PATH,
        FIGURES_DIR,
        PRESENTATION_PDF_PATH,
        RAW_DATA_PATH,
        WATCHLIST_CSV_PATH,
    )
except ImportError:
    from du_bao_sla_logistic_regression import (
        _load_opened_datetimes,
        compare_candidate_models,
        compute_descriptive_stats,
        evaluate_two_step_chronological,
        evaluate_what_if_scenarios,
        load_and_train_model,
    )
    from paths import (
        CLEAN_DATA_PATH,
        EVAL_METRICS_JSON_PATH,
        FIGURES_DIR,
        PRESENTATION_PDF_PATH,
        RAW_DATA_PATH,
        WATCHLIST_CSV_PATH,
    )

# ==============================================================================
# KHỐI 1: CẤU HÌNH KÍCH THƯỚC SLIDE 16:9 & BẢNG MÀU SÁNG HIỆN ĐẠI
# ==============================================================================
PAGE_W, PAGE_H = 960, 540  # 16:9 widescreen

BG_LIGHT = colors.HexColor('#F7FAFC')
WHITE = colors.white
NAVY = colors.HexColor('#14284B')
PRIMARY = colors.HexColor('#0F62FE')
PRIMARY_SOFT = colors.HexColor('#EDF4FF')
INK = colors.HexColor('#161B26')
MUTED = colors.HexColor('#4A5568')
BORDER = colors.HexColor('#D5E0EE')
RED = colors.HexColor('#C0392B')
RED_SOFT = colors.HexColor('#FDF2F2')
AMBER = colors.HexColor('#B76E00')
AMBER_SOFT = colors.HexColor('#FFFBEB')
GREEN = colors.HexColor('#198038')
GREEN_SOFT = colors.HexColor('#EFFAF3')
NEUTRAL_SOFT = colors.HexColor('#F1F5F9')


# ==============================================================================
# KHỐI 2: HÀM TIỆN ÍCH VẼ KHUNG SLIDE, SƠ ĐỒ MŨI TÊN, BẢNG CHỮ TO & ẢNH
# ==============================================================================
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
    font: str = 'VN', size: float = 12.6, leading: float = 18.8, color=INK,
) -> float:
    """Vẽ văn bản nhiều dòng (hỗ trợ '\\n') từ trên xuống và trả về tọa độ y kế tiếp."""
    c.setFont(font, size)
    c.setFillColor(color)
    for para in text.split('\n'):
        lines = wrap_lines(c, para, font, size, max_w)
        if not lines:
            y -= leading * 0.55
            continue
        for line in lines:
            c.drawString(x, y, line)
            y -= leading
    return y


def draw_slide_chrome(c: canvas.Canvas, kicker: str, title: str) -> None:
    """Vẽ nền sáng thoáng, nhãn phần và tiêu đề lớn — không chèn nhãn góc hay chân trang."""
    c.setFillColor(BG_LIGHT)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(PRIMARY)
    c.rect(0, PAGE_H - 5, PAGE_W, 5, stroke=0, fill=1)

    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 11)
    c.drawString(42, PAGE_H - 28, kicker.upper())

    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 22)
    c.drawString(42, PAGE_H - 56, title)

    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.line(42, PAGE_H - 68, PAGE_W - 42, PAGE_H - 68)


def draw_card(
    c: canvas.Canvas, x: float, y: float, w: float, h: float,
    fill=WHITE, stroke_color=BORDER, radius: float = 10, line_w: float = 1.0,
) -> None:
    """Vẽ thẻ nội dung bo góc sạch."""
    c.setFillColor(fill)
    c.setStrokeColor(stroke_color)
    c.setLineWidth(line_w)
    c.roundRect(x, y, w, h, radius, stroke=1, fill=1)


def draw_arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float, color=NAVY, lw: float = 1.8) -> None:
    """Vẽ mũi tên chỉ hướng giữa các khối trong sơ đồ."""
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(lw)
    c.line(x1, y1, x2, y2)
    dx, dy = x2 - x1, y2 - y1
    dist = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    head_len, head_w = 8.0, 4.2
    bx, by = x2 - ux * head_len, y2 - uy * head_len
    p = c.beginPath()
    p.moveTo(x2, y2)
    p.lineTo(bx + px * head_w, by + py * head_w)
    p.lineTo(bx - px * head_w, by - py * head_w)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.restoreState()


def fit_image(c: canvas.Canvas, path: str, x: float, y: float, max_w: float, max_h: float) -> None:
    """Chèn ảnh giữ nguyên tỷ lệ trong vùng chỉ định."""
    img = ImageReader(path)
    iw, ih = img.getSize()
    scale = min(max_w / iw, max_h / ih)
    dw, dh = iw * scale, ih * scale
    ox = x + (max_w - dw) / 2
    oy = y + (max_h - dh) / 2
    c.drawImage(img, ox, oy, width=dw, height=dh, preserveAspectRatio=True, mask='auto')


def draw_table(
    c: canvas.Canvas, x: float, top_y: float, headers: list[str], rows: list[list[str]],
    col_widths: list[float], row_h: float = 30, font_size: float = 11.0, highlight_row: int | None = None,
) -> None:
    """Vẽ bảng chuẩn chữ to dễ đọc."""
    total_w = sum(col_widths)
    c.setFillColor(NAVY)
    c.rect(x, top_y - row_h, total_w, row_h, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', font_size)
    cx = x
    for h_txt, cw in zip(headers, col_widths):
        c.drawString(cx + 9, top_y - row_h + (row_h - font_size) / 2 + 1.5, h_txt)
        cx += cw

    for idx, row_vals in enumerate(rows):
        ry = top_y - (idx + 2) * row_h
        is_hl = (highlight_row is not None and idx == highlight_row)
        c.setFillColor(GREEN_SOFT if is_hl else (NEUTRAL_SOFT if idx % 2 else WHITE))
        c.setStrokeColor(BORDER)
        c.setLineWidth(0.75)
        c.rect(x, ry, total_w, row_h, stroke=1, fill=1)
        c.setFillColor(INK)
        c.setFont('VN-Bold' if is_hl else 'VN', font_size)
        cx = x
        for val, cw in zip(row_vals, col_widths):
            c.drawString(cx + 9, ry + (row_h - font_size) / 2 + 1.5, str(val))
            cx += cw


# ==============================================================================
# KHỐI 3: TỔNG HỢP SỐ LIỆU THỰC NGHIỆM ĐỂ ĐỔ VÀO SLIDE
# ==============================================================================
def compute_live_summary() -> dict:
    """Tổng hợp toàn bộ số liệu thực nghiệm trực tiếp từ dữ liệu và mô hình."""
    bundle = load_and_train_model(str(CLEAN_DATA_PATH))
    df_raw = bundle['df_raw']
    df = bundle['df']
    raw_preview = pd.read_csv(
        RAW_DATA_PATH,
        usecols=['number', 'priority', 'opened_at', 'incident_state', 'reassignment_count', 'resolved_at', 'made_sla'],
        nrows=7,
    )
    raw_total_rows = max(0, sum(1 for _ in open(RAW_DATA_PATH, encoding='utf-8', errors='ignore')) - 1)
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

    opened_dt = _load_opened_datetimes()
    two_step = evaluate_two_step_chronological(df_raw, opened_dt=opened_dt, write_outputs=not EVAL_METRICS_JSON_PATH.exists())

    return {
        'raw_rows': raw_total_rows,
        'raw_preview': raw_preview,
        'clean_rows': bundle['clean_rows'],
        'clean_cols': bundle['clean_cols'],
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
        'two_step': two_step,
        'desc_res_all': compute_descriptive_stats(df_raw['resolution_time_hours']),
        'desc_res_0': compute_descriptive_stats(df_raw.loc[df_raw['sla_violation'] == 0, 'resolution_time_hours']),
        'desc_res_1': compute_descriptive_stats(df_raw.loc[df_raw['sla_violation'] == 1, 'resolution_time_hours']),
        'scenarios': evaluate_what_if_scenarios(
            test_df, red_thr=0.55, yellow_thr=0.35, capacity_limit=450, budget_million=120.0, effect_pct=45.0,
            model=bundle['model'], X_test=X_test,
        ),
        'sample_df': df.head(6),
    }


# ==============================================================================
# KHỐI 4: DỰNG TỪNG SLIDE (1 → 16) THEO MẠCH LOGIC TUẦN TỰ
# ==============================================================================
def build_pdf(out_path: str = str(PRESENTATION_PDF_PATH)) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    register_fonts()
    s = compute_live_summary()
    c = canvas.Canvas(out_path, pagesize=(PAGE_W, PAGE_H))

    lr_2s = s['two_step']['models']['logistic_regression']
    rf_2s = s['two_step']['models']['random_forest']
    dt_2s = s['two_step']['models']['decision_tree']
    s1_info = s['two_step']['stage1_dataset']
    s2_info = s['two_step']['stage2_dataset']
    lr_m, dt_m, rf_m = s['comparison'][0], s['comparison'][1], s['comparison'][2]

    # --- SLIDE 1: TRANG BÌA TỐI GIẢN + 4 THẺ TỔNG QUAN ---
    c.setFillColor(WHITE)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    c.setFillColor(PRIMARY)
    c.rect(0, PAGE_H - 7, PAGE_W, 7, stroke=0, fill=1)

    c.setFillColor(PRIMARY)
    c.circle(54, 472, 5, stroke=0, fill=1)
    c.setFont('VN-Bold', 12)
    c.drawString(68, 467, 'KHOA HỌC DỮ LIỆU • HỆ THỐNG HỖ TRỢ RA QUYẾT ĐỊNH (DSS)')

    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 28)
    c.drawString(48, 404, 'Dự Đoán & Cảnh Báo Sớm Nguy Cơ Vi Phạm SLA')
    c.drawString(48, 366, 'Hỗ Trợ Ra Quyết Định Cấp Quản Lý Tác Nghiệp CNTT')

    c.setFillColor(MUTED)
    c.setFont('VN', 14.5)
    c.drawString(48, 326, 'Chấm điểm xác suất ngay lúc mở ticket (t = 0) kết hợp kịch bản phân tuyến dưới ràng buộc công suất.')

    c.setFont('VN-Bold', 14)
    c.setFillColor(NAVY)
    c.drawString(48, 276, 'Sinh viên thực hiện: Nguyễn Duy Trường (MSV: 24110276)   •   GVHD: PGS. TS Lê Chí Ngọc')

    c.setStrokeColor(BORDER)
    c.setLineWidth(1)
    c.line(48, 242, PAGE_W - 48, 242)

    cover_cards = [
        ('CHỦ THỂ QUẢN TRỊ', 'Quản lý tác nghiệp CNTT', 'Giám sát & điều phối ca trực SLA'),
        ('NGUỒN DỮ LIỆU (UCI)', '141.712 → 24.918 ticket', 'Sạch null · 9 biến lúc mở t = 0'),
        ('MÔ HÌNH LÕI (XAI)', 'Logistic Regression', 'C=0.3 · Chu kỳ sin/cos + Q1 · 488 chiều'),
        ('KIỂM CHỨNG 2 BƯỚC', f"80/20 AUC: {s['roc_auc']:.4f}", f"Tương lai (7.782 ca): {lr_2s['future_new_data']['roc_auc']:.4f}"),
    ]
    cw = (PAGE_W - 96 - 42) / 4
    for i, (k, v, sub) in enumerate(cover_cards):
        cx = 48 + i * (cw + 14)
        draw_card(c, cx, 58, cw, 150, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
        c.setFillColor(PRIMARY)
        c.setFont('VN-Bold', 10.5)
        c.drawString(cx + 16, 180, k)
        c.setFillColor(NAVY)
        c.setFont('VN-Bold', 15)
        c.drawString(cx + 16, 146, v)
        draw_wrapped(c, sub, cx + 16, 118, cw - 32, size=11.8, leading=17, color=MUTED)
    c.showPage()

    # --- SLIDE 2: BỐI CẢNH & SƠ ĐỒ BÀI TOÁN BÁN CẤU TRÚC (t = 0) ---
    draw_slide_chrome(c, '1. Bối cảnh & Phát biểu bài toán', 'Bản Chất Bài Toán Ra Quyết Định Bán Cấu Trúc (t = 0)')

    # Khối trên: Sơ đồ luồng Bán cấu trúc (gọn, rõ, ít chữ)
    draw_card(c, 42, 226, PAGE_W - 84, 232, fill=WHITE)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 13.5)
    c.drawString(60, 434, 'Cơ chế phân tách Bán cấu trúc tại thời điểm mở ticket (t = 0)')

    # Cột trái: Có cấu trúc vs Phi cấu trúc
    draw_card(c, 60, 336, 224, 78, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#BFD7FF'), radius=8)
    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 12)
    c.drawString(74, 392, 'Phần Có Cấu Trúc')
    draw_wrapped(c, '9 đặc trưng lúc mở t = 0\n(Danh mục, triệu chứng, kênh, giờ mở)', 74, 372, 198, size=11.2, leading=15.5, color=INK)

    draw_card(c, 60, 246, 224, 78, fill=AMBER_SOFT, stroke_color=colors.HexColor('#FDE68A'), radius=8)
    c.setFillColor(AMBER)
    c.setFont('VN-Bold', 12)
    c.drawString(74, 302, 'Phần Phi Cấu Trúc')
    draw_wrapped(c, 'Sức trực ca hiện tại, độ khẩn thực tế,\nphản hồi doanh nghiệp ngoài dữ liệu', 74, 282, 198, size=11.2, leading=15.5, color=INK)

    # Cột giữa: Mô hình ML vs Quản lý tác nghiệp
    draw_card(c, 330, 336, 256, 78, fill=WHITE, stroke_color=PRIMARY, radius=8, line_w=1.2)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12.5)
    c.drawString(344, 392, 'Mô Hình Logistic Regression')
    draw_wrapped(c, 'Tính xác suất trễ P(Y=1|X)\n& Mô phỏng tác động What-If', 344, 372, 228, size=11.4, leading=15.5, color=INK)

    draw_card(c, 330, 246, 256, 78, fill=WHITE, stroke_color=AMBER, radius=8, line_w=1.2)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 12.5)
    c.drawString(344, 302, 'Quản Lý Tác Nghiệp CNTT')
    draw_wrapped(c, 'Cân nhắc trần công suất ca trực\n& Quyết định phê duyệt cuối cùng', 344, 282, 228, size=11.4, leading=15.5, color=INK)

    # Cột phải: Hành động 3 tầng
    draw_card(c, 634, 246, 264, 168, fill=GREEN_SOFT, stroke_color=GREEN, radius=8, line_w=1.2)
    c.setFillColor(GREEN)
    c.setFont('VN-Bold', 13)
    c.drawString(650, 390, 'HÀNH ĐỘNG PHÂN TUYẾN (3 TẦNG)')
    draw_wrapped(
        c,
        '• Tầng Đỏ (P ≥ 0.55): Can thiệp thẳng & khóa chuyển tuyến trong trần.\n'
        '• Tầng Vàng (0.35–0.55): Nhắc tiến độ 4h/lần & chuẩn hóa form.\n'
        '• Tầng Xanh (P < 0.35): Giữ luồng ổn định, không rút quân chéo.',
        650, 364, 232, size=11.4, leading=16.5, color=INK,
    )

    draw_arrow(c, 284, 375, 330, 375, PRIMARY)
    draw_arrow(c, 284, 285, 330, 285, AMBER)
    draw_arrow(c, 586, 375, 634, 345, PRIMARY)
    draw_arrow(c, 586, 285, 634, 315, AMBER)

    # Hai thẻ dưới giải thích lý do & bài toán nhị phân
    draw_card(c, 42, 34, 430, 176, fill=RED_SOFT, stroke_color=colors.HexColor('#F5C2C7'))
    c.setFillColor(RED)
    c.setFont('VN-Bold', 14)
    c.drawString(60, 182, '1. Vì sao không dựa vào Priority mặc định?')
    draw_wrapped(
        c,
        '• Trễ SLA (made_sla == False) gây phạt tiền hợp đồng.\n'
        '• Nhóm 3 - Moderate mặc định chiếm 95,04% ticket lúc mở và gánh tới 93,86% tổng số ca trễ toàn hệ thống.\n'
        '• 1 - Critical vẫn có 19,5% đúng hạn; 4 - Low vẫn trễ 14,7%.',
        60, 156, 394, size=12.0, leading=18.2, color=INK,
    )

    draw_card(c, 488, 34, 430, 176, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 14)
    c.drawString(506, 182, '2. Chuẩn hóa bài toán Phân lớp nhị phân')
    draw_wrapped(
        c,
        '• Nhãn mục tiêu: sla_violation = 1 khi ticket trễ hạn (made_sla == False); ngược lại = 0 (đúng hạn).\n'
        '• Nguyên tắc Zero Leakage: Chỉ dùng đúng 9 đặc trưng có sẵn ngay lúc khách mở phiếu (t = 0).',
        506, 156, 394, size=12.0, leading=18.2, color=INK,
    )
    c.showPage()

    # --- SLIDE 3: QUY TRÌNH 5 BƯỚC LÀM SẠCH -> TẬP CHUẨN (24.918 x 10) ---
    draw_slide_chrome(c, '2. Tiền xử lý & Chống rò rỉ t=0', f"Làm Sạch Nhật Ký {s['raw_rows']:,} × 36 → Ma Trận {s['clean_rows']:,} × 10 Cột".replace(',', '.'))
    steps_s4 = [
        ('BƯỚC 1', 'Gộp theo ticket', 'Gom 141.712 dòng theo mã number về 24.918 ca độc lập.'),
        ('BƯỚC 2', 'Lấy 8/36 cột gốc', 'Bỏ 28 cột hậu kiểm, rỗng >99% & trùng (tách opened_at ở B3).'),
        ('BƯỚC 3', 'Tách đầu/đuôi t=0', 'Lấy .first() cho X (tách giờ/thứ/tháng), .last() cho made_sla.'),
        ('BƯỚC 4', 'Survivorship Check', 'Giữ đủ 15.803 đúng hạn (63,4%) & 9.115 trễ (36,6%).'),
        ('BƯỚC 5', 'OHE + Chu kỳ sin/cos', '6 cột ẩn danh dùng OHE (min_freq=5) + sin/cos + Q1 → 488 chiều.'),
    ]
    sw = (PAGE_W - 84 - 44) / 5
    for i, (st, hd, desc) in enumerate(steps_s4):
        sx = 42 + i * (sw + 11)
        draw_card(c, sx, 334, sw, 124, fill=WHITE)
        c.setFillColor(PRIMARY)
        c.setFont('VN-Bold', 10.5)
        c.drawString(sx + 12, 436, st)
        c.setFillColor(NAVY)
        c.setFont('VN-Bold', 12.6)
        c.drawString(sx + 12, 412, hd)
        draw_wrapped(c, desc, sx + 12, 388, sw - 24, size=11.0, leading=15.5, color=MUTED)

    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 13.5)
    c.drawString(42, 306, 'Mẫu dữ liệu sạch clean_incident_data.csv (9 đặc trưng hợp lệ lúc mở t = 0 + 1 nhãn mục tiêu):')
    clean_headers = ['category', 'subcategory', 'u_symptom', 'priority', 'contact', 'location', 'hr / dow / m', 'sla_viol']
    clean_widths = [98, 122, 126, 114, 78, 110, 122, 106]
    clean_rows = [
        [r['category'], r['subcategory'], r['u_symptom'], r['priority'], r['contact_type'], r['location'], f"{int(r['open_hour'])}h · d{int(r['open_dayofweek'])} · T{int(r['open_month'])}", str(int(r['sla_violation']))]
        for _, r in s['sample_df'].iterrows()
    ]
    draw_table(c, 42, 294, clean_headers, clean_rows, clean_widths, row_h=30, font_size=10.6)

    draw_card(c, 42, 32, PAGE_W - 84, 42, fill=GREEN_SOFT, stroke_color=colors.HexColor('#B7E4C7'))
    c.setFillColor(GREEN)
    c.setFont('VN-Bold', 11.8)
    c.drawString(58, 48, 'Kiểm chứng tách tập theo thời gian:  Mẫu gốc T2–T4/2016 (17.136 ca, trễ 42,8%)   →   Dữ liệu mới ≥ 01/05/2016 (7.782 ca, trễ 22,9%).')
    c.showPage()

    # --- SLIDE 4: EDA 1/4 — PHÂN PHỐI THỜI GIAN XỬ LÝ & GIỜ MỞ TICKET ---
    draw_slide_chrome(c, '3. Phân tích mô tả (EDA 1/4)', 'Phân Phối Thời Gian Xử Lý Lệch Dương Mạnh & Giờ Mở Ticket')
    draw_card(c, 42, 130, PAGE_W - 84, 330)
    fit_image(c, str(FIGURES_DIR / 'eda_distribution.png'), 50, 136, PAGE_W - 100, 318)

    ra = s['desc_res_all']
    draw_card(c, 42, 32, PAGE_W - 84, 86, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
    draw_wrapped(
        c,
        f"• Thống kê thời gian xử lý: Mean = {ra['mean']:.2f}h >> Median = {ra['median']:.2f}h | Q1 = {ra['q1']:.2f}h, Q3 = {ra['q3']:.2f}h, IQR = {ra['iqr']:.2f}h | Skew = {ra['skewness']:.2f}.\n"
        '• Lý do chọn Phân lớp nhị phân: Đuôi thang bán logarit (semi-log) lệch phải rất nặng nên dự đoán xác suất vi phạm ổn định hơn hồi quy số giờ.',
        58, 96, PAGE_W - 116, size=12.4, leading=19.0, color=INK,
    )
    c.showPage()

    # --- SLIDE 5: EDA 2/4 — NGHỊCH LÝ PHÂN LOẠI PRIORITY ---
    draw_slide_chrome(c, '3. Phân tích mô tả (EDA 2/4)', 'Nghịch Lý Priority: 3 - Moderate Chiếm 93,86% Tổng Ca Vi Phạm SLA')
    draw_card(c, 42, 130, PAGE_W - 84, 330)
    fit_image(c, str(FIGURES_DIR / 'chart1_priority_paradox.png'), 50, 136, PAGE_W - 100, 318)

    mod_share = f"{s['prio'].loc['3 - Moderate', 'share']:.2f}%".replace('.', ',')
    mod_viol = f"{int(s['prio'].loc['3 - Moderate', 'viol']):,}".replace(',', '.')
    tot_viol = f"{s['viol_total']:,}".replace(',', '.')
    draw_card(c, 42, 32, PAGE_W - 84, 86, fill=AMBER_SOFT, stroke_color=colors.HexColor('#FDE68A'))
    draw_wrapped(
        c,
        f"• Phát hiện cốt lõi: Nhóm 2 - High (97,1%) và 1 - Critical (80,5%) trễ nội bộ cao, nhưng 3 - Moderate chiếm tới {mod_share} tổng ca trễ ({mod_viol}/{tot_viol}).\n"
        '• Ý nghĩa quản trị: Nhãn Priority mặc định (99,92% chưa xác nhận ở t=0) không phản ánh hết rủi ro → cần chấm điểm xác suất ngay lúc mở.',
        58, 96, PAGE_W - 116, size=12.4, leading=19.0, color=INK,
    )
    c.showPage()

    # --- SLIDE 6: EDA 3/4 — TỶ LỆ TRỄ THEO KÊNH TIẾP NHẬN & TOP 8 CATEGORY ---
    draw_slide_chrome(c, '3. Phân tích mô tả (EDA 3/4)', 'Tỷ Lệ Vi Phạm SLA Theo Kênh Tiếp Nhận & Top 8 Category Lớn Nhất')
    draw_card(c, 42, 130, PAGE_W - 84, 330)
    fit_image(c, str(FIGURES_DIR / 'eda_delay_by_category.png'), 50, 136, PAGE_W - 100, 318)

    draw_card(c, 42, 32, PAGE_W - 84, 86, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
    draw_wrapped(
        c,
        '• Kênh tiếp nhận (contact_type): Email trễ 63,9% (n=61) và Self-service trễ 43,5% (n=161), cao hơn nền Phone (36,5%) vì form khai báo thiếu chuẩn hóa.\n'
        '• Nhóm sự cố (category): Tỷ lệ trễ phân hóa mạnh từ 19,9% (Category 42) lên 49,7% (Category 46) → chứng minh mã danh mục giàu tín hiệu dự báo.',
        58, 96, PAGE_W - 116, size=12.4, leading=19.0, color=INK,
    )
    c.showPage()

    # --- SLIDE 7: EDA 4/4 — MA TRẬN TƯƠNG QUAN PEARSON HEATMAP ---
    draw_slide_chrome(c, '3. Phân tích mô tả (EDA 4/4)', 'Ma Trận Tương Quan Pearson: Tách Rõ Biến t=0 & Biến Hậu Kiểm')
    draw_card(c, 42, 34, 522, 426)
    fit_image(c, str(FIGURES_DIR / 'eda_correlation_heatmap.png'), 48, 40, 510, 414)

    draw_card(c, 580, 250, 338, 210, fill=WHITE)
    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 14)
    c.drawString(598, 434, '1. Tín hiệu hợp lệ lúc mở (t = 0)')
    draw_wrapped(
        c,
        '• is_peak_q1 (T1–T3) đạt r = +0,36: Mùa cao điểm Quý 1 liên hệ dương mạnh nhất với trễ SLA.\n'
        '• high_risk_cat (+0,10) & unknown_symptom (+0,07): Giúp tách rủi ro ngay đầu ca.\n'
        '• Giờ/thứ tuyến tính ≈ 0 → mã hóa sin/cos.',
        598, 404, 304, size=12.0, leading=18.2, color=INK,
    )

    draw_card(c, 580, 34, 338, 200, fill=RED_SOFT, stroke_color=colors.HexColor('#F5C2C7'))
    c.setFillColor(RED)
    c.setFont('VN-Bold', 14)
    c.drawString(598, 208, '2. Đối chứng hậu kiểm (KHÔNG train)')
    draw_wrapped(
        c,
        '• log10_hours (r = +0,66) & reassignment_count (r = +0,36): Tương quan rất cao vì phản ánh tiến trình sau xử lý.\n'
        '• Chỉ dùng mô tả nguyên nhân chuyển tuyến, loại tuyệt đối khỏi mô hình → sang bước Mô hình hóa (Slide 8).',
        598, 178, 304, size=12.0, leading=18.2, color=INK,
    )
    c.showPage()

    # --- SLIDE 8: THUẬT TOÁN LÕI LOGISTIC REGRESSION & CÔNG THỨC ---
    draw_slide_chrome(c, '4. Thuật toán mô hình hóa', 'Hồi Quy Logistic (Logistic Regression): Cơ Chế & Lý Do Chọn')
    draw_card(c, 42, 122, 436, 338, fill=WHITE)
    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 13.5)
    c.drawString(62, 434, '1. Hàm Sigmoid dự báo xác suất trễ SLA')

    draw_card(c, 62, 308, 396, 112, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 16)
    c.drawString(82, 360, 'pᵢ = P(Yᵢ = 1 | Xᵢ) =')
    frac_cx = 328
    c.drawCentredString(frac_cx, 378, '1')
    c.setStrokeColor(NAVY)
    c.setLineWidth(1.5)
    c.line(238, 366, 422, 366)
    c.setFont('VN-Bold', 14)
    c.drawString(244, 342, '1  +  e')
    c.setFont('VN-Bold', 11)
    c.drawString(290, 350, '− ( β₀ + ∑ βⱼ Xᵢⱼ )')
    c.setFont('VN', 11)
    c.setFillColor(MUTED)
    c.drawCentredString(260, 319, f"Hệ số chặn β₀ = {s['intercept']:+.4f}   |   Tổng số chiều = {s['n_encoded']}")

    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 13.5)
    c.drawString(62, 280, '2. Giải thích các thành phần')
    draw_wrapped(
        c,
        '• Yᵢ nhận {0, 1}: Nhãn (1 = trễ SLA khi made_sla == False).\n'
        '• Xᵢⱼ: Đặc trưng thứ j của ticket i tại lúc mở (t = 0).\n'
        '• βⱼ: Trọng số đo tác động (e^βⱼ = Odds Ratio).\n'
        '• Log-Loss (L2, C=0.3): Hàm lồi toàn cục → nghiệm duy nhất.',
        62, 254, 396, size=12.0, leading=19.2, color=INK,
    )

    draw_card(c, 494, 122, 424, 338, fill=WHITE)
    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 13.5)
    c.drawString(514, 434, '3. Vì sao chọn Logistic Regression làm lõi DSS?')
    reasons = [
        ('Chuẩn với 488 chiều OHE ẩn danh', 'Không áp đặt thứ tự số giả lên mã Category/Symptom; phạt L2 (C=0.3) chống nhiễu tốt.'),
        ('Xếp hạng mượt & hiệu chuẩn sát', 'Cho phổ xác suất [0, 1] liên tục, không bị vọt xác suất ảo khi nền trễ giảm theo mùa.'),
        ('Giải trình rõ tới từng biến gốc', 'Đọc thẳng đóng góp z = β₀ + ∑βⱼXⱼ để Quản lý nhìn đúng mã cần khóa chuyển tuyến.'),
        ('Độc lập biến & Chu kỳ sin/cos', 'Loại bỏ impact/urgency (đa cộng tuyến priority); nối mượt 23h–0h & tách mùa Q1.'),
    ]
    ry = 402
    for rh, rb in reasons:
        c.setFillColor(NAVY)
        c.setFont('VN-Bold', 12.2)
        c.drawString(514, ry, f'• {rh}')
        ry = draw_wrapped(c, rb, 526, ry - 18, 372, size=11.4, leading=16.0, color=MUTED) - 9

    draw_card(c, 42, 32, PAGE_W - 84, 76, fill=GREEN_SOFT, stroke_color=colors.HexColor('#B7E4C7'))
    draw_wrapped(
        c,
        f"Đối chiếu tập 80/20 (19.934 / 4.984): LR đạt ROC-AUC = {lr_m['roc_auc']:.4f}, dẫn đầu F1@0.50 ({lr_m['f1_50']:.4f}) & Recall@0.35 ({lr_m['rec_35']*100:.2f}%), vượt Decision Tree ({dt_m['roc_auc']:.4f}) và ổn định hơn Random Forest ({rf_m['roc_auc']:.4f}) khi kiểm chứng tương lai.",
        58, 86, PAGE_W - 116, size=12.0, leading=18.5, color=INK,
    )
    c.showPage()

    # --- SLIDE 9: KIỂM CHỨNG 2 GIAI ĐOẠN (80/20 -> DỮ LIỆU MỚI >= 01/05/2016) ---
    draw_slide_chrome(c, '5. Kiểm chứng thực tế 2 giai đoạn', f"Mẫu Gốc (< 01/05: {s1_info['total_n']:,}) → Dữ Liệu Mới (≥ 01/05: {s2_info['total_n']:,})".replace(',', '.'))
    draw_card(c, 42, 206, PAGE_W - 84, 254)
    fit_image(c, str(FIGURES_DIR / 'roc_comparison.png'), 50, 210, PAGE_W - 100, 246)

    tbl_headers = ['Thuật toán', '5-Fold CV', 'Test 20% AUC / PR', 'Mới AUC / PR', 'Pred TB vs Thực tế', 'Mới @0.25 (Rec / F1 / Cờ%)']
    tbl_widths = [180, 114, 134, 128, 130, 190]
    tbl_rows = []
    for m_obj in [lr_2s, rf_2s, dt_2s]:
        i20, fut = m_obj['internal_test_20pct'], m_obj['future_new_data']
        t25 = fut.get('threshold_0_25', {})
        tbl_rows.append([
            m_obj['label'],
            f"{m_obj['cv_5fold_roc_auc_mean']:.4f} ± {m_obj['cv_5fold_roc_auc_std']:.4f}",
            f"{i20['roc_auc']:.4f} / {i20['pr_auc']:.4f}",
            f"{fut['roc_auc']:.4f} / {fut['pr_auc']:.4f}",
            f"{fut['mean_predicted_prob']*100:.1f}% vs {fut['delayed_ratio']*100:.1f}%",
            f"{t25.get('recall',0)*100:.1f}% / {t25.get('f1',0):.4f} / {t25.get('flagged_pct',0)}%",
        ])
    draw_table(c, 42, 196, tbl_headers, tbl_rows, tbl_widths, row_h=29, font_size=10.3, highlight_row=0)

    draw_card(c, 42, 32, PAGE_W - 84, 38, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 11.2)
    c.drawString(56, 47, 'Label Shift (42,8% → 22,9%): LR hiệu chuẩn sát (24,3%) nên chỉnh ngưỡng Dashboard về 0.25 đạt F1 cao nhất (0.5078, cờ 36,6% ca); RF lệch 30,7% bị báo 78,7% ca.')
    c.showPage()

    # --- SLIDE 10: ĐÁNH ĐỔI PRECISION-RECALL & CHỌN NGƯỠNG 0.35 ---
    draw_slide_chrome(c, '6. Đánh giá nghiệp vụ & Chọn ngưỡng', 'Ưu Tiên Recall Tại Ngưỡng 0.35 Để Giảm Thiệt Hại Bỏ Sót (FN)')
    draw_card(c, 42, 168, PAGE_W - 84, 292)
    fit_image(c, str(FIGURES_DIR / 'chart2_roc_and_threshold.png'), 50, 174, PAGE_W - 100, 280)

    m50, m35 = s['m50'], s['m35']
    draw_card(c, 42, 32, 428, 124, fill=RED_SOFT, stroke_color=colors.HexColor('#F5C2C7'))
    c.setFillColor(RED)
    c.setFont('VN-Bold', 13.5)
    c.drawString(58, 132, 'Bỏ sót ca trễ (False Negative) — Chi phí LỚN')
    draw_wrapped(
        c,
        f"• Hậu quả: Không cảnh báo kịp → vỡ SLA & bị phạt tiền hợp đồng.\n"
        f"• Ngưỡng 0.50 bỏ sót {m50['cm'][1,0]} ca (Recall chỉ đạt {m50['rec']*100:.2f}%, F1 = {m50['f1']:.4f}).",
        58, 106, 396, size=12.0, leading=18.2, color=INK,
    )

    draw_card(c, 490, 32, 428, 124, fill=GREEN_SOFT, stroke_color=colors.HexColor('#B7E4C7'))
    c.setFillColor(GREEN)
    c.setFont('VN-Bold', 13.5)
    c.drawString(506, 132, 'Hạ ngưỡng 0.35 (DSS) — Kéo Recall & F1 tối ưu')
    draw_wrapped(
        c,
        f"• Ngưỡng 0.35: Recall đạt {m35['rec']*100:.2f}% (+{m35['cm'][1,1]-m50['cm'][1,1]} ca bắt đúng), F1 = {m35['f1']:.4f}.\n"
        '• Đánh đổi: Cảnh báo nhầm (FP) chỉ tốn công rà soát/nhắc tiến độ 4h/lần.',
        506, 106, 396, size=12.0, leading=18.2, color=INK,
    )
    c.showPage()

    # --- SLIDE 11: XAI 1/2 — HỆ SỐ BETA & ODDS RATIO ---
    draw_slide_chrome(c, '7. Giải thích mô hình (XAI 1/2)', 'Hệ Số Beta & Odds Ratio: Nhóm Yếu Tố Tăng / Giảm Rủi Ro Trễ SLA')
    draw_card(c, 42, 130, PAGE_W - 84, 330)
    fit_image(c, str(FIGURES_DIR / 'chart3_beta_coefficients.png'), 50, 136, PAGE_W - 100, 318)

    top_pos_str = ', '.join(f"{r['Dac_trung'].split('_')[-1]} (OR={r['Odds_Ratio']:.2f})" for _, r in s['coef_df'].head(4).iterrows())
    top_neg_str = ', '.join(f"{r['Dac_trung'].split('_')[-1]} (OR={r['Odds_Ratio']:.2f})" for _, r in s['coef_df'].tail(4).sort_values('Beta').iterrows())
    draw_card(c, 42, 32, PAGE_W - 84, 86, fill=PRIMARY_SOFT, stroke_color=colors.HexColor('#CBE0FF'))
    draw_wrapped(
        c,
        f"• Tăng rủi ro mạnh nhất (β > 0): {top_pos_str} — OHE giữ chính xác mã làm tăng Odds gấp 3,6–14,8 lần.\n"
        f"• Giảm rủi ro mạnh nhất (β < 0): {top_neg_str} — cơ sở cho kịch bản chuẩn hóa form triệu chứng ngay lúc mở.",
        58, 96, PAGE_W - 116, size=12.2, leading=19.0, color=INK,
    )
    c.showPage()

    # --- SLIDE 12: XAI 2/2 — ĐỐI CHIẾU CHÉO RANDOM FOREST MDI ---
    draw_slide_chrome(c, '7. Giải thích mô hình (XAI 2/2)', 'Đối Chiếu Chéo Độ Quan Trọng Đặc Trưng Theo Random Forest MDI')
    draw_card(c, 42, 130, PAGE_W - 84, 330)
    fit_image(c, str(FIGURES_DIR / 'feature_importance.png'), 50, 136, PAGE_W - 100, 318)

    draw_card(c, 42, 32, PAGE_W - 84, 86, fill=GREEN_SOFT, stroke_color=colors.HexColor('#B7E4C7'))
    draw_wrapped(
        c,
        '• Đồng thuận cao giữa 2 mô hình: Mùa cao điểm Q1 dẫn đầu (MDI 25,16%), tiếp theo là Symptom 534 (4,35%), Subcategory 43 (4,31%), chu kỳ sin/cos & 2 - High.\n'
        '• Kết luận XAI: Hai họ thuật toán (tuyến tính vs rừng cây) hội tụ cùng nhóm biến → khẳng định độ tin cậy của đặc trưng t = 0.',
        58, 96, PAGE_W - 116, size=12.2, leading=19.0, color=INK,
    )
    c.showPage()

    # --- SLIDE 13: MA TRẬN HÀNH ĐỘNG DSS — PHÂN TẦNG ĐỎ / VÀNG / XANH ---
    draw_slide_chrome(c, '8. Ma trận hành động DSS', 'Phân Tầng Cảnh Báo Sớm Trên Tập Kiểm Thử (4.984 Ticket)')
    draw_card(c, 42, 168, PAGE_W - 84, 292)
    fit_image(c, str(FIGURES_DIR / 'chart4_operational_tiers.png'), 50, 174, PAGE_W - 100, 280)

    t_red = s['tiers']['DO - Can thiep ngay']
    t_yel = s['tiers']['VANG - Theo doi sat']
    t_blu = s['tiers']['XANH - Binh thuong']
    tier_cards = [
        (f"ĐỎ (P ≥ 0.55) · {t_red['count']} ca", f"Trễ thực tế {t_red['rate']:.1f}% ({t_red['viol']}/{t_red['count']}). Can thiệp trực tiếp trong trần công suất & khóa chuyển tuyến.", RED_SOFT, RED),
        (f"VÀNG (0.35–0.55) · {t_yel['count']} ca", f"Trễ thực tế {t_yel['rate']:.1f}% ({t_yel['viol']}/{t_yel['count']}). Giám sát guardrail 4h/lần và chuẩn hóa form.", AMBER_SOFT, AMBER),
        (f"XANH (P < 0.35) · {t_blu['count']} ca", f"Trễ thực tế {t_blu['rate']:.1f}% ({t_blu['viol']}/{t_blu['count']}). Luồng chuẩn tự chạy (không cần duyệt tay), cấm rút quân chéo.", PRIMARY_SOFT, PRIMARY),
    ]
    tw = (PAGE_W - 84 - 32) / 3
    for i, (th, tb, tbg, tcol) in enumerate(tier_cards):
        tx = 42 + i * (tw + 16)
        draw_card(c, tx, 32, tw, 124, fill=tbg)
        c.setFillColor(tcol)
        c.setFont('VN-Bold', 13.5)
        c.drawString(tx + 16, 130, th)
        draw_wrapped(c, tb, tx + 16, 106, tw - 32, size=11.8, leading=17.5, color=INK)
    c.showPage()

    # --- SLIDE 14: PHÂN TÍCH KỊCH BẢN WHAT-IF T=0 ---
    draw_slide_chrome(c, '9. Kịch bản xử lý Bán cấu trúc', 'So Sánh 4 Kịch Bản Can Thiệp Dưới Ràng Buộc Trần Công Suất (t = 0)')
    draw_card(c, 42, 398, PAGE_W - 84, 62, fill=AMBER_SOFT, stroke_color=colors.HexColor('#FDE68A'))
    draw_wrapped(
        c,
        'Minh bạch giả định: Dữ liệu UCI không có cột chi phí/ca trực nên Trần 450 ca · Ngân sách 120tr · Hiệu quả 45% là tham số minh họa để Quản lý tự nhập trên Dashboard. Riêng tác động sửa X→X\' ở Kịch bản C (-13,0 ca) được đo trực tiếp từ mô hình ML.',
        58, 440, PAGE_W - 116, size=11.8, leading=17.2, color=INK,
    )

    sc_list = s['scenarios']['scenarios']
    sc_w = (PAGE_W - 84 - 18) / 2
    for idx, sc in enumerate(sc_list):
        col_i, row_i = idx % 2, idx // 2
        sx = 42 + col_i * (sc_w + 18)
        sy = 214 - row_i * 182
        is_red = sc['badge'] == 'red'
        bg = RED_SOFT if is_red else WHITE
        col = RED if is_red else (PRIMARY if sc['badge'] == 'blue' else GREEN)
        draw_card(c, sx, sy, sc_w, 170, fill=bg)
        c.setFillColor(col)
        c.roundRect(sx, sy + 134, sc_w, 36, 8, stroke=0, fill=1)
        c.setFillColor(WHITE)
        c.setFont('VN-Bold', 12.5)
        c.drawString(sx + 16, sy + 147, sc['short_name'])
        draw_wrapped(
            c,
            f"• Đặc trưng gắn: {sc['feature_link']}\n"
            f"• Quy mô: {sc['targeted_count']} ca | Vượt trần: {sc['overflow_count']} ca | Rủi ro lan: +{sc['flank_risk_count']} ca\n"
            f"• Chi phí mẫu: {sc['cost_million']} tr | Giảm trễ ròng: -{sc['prevented_violations']} ca (Tỷ lệ mới: {sc['new_violation_rate_pct']}%)\n"
            f"→ {sc['verdict']}",
            sx + 16, sy + 114, sc_w - 32, size=11.4, leading=16.5, color=INK,
        )
    c.showPage()

    # --- SLIDE 15: LIVE DEMO DASHBOARD CARBON v11 ---
    draw_slide_chrome(c, '10. Giao diện vận hành trực quan (Live Demo)', 'Dashboard Tương Tác Carbon v11 Phục Vụ Ra Quyết Định')
    preview_img = FIGURES_DIR / 'dashboard_preview.png'
    draw_card(c, 42, 88, 566, 372, fill=WHITE)
    if preview_img.exists():
        fit_image(c, str(preview_img), 48, 94, 554, 360)

    demo_steps = [
        ('Thao tác 1 · Ngưỡng Đỏ/Vàng (Tab 1)', 'Kéo thanh trượt 0.35 / 0.55 (hoặc 0.25 khi nền trễ thấp) xem tức thời Recall & 3 tầng.'),
        ('Thao tác 2 · Kịch bản What-If (Tab 2)', 'Nhập Trần công suất/Ngân sách minh họa để thấy Kịch bản A tràn +115 ca và chốt D hoặc C.'),
        ('Thao tác 3 · Mô phỏng & Dữ liệu (Tab 3–5)', 'Nạp 1 ticket t=0 xem công thức z, thử chuẩn hóa Symptom 491, và mở bảng gốc 36 cột.'),
    ]
    for i, (dh, db) in enumerate(demo_steps):
        dy = 344 - i * 128
        draw_card(c, 624, dy, 294, 116, fill=(PRIMARY_SOFT if i == 0 else (AMBER_SOFT if i == 1 else GREEN_SOFT)))
        c.setFillColor(NAVY)
        c.setFont('VN-Bold', 12.4)
        c.drawString(640, dy + 88, dh)
        draw_wrapped(c, db, 640, dy + 64, 262, size=11.6, leading=16.8, color=INK)

    draw_card(c, 42, 32, PAGE_W - 84, 42, fill=NAVY, stroke_color=NAVY)
    c.setFillColor(WHITE)
    c.setFont('VN-Bold', 12.2)
    c.drawCentredString(PAGE_W / 2, 48, 'Khởi chạy Demo trực tiếp:   python src/dashboard_app.py   →   http://127.0.0.1:5000')
    c.showPage()

    # --- SLIDE 16: KẾT LUẬN, KIẾN TRÚC VẬN HÀNH KHÉP KÍN & KHUYẾN NGHỊ ---
    draw_slide_chrome(c, '11. Kết luận & Khuyến nghị', 'Tổng Kết Thực Nghiệm & Vòng Lặp Vận Hành Khép Kín')

    # Sơ đồ 5 bước triển khai + vòng phản hồi ở nửa trên
    draw_card(c, 42, 274, PAGE_W - 84, 184, fill=WHITE)
    c.setFillColor(NAVY)
    c.setFont('VN-Bold', 13.5)
    c.drawString(60, 434, 'Kiến trúc triển khai thực tế & Giám sát rủi ro AI (Human-in-the-loop)')

    arch_boxes = [
        ('1. Mở ticket (t=0)', '9 biến đầu vào sạch\n0 thông tin tương lai', PRIMARY_SOFT, PRIMARY),
        ('2. Tiền xử lý', 'OHE (min_freq=5)\nsin/cos + Q1 = 488d', NEUTRAL_SOFT, NAVY),
        ('3. Mô hình LR', 'Chấm P(Y=1|X)\nBeta/OR & What-If', PRIMARY_SOFT, PRIMARY),
        ('4. Dashboard DSS', 'Ngưỡng 0.35 / 0.25\n3 tầng + Trần tải', NEUTRAL_SOFT, NAVY),
        ('5. Quản lý chốt', 'Duyệt ca Đỏ/Vàng &\nchốt kịch bản tải', GREEN_SOFT, GREEN),
    ]
    bw, gap, x0 = 148, 26, 58
    for i, (bh, bb, bfill, bcol) in enumerate(arch_boxes):
        bx = x0 + i * (bw + gap)
        draw_card(c, bx, 336, bw, 84, fill=bfill, stroke_color=bcol, radius=8, line_w=1.1)
        c.setFillColor(bcol)
        c.setFont('VN-Bold', 11.6)
        c.drawCentredString(bx + bw / 2, 398, bh)
        c.setFillColor(INK)
        c.setFont('VN', 10.6)
        for j, ltxt in enumerate(bb.split('\n')):
            c.drawCentredString(bx + bw / 2, 376 - j * 16, ltxt)
        if i < len(arch_boxes) - 1:
            draw_arrow(c, bx + bw, 378, bx + bw + gap, 378, NAVY, lw=1.6)

    # Thanh phản hồi dưới sơ đồ
    draw_card(c, 140, 290, 680, 28, fill=AMBER_SOFT, stroke_color=colors.HexColor('#FDE68A'), radius=6)
    c.setFillColor(AMBER)
    c.setFont('VN-Bold', 10.8)
    c.drawCentredString(480, 300, 'Vòng phản hồi thực tế: Kiểm tra định kỳ (lần thứ 10 vẫn soi tầng Vàng)  ·  Theo dõi Label Shift để chỉnh ngưỡng & train lại')
    c.saveState()
    c.setStrokeColor(AMBER)
    c.setLineWidth(1.4)
    c.setDash(4, 3)
    c.line(834, 336, 834, 304)
    c.line(834, 304, 820, 304)
    c.line(140, 304, 132, 304)
    c.restoreState()
    draw_arrow(c, 132, 304, 132, 336, AMBER, lw=1.4)

    # Hai thẻ dưới gọn gàng chữ to
    draw_card(c, 42, 32, 430, 226, fill=WHITE)
    c.setFillColor(PRIMARY)
    c.setFont('VN-Bold', 14)
    c.drawString(60, 232, '1. Kết quả cốt lõi đạt được')
    draw_wrapped(
        c,
        '• Giải quyết nghịch lý Priority: Gom 1.342/1.823 ca trễ (73,61%) vào 44,6% ticket Đỏ + Vàng ngay tại t = 0.\n\n'
        '• Kiểm chứng 2 giai đoạn vững: 80/20 đạt AUC 0.8075; dữ liệu mới >= 01/05 đạt AUC 0.7578, dự đoán TB 24,3% sát 22,9% (ngưỡng 0.25).\n\n'
        '• Mô phỏng What-If trong trần công suất, minh bạch Beta/OR & tránh hở sườn.',
        60, 204, 394, size=12.0, leading=17.8, color=INK,
    )

    draw_card(c, 488, 32, 430, 226, fill=WHITE)
    c.setFillColor(GREEN)
    c.setFont('VN-Bold', 14)
    c.drawString(506, 232, '2. Khuyến nghị & Giới hạn dữ liệu')
    draw_wrapped(
        c,
        '• Khóa chuyển tuyến ngay ở t=0 với Category 41 / Subcategory 43 và chuẩn hóa form trên Self-service / Email.\n\n'
        '• Giữ ổn định luồng Xanh, tuyệt đối không rút quân chéo vượt trần.\n\n'
        '• Giới hạn & Hướng mở rộng: Tập UCI đã ẩn danh & thiếu lịch trực thực tế → ghép thêm bảng ca trực các Group xử lý khi triển khai.',
        506, 204, 394, size=12.0, leading=17.8, color=INK,
    )
    c.showPage()

    c.save()
    print(f'Đã xuất bộ slide 16 trang tuần tự hoàn chỉnh: {out_path}')


if __name__ == '__main__':
    build_pdf()
