"""
DASHBOARD HỖ TRỢ RA QUYẾT ĐỊNH QUẢN LÝ & CẢNH BÁO SỚM VI PHẠM SLA (CSE3040)
---------------------------------------------------------------------------
Chạy lệnh: python src/dashboard_app.py (hoặc python -m src.dashboard_app)
Mở trình duyệt: http://127.0.0.1:5000

Ghi chú bảo trì:
- Đổi ngưỡng cảnh báo mặc định: sửa DEFAULT_RED_THR, DEFAULT_YELLOW_THR bên dưới.
- Đổi tham số kịch bản mặc định: sửa DEFAULT_CAPACITY_LIMIT, DEFAULT_BUDGET_MILLION, DEFAULT_EFFECT_PCT.
- Đổi cổng chạy web: sửa HOST, PORT bên dưới.
- Đổi danh sách hành động của quản lý: sửa MANAGER_ACTIONS bên dưới.
"""

import io
import json
import os
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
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
        CAT_COLS,
        NUM_COLS,
        add_time_features,
        assign_tier,
        build_histogram_data,
        compare_candidate_models,
        compute_descriptive_stats,
        evaluate_time_split,
        evaluate_two_step_chronological,
        evaluate_what_if_scenarios,
        format_feature_label,
        load_and_train_model,
    )
    from src.paths import (
        CLEAN_DATA_PATH,
        EDA_SUMMARY_CSV_PATH,
        EVAL_METRICS_JSON_PATH,
        FIGURES_DIR,
        RAW_DATA_PATH,
        STATIC_DIR,
        TEMPLATES_DIR,
    )
except ImportError:
    from du_bao_sla_logistic_regression import (
        CAT_COLS,
        NUM_COLS,
        add_time_features,
        assign_tier,
        build_histogram_data,
        compare_candidate_models,
        compute_descriptive_stats,
        evaluate_time_split,
        evaluate_two_step_chronological,
        evaluate_what_if_scenarios,
        format_feature_label,
        load_and_train_model,
    )
    from paths import (
        CLEAN_DATA_PATH,
        EDA_SUMMARY_CSV_PATH,
        EVAL_METRICS_JSON_PATH,
        FIGURES_DIR,
        RAW_DATA_PATH,
        STATIC_DIR,
        TEMPLATES_DIR,
    )

# ==============================================================================
# 1. CẤU HÌNH CHUNG
# ==============================================================================
DATA_PATH = str(CLEAN_DATA_PATH)
RAW_EVENT_PATH = str(RAW_DATA_PATH)
HOST = '127.0.0.1'
PORT = int(os.environ.get('PORT', 5000))

DEFAULT_RED_THR = 0.55         # Ngưỡng Cảnh báo Đỏ (>= 0.55)
DEFAULT_YELLOW_THR = 0.35      # Ngưỡng Cảnh báo Vàng (>= 0.35 và < Ngưỡng Đỏ)
DEFAULT_PAGE_SIZE = 15

DEFAULT_CAPACITY_LIMIT = 450   # Trần số ca đội ngũ có thể can thiệp trực tiếp mỗi lô
DEFAULT_BUDGET_MILLION = 120.0 # Ngân sách vận hành can thiệp khả dụng (triệu VNĐ)
DEFAULT_EFFECT_PCT = 45.0      # Giả định mức giảm rủi ro trễ khi can thiệp đúng quy trình (%)

MANAGER_ACTIONS = [
    'Chưa xử lý',
    'Khóa chuyển tuyến & chuẩn hóa phân loại',
    'Đưa vào nhóm giám sát trong trần công suất',
    'Ưu tiên theo quy tắc SLA (tránh rút quân)',
    'Giám sát tiến độ 4h/lần',
    'Giữ luồng tiêu chuẩn',
]

# ==============================================================================
# 2. KHỞI TẠO ỨNG DỤNG & TẢI MÔ HÌNH MỘT LẦN KHI MỞ SERVER
# ==============================================================================
app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

BUNDLE = load_and_train_model(DATA_PATH)
DF_RAW = BUNDLE['df_raw']
DF_MODEL = BUNDLE['df']
MODEL = BUNDLE['model']
X_TEST = BUNDLE['X_test']
Y_TEST = BUNDLE['y_test']
Y_PROB = BUNDLE['y_prob']
FEATURE_NAMES = BUNDLE['feature_names']
COEF_DF = BUNDLE['coef_df']
ROC_AUC_VALUE = float(roc_auc_score(Y_TEST, Y_PROB))

# Bảng dữ liệu tập test kèm thông tin vận hành thực tế để hiển thị trên Dashboard
TEST_TABLE_BASE = DF_RAW.loc[
    X_TEST.index,
    [
        'number', 'category', 'subcategory', 'u_symptom', 'priority',
        'contact_type', 'location', 'open_hour', 'open_dayofweek', 'open_month',
        'assignment_group', 'assigned_to', 'reassignment_count',
        'resolution_time_hours', 'sla_violation',
    ],
].copy()
TEST_TABLE_BASE['xac_suat_vi_pham_SLA'] = np.round(Y_PROB, 4)

# Lưu nhật ký quyết định của quản lý trong phiên demo
INTERVENTION_LOG: dict[str, dict] = {}
SCENARIO_DECISION: dict = {
    'scenario_id': 'balanced_budget',
    'scenario_name': 'Kịch bản D: Cân bằng 3-Moderate trong Trần công suất',
    'note': 'Lọc thuần t=0 trong trần công suất; giữ ổn định luồng Xanh (Group 70...) không gây quá tải chéo.',
}

# Tính sẵn thống kê mô tả, cặp Category->Subcategory hợp lệ & đối chiếu mô hình lúc khởi chạy
MODEL_COMPARISON = compare_candidate_models(DF_RAW)
TWO_STEP_METRICS = None
if os.path.exists(EVAL_METRICS_JSON_PATH):
    with open(EVAL_METRICS_JSON_PATH, encoding='utf-8') as _ef:
        _loaded_ts = json.load(_ef)
    if 'threshold_0_25' in _loaded_ts.get('models', {}).get('logistic_regression', {}).get('future_new_data', {}):
        TWO_STEP_METRICS = _loaded_ts
if TWO_STEP_METRICS is None:
    TWO_STEP_METRICS = evaluate_two_step_chronological(DF_RAW, write_outputs=True)
TIME_SPLIT_METRICS = evaluate_time_split(DF_RAW, two_step=TWO_STEP_METRICS)
EDA_STAGE_SUMMARY = (
    pd.read_csv(EDA_SUMMARY_CSV_PATH).to_dict(orient='records')
    if os.path.exists(EDA_SUMMARY_CSV_PATH) else []
)
TOP_KNOWN_SYMPTOM = str(DF_RAW.loc[DF_RAW['u_symptom'] != 'Unknown_Symptom', 'u_symptom'].mode()[0])
CATEGORY_SUBCAT_MAP = {
    cat: sorted(grp['subcategory'].unique().tolist())
    for cat, grp in DF_RAW.groupby('category')
}
RAW_EVENT_ROWS = 141712
RAW_EVENT_COLS = 36
if os.path.exists(RAW_EVENT_PATH):
    with open(RAW_EVENT_PATH, encoding='utf-8', errors='ignore') as _f:
        RAW_EVENT_ROWS = max(0, sum(1 for _ in _f) - 1)


def build_box_metrics(series: pd.Series) -> dict:
    """Bổ sung ranh giới râu Tukey (1.5*IQR cắt trong [min, max]) cho Box Plot."""
    st = compute_descriptive_stats(series)
    st['whisker_low'] = round(max(st['min'], st['outlier_low']), 4)
    st['whisker_high'] = round(min(st['max'], st['outlier_high']), 4)
    return st


def build_descriptive_cache() -> dict:
    """Tổng hợp sẵn thống kê mô tả, chuyển tuyến và ma trận tương quan."""
    y_arr = Y_TEST.to_numpy()
    p0 = Y_PROB[y_arr == 0]
    p1 = Y_PROB[y_arr == 1]

    t_all = DF_RAW['resolution_time_hours'].clip(lower=0)
    t_on = DF_RAW.loc[DF_RAW['sla_violation'] == 0, 'resolution_time_hours'].clip(lower=0)
    t_vi = DF_RAW.loc[DF_RAW['sla_violation'] == 1, 'resolution_time_hours'].clip(lower=0)

    re_bucket = DF_RAW['reassignment_count'].clip(upper=5)
    re_df = (
        DF_RAW.groupby(re_bucket)
        .agg(
            count=('sla_violation', 'count'),
            violations=('sla_violation', 'sum'),
            rate_pct=('sla_violation', lambda s: round(float(s.mean() * 100), 1)),
            median_hours=('resolution_time_hours', lambda s: round(float(s.median()), 1)),
        )
        .reset_index()
    )
    re_rows = [
        {
            'label': '5+ lần' if int(r['reassignment_count']) == 5 else f"{int(r['reassignment_count'])} lần",
            'count': int(r['count']),
            'violations': int(r['violations']),
            'rate_pct': float(r['rate_pct']),
            'median_hours': float(r['median_hours']),
        }
        for _, r in re_df.iterrows()
    ]

    corr_cols = [
        ('reassignment_count', 'Số lần chuyển tuyến'),
        ('resolution_time_hours', 'Thời gian xử lý (h)'),
        ('xac_suat_vi_pham_SLA', 'Xác suất dự đoán P'),
        ('open_hour', 'Giờ mở ticket'),
        ('open_dayofweek', 'Thứ trong tuần'),
        ('open_month', 'Tháng mở ticket'),
        ('sla_violation', 'Vi phạm SLA (0/1)'),
    ]
    corr_keys = [k for k, _ in corr_cols]
    corr_mat = TEST_TABLE_BASE[corr_keys].corr().round(3)
    correlations = [
        {
            'key': k,
            'label': lbl,
            'with_sla': float(corr_mat.loc[k, 'sla_violation']),
            'with_prob': float(corr_mat.loc[k, 'xac_suat_vi_pham_SLA']),
            'with_hours': float(corr_mat.loc[k, 'resolution_time_hours']),
        }
        for k, lbl in corr_cols[:-1]
    ]

    return {
        'prob_0': p0,
        'prob_1': p1,
        'stats_prob': {
            'all': build_box_metrics(pd.Series(Y_PROB)),
            'ontime': build_box_metrics(pd.Series(p0)),
            'violate': build_box_metrics(pd.Series(p1)),
        },
        'stats_resolution_raw': {
            'all': build_box_metrics(t_all),
            'ontime': build_box_metrics(t_on),
            'violate': build_box_metrics(t_vi),
        },
        'stats_resolution_log': {
            'all': build_box_metrics(np.log10(t_all + 1.0)),
            'ontime': build_box_metrics(np.log10(t_on + 1.0)),
            'violate': build_box_metrics(np.log10(t_vi + 1.0)),
        },
        'reassignment_impact': re_rows,
        'correlations': correlations,
    }


DESCRIPTIVE_CACHE = build_descriptive_cache()


# ==============================================================================
# 3. CÁC HÀM HỖ TRỢ NGHIỆP VỤ (NHỎ, DỄ ĐỌC)
# ==============================================================================
def parse_thresholds(source) -> tuple[float, float]:
    """Đọc và kiểm tra hợp lệ 2 ngưỡng Đỏ / Vàng từ tham số request."""
    try:
        red_thr = float(source.get('red_thr', DEFAULT_RED_THR))
    except (TypeError, ValueError):
        red_thr = DEFAULT_RED_THR

    try:
        yellow_thr = float(source.get('yellow_thr', DEFAULT_YELLOW_THR))
    except (TypeError, ValueError):
        yellow_thr = DEFAULT_YELLOW_THR

    yellow_thr = max(0.05, min(0.85, yellow_thr))
    red_thr = max(yellow_thr + 0.05, min(0.95, red_thr))
    return round(red_thr, 2), round(yellow_thr, 2)


def build_tiered_table(red_thr: float, yellow_thr: float) -> pd.DataFrame:
    """Gắn nhãn Đỏ / Vàng / Xanh theo cặp ngưỡng đang chọn."""
    df = TEST_TABLE_BASE.copy()
    df['muc_canh_bao'] = assign_tier(df['xac_suat_vi_pham_SLA'], red_thr, yellow_thr)
    return df


def filter_tickets(args) -> tuple[pd.DataFrame, float, float]:
    """Lọc danh sách ticket theo bộ lọc từ giao diện."""
    red_thr, yellow_thr = parse_thresholds(args)
    df = build_tiered_table(red_thr, yellow_thr)

    tier = (args.get('tier') or 'ALL').strip()
    if tier in ('DO', 'DO - Can thiep ngay'):
        df = df[df['muc_canh_bao'] == 'DO - Can thiep ngay']
    elif tier in ('VANG', 'VANG - Theo doi sat'):
        df = df[df['muc_canh_bao'] == 'VANG - Theo doi sat']
    elif tier in ('XANH', 'XANH - Binh thuong'):
        df = df[df['muc_canh_bao'] == 'XANH - Binh thuong']

    for col in ('priority', 'contact_type', 'category'):
        val = (args.get(col) or '').strip()
        if val and val != 'ALL':
            df = df[df[col] == val]

    prob_band = (args.get('prob_band') or 'ALL').strip()
    if prob_band == 'moderate_focus':
        df = df[(df['xac_suat_vi_pham_SLA'] >= 0.55) & (df['xac_suat_vi_pham_SLA'] < 0.90)]
    elif prob_band == 'extreme':
        df = df[df['xac_suat_vi_pham_SLA'] >= 0.90]
    elif prob_band == 'yellow_band':
        df = df[(df['xac_suat_vi_pham_SLA'] >= yellow_thr) & (df['xac_suat_vi_pham_SLA'] < red_thr)]

    search = (args.get('search') or '').strip().lower()
    if search:
        mask = (
            df['number'].str.lower().str.contains(search, na=False)
            | df['subcategory'].str.lower().str.contains(search, na=False)
            | df['u_symptom'].str.lower().str.contains(search, na=False)
        )
        df = df[mask]

    sort_by = args.get('sort_by') or 'moderate_prob_desc'
    if sort_by == 'prob_asc':
        df = df.sort_values('xac_suat_vi_pham_SLA', ascending=True)
    elif sort_by == 'reassignment_desc':
        df = df.sort_values(['reassignment_count', 'xac_suat_vi_pham_SLA'], ascending=[False, False])
    elif sort_by == 'moderate_prob_desc':
        df = df.assign(_is_mod=(df['priority'] == '3 - Moderate').astype(int)).sort_values(
            ['_is_mod', 'xac_suat_vi_pham_SLA'], ascending=[False, False]
        ).drop(columns=['_is_mod'])
    else:
        df = df.sort_values('xac_suat_vi_pham_SLA', ascending=False)

    return df, red_thr, yellow_thr


def compute_metrics_at(y_true: pd.Series, probs: np.ndarray, thr: float) -> dict:
    """Tính chỉ số phân loại và ma trận nhầm lẫn tại một ngưỡng."""
    pred = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        'threshold': round(thr, 2),
        'accuracy': round(float(accuracy_score(y_true, pred)), 4),
        'precision': round(float(precision_score(y_true, pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, pred, zero_division=0)), 4),
        'f1': round(float(f1_score(y_true, pred, zero_division=0)), 4),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
    }


def explain_single_ticket(row_df: pd.DataFrame) -> list[dict]:
    """Tính đóng góp Beta * giá trị cho từng đặc trưng của một ticket cụ thể."""
    transformed = MODEL.named_steps['prep'].transform(row_df)
    vec = transformed.toarray()[0] if hasattr(transformed, 'toarray') else np.asarray(transformed)[0]
    coefs = MODEL.named_steps['clf'].coef_[0]

    contributions = []
    for name, val, beta in zip(FEATURE_NAMES, vec, coefs):
        impact = float(val * beta)
        if abs(impact) > 1e-4:
            contributions.append({
                'feature': format_feature_label(name),
                'raw_name': name,
                'impact': round(impact, 4),
                'beta': round(float(beta), 4),
                'odds_ratio': round(float(np.exp(beta)), 2),
            })
    contributions.sort(key=lambda item: abs(item['impact']), reverse=True)
    return contributions[:8]


def recommend_action(tier: str) -> str:
    """Đề xuất hành động tương ứng với mức cảnh báo."""
    if tier == 'DO - Can thiep ngay':
        return 'Can thiệp trực tiếp, khóa chuyển tuyến lòng vòng và giao nhóm chuyên trách.'
    if tier == 'VANG - Theo doi sat':
        return 'Giám sát tiến độ 4h/lần, kiểm tra đủ thông tin xử lý và cảnh báo sớm nếu tồn đọng.'
    return 'Xử lý theo luồng tiêu chuẩn; có thể tạm giãn nhịp khi dồn lực cho tầng Đỏ.'


# ==============================================================================
# 4. CÁC ROUTE GIAO DIỆN & API
# ==============================================================================
@app.get('/figures/<path:filename>')
def serve_figure(filename: str):
    """Phục vụ trực tiếp các biểu đồ PNG phân tích trong reports/figures/."""
    return send_from_directory(str(FIGURES_DIR), filename)


@app.get('/')
def index():
    """Trang Dashboard chính."""
    options = {
        'categories': sorted(DF_RAW['category'].unique().tolist()),
        'subcategories': sorted(DF_RAW['subcategory'].unique().tolist()),
        'category_subcats': CATEGORY_SUBCAT_MAP,
        'top_known_symptom': TOP_KNOWN_SYMPTOM,
        'symptoms': sorted(DF_RAW['u_symptom'].unique().tolist()),
        'priorities': sorted(DF_RAW['priority'].unique().tolist()),
        'contact_types': sorted(DF_RAW['contact_type'].unique().tolist()),
        'locations': sorted(DF_RAW['location'].unique().tolist()),
        'actions': MANAGER_ACTIONS,
        'default_red_thr': DEFAULT_RED_THR,
        'default_yellow_thr': DEFAULT_YELLOW_THR,
        'default_capacity_limit': DEFAULT_CAPACITY_LIMIT,
        'default_budget_million': DEFAULT_BUDGET_MILLION,
        'default_effect_pct': DEFAULT_EFFECT_PCT,
    }
    return render_template('dashboard.html', options=options)


@app.get('/api/overview')
def api_overview():
    """Trả về KPI tổng quan, phân tầng 3 mức và hiệu năng mô hình theo ngưỡng đang chọn."""
    red_thr, yellow_thr = parse_thresholds(request.args)
    df = build_tiered_table(red_thr, yellow_thr)
    probs_rounded = df['xac_suat_vi_pham_SLA'].to_numpy()
    y_true = df['sla_violation']

    tier_order = [
        ('DO - Can thiep ngay', 'Cảnh báo Đỏ', f'P >= {red_thr:.2f}', 'red'),
        ('VANG - Theo doi sat', 'Cảnh báo Vàng', f'{yellow_thr:.2f} <= P < {red_thr:.2f}', 'yellow'),
        ('XANH - Binh thuong', 'Bình thường (Xanh)', f'P < {yellow_thr:.2f}', 'blue'),
    ]
    tiers = []
    total_n = len(df)
    total_viol = int(y_true.sum())
    for key, label, rule_text, badge in tier_order:
        sub = df[df['muc_canh_bao'] == key]
        cnt = len(sub)
        viol = int(sub['sla_violation'].sum())
        tiers.append({
            'key': key,
            'label': label,
            'rule': rule_text,
            'badge': badge,
            'count': cnt,
            'share_pct': round(cnt / total_n * 100, 1) if total_n else 0.0,
            'violations': viol,
            'violation_rate_pct': round(viol / cnt * 100, 1) if cnt else 0.0,
        })

    caught_red_yellow = tiers[0]['violations'] + tiers[1]['violations']
    attention_share = round((tiers[0]['count'] + tiers[1]['count']) / total_n * 100, 1)

    return jsonify({
        'red_thr': red_thr,
        'yellow_thr': yellow_thr,
        'dataset': {
            'total_clean_tickets': int(len(DF_RAW)),
            'train_tickets': int(len(BUNDLE['X_train'])),
            'test_tickets': total_n,
            'test_violations': total_viol,
            'overall_violation_rate_pct': round(float(DF_MODEL['sla_violation'].mean() * 100), 2),
        },
        'model_metrics': {
            'roc_auc': round(ROC_AUC_VALUE, 4),
            'at_yellow': compute_metrics_at(y_true, probs_rounded, yellow_thr),
            'at_default_50': compute_metrics_at(y_true, probs_rounded, 0.50),
        },
        'tiers': tiers,
        'operational_highlight': {
            'caught_violations': caught_red_yellow,
            'total_test_violations': total_viol,
            'coverage_pct': round(caught_red_yellow / total_viol * 100, 2) if total_viol else 0.0,
            'attention_share_pct': attention_share,
            'decisions_logged': len(INTERVENTION_LOG),
        },
    })


@app.get('/api/charts')
def api_charts():
    """Trả dữ liệu vẽ biểu đồ tương tác (Nghịch lý Priority, Precision-Recall, Hệ số Beta)."""
    # 1. Nghịch lý Priority trên toàn tập 24.918 ticket
    prio_order = ['1 - Critical', '2 - High', '3 - Moderate', '4 - Low']
    prio_stats = DF_MODEL.groupby('priority')['sla_violation'].agg(total='count', violations='sum').reindex(prio_order)
    total_all_viol = int(prio_stats['violations'].sum())
    priority_paradox = []
    for name, row in prio_stats.iterrows():
        priority_paradox.append({
            'priority': name,
            'total': int(row['total']),
            'violations': int(row['violations']),
            'rate_pct': round(float(row['violations'] / row['total'] * 100), 1),
            'share_pct': round(float(row['violations'] / total_all_viol * 100), 2),
        })

    # 2. Đường cong Precision - Recall theo ngưỡng 0.05..0.95
    thresholds = np.round(np.linspace(0.05, 0.95, 37), 3)
    y_arr = Y_TEST.to_numpy()
    pr_curve = []
    for thr in thresholds:
        pred = (Y_PROB >= thr).astype(int)
        tp = int(((pred == 1) & (y_arr == 1)).sum())
        fp = int(((pred == 1) & (y_arr == 0)).sum())
        fn = int(((pred == 0) & (y_arr == 1)).sum())
        pr_curve.append({
            'threshold': float(thr),
            'precision': round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            'recall': round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        })

    # 3. Top 8 yếu tố dương & Top 8 yếu tố âm
    top_pos = [
        {
            'label': format_feature_label(r['Dac_trung']),
            'beta': round(float(r['Beta']), 2),
            'odds_ratio': round(float(r['Odds_Ratio']), 2),
        }
        for _, r in COEF_DF.head(8).iterrows()
    ]
    top_neg = [
        {
            'label': format_feature_label(r['Dac_trung']),
            'beta': round(float(r['Beta']), 2),
            'odds_ratio': round(float(r['Odds_Ratio']), 2),
        }
        for _, r in COEF_DF.tail(8).sort_values('Beta', ascending=True).iterrows()
    ]

    return jsonify({
        'priority_paradox': priority_paradox,
        'pr_curve': pr_curve,
        'beta_positive': top_pos,
        'beta_negative': top_neg,
    })


@app.get('/api/tickets')
def api_tickets():
    """Trả về danh sách ticket đã lọc & phân trang cho bảng cảnh báo."""
    df, red_thr, yellow_thr = filter_tickets(request.args)

    try:
        page = max(1, int(request.args.get('page', 1)))
    except ValueError:
        page = 1
    try:
        limit = max(5, min(100, int(request.args.get('limit', DEFAULT_PAGE_SIZE))))
    except ValueError:
        limit = DEFAULT_PAGE_SIZE

    total_rows = len(df)
    total_pages = max(1, (total_rows + limit - 1) // limit)
    page = min(page, total_pages)
    start = (page - 1) * limit
    page_df = df.iloc[start:start + limit]

    records = []
    for _, r in page_df.iterrows():
        num = r['number']
        logged = INTERVENTION_LOG.get(num, {})
        records.append({
            'number': num,
            'category': r['category'],
            'subcategory': r['subcategory'],
            'u_symptom': r['u_symptom'],
            'priority': r['priority'],
            'contact_type': r['contact_type'],
            'location': r['location'],
            'open_hour': int(r['open_hour']),
            'open_dayofweek': int(r['open_dayofweek']),
            'open_month': int(r['open_month']),
            'assignment_group': r['assignment_group'],
            'assigned_to': r['assigned_to'],
            'reassignment_count': int(r['reassignment_count']),
            'resolution_time_hours': round(float(r['resolution_time_hours']), 1),
            'sla_violation': int(r['sla_violation']),
            'probability': float(r['xac_suat_vi_pham_SLA']),
            'tier': r['muc_canh_bao'],
            'manager_action': logged.get('action', 'Chưa xử lý'),
            'manager_note': logged.get('note', ''),
        })

    return jsonify({
        'red_thr': red_thr,
        'yellow_thr': yellow_thr,
        'total_rows': total_rows,
        'page': page,
        'limit': limit,
        'total_pages': total_pages,
        'tickets': records,
    })


@app.post('/api/tickets/<ticket_number>/action')
def api_ticket_action(ticket_number: str):
    """Lưu quyết định điều phối của quản lý cho một ticket."""
    payload = request.get_json(silent=True) or {}
    action = str(payload.get('action', 'Chưa xử lý')).strip()
    note = str(payload.get('note', '')).strip()

    if action == 'Chưa xử lý' and not note:
        INTERVENTION_LOG.pop(ticket_number, None)
    else:
        INTERVENTION_LOG[ticket_number] = {'action': action, 'note': note}

    return jsonify({
        'ok': True,
        'ticket_number': ticket_number,
        'action': action,
        'note': note,
        'decisions_logged': len(INTERVENTION_LOG),
    })


@app.post('/api/predict')
def api_predict():
    """Dự đoán tức thời cho 1 ticket mới tại thời điểm mở và giải thích các yếu tố tác động."""
    payload = request.get_json(silent=True) or {}
    red_thr, yellow_thr = parse_thresholds(payload)

    sample_raw = pd.DataFrame([{
        'category': str(payload.get('category', 'Category 34')),
        'subcategory': str(payload.get('subcategory', 'Subcategory 112')),
        'u_symptom': str(payload.get('u_symptom', 'Symptom 134')),
        'priority': str(payload.get('priority', '3 - Moderate')),
        'contact_type': str(payload.get('contact_type', 'Phone')),
        'location': str(payload.get('location', 'Location 161')),
        'open_hour': int(payload.get('open_hour', 15)),
        'open_dayofweek': int(payload.get('open_dayofweek', 1)),
        'open_month': int(payload.get('open_month', 3)),
    }])
    sample_feat = add_time_features(sample_raw)

    prob = float(MODEL.predict_proba(sample_feat[CAT_COLS + NUM_COLS])[0, 1])
    logit_z = float(MODEL.decision_function(sample_feat[CAT_COLS + NUM_COLS])[0])
    intercept_b0 = float(MODEL.named_steps['clf'].intercept_[0])
    prob_rounded = round(prob, 4)
    prob_display_pct = round(min(99.9, max(0.1, prob * 100.0)), 1)
    tier = str(assign_tier(np.array([prob_rounded]), red_thr, yellow_thr)[0])

    return jsonify({
        'probability': prob_rounded,
        'probability_pct': prob_display_pct,
        'logit_z': round(logit_z, 4),
        'intercept_b0': round(intercept_b0, 4),
        'tier': tier,
        'recommendation': recommend_action(tier),
        'red_thr': red_thr,
        'yellow_thr': yellow_thr,
        'drivers': explain_single_ticket(sample_feat[CAT_COLS + NUM_COLS]),
    })


@app.get('/api/export')
def api_export():
    """Xuất danh sách ticket theo đúng bộ lọc và ngưỡng hiện tại ra file CSV."""
    df, _, _ = filter_tickets(request.args)
    export_cols = [
        'number', 'category', 'subcategory', 'u_symptom', 'priority',
        'contact_type', 'location', 'open_hour', 'sla_violation',
        'xac_suat_vi_pham_SLA', 'muc_canh_bao',
    ]
    out_df = df[export_cols].copy()
    out_df['quyet_dinh_quan_ly'] = out_df['number'].map(
        lambda n: INTERVENTION_LOG.get(n, {}).get('action', 'Chưa xử lý')
    )

    buffer = io.StringIO()
    out_df.to_csv(buffer, index=False, encoding='utf-8-sig')
    return Response(
        buffer.getvalue(),
        mimetype='text/csv; charset=utf-8',
        headers={'Content-Disposition': 'attachment; filename=danh_sach_canh_bao_loc.csv'},
    )


@app.get('/api/scenarios')
def api_scenarios():
    """Đánh giá 4 kịch bản can thiệp bán cấu trúc dưới trần năng lực & ngân sách người dùng nhập."""
    red_thr, yellow_thr = parse_thresholds(request.args)
    try:
        capacity_limit = max(50, min(2000, int(request.args.get('capacity_limit', DEFAULT_CAPACITY_LIMIT))))
    except (TypeError, ValueError):
        capacity_limit = DEFAULT_CAPACITY_LIMIT
    try:
        budget_million = max(10.0, min(1000.0, float(request.args.get('budget_million', DEFAULT_BUDGET_MILLION))))
    except (TypeError, ValueError):
        budget_million = DEFAULT_BUDGET_MILLION
    try:
        effect_pct = max(10.0, min(85.0, float(request.args.get('effect_pct', DEFAULT_EFFECT_PCT))))
    except (TypeError, ValueError):
        effect_pct = DEFAULT_EFFECT_PCT

    result = evaluate_what_if_scenarios(
        TEST_TABLE_BASE,
        red_thr=red_thr,
        yellow_thr=yellow_thr,
        capacity_limit=capacity_limit,
        budget_million=budget_million,
        effect_pct=effect_pct,
        model=MODEL,
        X_test=X_TEST,
        top_known_symptom=TOP_KNOWN_SYMPTOM,
    )
    result['saved_decision'] = SCENARIO_DECISION
    return jsonify(result)


@app.post('/api/scenarios/decision')
def api_scenario_decision():
    """Ghi nhận phương án quản lý tác nghiệp do con người lựa chọn (Human-in-the-loop)."""
    payload = request.get_json(silent=True) or {}
    SCENARIO_DECISION['scenario_id'] = str(payload.get('scenario_id', 'balanced_budget')).strip()
    SCENARIO_DECISION['scenario_name'] = str(payload.get('scenario_name', 'Kịch bản cân bằng')).strip()
    SCENARIO_DECISION['note'] = str(payload.get('note', '')).strip()
    return jsonify({'ok': True, 'saved_decision': SCENARIO_DECISION})


@app.get('/api/descriptive')
def api_descriptive():
    """Trả về thống kê mô tả, Histogram theo bin_width, Box Plot và phân tích chuyển tuyến."""
    try:
        bin_width = float(request.args.get('bin_width', 0.10))
    except (TypeError, ValueError):
        bin_width = 0.10

    hist_prob = build_histogram_data(
        DESCRIPTIVE_CACHE['prob_0'],
        DESCRIPTIVE_CACHE['prob_1'],
        bin_width=bin_width,
    )
    return jsonify({
        'bin_width': bin_width,
        'hist_prob': hist_prob,
        'stats_prob': DESCRIPTIVE_CACHE['stats_prob'],
        'stats_resolution_raw': DESCRIPTIVE_CACHE['stats_resolution_raw'],
        'stats_resolution_log': DESCRIPTIVE_CACHE['stats_resolution_log'],
        'reassignment_impact': DESCRIPTIVE_CACHE['reassignment_impact'],
        'correlations': DESCRIPTIVE_CACHE['correlations'],
        'eda_stage_summary': EDA_STAGE_SUMMARY,
    })


@app.get('/api/verification')
def api_verification():
    """Trả về bằng chứng thuật toán, tham số pipeline, kiểm chứng rò rỉ & lý do chọn đặc trưng."""
    clf = MODEL.named_steps['clf']
    prep = MODEL.named_steps['prep']
    on_time_n = int((DF_MODEL['sla_violation'] == 0).sum())
    viol_n = int((DF_MODEL['sla_violation'] == 1).sum())
    total_n = len(DF_MODEL)

    return jsonify({
        'problem_definition': {
            'type': 'Phân lớp nhị phân có xác suất (Logistic Regression) — Hỗ trợ ra quyết định cấp Quản lý tác nghiệp',
            'target_definition': 'Vi phạm SLA (sla_violation = 1) khi made_sla == False; đầu ra là xác suất rủi ro P(Y=1|X), cảnh báo và đề xuất hành động để tránh phạt hợp đồng.',
            'decision_scope': 'Cấp Quản lý tác nghiệp trong dịch vụ CNTT: chủ động giám sát, phân tuyến và can thiệp trước khi sự cố vi phạm SLA.',
        },
        'model_proof': {
            'algorithm': 'LogisticRegression (scikit-learn)',
            'solver': clf.solver,
            'penalty_l2_C': clf.C,
            'max_iter': clf.max_iter,
            'random_state': clf.random_state,
            'ohe_min_frequency': prep.named_transformers_['cat'].min_frequency,
            'total_encoded_features': len(FEATURE_NAMES),
            'intercept_beta0': round(float(clf.intercept_[0]), 4),
            'split': f'80% Train ({len(BUNDLE["X_train"]):,} ticket) / 20% Test ({len(X_TEST):,} ticket), stratify=y, random_state=42'.replace(',', '.'),
            'time_split': TIME_SPLIT_METRICS,
        },
        'model_comparison': MODEL_COMPARISON,
        'two_step_validation': TWO_STEP_METRICS,
        'data_governance': {
            'source': 'UCI Machine Learning Repository — ServiceNow Incident Management Process Enriched Event Log.',
            'raw_shape': f'{RAW_EVENT_ROWS:,} sự kiện × {RAW_EVENT_COLS} cột'.replace(',', '.'),
            'clean_shape': f'{total_n:,} ticket × {DF_RAW.shape[1]} cột (0 giá trị null)'.replace(',', '.'),
            'model_shape': f'{total_n:,} dòng × {DF_MODEL.shape[1]} cột (9 đặc trưng lúc mở + sla_violation)'.replace(',', '.'),
            'survivorship_check': (
                f'Đã kiểm chứng KHÔNG dính Survivorship Bias đơn thuần: chứa đủ cả {on_time_n:,} ticket Đúng hạn '
                f'({on_time_n / total_n * 100:.2f}%) và {viol_n:,} ticket Vi phạm SLA ({viol_n / total_n * 100:.2f}%).'
            ).replace(',', '.'),
            'leakage_check': 'File data/processed/clean_incident_data.csv đã rút gọn đúng 10 cột sạch lúc mở ticket (9 biến X + sla_violation); 8 biến định danh & hậu kiểm chỉ ghép bổ sung từ file gốc để thống kê mô tả, không đưa vào mô hình hay bộ lọc kịch bản t=0.',
            'scope_limit': 'Lưu ý khách quan: dữ liệu tập trung T3–T5/2016 (T3 cao điểm trễ 60,1%); chỉ các ticket đã đóng mới chốt nhãn made_sla; kết quả phản ánh liên hệ lịch sử.',
        },
        'feature_rationale': [
            {'feature': 'priority & category / subcategory', 'role': 'Mã danh nghĩa ẩn danh được One-Hot Encoding (không ép số thứ tự), giữ đúng trọng số từng nhóm rủi ro (Subcategory 43 OR=5,99, Category 41 OR=3,80).'},
            {'feature': 'u_symptom & location', 'role': 'Triệu chứng & địa điểm ẩn danh (gom 300 symptom hiếm < 5 ca qua min_frequency=5 chống nhiễu; Location 232 OR=2,55).'},
            {'feature': 'contact_type', 'role': 'Kênh tiếp nhận (Self-service trễ 43,5%, Email trễ 63,9% trên toàn tập) phản ánh chất lượng thông tin đầu vào.'},
            {'feature': 'hour_sin/cos, dow_sin/cos & is_peak_q1', 'role': 'Mã hóa chu kỳ 24h & 7 ngày (23h nối 0h) + tách cờ cao điểm Q1 giúp dự báo dữ liệu mới ≥ 01/05/2016 đạt 24,3% sát thực tế 22,9%.'},
        ],
    })


@app.get('/api/data-preview')
def api_data_preview():
    """Hiển thị trực tiếp mẫu dữ liệu sạch hoặc dữ liệu gốc thô 36 cột để đối chiếu khi vấn đáp."""
    source = (request.args.get('source') or 'clean').strip().lower()
    search = (request.args.get('search') or '').strip().lower()
    try:
        limit = max(5, min(30, int(request.args.get('limit', 12))))
    except (TypeError, ValueError):
        limit = 12

    if source == 'raw' and os.path.exists(RAW_EVENT_PATH):
        rows_df = pd.DataFrame()
        if search:
            matched = []
            for chunk in pd.read_csv(RAW_EVENT_PATH, chunksize=25000, low_memory=False):
                mask = chunk['number'].astype(str).str.lower().str.contains(search, na=False)
                hit = chunk[mask]
                if len(hit) > 0:
                    matched.append(hit)
                if sum(len(m) for m in matched) >= limit:
                    break
            if matched:
                rows_df = pd.concat(matched, ignore_index=True).head(limit)
        else:
            rows_df = pd.read_csv(RAW_EVENT_PATH, nrows=limit, low_memory=False)

        cols = list(rows_df.columns) if len(rows_df) > 0 else list(pd.read_csv(RAW_EVENT_PATH, nrows=0).columns)
        safe_rows = rows_df.fillna('').astype(str).to_dict(orient='records') if len(rows_df) > 0 else []
        return jsonify({
            'source': 'raw',
            'file_name': 'data/raw/incident_event_log.csv',
            'shape_label': f'{RAW_EVENT_ROWS:,} dòng × {len(cols)} cột'.replace(',', '.'),
            'columns': cols,
            'rows': safe_rows,
        })

    if source == 'model10':
        base_df = DF_MODEL
        if search:
            mask = (
                DF_RAW['number'].astype(str).str.lower().str.contains(search, na=False)
                | base_df['category'].astype(str).str.lower().str.contains(search, na=False)
                | base_df['subcategory'].astype(str).str.lower().str.contains(search, na=False)
            )
            base_df = base_df[mask]
        sample_df = base_df.head(limit)
        cols = list(sample_df.columns)
        return jsonify({
            'source': 'model10',
            'file_name': 'data/processed/clean_incident_data.csv (10 cột sạch chuẩn Slide 4)',
            'shape_label': f'{len(DF_MODEL):,} dòng × {len(cols)} cột'.replace(',', '.'),
            'columns': cols,
            'rows': sample_df.fillna('').astype(str).to_dict(orient='records'),
        })

    clean_df = DF_RAW
    if search:
        mask = (
            clean_df['number'].astype(str).str.lower().str.contains(search, na=False)
            | clean_df['category'].astype(str).str.lower().str.contains(search, na=False)
            | clean_df['subcategory'].astype(str).str.lower().str.contains(search, na=False)
        )
        clean_df = clean_df[mask]
    sample_df = clean_df.head(limit)
    cols = list(sample_df.columns)
    return jsonify({
        'source': 'clean',
        'file_name': 'data/processed/clean_incident_data.csv + ghép định danh/hậu kiểm từ raw CSV',
        'shape_label': f'{len(DF_RAW):,} dòng × {len(cols)} cột'.replace(',', '.'),
        'columns': cols,
        'rows': sample_df.fillna('').astype(str).to_dict(orient='records'),
    })


if __name__ == '__main__':
    print(f'Đang khởi chạy Dashboard tại http://{HOST}:{PORT} ...')
    app.run(host=HOST, port=PORT, debug=False)
