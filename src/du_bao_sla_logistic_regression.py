"""
DỰ ÁN CUỐI KỲ: KHOA HỌC DỮ LIỆU (CSE3040)
Đề tài: Dự đoán và cảnh báo sớm nguy cơ vi phạm SLA nhằm hỗ trợ ra quyết định
        ở cấp Quản lý tác nghiệp trong dịch vụ CNTT.
Bài toán: Phân lớp nhị phân có xác suất + Hệ hỗ trợ ra quyết định bán cấu trúc.
Sinh viên: Nguyễn Duy Trường - MSV: 24110276
Thuật toán chính: Logistic Regression (C=0.3, mã hóa thời gian chu kỳ sin/cos + cao điểm T1-T3)
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from src.paths import (
        CLEAN_DATA_PATH,
        EDA_CORR_CSV_PATH,
        EDA_SUMMARY_CSV_PATH,
        EVAL_METRICS_JSON_PATH,
        FEATURE_IMPORTANCE_CSV_PATH,
        FIGURES_DIR,
        RAW_DATA_PATH,
        WATCHLIST_CSV_PATH,
    )
except ImportError:
    from paths import (
        CLEAN_DATA_PATH,
        EDA_CORR_CSV_PATH,
        EDA_SUMMARY_CSV_PATH,
        EVAL_METRICS_JSON_PATH,
        FEATURE_IMPORTANCE_CSV_PATH,
        FIGURES_DIR,
        RAW_DATA_PATH,
        WATCHLIST_CSV_PATH,
    )

plt.rcParams['font.sans-serif'] = ['Arial', 'Segoe UI', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# KHỐI 1: CẤU HÌNH ĐẶC TRƯNG ĐẦU VÀO (t = 0) & NHÃN TIẾNG VIỆT
# ==============================================================================
CAT_COLS = ['category', 'subcategory', 'u_symptom', 'priority', 'contact_type', 'location']
RAW_TIME_COLS = ['open_hour', 'open_dayofweek', 'open_month']
NUM_COLS = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_peak_q1']
COLS_10 = CAT_COLS + RAW_TIME_COLS + ['sla_violation']
WATCHLIST_COLS = [
    'number', 'category', 'subcategory', 'u_symptom', 'priority',
    'contact_type', 'location', 'open_hour', 'sla_violation',
]

# Các Category / Subcategory rủi ro gốc cao nhận diện được ngay lúc mở ticket (t = 0)
HIGH_RISK_CATS = {'Category 41', 'Category 34', 'Category 33'}
HIGH_RISK_SUBS = {'Subcategory 43', 'Subcategory 220', 'Subcategory 305', 'Subcategory 249', 'Subcategory 240', 'Subcategory 30'}

PREFIX_LABELS = [
    ('priority_', 'Priority: '),
    ('category_', 'Cat: '),
    ('subcategory_', 'Subcat: '),
    ('u_symptom_', 'Symptom: '),
    ('contact_type_', 'Kênh: '),
    ('location_', 'Vị trí: '),
]
TIME_LABELS = {
    'is_peak_q1': 'Mùa cao điểm Q1 (T1–T3)',
    'hour_sin': 'Chu kỳ giờ mở (sin)',
    'hour_cos': 'Chu kỳ giờ mở (cos)',
    'dow_sin': 'Chu kỳ thứ trong tuần (sin)',
    'dow_cos': 'Chu kỳ thứ trong tuần (cos)',
}


# ==============================================================================
# KHỐI 2: BIẾN ĐỔI CHU KỲ THỜI GIAN & XÂY DỰNG PIPELINE (OHE + SCALER + MODEL)
# ==============================================================================
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Chuyển đổi giờ/thứ thành đặc trưng chu kỳ sin/cos và tách cờ cao điểm Q1 (tháng <= 3)."""
    out = df.copy()
    hour = pd.to_numeric(out['open_hour'], errors='coerce').fillna(0).astype(float)
    dow = pd.to_numeric(out['open_dayofweek'], errors='coerce').fillna(0).astype(float)
    month = pd.to_numeric(out['open_month'], errors='coerce').fillna(4).astype(float)

    out['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0)
    out['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0)
    out['dow_sin'] = np.sin(2.0 * np.pi * dow / 7.0)
    out['dow_cos'] = np.cos(2.0 * np.pi * dow / 7.0)
    out['is_peak_q1'] = (month <= 3).astype(int)
    return out


def build_model_pipeline(clf=None) -> Pipeline:
    """Tạo Pipeline chuẩn hóa OneHotEncoder + StandardScaler dùng chung cho huấn luyện và đối chiếu."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=5), CAT_COLS),
            ('num', StandardScaler(), NUM_COLS),
        ]
    )
    estimator = clf if clf is not None else LogisticRegression(C=0.3, max_iter=1000, random_state=42)
    return Pipeline([('prep', preprocessor), ('clf', estimator)])


def format_feature_label(raw_name: str) -> str:
    """Chuyển tên cột sau mã hóa sang nhãn tiếng Việt ngắn gọn."""
    if raw_name in TIME_LABELS:
        return TIME_LABELS[raw_name]
    for prefix, label in PREFIX_LABELS:
        if raw_name.startswith(prefix):
            return label + raw_name[len(prefix):]
    return raw_name


def evaluate_at_threshold(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict:
    """Tính các chỉ số phân loại và ma trận nhầm lẫn tại ngưỡng xác suất cho trước."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'threshold': threshold,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'cm': confusion_matrix(y_true, y_pred),
        'report': classification_report(y_true, y_pred, digits=4),
    }


# ==============================================================================
# KHỐI 3: VẼ CÁC BIỂU ĐỒ BÁO CÁO CHÍNH (PRIORITY, ROC, BETA, PHÂN TẦNG)
# ==============================================================================
def plot_priority_paradox(df: pd.DataFrame, out_path: str = str(FIGURES_DIR / 'chart1_priority_paradox.png')) -> None:
    """Vẽ biểu đồ nghịch lý phân loại Priority từ toàn bộ tập dữ liệu đã làm sạch."""
    priority_order = ['1 - Critical', '2 - High', '3 - Moderate', '4 - Low']
    colors = ['#D64D47', '#F0A841', '#2B547E', '#4BB7D5']
    stats = (
        df.groupby('priority')['sla_violation']
        .agg(total='count', violations='sum')
        .reindex(priority_order)
    )
    stats['rate_pct'] = stats['violations'] / stats['total'] * 100
    total_violations = int(stats['violations'].sum())
    stats['share_pct'] = stats['violations'] / total_violations * 100
    moderate_share = stats.loc['3 - Moderate', 'share_pct']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)
    fig.suptitle(
        f'Nghịch lý phân loại Priority: {moderate_share:.2f}% sự cố trễ SLA nằm trong nhóm 3 - Moderate'.replace('.', ','),
        fontsize=13, fontweight='bold', color='#222222', y=0.98
    )

    bars1 = ax1.bar(stats.index, stats['rate_pct'], color=colors, width=0.52, edgecolor='#333333', linewidth=0.8)
    ax1.set_title('Tỷ lệ vi phạm SLA nội bộ từng mức Priority (%)', fontsize=11, fontweight='bold', pad=10)
    ax1.set_ylabel('Tỷ lệ trễ hạn SLA (%)', fontsize=10)
    ax1.set_ylim(0, 114)
    ax1.grid(axis='y', linestyle='-', alpha=0.35)
    ax1.set_axisbelow(True)
    for bar, (_, row) in zip(bars1, stats.iterrows()):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
            f"{row['rate_pct']:.1f}%\n({int(row['violations'])}/{int(row['total'])})",
            ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#222222'
        )

    bars2 = ax2.bar(stats.index, stats['share_pct'], color=colors, width=0.52, edgecolor='#333333', linewidth=0.8)
    ax2.set_title(f'Tỷ trọng đóng góp vào tổng {total_violations:,} ca trễ SLA (%)'.replace(',', '.'), fontsize=11, fontweight='bold', pad=10)
    ax2.set_ylabel('Tỷ trọng tổng số ca vi phạm (%)', fontsize=10)
    ax2.set_ylim(0, 110)
    ax2.grid(axis='y', linestyle='-', alpha=0.35)
    ax2.set_axisbelow(True)
    for bar, (_, row) in zip(bars2, stats.iterrows()):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
            f"{row['share_pct']:.2f}%",
            ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#222222'
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roc_and_threshold(y_test: pd.Series, y_prob: np.ndarray, out_path: str = str(FIGURES_DIR / 'chart2_roc_and_threshold.png')) -> None:
    """Vẽ đường cong ROC và biểu đồ đánh đổi Precision - Recall theo ngưỡng quyết định."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)

    thresholds = np.linspace(0.05, 0.95, 181)
    y_true_arr = y_test.to_numpy()
    precisions, recalls = [], []
    for thr in thresholds:
        pred = (y_prob >= thr).astype(int)
        tp = int(((pred == 1) & (y_true_arr == 1)).sum())
        fp = int(((pred == 1) & (y_true_arr == 0)).sum())
        fn = int(((pred == 0) & (y_true_arr == 1)).sum())
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 1.0)
        recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)
    fig.suptitle(
        f'Hiệu năng mô hình Logistic Regression trên tập kiểm thử ({len(y_test):,} ticket)'.replace(',', '.'),
        fontsize=13, fontweight='bold', color='#222222', y=0.98
    )

    ax1.plot(fpr, tpr, color='#1D5D8F', linewidth=2.3, label=f'Logistic Regression (ROC-AUC = {auc_val:.4f})')
    ax1.fill_between(fpr, tpr, alpha=0.14, color='#1D5D8F')
    ax1.plot([0, 1], [0, 1], linestyle='--', color='#7F8C8D', linewidth=1.2, label='Ngẫu nhiên (AUC = 0.5000)')
    ax1.set_title('Đường cong ROC đánh giá năng lực phân tách rủi ro', fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlabel('Tỷ lệ cảnh báo giả (False Positive Rate)', fontsize=10)
    ax1.set_ylabel('Tỷ lệ bắt đúng ca trễ hạn (True Positive Rate)', fontsize=10)
    ax1.set_xlim(-0.04, 1.04)
    ax1.set_ylim(-0.04, 1.05)
    ax1.grid(True, linestyle='-', alpha=0.35)
    ax1.legend(loc='lower right', frameon=True, fontsize=9.5)

    ax2.plot(thresholds, precisions, color='#1B8A5A', linewidth=2.2, label='Precision (Độ chính xác cảnh báo)')
    ax2.plot(thresholds, recalls, color='#C9302C', linewidth=2.2, label='Recall (Độ phủ bắt sót ca trễ)')
    ax2.axvline(0.35, color='#E67E22', linestyle='--', linewidth=1.6)
    ax2.axvline(0.50, color='#2C3E50', linestyle='--', linewidth=1.6)
    ax2.text(0.362, 0.34, 'Ngưỡng 0.35\n(Ưu tiên cao)', color='#D35400', fontsize=9, fontweight='bold', ha='left')
    ax2.text(0.512, 0.86, 'Ngưỡng 0.50\n(Mặc định)', color='#2C3E50', fontsize=9, fontweight='bold', ha='left')
    ax2.set_title('Đánh đổi Precision - Recall theo ngưỡng quyết định P', fontsize=11, fontweight='bold', pad=10)
    ax2.set_xlabel('Ngưỡng xác suất cảnh báo P(Y=1|X)', fontsize=10)
    ax2.set_ylabel('Giá trị chỉ số', fontsize=10)
    ax2.set_xlim(0.05, 0.95)
    ax2.set_ylim(0.0, 1.04)
    ax2.grid(True, linestyle='-', alpha=0.35)
    ax2.legend(loc='lower left', frameon=True, fontsize=9.2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_beta_coefficients(coef_df: pd.DataFrame, out_path: str = str(FIGURES_DIR / 'chart3_beta_coefficients.png')) -> None:
    """Vẽ top 8 yếu tố làm tăng và top 8 yếu tố làm giảm nguy cơ trễ SLA."""
    top_pos = coef_df.head(8).sort_values('Beta', ascending=True)
    top_neg = coef_df.tail(8).sort_values('Beta', ascending=True)
    combined = pd.concat([top_neg, top_pos], ignore_index=True)
    combined['Nhan'] = combined['Dac_trung'].map(format_feature_label)

    bar_colors = ['#1E8449' if b < 0 else '#C0392B' for b in combined['Beta']]
    max_abs = max(3.6, float(combined['Beta'].abs().max()) + 1.4)

    fig, ax = plt.subplots(figsize=(13.5, 7.2), dpi=180)
    bars = ax.barh(combined['Nhan'], combined['Beta'], color=bar_colors, height=0.66, edgecolor='#222222', linewidth=0.7)
    ax.axvline(0, color='#222222', linewidth=1.1)
    ax.set_title('Các yếu tố tác động mạnh nhất đến nguy cơ vi phạm SLA (Hệ số Beta, C=0.3)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Hệ số Beta (Dương = Tăng rủi ro trễ hạn | Âm = Giảm rủi ro trễ hạn)', fontsize=10.5)
    ax.set_xlim(-max_abs, max_abs)
    ax.grid(axis='x', linestyle='-', alpha=0.35)
    ax.grid(axis='y', linestyle='-', alpha=0.25)
    ax.set_axisbelow(True)

    for bar, (_, row) in zip(bars, combined.iterrows()):
        beta = row['Beta']
        odds = row['Odds_Ratio']
        text = f"β={beta:+.2f} (OR={odds:.2f})"
        if beta >= 0:
            ax.text(beta + 0.08, bar.get_y() + bar.get_height() / 2, text, va='center', ha='left', fontsize=9.2, fontweight='bold', color='#222222')
        else:
            ax.text(beta - 0.08, bar.get_y() + bar.get_height() / 2, text, va='center', ha='right', fontsize=9.2, fontweight='bold', color='#222222')

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_operational_tiers(watchlist: pd.DataFrame, out_path: str = str(FIGURES_DIR / 'chart4_operational_tiers.png')) -> None:
    """Vẽ biểu đồ tỷ lệ trễ SLA thực tế theo 3 tầng cảnh báo."""
    tier_meta = [
        ('DO - Can thiep ngay', 'Mức 1: Cảnh báo Đỏ (P >= 0.55)\nCan thiệp trong trần công suất', '#C0392B'),
        ('VANG - Theo doi sat', 'Mức 2: Cảnh báo Vàng (0.35 <= P < 0.55)\nÁp dụng checklist chuẩn hóa', '#F39C12'),
        ('XANH - Binh thuong', 'Mức 3: Bình thường (P < 0.35)\nGiữ luồng ổn định (không rút quân chéo)', '#2980B9'),
    ]
    total_test = len(watchlist)
    labels, rates, counts, pcts, colors = [], [], [], [], []
    for key, label, color in tier_meta:
        sub = watchlist[watchlist['muc_canh_bao'] == key]
        cnt = len(sub)
        rate = sub['sla_violation'].mean() * 100 if cnt > 0 else 0.0
        pct = cnt / total_test * 100
        labels.append(label)
        rates.append(rate)
        counts.append(cnt)
        pcts.append(pct)
        colors.append(color)

    fig, ax = plt.subplots(figsize=(12.2, 5.6), dpi=180)
    bars = ax.bar(labels, rates, color=colors, width=0.45, edgecolor='#222222', linewidth=0.8)
    ax.set_title(
        f'Hiệu quả phân tầng cảnh báo sớm cấp Quản lý tác nghiệp (Tập Test: {total_test:,} ticket)'.replace(',', '.'),
        fontsize=12.5, fontweight='bold', pad=12
    )
    ax.set_ylabel('Tỷ lệ vi phạm SLA thực tế trong từng tầng (%)', fontsize=10.5)
    ax.set_ylim(0, max(rates) + 18)
    ax.grid(axis='y', linestyle='-', alpha=0.35)
    ax.set_axisbelow(True)

    for bar, rate, cnt, pct in zip(bars, rates, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8,
            f"Trễ thực tế: {rate:.1f}%\n({cnt} ticket - {pct:.1f}% tổng số)",
            ha='center', va='bottom', fontsize=9.8, fontweight='bold', color='#222222'
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ==============================================================================
# KHỐI 4: PHÂN TẦNG CẢNH BÁO SỚM & NẠP DỮ LIỆU HUẤN LUYỆN (80/20 + GHÉP HẬU KIỂM)
# ==============================================================================
def assign_tier(probs: pd.Series | np.ndarray, red_thr: float = 0.55, yellow_thr: float = 0.35) -> np.ndarray:
    """Phân tầng cảnh báo Đỏ / Vàng / Xanh theo ngưỡng xác suất."""
    return np.where(
        probs >= red_thr, 'DO - Can thiep ngay',
        np.where(probs >= yellow_thr, 'VANG - Theo doi sat', 'XANH - Binh thuong')
    )


def build_watchlist(
    df_raw: pd.DataFrame,
    test_index: pd.Index,
    y_prob: np.ndarray,
    red_thr: float = 0.55,
    yellow_thr: float = 0.35,
    cols: list[str] | None = None,
) -> pd.DataFrame:
    """Tạo bảng danh sách cảnh báo sớm từ tập kiểm thử và xác suất dự đoán."""
    selected_cols = cols if cols is not None else WATCHLIST_COLS
    watchlist = df_raw.loc[test_index, selected_cols].copy()
    watchlist['xac_suat_vi_pham_SLA'] = np.round(y_prob, 4)
    watchlist['muc_canh_bao'] = assign_tier(watchlist['xac_suat_vi_pham_SLA'], red_thr, yellow_thr)
    return watchlist.sort_values('xac_suat_vi_pham_SLA', ascending=False)


DISPLAY_AUX_COLS = [
    'number', 'impact', 'urgency', 'assignment_group', 'assigned_to',
    'resolution_time_hours', 'reassignment_count', 'reopen_count',
]


def _extract_raw_display_metadata(raw_path: str = str(RAW_DATA_PATH)) -> pd.DataFrame:
    """Trích 8 cột định danh & hậu kiểm (chỉ dùng cho mô tả/hiển thị, không nạp vào mô hình) từ dữ liệu gốc."""
    use_cols = [
        'number', 'impact', 'urgency', 'assignment_group', 'assigned_to',
        'reassignment_count', 'reopen_count', 'opened_at', 'resolved_at', 'closed_at',
    ]
    raw = pd.read_csv(raw_path, usecols=use_cols, low_memory=False)
    grp = raw.groupby('number', sort=False)
    first_rows = grp.head(1).reset_index(drop=True)
    last_rows = grp.tail(1).reset_index(drop=True)

    raw_known = raw[['number', 'assignment_group', 'assigned_to']].replace('?', pd.NA).groupby('number', sort=False)
    ag = raw_known['assignment_group'].first().fillna('Unknown_Group').reset_index(drop=True)
    at = raw_known['assigned_to'].first().fillna('Unassigned').reset_index(drop=True)

    opened = pd.to_datetime(last_rows['opened_at'], format='%d/%m/%Y %H:%M', errors='coerce')
    resolved_src = last_rows['resolved_at'].where(last_rows['resolved_at'] != '?', last_rows['closed_at'])
    resolved = pd.to_datetime(resolved_src, format='%d/%m/%Y %H:%M', errors='coerce')
    res_hours = ((resolved - opened).dt.total_seconds() / 3600.0).fillna(0.0).clip(lower=0.0).round(2)

    return pd.DataFrame({
        'number': last_rows['number'],
        'impact': first_rows['impact'].replace('?', 'Unknown_Impact'),
        'urgency': first_rows['urgency'].replace('?', 'Unknown_Urgency'),
        'assignment_group': ag,
        'assigned_to': at,
        'resolution_time_hours': res_hours,
        'reassignment_count': pd.to_numeric(last_rows['reassignment_count'], errors='coerce').fillna(0).astype(int),
        'reopen_count': pd.to_numeric(last_rows['reopen_count'], errors='coerce').fillna(0).astype(int),
    })


def load_incident_dataset(
    data_path: str = str(CLEAN_DATA_PATH),
    raw_path: str = str(RAW_DATA_PATH),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc tập dữ liệu sạch (10 cột) và tự bổ sung các cột hiển thị từ raw CSV nếu thiếu."""
    df_clean = pd.read_csv(data_path)
    missing = [col for col in DISPLAY_AUX_COLS if col not in df_clean.columns]
    if not missing:
        return df_clean, df_clean

    df_full = df_clean.copy()
    raw_file = str(raw_path)
    loaded_meta = None
    if raw_file and pd.io.common.file_exists(raw_file):
        meta = _extract_raw_display_metadata(raw_file)
        if len(meta) == len(df_full):
            loaded_meta = meta

    if loaded_meta is not None:
        for col in missing:
            df_full[col] = loaded_meta[col].to_numpy()
    else:
        n = len(df_full)
        fallback = {
            'number': [f'TKT-{i + 1:06d}' for i in range(n)],
            'impact': 'Unknown_Impact',
            'urgency': 'Unknown_Urgency',
            'assignment_group': 'Unknown_Group',
            'assigned_to': 'Unassigned',
            'resolution_time_hours': 0.0,
            'reassignment_count': 0,
            'reopen_count': 0,
        }
        for col in missing:
            df_full[col] = fallback[col]

    return df_clean, df_full


def load_and_train_model(
    data_path: str = str(CLEAN_DATA_PATH),
    raw_path: str = str(RAW_DATA_PATH),
) -> dict:
    """Đọc dữ liệu sạch (10 cột), sinh sin/cos + cao điểm Q1 và huấn luyện Logistic Regression (C=0.3)."""
    df_clean, df_raw = load_incident_dataset(data_path, raw_path)
    df_feat = add_time_features(df_raw)
    df = df_clean[COLS_10].copy()

    X = df_feat[CAT_COLS + NUM_COLS]
    y = df['sla_violation']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model_pipeline(LogisticRegression(C=0.3, max_iter=1000, random_state=42))
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    ohe_names = model.named_steps['prep'].named_transformers_['cat'].get_feature_names_out(CAT_COLS)
    feature_names = list(ohe_names) + NUM_COLS
    betas = model.named_steps['clf'].coef_[0]

    coef_df = pd.DataFrame({
        'Dac_trung': feature_names,
        'Beta': betas,
        'Odds_Ratio': np.exp(betas),
    }).sort_values('Beta', ascending=False)

    return {
        'df_clean': df_clean,
        'df_raw': df_raw,
        'df': df,
        'clean_rows': df_clean.shape[0],
        'clean_cols': df_clean.shape[1],
        'model': model,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_prob': y_prob,
        'feature_names': feature_names,
        'coef_df': coef_df,
    }


# ==============================================================================
# KHỐI 5: KIỂM CHỨNG 2 GIAI ĐOẠN THEO THỜI GIAN (OUT-OF-TIME MỐC 01/05/2016)
# ==============================================================================
def _load_opened_datetimes(raw_path: str = str(RAW_DATA_PATH)) -> pd.Series | None:
    """Đọc mốc thời gian mở ticket (`opened_at`) duy nhất theo từng mã sự cố từ file gốc."""
    if not raw_path or not pd.io.common.file_exists(str(raw_path)):
        return None
    raw = pd.read_csv(raw_path, usecols=['number', 'opened_at'], low_memory=False)
    first_opened = raw.groupby('number', sort=False)['opened_at'].first().reset_index(drop=True)
    return pd.to_datetime(first_opened, format='%d/%m/%Y %H:%M', errors='coerce')


def _compute_split_eval(y_true: pd.Series, probs: np.ndarray) -> dict:
    """Tính ROC-AUC, PR-AUC và các chỉ số phân loại tại ngưỡng 0.50, 0.35 và 0.25 (thích ứng Label Shift)."""
    def at_thr(thr: float) -> dict:
        pred = (probs >= thr).astype(int)
        return {
            'threshold': thr,
            'accuracy': round(float(accuracy_score(y_true, pred)), 4),
            'precision': round(float(precision_score(y_true, pred, zero_division=0)), 4),
            'recall': round(float(recall_score(y_true, pred, zero_division=0)), 4),
            'f1': round(float(f1_score(y_true, pred, zero_division=0)), 4),
            'flagged_pct': round(float(pred.mean() * 100.0), 1),
            'confusion_matrix': confusion_matrix(y_true, pred).tolist(),
        }

    return {
        'num_records': int(len(y_true)),
        'delayed_count': int(y_true.sum()),
        'delayed_ratio': round(float(y_true.mean()), 4),
        'roc_auc': round(float(roc_auc_score(y_true, probs)), 4),
        'pr_auc': round(float(average_precision_score(y_true, probs)), 4),
        'mean_predicted_prob': round(float(probs.mean()), 4),
        'threshold_0_50': at_thr(0.50),
        'threshold_0_35': at_thr(0.35),
        'threshold_0_25': at_thr(0.25),
    }


def evaluate_two_step_chronological(
    df_raw: pd.DataFrame,
    opened_dt: pd.Series | None = None,
    cutoff: str = '2016-05-01',
    write_outputs: bool = True,
) -> dict:
    """Kiểm chứng 2 giai đoạn theo thời gian thực:
    - Bước 1: Dữ liệu giai đoạn gốc (< 01/05/2016) tách 80% Train (kèm 5-Fold CV) / 20% Test nội bộ.
    - Bước 2: Áp dụng trực tiếp lên dữ liệu mới phát sinh về sau (>= 01/05/2016) cho cả 3 mô hình.
    """
    if opened_dt is None:
        opened_dt = _load_opened_datetimes()
    if opened_dt is not None and len(opened_dt) == len(df_raw):
        old_mask = (opened_dt < pd.Timestamp(cutoff)).to_numpy()
    else:
        old_mask = df_raw['open_month'].isin([1, 2, 3, 4]).to_numpy()
    new_mask = ~old_mask

    df_feat = add_time_features(df_raw)
    X_all = df_feat[CAT_COLS + NUM_COLS]
    y_all = df_raw['sla_violation']

    X_old, y_old = X_all[old_mask], y_all[old_mask]
    X_new, y_new = X_all[new_mask], y_all[new_mask]

    X_train, X_test20, y_train, y_test20 = train_test_split(
        X_old, y_old, test_size=0.20, random_state=42, stratify=y_old
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = [
        ('logistic_regression', 'Logistic Regression (C=0.3)', LogisticRegression(C=0.3, max_iter=1000, random_state=42), '-'),
        ('random_forest', 'Random Forest (100 cây)', RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1), '--'),
        ('decision_tree', 'Decision Tree (depth=10)', DecisionTreeClassifier(criterion='gini', max_depth=10, random_state=42), '-.'),
    ]

    models_out = {}
    roc_holdout, roc_new = [], []
    rf_pipe = None
    for key, label, clf, style in candidates:
        pipe = build_model_pipeline(clf)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc')
        pipe.fit(X_train, y_train)
        p20 = pipe.predict_proba(X_test20)[:, 1]
        pnew = pipe.predict_proba(X_new)[:, 1]
        roc_holdout.append((label, p20, style))
        roc_new.append((label, pnew, style))
        if key == 'random_forest':
            rf_pipe = pipe

        models_out[key] = {
            'label': label,
            'cv_5fold_roc_auc_mean': round(float(cv_scores.mean()), 4),
            'cv_5fold_roc_auc_std': round(float(cv_scores.std()), 4),
            'internal_test_20pct': _compute_split_eval(y_test20, p20),
            'future_new_data': _compute_split_eval(y_new, pnew),
        }

    # Feature importance MDI từ Random Forest trên tập Train giai đoạn 1
    ohe_names = list(rf_pipe.named_steps['prep'].named_transformers_['cat'].get_feature_names_out(CAT_COLS))
    feat_names = ohe_names + NUM_COLS
    importances = pd.Series(rf_pipe.named_steps['clf'].feature_importances_, index=feat_names).sort_values(ascending=False)
    imp_df = pd.DataFrame({
        'feature': importances.index,
        'label': [format_feature_label(f) for f in importances.index],
        'importance': np.round(importances.values, 6),
        'importance_pct': np.round(importances.values * 100.0, 2),
    })

    result = {
        'cutoff_date': cutoff,
        'stage1_dataset': {
            'period': 'T2–T4/2016 (< 01/05/2016)',
            'total_n': int(len(X_old)),
            'train_80_n': int(len(X_train)),
            'test_20_n': int(len(X_test20)),
            'delayed_rate_pct': round(float(y_old.mean() * 100.0), 2),
        },
        'stage2_dataset': {
            'period': 'Dữ liệu mới (>= 01/05/2016)',
            'total_n': int(len(X_new)),
            'delayed_count': int(y_new.sum()),
            'delayed_rate_pct': round(float(y_new.mean() * 100.0), 2),
        },
        'models': models_out,
        'top_rf_importance': imp_df.head(10).to_dict(orient='records'),
    }

    if write_outputs:
        Path(EVAL_METRICS_JSON_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(EVAL_METRICS_JSON_PATH, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        imp_df.to_csv(FEATURE_IMPORTANCE_CSV_PATH, index=False, encoding='utf-8-sig')
        plot_roc_two_step_comparison(y_test20, roc_holdout, y_new, roc_new)
        plot_rf_feature_importance(imp_df)

    return result


def plot_roc_two_step_comparison(
    y_test20: pd.Series,
    roc_holdout: list,
    y_new: pd.Series,
    roc_new: list,
    out_path: str = str(FIGURES_DIR / 'roc_comparison.png'),
) -> None:
    """Vẽ đối chiếu đường cong ROC 2 giai đoạn: 20% Test nội bộ vs Dữ liệu mới tương lai."""
    palette = {'Logistic Regression (C=0.3)': '#1D5D8F', 'Random Forest (100 cây)': '#D68910', 'Decision Tree (depth=10)': '#7F8C8D'}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)
    fig.suptitle(
        'Kiểm chứng 2 giai đoạn: Test nội bộ 20% (T2–T4/2016) vs Dữ liệu mới phát sinh (≥ 01/05/2016)',
        fontsize=12.5, fontweight='bold', color='#222222', y=0.98
    )

    for ax, y_t, curves, label_prefix in [
        (ax1, y_test20, roc_holdout, 'Bước 1: 20% Test nội bộ'),
        (ax2, y_new, roc_new, 'Bước 2: Dữ liệu mới tương lai'),
    ]:
        n_str = f'{len(y_t):,}'.replace(',', '.')
        title = f'{label_prefix} (n = {n_str}, trễ {y_t.mean()*100:.1f}%)'
        for label, probs, style in curves:
            fpr, tpr, _ = roc_curve(y_t, probs)
            auc_v = roc_auc_score(y_t, probs)
            ax.plot(fpr, tpr, linestyle=style, linewidth=2.2, color=palette.get(label, '#1D5D8F'), label=f'{label} (AUC = {auc_v:.4f})')
        ax.plot([0, 1], [0, 1], ':', color='#888888', linewidth=1.1, label='Ngẫu nhiên (0.5000)')
        ax.set_title(title, fontsize=10.8, fontweight='bold', pad=8)
        ax.set_xlabel('False Positive Rate (Cảnh báo giả)', fontsize=9.8)
        ax.set_ylabel('True Positive Rate (Recall)', fontsize=9.8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=8.8, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_rf_feature_importance(
    imp_df: pd.DataFrame,
    out_path: str = str(FIGURES_DIR / 'feature_importance.png'),
) -> None:
    """Vẽ Top 10 đặc trưng quan trọng nhất theo Random Forest MDI để đối chiếu chéo với Logistic Beta."""
    top10 = imp_df.head(10).sort_values('importance_pct', ascending=True)
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=180)
    bars = ax.barh(top10['label'], top10['importance_pct'], color='#0F62FE', height=0.62, edgecolor='#222222', linewidth=0.6)
    ax.set_title('Top 10 đặc trưng quan trọng nhất theo Random Forest MDI (Giai đoạn Train T2–T4/2016)', fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel('Độ quan trọng đặc trưng MDI (%)', fontsize=10)
    ax.set_xlim(0, float(top10['importance_pct'].max()) * 1.22)
    ax.grid(axis='x', alpha=0.3)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, top10['importance_pct']):
        ax.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f'{val:.2f}%', va='center', fontsize=9.2, fontweight='bold', color='#222222')
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ==============================================================================
# KHỐI 6: PHÂN TÍCH MÔ TẢ MỞ RỘNG (EDA SUMMARY, HISTOGRAM, HEATMAP, BOXPLOT)
# ==============================================================================
def run_extended_eda(df_raw: pd.DataFrame, opened_dt: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy EDA toàn diện (so sánh Cũ vs Mới, Histogram, Tỷ lệ nhóm, Heatmap tương quan Pearson)."""
    if opened_dt is None:
        opened_dt = _load_opened_datetimes()
    old_mask = (opened_dt < pd.Timestamp('2016-05-01')).to_numpy() if (opened_dt is not None and len(opened_dt) == len(df_raw)) else df_raw['open_month'].isin([1, 2, 3, 4]).to_numpy()

    eda_cols = ['resolution_time_hours', 'reassignment_count', 'reopen_count', 'open_hour', 'open_dayofweek']
    summary_rows = []
    for ds_label, sub_df in [
        ('all_24918', df_raw),
        ('stage1_feb_apr_2016', df_raw[old_mask]),
        ('stage2_may_2016_plus', df_raw[~old_mask]),
    ]:
        for col in eda_cols:
            s = pd.to_numeric(sub_df[col], errors='coerce').dropna()
            q1, med, q3 = float(s.quantile(0.25)), float(s.quantile(0.50)), float(s.quantile(0.75))
            summary_rows.append({
                'dataset': ds_label,
                'feature': col,
                'count': int(len(s)),
                'missing': int(sub_df[col].isna().sum()),
                'mean': round(float(s.mean()), 3),
                'std': round(float(s.std(ddof=1)), 3),
                'min': round(float(s.min()), 3),
                'q1_25pct': round(q1, 3),
                'median_50pct': round(med, 3),
                'q3_75pct': round(q3, 3),
                'iqr': round(q3 - q1, 3),
                'max': round(float(s.max()), 3),
                'skewness': round(float(s.skew()), 3),
                'kurtosis': round(float(s.kurtosis()), 3),
            })
    summary_df = pd.DataFrame(summary_rows)
    EDA_SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(EDA_SUMMARY_CSV_PATH, index=False, encoding='utf-8-sig')

    # 1. Biểu đồ eda_distribution.png (Phân bố Log10 thời gian xử lý & Giờ mở ticket)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.suptitle(f'Phân tích mô tả phân phối dữ liệu ({len(df_raw):,} ticket)'.replace(',', '.'), fontsize=12.5, fontweight='bold', y=0.98)

    log_h = np.log10(df_raw['resolution_time_hours'].clip(lower=0) + 1.0)
    ax1.hist(log_h, bins=28, color='#0F62FE', edgecolor='white', alpha=0.85)
    ax1.axvline(np.log10(df_raw['resolution_time_hours'].median() + 1.0), color='#D68910', linestyle='-.', linewidth=2.0, label=f"Median = {df_raw['resolution_time_hours'].median():.2f}h")
    ax1.axvline(np.log10(df_raw['resolution_time_hours'].mean() + 1.0), color='#C0392B', linestyle='--', linewidth=2.0, label=f"Mean = {df_raw['resolution_time_hours'].mean():.2f}h (Skew=7,11)")
    ax1.set_title('Phân bố thời gian xử lý Log10(giờ + 1)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('log10(resolution_time_hours + 1)', fontsize=9.8)
    ax1.set_ylabel('Số lượng ticket', fontsize=9.8)
    ax1.legend(fontsize=8.8)
    ax1.grid(alpha=0.25)

    h_on = df_raw.loc[df_raw['sla_violation'] == 0, 'open_hour']
    h_vi = df_raw.loc[df_raw['sla_violation'] == 1, 'open_hour']
    ax2.hist([h_on, h_vi], bins=np.arange(-0.5, 24.5, 1.0), stacked=True, color=['#4BB7D5', '#C0392B'], edgecolor='white', label=['Đúng hạn (y=0)', 'Vi phạm SLA (y=1)'])
    ax2.set_title('Phân bố giờ mở ticket (0–23h) theo trạng thái SLA', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Giờ mở ticket (open_hour)', fontsize=9.8)
    ax2.set_ylabel('Số lượng ticket', fontsize=9.8)
    ax2.set_xticks(range(0, 24, 2))
    ax2.legend(fontsize=8.8)
    ax2.grid(alpha=0.25)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES_DIR / 'eda_distribution.png', dpi=180)
    plt.close(fig)

    # 2. Biểu đồ eda_delay_by_category.png (Tỷ lệ trễ theo kênh tiếp nhận & Top 8 Category)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.suptitle('Phân tích mô tả tỷ lệ vi phạm SLA theo Kênh tiếp nhận & Nhóm sự cố', fontsize=12.5, fontweight='bold', y=0.98)

    ct = (df_raw.groupby('contact_type')['sla_violation'].agg(['count', 'mean']).sort_values('mean', ascending=False))
    bars1 = ax1.bar(ct.index, ct['mean'] * 100.0, color='#0F62FE', alpha=0.88, edgecolor='#222222', linewidth=0.7)
    ax1.set_title('Tỷ lệ trễ SLA theo Kênh tiếp nhận (contact_type)', fontsize=10.8, fontweight='bold')
    ax1.set_ylabel('Tỷ lệ trễ SLA (%)', fontsize=9.8)
    ax1.set_ylim(0, 82)
    ax1.grid(axis='y', alpha=0.3)
    for b, (_, r) in zip(bars1, ct.iterrows()):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{r['mean']*100:.1f}%\n(n={int(r['count'])})", ha='center', fontsize=8.5, fontweight='bold')

    top_cats = df_raw['category'].value_counts().head(8).index
    cat_df = df_raw[df_raw['category'].isin(top_cats)].groupby('category')['sla_violation'].agg(['count', 'mean']).sort_values('mean', ascending=True)
    bars2 = ax2.barh(cat_df.index, cat_df['mean'] * 100.0, color='#1F618D', alpha=0.9, edgecolor='#222222', linewidth=0.7)
    ax2.set_title('Tỷ lệ trễ SLA tại Top 8 Category có số lượng lớn nhất', fontsize=10.8, fontweight='bold')
    ax2.set_xlabel('Tỷ lệ trễ SLA (%)', fontsize=9.8)
    ax2.set_xlim(0, 72)
    ax2.grid(axis='x', alpha=0.3)
    for b, (_, r) in zip(bars2, cat_df.iterrows()):
        ax2.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{r['mean']*100:.1f}% (n={int(r['count'])})", va='center', fontsize=8.5, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES_DIR / 'eda_delay_by_category.png', dpi=180)
    plt.close(fig)

    # 3. Ma trận tương quan Pearson Heatmap (t=0 features + biến hậu kiểm để đối chứng)
    corr_df = pd.DataFrame({
        'sla_violation': df_raw['sla_violation'],
        'is_peak_q1': (df_raw['open_month'] <= 3).astype(int),
        'is_self_or_email': df_raw['contact_type'].isin(['Self service', 'Email']).astype(int),
        'is_unknown_symptom': (df_raw['u_symptom'] == 'Unknown_Symptom').astype(int),
        'is_high_risk_cat': df_raw['category'].isin(HIGH_RISK_CATS).astype(int),
        'open_hour': df_raw['open_hour'],
        'open_dayofweek': df_raw['open_dayofweek'],
        'reassignment_count': df_raw['reassignment_count'],
        'log10_res_hours': np.log10(df_raw['resolution_time_hours'].clip(lower=0) + 1.0),
    })
    corr_mat = corr_df.corr().round(3)
    target_corr = corr_mat['sla_violation'].drop('sla_violation').to_frame('pearson_r')
    target_corr['abs_r'] = target_corr['pearson_r'].abs()
    target_corr = target_corr.sort_values('abs_r', ascending=False).reset_index().rename(columns={'index': 'feature'})
    target_corr.to_csv(EDA_CORR_CSV_PATH, index=False, encoding='utf-8-sig')

    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=180)
    im = ax.imshow(corr_mat.values, cmap='coolwarm', vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Hệ số tương quan Pearson (r)')
    labels = [
        'sla_violation (Nhãn)', 'is_peak_q1 (T1–T3)', 'self_service/email',
        'unknown_symptom', 'high_risk_cat', 'open_hour', 'open_dayofweek',
        'reassignment (hậu kiểm)', 'log10_hours (hậu kiểm)',
    ]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_mat.values[i, j]
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=('white' if abs(val) > 0.45 else 'black'), fontsize=8.2)
    ax.set_title('Ma trận tương quan Pearson (Đặc trưng t=0, biến hậu kiểm & nhãn SLA)', fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'eda_correlation_heatmap.png', dpi=180)
    plt.close(fig)

    # 4. Box Plot thuần EDA cho thời gian xử lý Log10 (tách biệt hẳn phần mô hình, dùng cho Slide 7)
    t_all = np.log10(df_raw['resolution_time_hours'].clip(lower=0) + 1.0)
    t_on = np.log10(df_raw.loc[df_raw['sla_violation'] == 0, 'resolution_time_hours'].clip(lower=0) + 1.0)
    t_vi = np.log10(df_raw.loc[df_raw['sla_violation'] == 1, 'resolution_time_hours'].clip(lower=0) + 1.0)
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=180)
    bp = ax.boxplot(
        [t_all, t_on, t_vi],
        tick_labels=[
            f"Toàn tập\nMed={df_raw['resolution_time_hours'].median():.1f}h",
            f"Đúng hạn (y=0)\nMed={df_raw.loc[df_raw['sla_violation']==0,'resolution_time_hours'].median():.2f}h",
            f"Vi phạm SLA (y=1)\nMed={df_raw.loc[df_raw['sla_violation']==1,'resolution_time_hours'].median():.1f}h",
        ],
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker='o', markersize=2.5, alpha=0.22, markeredgecolor='#555555'),
        medianprops=dict(color='#111111', linewidth=2.2),
    )
    for box, col in zip(bp['boxes'], ['#E2E8F0', '#AED6F1', '#F5B7B1']):
        box.set_facecolor(col)
    ax.set_title('Box Plot thời gian xử lý Log10(giờ + 1) & Ngoại lai 1,5×IQR', fontsize=12, fontweight='bold', pad=10)
    ax.set_ylabel('log10(resolution_time_hours + 1)', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'eda_boxplot_log10.png', dpi=180)
    plt.close(fig)

    return summary_df, target_corr


def evaluate_time_split(df_raw: pd.DataFrame, two_step: dict | None = None) -> dict:
    """Trích thông số kiểm chứng Out-of-time chuẩn từ mốc duy nhất 01/05/2016 (sạch hoàn toàn năm 2017)."""
    res = two_step if two_step is not None else evaluate_two_step_chronological(df_raw, write_outputs=False)
    s1 = res['stage1_dataset']
    lr_fut = res['models']['logistic_regression']['future_new_data']
    return {
        'cutoff': res['cutoff_date'],
        'train_n': int(s1['train_80_n']),
        'stage1_total_n': int(s1['total_n']),
        'test_n': int(lr_fut['num_records']),
        'roc_auc': lr_fut['roc_auc'],
        'pr_auc': lr_fut['pr_auc'],
        'pred_mean_pct': round(lr_fut['mean_predicted_prob'] * 100.0, 1),
        'actual_mean_pct': round(lr_fut['delayed_ratio'] * 100.0, 1),
        'acc_50': lr_fut['threshold_0_50']['accuracy'],
        'rec_35': lr_fut['threshold_0_35']['recall'],
        'f1_35': lr_fut['threshold_0_35']['f1'],
        'rec_25': lr_fut['threshold_0_25']['recall'],
        'f1_25': lr_fut['threshold_0_25']['f1'],
        'flagged_25_pct': lr_fut['threshold_0_25']['flagged_pct'],
    }


# ==============================================================================
# KHỐI 7: ĐỐI CHIẾU MÔ HÌNH, KỊCH BẢN BÁN CẤU TRÚC (WHAT-IF) & HÀM MAIN
# ==============================================================================
def compute_descriptive_stats(values: pd.Series | np.ndarray) -> dict:
    """Tính đầy đủ bộ chỉ số thống kê mô tả: Mean, Std, Skewness, Tứ phân vị Q0..Q4, IQR và Ngoại lai 1.5*IQR."""
    series = pd.to_numeric(pd.Series(values), errors='coerce').dropna()
    if len(series) == 0:
        return {}

    q0, q1, q2, q3, q4 = [float(v) for v in series.quantile([0.0, 0.25, 0.5, 0.75, 1.0])]
    iqr = q3 - q1
    out_low = q1 - 1.5 * iqr
    out_high = q3 + 1.5 * iqr
    out_mask = (series < out_low) | (series > out_high)
    out_count = int(out_mask.sum())

    return {
        'n': int(len(series)),
        'mean': round(float(series.mean()), 4),
        'std': round(float(series.std(ddof=1)), 4),
        'skewness': round(float(series.skew()), 4),
        'min': round(q0, 4),
        'q1': round(q1, 4),
        'median': round(q2, 4),
        'q3': round(q3, 4),
        'max': round(q4, 4),
        'range': round(q4 - q0, 4),
        'iqr': round(iqr, 4),
        'quartile_deviation': round(iqr / 2.0, 4),
        'outlier_low': round(out_low, 4),
        'outlier_high': round(out_high, 4),
        'outlier_count': out_count,
        'outlier_pct': round(out_count / len(series) * 100.0, 2),
    }


def build_histogram_data(probs_0: np.ndarray, probs_1: np.ndarray, bin_width: float = 0.10) -> list[dict]:
    """Tính phân phối tần suất (%) theo từng khoảng chia bin để vẽ Histogram và Đa giác tần số."""
    allowed = (0.05, 0.10, 0.20)
    bw = min(allowed, key=lambda x: abs(x - float(bin_width)))
    edges = np.round(np.arange(0.0, 1.0 + bw * 0.5, bw), 4)
    edges[-1] = 1.0001

    c0, _ = np.histogram(probs_0, bins=edges)
    c1, _ = np.histogram(probs_1, bins=edges)
    n0 = max(1, len(probs_0))
    n1 = max(1, len(probs_1))

    rows = []
    for idx in range(len(edges) - 1):
        lo = float(edges[idx])
        hi = min(1.0, float(edges[idx + 1]))
        mid = round((lo + hi) / 2.0, 4)
        cnt0, cnt1 = int(c0[idx]), int(c1[idx])
        rows.append({
            'label': f'{lo:.2f}–{hi:.2f}',
            'lo': lo,
            'hi': hi,
            'mid': mid,
            'count_0': cnt0,
            'count_1': cnt1,
            'pct_0': round(cnt0 / n0 * 100.0, 2),
            'pct_1': round(cnt1 / n1 * 100.0, 2),
        })
    return rows


def compare_candidate_models(df_raw: pd.DataFrame) -> list[dict]:
    """Đối chiếu Logistic Regression (C=0.3) với Decision Tree và Random Forest trên cùng đặc trưng & tập chia."""
    df_feat = add_time_features(df_raw)
    X = df_feat[CAT_COLS + NUM_COLS]
    y = df_raw['sla_violation']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = [
        (
            'Logistic Regression (L2, C=0.3, lbfgs)',
            LogisticRegression(C=0.3, max_iter=1000, random_state=42),
            'Cao — Khớp hiệu chuẩn [90–99%) đạt 94,5% vs 93,9%; đọc trực tiếp Beta/Odds Ratio từng nguyên nhân gốc',
            'ĐƯỢC CHỌN: Hiệu chuẩn xác suất sát thực tế nhất, vượt Decision Tree rõ rệt và cho phép mô phỏng counterfactual X→X\'.',
        ),
        (
            'Decision Tree (criterion=gini, max_depth=10)',
            DecisionTreeClassifier(criterion='gini', max_depth=10, random_state=42),
            'Trung bình — Luật cây trực quan nhưng dễ phân mảnh xác suất trên không gian one-hot nhiều chiều',
            'Đối chứng: AUC và Recall@0.35 thấp hơn Logistic Regression.',
        ),
        (
            'Random Forest (n_estimators=100, max_depth=15)',
            RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
            'Thấp hơn — Ensemble 100 cây nên không có hệ số Beta định hướng trực tiếp từng đặc trưng',
            'Đối chứng: AUC nhỉnh nhẹ nhưng kém minh bạch khi giải trình hướng can thiệp từng feature.',
        ),
    ]

    results = []
    for name, clf, explainability, note in candidates:
        pipe = build_model_pipeline(clf)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        elapsed = time.perf_counter() - t0

        m50 = evaluate_at_threshold(y_test, prob, 0.50)
        m35 = evaluate_at_threshold(y_test, prob, 0.35)
        results.append({
            'model_name': name,
            'roc_auc': round(float(roc_auc_score(y_test, prob)), 4),
            'acc_50': round(float(m50['accuracy']), 4),
            'prec_50': round(float(m50['precision']), 4),
            'rec_50': round(float(m50['recall']), 4),
            'f1_50': round(float(m50['f1']), 4),
            'prec_35': round(float(m35['precision']), 4),
            'rec_35': round(float(m35['recall']), 4),
            'f1_35': round(float(m35['f1']), 4),
            'fit_time_s': round(float(elapsed), 3),
            'explainability': explainability,
            'note': note,
            'is_selected': 'Logistic Regression' in name,
        })
    return results


def evaluate_what_if_scenarios(
    test_df: pd.DataFrame,
    red_thr: float = 0.55,
    yellow_thr: float = 0.35,
    capacity_limit: int = 450,
    budget_million: float = 120.0,
    effect_pct: float = 45.0,
    model: Pipeline | None = None,
    X_test: pd.DataFrame | None = None,
    top_known_symptom: str = 'Symptom 491',
) -> dict:
    """
    Mô phỏng 4 kịch bản can thiệp BÁN CẤU TRÚC tại đúng thời điểm mở ticket (t = 0):
    - KHÔNG dùng biến hậu kiểm (reassignment_count) để lọc danh sách ở t = 0.
    - Kết hợp song song: (1) Tác động đo trực tiếp từ mô hình ML (X -> X' qua predict_proba)
      và (2) Giả định hiệu quả can thiệp quy trình do Quản lý tự nhập.
    """
    prob_col = 'xac_suat_vi_pham_SLA'
    total_n = len(test_df)
    base_violations = int(test_df['sla_violation'].sum())
    base_rate = round(base_violations / total_n * 100.0, 2) if total_n else 0.0

    unit_direct_cost = 0.20      # Giả định minh họa: 0.20 triệu VNĐ / ca can thiệp trực tiếp
    unit_guardrail_cost = 0.06   # Giả định minh họa: 0.06 triệu VNĐ / ca chuẩn hóa định tuyến t=0
    reform_fixed_cost = 35.0     # Giả định minh họa: 35 triệu VNĐ chuẩn hóa form Self-service / Email

    budget_slots = int(max(0.0, budget_million) / unit_direct_cost)
    effective_slots = max(1, min(int(capacity_limit), budget_slots))
    eff_direct = max(0.05, min(0.85, float(effect_pct) / 100.0))
    eff_guardrail = max(0.05, eff_direct * 0.72)

    red_mask = test_df[prob_col] >= red_thr
    yellow_mask = (test_df[prob_col] >= yellow_thr) & (test_df[prob_col] < red_thr)

    red_df = test_df[red_mask].sort_values(prob_col, ascending=False)
    yellow_df = test_df[yellow_mask].sort_values(prob_col, ascending=False)

    # Kịch bản A: Phản ví dụ - Dồn lực trực tiếp vào toàn bộ tầng Đỏ không kiểm soát trần công suất
    a_target = len(red_df)
    a_covered = min(a_target, effective_slots)
    a_overflow = max(0, a_target - effective_slots)
    a_covered_viol = int(red_df.iloc[:a_covered]['sla_violation'].sum()) if a_covered else 0
    a_prevented_gross = int(round(a_covered_viol * eff_direct))
    # Nếu vượt trần năng lực, việc rút người từ đội phổ thông (VD: Group 70) làm chậm theo nhóm Vàng (ngoài ngưỡng)
    a_flank_exposed = int(yellow_df['sla_violation'].sum()) if a_overflow > 0 else 0
    a_flank_added_delay = int(round(min(a_overflow, len(yellow_df)) * 0.14)) if a_overflow > 0 else 0
    a_net_prevented = max(0, a_prevented_gross - a_flank_added_delay)
    a_cost = round(a_covered * unit_direct_cost, 1)

    # Kịch bản B (Thuần t = 0): Định tuyến thẳng ngay từ lúc mở với Category / Subcategory rủi ro gốc cao
    b_mask = (test_df[prob_col] >= yellow_thr) & (
        test_df['category'].isin(HIGH_RISK_CATS) | test_df['subcategory'].isin(HIGH_RISK_SUBS)
    )
    b_df = test_df[b_mask].sort_values(prob_col, ascending=False)
    b_affordable = min(len(b_df), int(max(0.0, budget_million) / unit_guardrail_cost))
    b_viol_in_scope = int(b_df.iloc[:b_affordable]['sla_violation'].sum()) if b_affordable else 0
    b_prevented = int(round(b_viol_in_scope * eff_guardrail))
    b_cost = round(b_affordable * unit_guardrail_cost, 1)
    b_overflow = max(0, len(b_df) - b_affordable)
    b_hist_reassign_pct = round(float((b_df['reassignment_count'] >= 2).mean() * 100.0), 1) if len(b_df) else 0.0

    # Kịch bản C (Thuần t = 0 + Đo Counterfactual trực tiếp bằng Mô hình ML):
    # Sửa kênh Self service / Email -> Phone & chuẩn hóa Unknown_Symptom -> Symptom 491
    c_mask = test_df['contact_type'].isin(['Self service', 'Email']) | (
        (test_df[prob_col] >= yellow_thr) & (test_df['u_symptom'] == 'Unknown_Symptom')
    )
    c_df = test_df[c_mask]
    c_can_fund = budget_million >= reform_fixed_cost

    c_model_delta = 0.0
    c_red_drop = 0
    if model is not None and X_test is not None:
        x_cf = X_test.copy()
        orig_p = test_df[prob_col].to_numpy()
        mod_c_mask = test_df['contact_type'].isin(['Self service', 'Email']) | (test_df['u_symptom'] == 'Unknown_Symptom')
        x_cf.loc[test_df['contact_type'].isin(['Self service', 'Email']), 'contact_type'] = 'Phone'
        x_cf.loc[test_df['u_symptom'] == 'Unknown_Symptom', 'u_symptom'] = top_known_symptom
        new_p = model.predict_proba(x_cf)[:, 1]
        c_model_delta = round(float(max(0.0, (orig_p[mod_c_mask] - new_p[mod_c_mask]).sum())), 1)
        c_red_drop = int(max(0, (orig_p >= red_thr).sum() - (new_p >= red_thr).sum()))

    c_viol_in_scope = int(c_df['sla_violation'].sum()) if c_can_fund else 0
    c_prevented = int(round(c_model_delta + max(0.0, c_viol_in_scope * (eff_direct * 0.35)))) if c_can_fund else 0
    c_cost = reform_fixed_cost if c_can_fund else 0.0
    c_overflow = 0 if c_can_fund else len(c_df)

    # Kịch bản D (Thuần t = 0): Cân bằng trong trần công suất với nhóm 3 - Moderate & Checklist t=0
    d_mod_red_df = test_df[
        (test_df[prob_col] >= red_thr) & (test_df['priority'] == '3 - Moderate')
    ].sort_values(prob_col, ascending=False)
    d_direct_slots = min(len(d_mod_red_df), effective_slots)
    d_direct_cost = d_direct_slots * unit_direct_cost
    rem_budget = max(0.0, budget_million - d_direct_cost)

    d_direct_idx = set(d_mod_red_df.iloc[:d_direct_slots].index)
    d_direct_viol = int(d_mod_red_df.iloc[:d_direct_slots]['sla_violation'].sum()) if d_direct_slots else 0

    d_guard_pool = test_df[
        (test_df[prob_col] >= yellow_thr)
        & (~test_df.index.isin(d_direct_idx))
        & (
            test_df['category'].isin(HIGH_RISK_CATS)
            | test_df['subcategory'].isin(HIGH_RISK_SUBS)
            | (test_df['priority'] == '3 - Moderate')
        )
    ].sort_values(prob_col, ascending=False)
    d_guard_slots = min(len(d_guard_pool), int(rem_budget / unit_guardrail_cost))
    d_guard_viol = int(d_guard_pool.iloc[:d_guard_slots]['sla_violation'].sum()) if d_guard_slots else 0

    d_prevented = int(round(d_direct_viol * eff_direct + d_guard_viol * (eff_guardrail * 0.55)))
    d_cost = round(d_direct_cost + d_guard_slots * unit_guardrail_cost, 1)

    scenarios = [
        {
            'id': 'naive_push',
            'short_name': 'Kịch bản A: Đẩy ưu tiên thuần túy',
            'level': 'Tác nghiệp không giới hạn tải',
            'feature_link': f'Dồn lực mọi ticket Đỏ (P ≥ {red_thr:.2f}) không giới hạn tải',
            'model_counterfactual_note': 'Không đổi biến đầu vào X; dựa hoàn toàn vào dồn sức người.',
            'targeted_count': a_target,
            'covered_count': a_covered,
            'overflow_count': a_overflow,
            'flank_risk_count': a_flank_added_delay,
            'flank_exposed_pool': a_flank_exposed,
            'cost_million': a_cost,
            'model_delta_expected': 0.0,
            'prevented_violations': a_net_prevented,
            'remaining_violations': max(0, base_violations - a_net_prevented),
            'new_violation_rate_pct': round((base_violations - a_net_prevented) / total_n * 100.0, 2),
            'capacity_util_pct': round(a_covered / max(1, capacity_limit) * 100.0, 1),
            'verdict': (
                f'Vượt trần năng lực {a_overflow} ca → có nguy cơ rút quân làm chậm thêm ~{a_flank_added_delay} ca ở tầng Vàng (ngoài ngưỡng).'
                if a_overflow > 0 else 'Nằm trong trần công suất hiện tại, chưa xuất hiện tràn tải.'
            ),
            'badge': 'red' if a_overflow > 0 else 'blue',
        },
        {
            'id': 'routing_guard',
            'short_name': 'Kịch bản B: Định tuyến thẳng nhóm Cat/Subcat t=0',
            'level': 'Phân tuyến tác nghiệp (t=0)',
            'feature_link': 'Cat 41/34/33 & Subcat 43/220/305/249 (lọc thuần lúc mở, không leakage)',
            'model_counterfactual_note': f'Trong nhóm lọc thuần t=0 này, lịch sử ghi nhận {b_hist_reassign_pct}% từng bị chuyển tuyến ≥ 2 lần.',
            'targeted_count': len(b_df),
            'covered_count': b_affordable,
            'overflow_count': b_overflow,
            'flank_risk_count': 0,
            'flank_exposed_pool': 0,
            'cost_million': b_cost,
            'model_delta_expected': 0.0,
            'prevented_violations': b_prevented,
            'remaining_violations': max(0, base_violations - b_prevented),
            'new_violation_rate_pct': round((base_violations - b_prevented) / total_n * 100.0, 2),
            'capacity_util_pct': 0.0,
            'verdict': 'Định tuyến thẳng nhóm Category/Subcategory trễ cao (~80%) ngay lúc mở; 0 ca vượt tải, 0 ảnh hưởng nhóm khác.',
            'badge': 'blue',
        },
        {
            'id': 'channel_reform',
            'short_name': 'Kịch bản C: Cải tổ kênh Self-service/Email & Triệu chứng',
            'level': 'Chuẩn hóa đầu vào lúc tiếp nhận',
            'feature_link': f'Self-service/Email & Unknown_Symptom → {top_known_symptom}',
            'model_counterfactual_note': f'Mô hình (X→X\') đo giảm kỳ vọng -{c_model_delta} ca & rút {c_red_drop} ca khỏi tầng Đỏ; phần còn lại là giả định quy trình.',
            'targeted_count': len(c_df),
            'covered_count': len(c_df) if c_can_fund else 0,
            'overflow_count': c_overflow,
            'flank_risk_count': 0,
            'flank_exposed_pool': 0,
            'cost_million': c_cost,
            'model_delta_expected': c_model_delta,
            'prevented_violations': c_prevented,
            'remaining_violations': max(0, base_violations - c_prevented),
            'new_violation_rate_pct': round((base_violations - c_prevented) / total_n * 100.0, 2),
            'capacity_util_pct': 0.0,
            'verdict': (
                f'Đo được tác động thật từ mô hình (-{c_model_delta} ca kỳ vọng từ sửa X→X\') kết hợp cải thiện quy trình, không rút người ca trực.'
                if c_can_fund else f'Ngân sách chưa đủ mức tối thiểu {reform_fixed_cost:.0f} triệu cho gói cải tổ.'
            ),
            'badge': 'green' if c_can_fund else 'yellow',
        },
        {
            'id': 'balanced_budget',
            'short_name': 'Kịch bản D: Cân bằng 3-Moderate trong Trần công suất',
            'level': 'Điều phối tác nghiệp trong giới hạn ca trực',
            'feature_link': f'Trực tiếp {d_direct_slots} ca Moderate Đỏ + Checklist t=0 cho {d_guard_slots} ca Moderate',
            'model_counterfactual_note': 'Chọn thuần theo xếp hạng P(Y=1|X) lúc mở trong trần năng lực; giữ nguyên đội ngũ luồng Xanh (Group 70...).',
            'targeted_count': d_direct_slots + d_guard_slots,
            'covered_count': d_direct_slots + d_guard_slots,
            'overflow_count': 0,
            'flank_risk_count': 0,
            'flank_exposed_pool': 0,
            'cost_million': d_cost,
            'model_delta_expected': 0.0,
            'prevented_violations': d_prevented,
            'remaining_violations': max(0, base_violations - d_prevented),
            'new_violation_rate_pct': round((base_violations - d_prevented) / total_n * 100.0, 2),
            'capacity_util_pct': round(d_direct_slots / max(1, capacity_limit) * 100.0, 1),
            'verdict': 'Nằm gọn trong trần công suất & ngân sách minh họa; tập trung đúng phần lõi nhóm Moderate mà không làm chậm luồng Xanh.',
            'badge': 'green',
        },
    ]

    return {
        'inputs': {
            'red_thr': red_thr,
            'yellow_thr': yellow_thr,
            'capacity_limit': int(capacity_limit),
            'budget_million': round(float(budget_million), 1),
            'effect_pct': round(float(effect_pct), 1),
            'effective_direct_slots': effective_slots,
            'unit_direct_cost': unit_direct_cost,
            'unit_guardrail_cost': unit_guardrail_cost,
            'reform_fixed_cost': reform_fixed_cost,
        },
        'baseline': {
            'total_tickets': total_n,
            'violations': base_violations,
            'violation_rate_pct': base_rate,
        },
        'scenarios': scenarios,
    }


def plot_descriptive_stats(
    df_raw: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    out_path: str = str(FIGURES_DIR / 'chart5_descriptive_boxplot_distribution.png'),
) -> None:
    """Vẽ phổ phân phối xác suất (Histogram + Đa giác tần số) và Box Plot thời gian xử lý (Log10)."""
    y_arr = y_test.to_numpy()
    p0 = y_prob[y_arr == 0]
    p1 = y_prob[y_arr == 1]

    bins = np.linspace(0.0, 1.0, 11)
    h0, edges = np.histogram(p0, bins=bins)
    h1, _ = np.histogram(p1, bins=bins)
    pct0 = h0 / len(p0) * 100.0
    pct1 = h1 / len(p1) * 100.0
    mids = (edges[:-1] + edges[1:]) / 2.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)
    fig.suptitle(
        'Thống kê mô tả theo bài giảng: Phổ xác suất rủi ro & Box Plot thời gian xử lý (Log10)',
        fontsize=13, fontweight='bold', color='#222222', y=0.98
    )

    w = 0.04
    ax1.bar(mids - w / 2, pct0, width=w, color='#1F618D', alpha=0.72, label=f'Đúng hạn (y=0, Median={np.median(p0):.2f})')
    ax1.bar(mids + w / 2, pct1, width=w, color='#C0392B', alpha=0.72, label=f'Vi phạm SLA (y=1, Median={np.median(p1):.2f})')
    ax1.plot(mids, pct0, color='#154360', marker='o', linewidth=1.8)
    ax1.plot(mids, pct1, color='#922B21', marker='s', linewidth=1.8)
    ax1.set_title('Histogram & Đa giác tần số P(Y=1|X) (bin = 0.10)', fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlabel('Xác suất dự đoán vi phạm SLA P(Y=1|X)', fontsize=10)
    ax1.set_ylabel('Tỷ trọng trong mỗi nhóm (%)', fontsize=10)
    ax1.grid(True, linestyle='-', alpha=0.3)
    ax1.legend(loc='upper right', fontsize=8.8)

    t0_log = np.log10(df_raw.loc[df_raw['sla_violation'] == 0, 'resolution_time_hours'].clip(lower=0) + 1.0)
    t1_log = np.log10(df_raw.loc[df_raw['sla_violation'] == 1, 'resolution_time_hours'].clip(lower=0) + 1.0)
    bp = ax2.boxplot(
        [t0_log, t1_log],
        tick_labels=['Đúng hạn (y=0)\nMed = 1,85h | IQR = 30,6h', 'Vi phạm SLA (y=1)\nMed = 212,0h | IQR = 289,1h'],
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker='o', markersize=2.5, alpha=0.25, markeredgecolor='#555555'),
        medianprops=dict(color='#111111', linewidth=2.2),
    )
    bp['boxes'][0].set_facecolor('#AED6F1')
    bp['boxes'][1].set_facecolor('#F5B7B1')
    ax2.set_title('Box Plot thời gian xử lý log10(giờ + 1) & ngoại lai 1,5×IQR', fontsize=11, fontweight='bold', pad=10)
    ax2.set_ylabel('log10(Thời gian xử lý + 1)', fontsize=10)
    ax2.set_ylim(-0.2, 4.55)
    ax2.grid(axis='y', linestyle='-', alpha=0.3)
    ax2.text(
        1.5, 4.38,
        'Toàn tập lệch dương mạnh (Skew = 7,11) · Mean = 177,3h >> Median = 25,8h',
        ha='center', va='top', fontsize=9, bbox=dict(boxstyle='round,pad=0.35', facecolor='#FFF9E6', edgecolor='#D68910')
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    # 1. NẠP DỮ LIỆU & HUẤN LUYỆN MÔ HÌNH
    bundle = load_and_train_model(str(CLEAN_DATA_PATH))
    df_raw = bundle['df_raw']
    df = bundle['df']
    X_test = bundle['X_test']
    y_test = bundle['y_test']
    y_prob = bundle['y_prob']
    coef_df = bundle['coef_df']

    print("=== 1. TỔNG QUAN DỮ LIỆU ===")
    print(f"Kích thước file dữ liệu sạch (clean_incident_data.csv): {bundle['clean_rows']} dòng x {bundle['clean_cols']} cột")
    print(f"Tập đặc trưng mô hình (cols_10 -> sin/cos + is_peak_q1): {df.shape[0]} dòng x {df.shape[1]} cột -> sinh {len(bundle['feature_names'])} chiều")
    print("Phân phối biến mục tiêu sla_violation (%):")
    print((df['sla_violation'].value_counts(normalize=True) * 100).round(2))

    # 2. ĐÁNH GIÁ HIỆU NĂNG MÔ HÌNH (CHIA 80/20 + KIỂM CHỨNG THỜI GIAN CHUẨN >= 01/05/2016)
    roc_auc = roc_auc_score(y_test, y_prob)
    res_50 = evaluate_at_threshold(y_test, y_prob, 0.50)
    res_35 = evaluate_at_threshold(y_test, y_prob, 0.35)
    opened_dt = _load_opened_datetimes()
    two_step = evaluate_two_step_chronological(df_raw, opened_dt=opened_dt, write_outputs=True)
    ts_res = evaluate_time_split(df_raw, two_step=two_step)

    print("\n=== 2. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ ===")
    print(f"ROC-AUC (chia 80/20): {roc_auc:.4f} | Out-of-time (>= 01/05/2016, n={ts_res['test_n']}): AUC={ts_res['roc_auc']:.4f}, Pred={ts_res['pred_mean_pct']}% vs Actual={ts_res['actual_mean_pct']}%, Rec@0.25={ts_res['rec_25']:.4f}")
    for res in (res_50, res_35):
        print(f"\n-- Ngưỡng {res['threshold']:.2f} --")
        print(f"Accuracy : {res['accuracy']:.4f}")
        print(f"Precision: {res['precision']:.4f}")
        print(f"Recall   : {res['recall']:.4f}")
        print(f"F1-Score : {res['f1']:.4f}")
        print(f"Confusion Matrix:\n{res['cm']}")
        print("Báo cáo phân loại chi tiết:")
        print(res['report'])

    # 3. PHÂN TÍCH HỆ SỐ BETA & ODDS RATIO
    print("=== 3. TOP 10 YẾU TỐ LÀM TĂNG NGUY CƠ VI PHẠM SLA (BETA DƯƠNG) ===")
    print(coef_df.head(10).to_string(index=False))
    print("\n=== 4. TOP 10 YẾU TỐ LÀM GIẢM NGUY CƠ VI PHẠM SLA (BETA ÂM) ===")
    print(coef_df.tail(10).sort_values('Beta').to_string(index=False))

    # 4. XUẤT DANH SÁCH CẢNH BÁO SỚM
    watchlist = build_watchlist(df_raw, X_test.index, y_prob)
    WATCHLIST_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    watchlist.to_csv(WATCHLIST_CSV_PATH, index=False, encoding='utf-8-sig')

    print("\n=== 5. THỐNG KÊ PHÂN TẦNG CẢNH BÁO SỚM ===")
    tier_summary = watchlist.groupby('muc_canh_bao').agg(
        so_ticket=('sla_violation', 'count'),
        ty_le_tap_test_pct=('sla_violation', lambda s: round(len(s) / len(watchlist) * 100, 2)),
        so_ca_tre=('sla_violation', 'sum'),
        ty_le_tre_thuc_te_pct=('sla_violation', lambda s: round(s.mean() * 100, 2)),
    )
    print(tier_summary.to_string())
    print(f"\nĐã xuất danh sách cảnh báo sớm ra file: {WATCHLIST_CSV_PATH}")

    # 5. ĐỐI CHIẾU 3 THUẬT TOÁN & KIỂM CHỨNG 2 GIAI ĐOẠN (80/20 NỘI BỘ -> TƯƠNG LAI >= 01/05/2016) & EDA MỞ RỘNG
    print("\n=== 6. ĐỐI CHIẾU THUẬT TOÁN TRÊN CÙNG ĐẶC TRƯNG & TẬP CHIA 80/20 ===")
    comp_df = pd.DataFrame(compare_candidate_models(df_raw))
    print(comp_df[['model_name', 'roc_auc', 'acc_50', 'f1_50', 'rec_35', 'f1_35', 'fit_time_s']].to_string(index=False))

    s1, s2 = two_step['stage1_dataset'], two_step['stage2_dataset']
    print(f"\n=== 7. KIỂM CHỨNG 2 GIAI ĐOẠN ({s1['period']} n={s1['total_n']} -> {s2['period']} n={s2['total_n']}, trễ {s2['delayed_rate_pct']}%) ===")
    for k, m in two_step['models'].items():
        i20, fut = m['internal_test_20pct'], m['future_new_data']
        print(
            f"- {m['label']}: 5-Fold CV={m['cv_5fold_roc_auc_mean']:.4f}±{m['cv_5fold_roc_auc_std']:.4f} | "
            f"Test20% AUC={i20['roc_auc']:.4f} PR={i20['pr_auc']:.4f} | "
            f"Mới AUC={fut['roc_auc']:.4f} PR={fut['pr_auc']:.4f} PredTB={fut['mean_predicted_prob']*100:.1f}%"
        )

    summary_df, corr_target_df = run_extended_eda(df_raw, opened_dt=opened_dt)
    print(f"Đã xuất báo cáo EDA & Kiểm chứng 2 bước: {EDA_SUMMARY_CSV_PATH}, {EVAL_METRICS_JSON_PATH}")

    print("\n=== 8. THỐNG KÊ MÔ TẢ THỜI GIAN XỬ LÝ & NGOẠI LAI (1.5xIQR) ===")
    for lbl, ser in [
        ('Xác suất dự đoán tập Test', pd.Series(y_prob)),
        ('Thời gian xử lý - Đúng hạn (y=0)', df_raw.loc[df_raw['sla_violation'] == 0, 'resolution_time_hours']),
        ('Thời gian xử lý - Vi phạm (y=1)', df_raw.loc[df_raw['sla_violation'] == 1, 'resolution_time_hours']),
    ]:
        st = compute_descriptive_stats(ser)
        print(f"- {lbl}: Mean={st['mean']}, Med={st['median']}, IQR={st['iqr']}, Skew={st['skewness']}, Outlier(1.5xIQR)={st['outlier_count']} ({st['outlier_pct']}%)")

    # 6. XUẤT TẤT CẢ BIỂU ĐỒ PNG VÀO reports/figures/
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_priority_paradox(df)
    plot_roc_and_threshold(y_test, y_prob)
    plot_beta_coefficients(coef_df)
    plot_operational_tiers(watchlist)
    plot_descriptive_stats(df_raw, y_test, y_prob)
    print(f"Đã xuất đầy đủ biểu đồ PNG (chart1..5, eda_*, roc_comparison, feature_importance) vào: {FIGURES_DIR}")


if __name__ == '__main__':
    main()
