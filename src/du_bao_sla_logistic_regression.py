"""
DỰ ÁN CUỐI KỲ: KHOA HỌC DỮ LIỆU (CSE3040)
Đề tài: Dự đoán và cảnh báo sớm nguy cơ vi phạm SLA nhằm hỗ trợ ra quyết định
        ở cấp Quản lý tác nghiệp trong dịch vụ CNTT.
Bài toán: Phân lớp nhị phân có xác suất + Hệ hỗ trợ ra quyết định bán cấu trúc.
Sinh viên: Nguyễn Duy Trường - MSV: 24110276
Thuật toán chính: Logistic Regression (C=0.3, mã hóa thời gian chu kỳ sin/cos + cao điểm T1-T3)
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from src.paths import CLEAN_DATA_PATH, FIGURES_DIR, RAW_DATA_PATH, WATCHLIST_CSV_PATH
except ImportError:
    from paths import CLEAN_DATA_PATH, FIGURES_DIR, RAW_DATA_PATH, WATCHLIST_CSV_PATH

plt.rcParams['font.sans-serif'] = ['Arial', 'Segoe UI', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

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


def evaluate_time_split(df_raw: pd.DataFrame) -> dict:
    """Kiểm chứng theo thời gian thực: Train Tháng 1–4, Test dự báo tương lai Tháng 5 (out-of-time)."""
    df_feat = add_time_features(df_raw)
    tr_mask = df_raw['open_month'].isin([1, 2, 3, 4])
    te_mask = df_raw['open_month'] == 5

    X_tr = df_feat.loc[tr_mask, CAT_COLS + NUM_COLS]
    y_tr = df_raw.loc[tr_mask, 'sla_violation']
    X_te = df_feat.loc[te_mask, CAT_COLS + NUM_COLS]
    y_te = df_raw.loc[te_mask, 'sla_violation']

    model = build_model_pipeline(LogisticRegression(C=0.3, max_iter=1000, random_state=42))
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    m35 = evaluate_at_threshold(y_te, prob, 0.35)
    m50 = evaluate_at_threshold(y_te, prob, 0.50)

    return {
        'train_n': int(tr_mask.sum()),
        'test_n': int(te_mask.sum()),
        'roc_auc': round(float(roc_auc_score(y_te, prob)), 4),
        'pred_mean_pct': round(float(prob.mean() * 100.0), 1),
        'actual_mean_pct': round(float(y_te.mean() * 100.0), 1),
        'acc_50': round(float(m50['accuracy']), 4),
        'rec_35': round(float(m35['recall']), 4),
        'f1_35': round(float(m35['f1']), 4),
    }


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

    # 2. ĐÁNH GIÁ HIỆU NĂNG MÔ HÌNH (CHIA 80/20 + KIỂM CHỨNG THEO THỜI GIAN T5)
    roc_auc = roc_auc_score(y_test, y_prob)
    res_50 = evaluate_at_threshold(y_test, y_prob, 0.50)
    res_35 = evaluate_at_threshold(y_test, y_prob, 0.35)
    ts_res = evaluate_time_split(df_raw)

    print("\n=== 2. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ ===")
    print(f"ROC-AUC (chia 80/20): {roc_auc:.4f} | Kiểm chứng thời gian (Train T1-T4 -> Test T5 n={ts_res['test_n']}): AUC={ts_res['roc_auc']:.4f}, Pred={ts_res['pred_mean_pct']}% vs Actual={ts_res['actual_mean_pct']}%")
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

    # 5. ĐỐI CHIẾU 3 THUẬT TOÁN & THỐNG KÊ MÔ TẢ & KỊCH BẢN t=0
    print("\n=== 6. ĐỐI CHIẾU THUẬT TOÁN TRÊN CÙNG ĐẶC TRƯNG & TẬP CHIA 80/20 ===")
    comp_df = pd.DataFrame(compare_candidate_models(df_raw))
    print(comp_df[['model_name', 'roc_auc', 'acc_50', 'f1_50', 'rec_35', 'f1_35', 'fit_time_s']].to_string(index=False))

    print("\n=== 7. THỐNG KÊ MÔ TẢ THỜI GIAN XỬ LÝ & NGOẠI LAI (1.5xIQR) ===")
    for lbl, ser in [
        ('Xác suất dự đoán tập Test', pd.Series(y_prob)),
        ('Thời gian xử lý - Đúng hạn (y=0)', df_raw.loc[df_raw['sla_violation'] == 0, 'resolution_time_hours']),
        ('Thời gian xử lý - Vi phạm (y=1)', df_raw.loc[df_raw['sla_violation'] == 1, 'resolution_time_hours']),
    ]:
        st = compute_descriptive_stats(ser)
        print(f"- {lbl}: Mean={st['mean']}, Med={st['median']}, IQR={st['iqr']}, Skew={st['skewness']}, Outlier(1.5xIQR)={st['outlier_count']} ({st['outlier_pct']}%)")

    # 6. XUẤT 5 BIỂU ĐỒ PNG
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_priority_paradox(df)
    plot_roc_and_threshold(y_test, y_prob)
    plot_beta_coefficients(coef_df)
    plot_operational_tiers(watchlist)
    plot_descriptive_stats(df_raw, y_test, y_prob)
    print(f"Đã xuất 5 biểu đồ PNG vào: {FIGURES_DIR}")


if __name__ == '__main__':
    main()
