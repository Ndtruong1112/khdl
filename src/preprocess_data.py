"""
Tiền xử lý dữ liệu từ nhật ký sự cố gốc ServiceNow (141.712 × 36)
sang tập dữ liệu sạch 10 cột chuẩn hóa tại thời điểm mở ticket (24.918 × 10).
"""

from pathlib import Path
import pandas as pd

try:
    from src.paths import CLEAN_DATA_PATH, RAW_DATA_PATH
except ImportError:
    from paths import CLEAN_DATA_PATH, RAW_DATA_PATH

# ==============================================================================
# KHỐI 1: CẤU HÌNH GIÁ TRỊ MẶC ĐỊNH & DANH SÁCH CỘT HỢP LỆ TẠI t=0
# ==============================================================================
# Chỉ đọc đúng 9 biến có sẵn lúc mở ticket + nhãn made_sla; bỏ hoàn toàn cột hậu kiểm.
CAT_DEFAULTS = {
    'category': 'Unknown_Category',
    'subcategory': 'Unknown_Subcategory',
    'u_symptom': 'Unknown_Symptom',
    'priority': 'Unknown_Priority',
    'contact_type': 'Unknown_Contact',
    'location': 'Unknown_Location',
}
RAW_USE_COLS = ['number', *CAT_DEFAULTS.keys(), 'opened_at', 'made_sla']
OUTPUT_COLS = [*CAT_DEFAULTS.keys(), 'open_hour', 'open_dayofweek', 'open_month', 'sla_violation']


# ==============================================================================
# KHỐI 2: HÀM GỘP NHẬT KÝ SỰ KIỆN & CHỐNG RÒ RỈ TƯƠNG LAI
# ==============================================================================
def clean_raw_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Gộp nhật ký sự kiện theo ticket `number`, chống rò rỉ t=0 và xuất đúng 10 cột sạch."""
    if raw.empty:
        raise ValueError('Dữ liệu đầu vào rỗng, không thể tiền xử lý.')

    # Giữ bản ghi đầu tiên cho đặc trưng mở ticket (t=0) và trạng thái cuối cùng để chốt nhãn SLA
    grp = raw.groupby('number', sort=False)
    grp_known = raw.replace('?', pd.NA).groupby('number', sort=False)

    clean = pd.DataFrame({
        col: grp_known[col].first().fillna(fallback).reset_index(drop=True)
        for col, fallback in CAT_DEFAULTS.items()
    })

    opened_dt = pd.to_datetime(
        grp['opened_at'].first().reset_index(drop=True),
        format='%d/%m/%Y %H:%M',
        errors='raise',
    )
    clean['open_hour'] = opened_dt.dt.hour.astype('int64')
    clean['open_dayofweek'] = opened_dt.dt.dayofweek.astype('int64')
    clean['open_month'] = opened_dt.dt.month.astype('int64')
    clean['sla_violation'] = (grp['made_sla'].last().reset_index(drop=True) == False).astype('int64')
    return clean[OUTPUT_COLS]


# ==============================================================================
# KHỐI 3: CHẠY TIỀN XỬ LÝ, KIỂM TRA 0 NULL & XUẤT FILE CLEAN
# ==============================================================================
def run_preprocessing(
    raw_path: str = str(RAW_DATA_PATH),
    out_path: str = str(CLEAN_DATA_PATH),
) -> pd.DataFrame:
    """Đọc raw CSV, làm sạch về 10 cột chuẩn Slide 4, kiểm tra 0 null và lưu CSV."""
    raw = pd.read_csv(raw_path, usecols=RAW_USE_COLS, low_memory=False)
    clean = clean_raw_events(raw)
    assert int(clean.isna().sum().sum()) == 0, 'Tập clean vẫn còn giá trị null'

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_path, index=False)
    print(f'Đã tiền xử lý xong: {raw_path} ({len(raw):,} sự kiện -> {clean.shape[0]:,} ticket x {clean.shape[1]} cột)')
    print(f'Đã lưu file sạch: {out_path} | Null cells: {int(clean.isna().sum().sum())}')
    print('Phân phối sla_violation (%):')
    print((clean['sla_violation'].value_counts(normalize=True) * 100).round(2).to_string())
    return clean


if __name__ == '__main__':
    run_preprocessing()
