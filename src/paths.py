"""Khai báo tập trung toàn bộ đường dẫn tệp của dự án (chạy ổn định từ mọi thư mục làm việc)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / 'src'
TEMPLATES_DIR = SRC_DIR / 'templates'
STATIC_DIR = SRC_DIR / 'static'

RAW_DATA_PATH = BASE_DIR / 'data' / 'raw' / 'incident_event_log.csv'
CLEAN_DATA_PATH = BASE_DIR / 'data' / 'processed' / 'clean_incident_data.csv'
WATCHLIST_CSV_PATH = BASE_DIR / 'data' / 'outputs' / 'danh_sach_ticket_canh_bao_SLA.csv'

FIGURES_DIR = BASE_DIR / 'reports' / 'figures'
SLIDES_DIR = BASE_DIR / 'reports' / 'slides'
PRESENTATION_PDF_PATH = SLIDES_DIR / 'Representing Data Presentation.pdf'
