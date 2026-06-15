"""
src/data_loader.py
===================
Tải dữ liệu thực Việt Nam 2020-2025 từ thư mục data/ với cache Streamlit.
Tất cả các trang (pages/) đều import từ đây — KHÔNG hardcode số liệu.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@st.cache_data(show_spinner=False)
def load_macro() -> pd.DataFrame:
    """vietnam_macro_2020_2025.csv — Vĩ mô 2020-2025 (GDP, FDI, xuất nhập khẩu, kinh tế số...)."""
    df = pd.read_csv(DATA_DIR / "vietnam_macro_2020_2025.csv")
    return df.sort_values("year").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_sectors() -> pd.DataFrame:
    """vietnam_sectors_2024.csv — 10 ngành kinh tế 2024."""
    return pd.read_csv(DATA_DIR / "vietnam_sectors_2024.csv")


@st.cache_data(show_spinner=False)
def load_regions() -> pd.DataFrame:
    """vietnam_regions_2024.csv — 6 vùng kinh tế - xã hội 2024."""
    return pd.read_csv(DATA_DIR / "vietnam_regions_2024.csv")


# ─────────────────────────────────────────────────────────────────
# Bảng 1.3 (PDF) — K, L, AI, H 2020-2025 — không có trong CSV macro
# nên cố định theo đúng đề bài (dùng chung cho Bài 1, 8...)
# ─────────────────────────────────────────────────────────────────
TABLE_1_3 = {
    "year":  [2020, 2021, 2022, 2023, 2024, 2025],
    "K":     [16500, 17800, 19600, 21300, 23500, 25900],   # vốn tích lũy, nghìn tỷ VND
    "L":     [53.6, 50.5, 51.7, 52.4, 52.9, 53.4],         # triệu lao động
    "AI":    [55.6, 60.2, 65.4, 67.0, 73.8, 80.1],         # nghìn DN số
    "H":     [24.1, 26.1, 26.2, 27.0, 28.4, 29.2],         # % LĐ qua đào tạo
}

# Hệ số hàm sản xuất Cobb-Douglas mở rộng (Mục 1.3, PDF)
CD_PARAMS = {"alpha": 0.33, "beta": 0.42, "gamma": 0.10, "delta": 0.08, "theta": 0.07}


@st.cache_data(show_spinner=False)
def get_table_1_3() -> pd.DataFrame:
    """Bảng dữ liệu K, L, D, AI, H, Y giai đoạn 2020-2025 (Bảng 1.3 PDF + macro CSV)."""
    macro = load_macro()
    df = pd.DataFrame(TABLE_1_3)
    df["Y"] = macro["GDP_trillion_VND"].values
    df["D"] = macro["digital_economy_share_GDP_pct"].values
    return df[["year", "Y", "K", "L", "D", "AI", "H"]]
