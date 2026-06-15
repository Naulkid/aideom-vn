"""
src/utils.py
============
Hàm tiện ích chung cho toàn bộ app AIDEOM-VN: theme màu, helper Plotly,
khởi tạo sys.path, format số, v.v.
"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st


def setup_path():
    """Đảm bảo có thể `from src... import ...` từ pages/."""
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


# ─────────────────────────────────────────────────────────────────
# Bảng màu — đồng bộ dark theme (#FF6B6B primary)
# ─────────────────────────────────────────────────────────────────
COLORS = {
    "primary":   "#FF6B6B",
    "secondary": "#4ECDC4",
    "accent1":   "#FFD166",
    "accent2":   "#6A8EAE",
    "accent3":   "#A06CD5",
    "green":     "#06D6A0",
    "red":       "#EF476F",
    "gray":      "#6C757D",
    "bg":        "#0E1117",
    "panel":     "#1A1F2B",
}

PLOTLY_TEMPLATE = "plotly_dark"

QUALITATIVE_SEQ = [
    "#FF6B6B", "#4ECDC4", "#FFD166", "#6A8EAE",
    "#A06CD5", "#06D6A0", "#EF476F", "#118AB2",
]


def style_fig(fig: go.Figure, title: str = "", height: int = 450) -> go.Figure:
    """Áp dụng style dark đồng bộ cho mọi biểu đồ Plotly."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(size=12),
    )
    return fig


def fmt_num(x, decimals=2):
    """Định dạng số có dấu phân cách hàng nghìn."""
    try:
        return f"{x:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(x)


def page_header(title: str, subtitle: str = "", icon: str = "📊"):
    """Header chuẩn cho mỗi page."""
    st.markdown(f"## {icon} {title}")
    if subtitle:
        st.caption(subtitle)
    st.divider()


def section_note(text: str, kind: str = "info"):
    """Box nhận xét chính sách."""
    if kind == "info":
        st.info(text, icon="💡")
    elif kind == "success":
        st.success(text, icon="✅")
    elif kind == "warning":
        st.warning(text, icon="⚠️")
    else:
        st.error(text, icon="🚫")


def cobb_douglas(K, L, D, AI, H, A=1.0,
                 alpha=0.33, beta=0.42, gamma=0.10, delta=0.08, theta=0.07):
    """Hàm sản xuất Cobb-Douglas mở rộng: Y = A * K^a * L^b * D^g * AI^d * H^t."""
    return A * (np.asarray(K, dtype=float) ** alpha) \
             * (np.asarray(L, dtype=float) ** beta) \
             * (np.asarray(D, dtype=float) ** gamma) \
             * (np.asarray(AI, dtype=float) ** delta) \
             * (np.asarray(H, dtype=float) ** theta)


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
