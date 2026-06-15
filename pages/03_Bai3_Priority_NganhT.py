"""
pages/03_Bai3_Priority_NganhT.py
====================================
Bài 3 — Tính chỉ số ưu tiên ngành Priorityᵢ cho 10 ngành Việt Nam.

Priorityᵢ = a1·Growth + a2·Productivity + a3·Spillover + a4·Export
            + a5·Employment + a6·AIReadiness - a7·Risk
(sau chuẩn hóa min-max [0,1], Risk được đảo dấu)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_sectors, load_macro
from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 3 — Chỉ số ưu tiên ngành", page_icon="📈", layout="wide")

page_header(
    "Bài 3 — Chỉ số ưu tiên ngành Priorityᵢ cho 10 ngành Việt Nam",
    "Min-max normalization, weighted scoring, sensitivity — Cấp độ DỄ",
    icon="📈",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"""
    Priority_i = a_1 \widetilde{Growth}_i + a_2 \widetilde{Prod}_i + a_3 \widetilde{Spill}_i
    + a_4 \widetilde{Export}_i + a_5 \widetilde{Emp}_i + a_6 \widetilde{AI}_i - a_7 \widetilde{Risk}_i
    """)
    st.markdown("Chuẩn hóa min-max về $[0,1]$:")
    st.latex(r"\tilde{x}_i = \frac{x_i - \min x}{\max x - \min x} \quad \text{(chỉ tiêu lợi ích)}")
    st.latex(r"\tilde{x}_i = \frac{\max x - x_i}{\max x - \min x} \quad \text{(chỉ tiêu rủi ro — đảo dấu)}")
    st.markdown(
        "Năng suất lao động $Productivity_i$ tính từ CSV: "
        "$Productivity_i = \\dfrac{\\%GDP_i \\times GDP_{2024}}{Labor_i}$ (tỷ VND/LĐ)."
    )
    st.caption("Nguồn: Mục 3.2-3.3, Đề bài cuối kì — Nghị quyết 57-NQ/TW.")

# ─────────────────────────────────────────────────────────────────
# Dữ liệu
# ─────────────────────────────────────────────────────────────────
sectors = load_sectors().copy()
macro = load_macro()
GDP_2024_TRILLION_VND = macro.loc[macro["year"] == 2024, "GDP_trillion_VND"].values[0]
GDP_2024_BILLION = GDP_2024_TRILLION_VND * 1000  # nghìn tỷ -> tỷ VND

sectors["productivity"] = (sectors["gdp_share_2024_pct"] / 100 * GDP_2024_BILLION) / sectors["labor_million"]

COLS_GOOD = {
    "growth_rate_2024_pct": "Tăng trưởng (%)",
    "productivity": "Năng suất (tỷ VND/LĐ)",
    "spillover_coef_0_1": "Lan tỏa (0-1)",
    "export_billion_USD": "Xuất khẩu (tỷ USD)",
    "labor_million": "Việc làm (tr.LĐ)",
    "ai_readiness_0_100": "AI Readiness",
}
COL_RISK = "automation_risk_pct"


def norm_good(s):
    return (s - s.min()) / (s.max() - s.min())


def norm_bad(s):
    return (s.max() - s) / (s.max() - s.min())


X_good = sectors[list(COLS_GOOD.keys())].apply(norm_good)
X_good.columns = list(COLS_GOOD.values())
X_risk_inv = norm_bad(sectors[COL_RISK])

# ─────────────────────────────────────────────────────────────────
# Sidebar — trọng số
# ─────────────────────────────────────────────────────────────────
DEFAULT_W = {"Tăng trưởng (%)": 0.15, "Năng suất (tỷ VND/LĐ)": 0.15, "Lan tỏa (0-1)": 0.20,
              "Xuất khẩu (tỷ USD)": 0.15, "Việc làm (tr.LĐ)": 0.10, "AI Readiness": 0.20, "Risk": 0.15}

with st.sidebar:
    st.markdown("### ⚙️ Bộ trọng số chính sách")
    preset = st.radio("Chọn bộ trọng số", ["Mặc định", "Định hướng tăng trưởng", "Định hướng bao trùm", "Tự chỉnh"], index=0)

    if preset == "Mặc định":
        w = DEFAULT_W.copy()
    elif preset == "Định hướng tăng trưởng":
        w = {"Tăng trưởng (%)": 0.25, "Năng suất (tỷ VND/LĐ)": 0.20, "Lan tỏa (0-1)": 0.10,
             "Xuất khẩu (tỷ USD)": 0.25, "Việc làm (tr.LĐ)": 0.05, "AI Readiness": 0.10, "Risk": 0.05}
    elif preset == "Định hướng bao trùm":
        w = {"Tăng trưởng (%)": 0.05, "Năng suất (tỷ VND/LĐ)": 0.10, "Lan tỏa (0-1)": 0.20,
             "Xuất khẩu (tỷ USD)": 0.05, "Việc làm (tr.LĐ)": 0.25, "AI Readiness": 0.10, "Risk": 0.25}
    else:
        w = {}
        for k, v in DEFAULT_W.items():
            w[k] = st.slider(f"a — {k}", 0.0, 0.5, v, 0.01)

    total_w = sum(w.values())
    st.caption(f"Tổng trọng số hiện tại = {total_w:.2f}")

    st.divider()
    a6_test = st.slider("Độ nhạy a₆ (AI Readiness) — câu 3.4.3", 0.05, 0.40, w.get("AI Readiness", 0.20), 0.05)

# ─────────────────────────────────────────────────────────────────
# Câu 3.4.1 — Ma trận chuẩn hóa
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 3.4.1 — Ma trận chuẩn hóa min-max")

X_disp = X_good.copy()
X_disp["Risk (đảo dấu)"] = X_risk_inv
X_disp.index = sectors["sector_name_en"]

st.dataframe(X_disp.style.format(precision=3).background_gradient(cmap="RdYlGn", axis=0), use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 3.4.2 — Tính Priority & xếp hạng
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 3.4.2 — Chỉ số Priority & xếp hạng 10 ngành")


def compute_priority(weights):
    priority = np.zeros(len(sectors))
    for k, v in weights.items():
        if k == "Risk":
            priority -= v * X_risk_inv.values
        else:
            priority += v * X_good[k].values
    return priority


priority = compute_priority(w)
df_rank = pd.DataFrame({
    "Ngành": sectors["sector_name_en"],
    "Priority": priority,
}).sort_values("Priority", ascending=False).reset_index(drop=True)
df_rank.index = df_rank.index + 1

fig1 = go.Figure(go.Bar(
    x=df_rank["Priority"], y=df_rank["Ngành"], orientation="h",
    marker_color=QUALITATIVE_SEQ[0],
    text=[f"{v:.3f}" for v in df_rank["Priority"]], textposition="outside",
))
fig1.update_yaxes(autorange="reversed")
fig1 = style_fig(fig1, "Xếp hạng Priority — 10 ngành (trọng số hiện tại)", height=480)
fig1.update_xaxes(title="Priority")
st.plotly_chart(fig1, use_container_width=True)

top3 = df_rank.head(3)["Ngành"].tolist()
section_note(
    f"Ba ngành ưu tiên hàng đầu: **{', '.join(top3)}**. "
    f"Các ngành này có lan tỏa công nghệ cao, AI readiness tốt và rủi ro tự động hóa "
    f"được bù đắp bởi năng suất/xuất khẩu cao — phù hợp định hướng đột phá KH-CN, "
    f"chuyển đổi số theo Nghị quyết 57-NQ/TW.",
    "success",
)

# ─────────────────────────────────────────────────────────────────
# Câu 3.4.3 — Độ nhạy theo a6 (AI Readiness)
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 3.4.3 — Phân tích độ nhạy theo a₆ (AI Readiness)")

a6_range = np.arange(0.05, 0.45, 0.05)
priority_matrix = []
for a6 in a6_range:
    remaining = 1.0 - a6
    base_keys = [k for k in DEFAULT_W if k != "AI Readiness"]
    base_sum = sum(DEFAULT_W[k] for k in base_keys)
    w_new = {k: DEFAULT_W[k] / base_sum * remaining for k in base_keys}
    w_new["AI Readiness"] = a6
    priority_matrix.append(compute_priority(w_new))
priority_matrix = np.array(priority_matrix)

fig2 = go.Figure(go.Heatmap(
    z=priority_matrix.T, x=[f"{a:.2f}" for a in a6_range], y=sectors["sector_name_en"],
    colorscale="RdYlGn", colorbar=dict(title="Priority"),
))
fig2 = style_fig(fig2, "Heatmap Priority theo a₆ (AI Readiness)", height=480)
fig2.update_xaxes(title="a₆")
st.plotly_chart(fig2, use_container_width=True)

top3_each = [list(sectors["sector_name_en"].iloc[np.argsort(row)[::-1][:3]]) for row in priority_matrix]
stable = all(set(t) == set(top3_each[0]) for t in top3_each)

section_note(
    f"Khi a₆ thay đổi từ 0,05 đến 0,40, top-3 ngành "
    f"{'**ổn định**' if stable else '**có thay đổi**'} "
    f"(top-3 tại a₆={a6_range[0]:.2f}: {', '.join(top3_each[0])}; "
    f"tại a₆={a6_range[-1]:.2f}: {', '.join(top3_each[-1])}).",
    "info" if stable else "warning",
)

# ─────────────────────────────────────────────────────────────────
# Câu 3.4.4 — So sánh 2 bộ trọng số chính sách
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 3.4.4 — So sánh 'Tăng trưởng' vs 'Bao trùm'")

W_GROWTH = {"Tăng trưởng (%)": 0.25, "Năng suất (tỷ VND/LĐ)": 0.20, "Lan tỏa (0-1)": 0.10,
            "Xuất khẩu (tỷ USD)": 0.25, "Việc làm (tr.LĐ)": 0.05, "AI Readiness": 0.10, "Risk": 0.05}
W_INCLUSIVE = {"Tăng trưởng (%)": 0.05, "Năng suất (tỷ VND/LĐ)": 0.10, "Lan tỏa (0-1)": 0.20,
               "Xuất khẩu (tỷ USD)": 0.05, "Việc làm (tr.LĐ)": 0.25, "AI Readiness": 0.10, "Risk": 0.25}

p_growth = compute_priority(W_GROWTH)
p_inclusive = compute_priority(W_INCLUSIVE)

df_compare = pd.DataFrame({
    "Ngành": sectors["sector_name_en"],
    "Priority (Tăng trưởng)": p_growth,
    "Priority (Bao trùm)": p_inclusive,
})
top3_growth = df_compare.nlargest(3, "Priority (Tăng trưởng)")["Ngành"].tolist()
top3_inclusive = df_compare.nlargest(3, "Priority (Bao trùm)")["Ngành"].tolist()

fig3 = go.Figure()
fig3.add_trace(go.Bar(x=df_compare["Ngành"], y=df_compare["Priority (Tăng trưởng)"],
                       name="Định hướng tăng trưởng", marker_color=QUALITATIVE_SEQ[0]))
fig3.add_trace(go.Bar(x=df_compare["Ngành"], y=df_compare["Priority (Bao trùm)"],
                       name="Định hướng bao trùm", marker_color=QUALITATIVE_SEQ[1]))
fig3.update_layout(barmode="group")
fig3 = style_fig(fig3, "So sánh Priority theo hai định hướng chính sách", height=450)
fig3.update_xaxes(tickangle=-30)
st.plotly_chart(fig3, use_container_width=True)

overlap = set(top3_growth) & set(top3_inclusive)
section_note(
    f"Top-3 'Tăng trưởng': **{', '.join(top3_growth)}**. "
    f"Top-3 'Bao trùm': **{', '.join(top3_inclusive)}**. "
    f"Hai bộ trọng số {'có' if overlap else 'không có'} ngành chung "
    f"({', '.join(overlap) if overlap else 'không trùng nhau'}) — "
    f"cho thấy đánh đổi rõ giữa mục tiêu hiệu quả và mục tiêu công bằng/giảm rủi ro.",
    "info",
)
