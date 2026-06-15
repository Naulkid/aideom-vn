"""
pages/06_Bai6_TOPSIS_6Vung.py
=================================
Bài 6 — TOPSIS xếp hạng 6 vùng kinh tế Việt Nam theo mức độ ưu tiên đầu tư AI.

TOPSIS: chuẩn hóa vector → ma trận có trọng số → A*, A⁻ → khoảng cách Euclide → Cᵢ*.
So sánh trọng số chuyên gia vs trọng số Entropy (khách quan).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_regions
from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 6 — TOPSIS 6 vùng", page_icon="🏆", layout="wide")

page_header(
    "Bài 6 — TOPSIS xếp hạng 6 vùng kinh tế theo mức độ ưu tiên đầu tư AI",
    "MCDM: chuẩn hóa vector, Entropy weight — Quyết định 127/QĐ-TTg — Cấp độ TRUNG BÌNH",
    icon="🏆",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học (TOPSIS)", expanded=False):
    st.markdown("**Bước 1 — Chuẩn hóa vector:**")
    st.latex(r"r_{ij} = \frac{x_{ij}}{\sqrt{\sum_i x_{ij}^2}}")
    st.markdown("**Bước 2 — Ma trận có trọng số:**")
    st.latex(r"v_{ij} = w_j \cdot r_{ij}")
    st.markdown("**Bước 3 — Lời giải lý tưởng dương/âm:**")
    st.latex(r"A^* = \{\max_i v_{ij} \text{ (lợi ích)}; \min_i v_{ij} \text{ (chi phí)}\}, \quad A^- = \{\dots\}")
    st.markdown("**Bước 4 — Khoảng cách Euclide:**")
    st.latex(r"S_i^* = \sqrt{\sum_j (v_{ij}-v_j^*)^2}, \quad S_i^- = \sqrt{\sum_j (v_{ij}-v_j^-)^2}")
    st.markdown("**Bước 5 — Hệ số gần gũi & xếp hạng:**")
    st.latex(r"C_i^* = \frac{S_i^-}{S_i^* + S_i^-}, \quad 0 \le C_i^* \le 1")
    st.markdown("**Trọng số Entropy (khách quan):**")
    st.latex(r"E_j = -k\sum_i P_{ij}\ln P_{ij}, \quad k=\frac{1}{\ln n}, \quad w_j = \frac{1-E_j}{\sum_j(1-E_j)}")
    st.caption("Nguồn: Mục 6.2, Đề bài cuối kì — Quyết định 127/QĐ-TTg (AI ASEAN hub đến 2030).")

# ─────────────────────────────────────────────────────────────────
# Dữ liệu
# ─────────────────────────────────────────────────────────────────
regions = load_regions().copy()
CRITERIA = {
    "grdp_per_capita_million_VND": "GRDP/người (tr.VND)",
    "fdi_registered_billion_USD": "FDI (tỷ USD)",
    "digital_index_0_100": "Digital Index",
    "ai_readiness_0_100": "AI Readiness",
    "trained_labor_pct": "LĐ qua ĐT (%)",
    "rd_intensity_pct": "R&D/GRDP (%)",
    "internet_penetration_pct": "Internet (%)",
    "gini_coef": "Gini",
}
IS_BENEFIT = {"grdp_per_capita_million_VND": True, "fdi_registered_billion_USD": True,
               "digital_index_0_100": True, "ai_readiness_0_100": True,
               "trained_labor_pct": True, "rd_intensity_pct": True,
               "internet_penetration_pct": True, "gini_coef": False}
COLS = list(CRITERIA.keys())
X = regions[COLS].values.astype(float)
region_names = regions["region_name_en"].values

# ─────────────────────────────────────────────────────────────────
# Sidebar — trọng số
# ─────────────────────────────────────────────────────────────────
DEFAULT_W = [0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10]

with st.sidebar:
    st.markdown("### ⚙️ Trọng số chuyên gia")
    w_input = []
    for col, default in zip(COLS, DEFAULT_W):
        w_input.append(st.slider(CRITERIA[col], 0.0, 0.40, default, 0.01, key=f"w_{col}"))
    w = np.array(w_input)
    w = w / w.sum()
    st.caption(f"Trọng số đã chuẩn hóa (Σ=1): {', '.join(f'{v:.2f}' for v in w)}")

    st.divider()
    w_ai_sens = st.slider("Độ nhạy w_AI (câu 6.4.3)", 0.10, 0.40, float(w[3]), 0.01)


def run_topsis(X, w, is_benefit):
    R = X / np.sqrt((X ** 2).sum(axis=0))
    V = R * w
    is_b = np.array(is_benefit)
    A_star = np.where(is_b, V.max(axis=0), V.min(axis=0))
    A_neg = np.where(is_b, V.min(axis=0), V.max(axis=0))
    S_star = np.sqrt(((V - A_star) ** 2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
    return S_neg / (S_star + S_neg)


def entropy_weights(X, is_benefit):
    Xn = X.copy().astype(float)
    for j in range(X.shape[1]):
        if not is_benefit[j]:
            Xn[:, j] = Xn[:, j].max() - Xn[:, j]
    P = Xn / Xn.sum(axis=0)
    k = 1.0 / np.log(len(X))
    E = -k * np.nansum(P * np.log(P + 1e-12), axis=0)
    d = 1 - E
    return d / d.sum()


is_b_list = [IS_BENEFIT[c] for c in COLS]

# ─────────────────────────────────────────────────────────────────
# Câu 6.4.1 — TOPSIS trọng số chuyên gia
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 6.4.1 — TOPSIS với trọng số chuyên gia")

C_star = run_topsis(X, w, is_b_list)
df_rank = pd.DataFrame({"Vùng": region_names, "TOPSIS_score": C_star}).sort_values("TOPSIS_score", ascending=False)

fig1 = go.Figure(go.Bar(
    x=df_rank["TOPSIS_score"], y=df_rank["Vùng"], orientation="h",
    marker_color=QUALITATIVE_SEQ[0],
    text=[f"{v:.3f}" for v in df_rank["TOPSIS_score"]], textposition="outside",
))
fig1.update_yaxes(autorange="reversed")
fig1 = style_fig(fig1, "Xếp hạng TOPSIS — trọng số chuyên gia", height=420)
fig1.update_xaxes(title="Cᵢ*", range=[0, 1.05])
st.plotly_chart(fig1, use_container_width=True)

top_region = df_rank.iloc[0]["Vùng"]
section_note(
    f"Vùng dẫn đầu theo TOPSIS (trọng số chuyên gia): **{top_region}** "
    f"(Cᵢ* = {df_rank.iloc[0]['TOPSIS_score']:.3f}). Đây là vùng có chỉ số AI Readiness, "
    f"Digital Index và GRDP/người cao nhất — phù hợp để triển khai trung tâm AI quốc gia đầu tiên "
    f"theo Quyết định 127/QĐ-TTg.",
    "success",
)

# ─────────────────────────────────────────────────────────────────
# Câu 6.4.2 — TOPSIS trọng số Entropy
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 6.4.2 — TOPSIS với trọng số Entropy (khách quan)")

w_entropy = entropy_weights(X, is_b_list)
C_entropy = run_topsis(X, w_entropy, is_b_list)

df_compare = pd.DataFrame({
    "Vùng": region_names,
    "TOPSIS (chuyên gia)": C_star,
    "TOPSIS (Entropy)": C_entropy,
}).sort_values("TOPSIS (Entropy)", ascending=False)

col_l, col_r = st.columns([2, 1])
with col_l:
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=df_compare["Vùng"], y=df_compare["TOPSIS (chuyên gia)"],
                           name="Chuyên gia", marker_color=QUALITATIVE_SEQ[0]))
    fig2.add_trace(go.Bar(x=df_compare["Vùng"], y=df_compare["TOPSIS (Entropy)"],
                           name="Entropy", marker_color=QUALITATIVE_SEQ[1]))
    fig2.update_layout(barmode="group")
    fig2 = style_fig(fig2, "So sánh điểm TOPSIS: chuyên gia vs Entropy", height=420)
    fig2.update_xaxes(tickangle=-20)
    st.plotly_chart(fig2, use_container_width=True)

with col_r:
    st.markdown("**Trọng số Entropy**")
    df_w = pd.DataFrame({"Tiêu chí": [CRITERIA[c] for c in COLS], "w (Entropy)": w_entropy, "w (Chuyên gia)": w})
    st.dataframe(df_w.style.format({"w (Entropy)": "{:.3f}", "w (Chuyên gia)": "{:.3f}"}), use_container_width=True, hide_index=True)

rank_change = (
    df_compare["TOPSIS (chuyên gia)"].rank(ascending=False) - df_compare["TOPSIS (Entropy)"].rank(ascending=False)
).abs()
max_change_region = df_compare["Vùng"].iloc[rank_change.values.argmax()]
section_note(
    f"Trọng số Entropy nhấn vào tiêu chí có **độ phân tán lớn** giữa các vùng (FDI, Gini, R&D) "
    f"hơn là theo cảm tính chuyên gia (AI Readiness). Vùng có thay đổi xếp hạng lớn nhất: "
    f"**{max_change_region}** — do FDI và Gini phân tán mạnh giữa các vùng.",
    "info",
)

# ─────────────────────────────────────────────────────────────────
# Câu 6.4.3 — Độ nhạy w_AI
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 6.4.3 — Phân tích độ nhạy theo w_AI Readiness")

w_ai_range = np.arange(0.10, 0.45, 0.05)
sens_matrix = []
for w_ai in w_ai_range:
    remaining = 1.0 - w_ai
    base_idx = [j for j in range(8) if j != 3]
    base_sum = sum(DEFAULT_W[j] for j in base_idx)
    w_new = np.zeros(8)
    for j in base_idx:
        w_new[j] = DEFAULT_W[j] / base_sum * remaining
    w_new[3] = w_ai
    sens_matrix.append(run_topsis(X, w_new, is_b_list))
sens_matrix = np.array(sens_matrix)

fig3 = go.Figure()
for i, name in enumerate(region_names):
    fig3.add_trace(go.Scatter(x=w_ai_range, y=sens_matrix[:, i], mode="lines+markers",
                               name=name, line=dict(color=QUALITATIVE_SEQ[i % len(QUALITATIVE_SEQ)])))
fig3 = style_fig(fig3, "Độ nhạy điểm TOPSIS theo w_AI Readiness", height=440)
fig3.update_xaxes(title="w_AI")
fig3.update_yaxes(title="Cᵢ*")
st.plotly_chart(fig3, use_container_width=True)

top3_each = [list(pd.Series(row, index=region_names).nlargest(3).index) for row in sens_matrix]
stable = all(set(t) == set(top3_each[0]) for t in top3_each)
section_note(
    f"Khi w_AI thay đổi từ 0,10 đến 0,40, top-3 vùng "
    f"{'**ổn định**' if stable else '**có thay đổi**'}: "
    f"tại w_AI={w_ai_range[0]:.2f} → {', '.join(top3_each[0])}; "
    f"tại w_AI={w_ai_range[-1]:.2f} → {', '.join(top3_each[-1])}.",
    "success" if stable else "warning",
)

# ─────────────────────────────────────────────────────────────────
# Câu 6.4.4 — Đề xuất 3 vùng triển khai trung tâm AI
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 6.4.4 — Đề xuất 3 vùng triển khai trung tâm AI lớn")

top3_final = df_rank.head(3)
fig4 = go.Figure(go.Bar(
    x=top3_final["Vùng"], y=top3_final["TOPSIS_score"],
    marker_color=QUALITATIVE_SEQ[:3],
    text=[f"{v:.3f}" for v in top3_final["TOPSIS_score"]], textposition="outside",
))
fig4 = style_fig(fig4, "Top-3 vùng đề xuất triển khai trung tâm AI (theo Quyết định 127/QĐ-TTg)", height=380)
st.plotly_chart(fig4, use_container_width=True)

section_note(
    f"Theo TOPSIS (trọng số chuyên gia), 3 vùng được đề xuất: "
    f"**{', '.join(top3_final['Vùng'])}**. Đây là kết quả thuần kỹ thuật từ chỉ số sẵn sàng số/AI — "
    f"trong thực tế cần điều chỉnh thêm các tiêu chí địa-chính trị (an ninh quốc phòng, cân bằng "
    f"vùng miền, hạ tầng năng lượng) để bảo đảm tính khả thi và công bằng.",
    "info",
)
